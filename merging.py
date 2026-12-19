"""Box geometry and cross-model detection merging/voting logic."""
from typing import Dict, List, Optional, Tuple

from config import (
    BLOCKER_LABELS,
    COCO_LOOKALIKES,
    DEFAULT_MODEL_WEIGHT,
    MODEL_WEIGHTS,
    WORLD_SPECIES,
)
from models import Detection, Discarded

# interections and unions are used to compute IoU and containment ratios.  The
# same_object() function is used to cluster boxes and to detect when a person
# box is blocking an animal box.  The _resolve_cluster() function is used to
# pick a single label for a cluster of boxes, and merge the cluster into one
# Detection object.  The merge_detections() function is the main entry point,
# which clusters, resolves, and removes animals that are blocked by a person.
def iou(a: List[float], b: List[float]) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _overlap(a: List[float], b: List[float]) -> Tuple[float, float]:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0, 0.0
    inter = iw * ih
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter, (inter / smaller if smaller > 0 else 0.0)


def same_object(a: List[float], b: List[float], iou_threshold: float) -> bool:
    if iou(a, b) >= iou_threshold:
        return True
    _, contained = _overlap(a, b)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    ratio = min(area_a, area_b) / max(area_a, area_b) if max(area_a, area_b) > 0 else 0.0
    return contained >= 0.85 and ratio >= 0.4


def _resolve_cluster(
    cluster: List[Detection],
    world_specific_min_conf: float,
) -> Tuple[Optional[Detection], List[Detection], List[Discarded]]:
    """Pick one label for a cluster of animal boxes.

    Returns (winner, winner_members, discarded_members).
    """
    per_label_source_conf: Dict[str, Dict[str, float]] = {}
    for det in cluster:
        for source in (det.sources or ["unknown"]):
            source_map = per_label_source_conf.setdefault(det.label, {})
            source_map[source] = max(source_map.get(source, 0.0), det.confidence)

    scores: Dict[str, float] = {}
    best_conf: Dict[str, float] = {}
    for label, source_conf in per_label_source_conf.items():
        weighted = sorted(
            (conf * MODEL_WEIGHTS.get(source, DEFAULT_MODEL_WEIGHT)
             for source, conf in source_conf.items()),
            reverse=True,
        )
        score = weighted[0] + 0.35 * sum(weighted[1:])
        score += 0.05 * max(0, len(source_conf) - 1)
        scores[label] = score
        best_conf[label] = max(source_conf.values())

    winner = max(scores, key=lambda label: (scores[label], best_conf[label]))

    # Specialist preference for COCO lookalikes that may really be a
    # boar/nilgai/other Indian species. Heuristic, not calibration.
    if winner in COCO_LOOKALIKES:
        candidates = [
            d for d in cluster
            if d.label in WORLD_SPECIES and "world" in d.sources
            and d.confidence >= world_specific_min_conf
            and d.confidence >= 0.70 * best_conf[winner]
        ]
        if candidates:
            winner = max(candidates, key=lambda d: d.confidence).label

    members = [d for d in cluster if d.label == winner]
    top = max(members, key=lambda d: d.confidence)
    sources = sorted({s for d in members for s in d.sources})
    detected_by = sorted({s for d in cluster for s in d.sources})

    alternatives = [
        {"label": label, "confidence": round(best_conf[label], 3),
         "sources": sorted(per_label_source_conf[label])}
        for label in sorted(scores, key=scores.get, reverse=True) if label != winner
    ]

    discarded: List[Discarded] = []
    for d in cluster:
        if d.label != winner:
            discarded.append(Discarded(d, f"lost label conflict to '{winner}'"))
        elif d is not top:
            discarded.append(Discarded(d, "merged into higher-confidence duplicate"))

    result = Detection(winner, top.confidence, list(top.box), sources, detected_by, alternatives)
    return result, members, discarded


def merge_detections(
    detections: List[Detection],
    iou_threshold: float,
    person_blocker_conf: float = 0.25,
    world_specific_min_conf: float = 0.55,
) -> Tuple[List[Detection], List[Discarded]]:
    """Cluster and merge detections, discarding those blocked by a person."""
    discarded: List[Discarded] = []
    persons = [d for d in detections if d.label in BLOCKER_LABELS]
    animals = [d for d in detections if d.label not in BLOCKER_LABELS]
    blockers = [p for p in persons if p.confidence >= person_blocker_conf]
    for p in persons:
        discarded.append(Discarded(p, "person detection (blocker only, not an animal)"))

    # Cluster against the cluster's seed (highest-confidence) box, not any
    # member, so neighbouring animals can't be chained into one cluster.
    clusters: List[List[Detection]] = []
    for det in sorted(animals, key=lambda d: d.confidence, reverse=True):
        home = next((c for c in clusters if same_object(c[0].box, det.box, iou_threshold)), None)
        if home is None:
            clusters.append([det])
        else:
            home.append(det)

    resolved: List[Detection] = []
    for cluster in clusters:
        winner, members, lost = _resolve_cluster(cluster, world_specific_min_conf)
        discarded.extend(lost)
        blocking = next(
            (p for p in blockers
             if any(same_object(p.box, m.box, iou_threshold) for m in members)),
            None,
        )
        if blocking is not None:
            discarded.append(Discarded(
                winner, f"overlaps person box (person conf {blocking.confidence:.2f})"))
            continue
        resolved.append(winner)

    resolved.sort(key=lambda d: (d.votes, d.confidence), reverse=True)
    return resolved, discarded
