"""Detector implementations, the ensemble runner and its builder."""
import asyncio
import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from ultralytics import YOLO

from config import (
    BLOCKER_LABELS,
    COCO_ANIMALS,
    COCO_BLOCKERS,
    COCO_LABELS,
    COCO_LOOKALIKES,
    Settings,
    BASE_DIR,
)
from merging import merge_detections
from models import Detection, Discarded, normalize_label

log = logging.getLogger("crop-protection")

#Ye common rule define karta hai: har detector ek image frame lega aur usme detect hue animals ki Detection objects wali list return karega.”

class Detector:
    name = "detector"
    timeout_s: Optional[float] = None
    disabled_reason: Optional[str] = None
    consecutive_failures: int = 0
    last_error: Optional[str] = None

    def predict(self, frame: np.ndarray) -> List[Detection]:
        raise NotImplementedError


class CocoDetector(Detector):
    name = "coco"

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.model = YOLO(cfg.model_path)
        self.animal_ids, self.blocker_ids = self._map_classes() # pairing karo

    def _map_classes(self):

        names = getattr(self.model, "names", None)
        if not names:
            log.warning("Model exposes no class names; assuming standard COCO indices")
            return dict(COCO_ANIMALS), dict(COCO_BLOCKERS)
        animals: Dict[int, str] = {}
        blockers: Dict[int, str] = {}
        for idx, raw in dict(names).items():
            label = normalize_label(str(raw))
            if label in COCO_LABELS:
                animals[int(idx)] = label
            elif label in BLOCKER_LABELS:
                blockers[int(idx)] = label
        if not animals:
            raise RuntimeError(f"{self.cfg.model_path} has no recognised animal classes")
        missing = COCO_LABELS - set(animals.values())
        if missing:
            log.warning("COCO weights lack expected classes: %s", sorted(missing))
        return animals, blockers

    def predict(self, frame: np.ndarray) -> List[Detection]:
        inference_conf = min(self.cfg.detection_conf, self.cfg.person_blocker_conf)
        result = self.model(frame, imgsz=640, conf=inference_conf, iou=0.45, verbose=False)[0]

        found: List[Detection] = []
        for box in (result.boxes if result.boxes is not None else []):
            class_id = int(box.cls[0])
            label = self.animal_ids.get(class_id) or self.blocker_ids.get(class_id)
            if label is None:
                continue

            confidence = float(box.conf[0])
            minimum_conf = (
                self.cfg.person_blocker_conf if label in BLOCKER_LABELS
                else self.cfg.detection_conf
            )
            if confidence < minimum_conf:
                continue

            det = Detection(label, confidence, [float(v) for v in box.xyxy[0].tolist()], [self.name])
            if det.area >= self.cfg.min_box_area:
                found.append(det)
        return found


class WorldDetector(Detector):
    """Optional zero-shot specialist for animal classes outside COCO."""
    name = "world"
    #	YOLO-World model load karta hai aur uske confidence aur minimum box-size settings deta hai.
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        # Lazy import lets COCO continue to run if world_detector.py or its
        # dependencies are unavailable. build_ensemble catches the exception.
        from world_detector import IndianWildlifeModel

        self.engine = IndianWildlifeModel(
            weights=cfg.world_model_path,
            confidence=cfg.specialist_min_conf,
            min_box_area=cfg.min_box_area,
        )
    # 	Image par YOLO-World chalata hai aur results ko COCO wale common Detection format mein badalta hai.
    def predict(self, frame: np.ndarray) -> List[Detection]:
        return [
            Detection(normalize_label(p["label"]), p["confidence"], p["box"], [self.name])
            for p in self.engine.predict(frame)
        ]


@dataclass
class DetectionResult:
    detections: List[Detection]
    per_source: Dict[str, int]
    raw: List[Detection]
    discarded: List[Discarded]
    failed: Dict[str, str] = field(default_factory=dict)  # detector name -> error
    attempted: int = 0

    @property
    def all_failed(self) -> bool:
        return self.attempted > 0 and len(self.failed) == self.attempted

    @property
    def partial(self) -> bool:
        return bool(self.failed)


class DetectorEnsemble: #setting set karo 
    def __init__(self, detectors: List[Detector], cfg: Settings):
        self.detectors = detectors
        self.cfg = cfg
        # One lock per detector: a loaded YOLO model must not run two
        # inferences at once. Different detectors still run in parallel.
        self._locks = {d.name: threading.Lock() for d in detectors}

    @property
    def names(self) -> List[str]:
        return [d.name for d in self.detectors if not d.disabled_reason]

    @property
    def disabled(self) -> Dict[str, str]:
        return {d.name: d.disabled_reason for d in self.detectors if d.disabled_reason}

    @property
    def status(self) -> Dict[str, Dict[str, object]]:
        """Runtime health: loaded does not mean healthy."""
        return {
            d.name: {
                "loaded": True,
                "healthy": d.consecutive_failures == 0 and not d.disabled_reason,
                "consecutive_failures": d.consecutive_failures,
                "last_error": d.last_error,
            }
            for d in self.detectors
        }

    async def _run(self, detector: Detector, frame: np.ndarray) -> List[Detection]:
        lock = self._locks[detector.name]

        def guarded() -> List[Detection]:
            with lock:
                return detector.predict(frame)

        job = asyncio.to_thread(guarded)
        return await (asyncio.wait_for(job, detector.timeout_s) if detector.timeout_s else job)

    def _single_threshold(self, d: Detection) -> float:
        if d.sources == ["world"]:
            return max(self.cfg.single_model_min_conf, self.cfg.specialist_min_conf, 0.45)
        if d.label in COCO_LOOKALIKES and d.sources == ["coco"]:
            return max(self.cfg.single_model_min_conf, self.cfg.coco_lookalike_min_conf)
        return self.cfg.single_model_min_conf

    async def detect(self, frame: np.ndarray) -> DetectionResult:
        active = [d for d in self.detectors if not d.disabled_reason]
        outputs = await asyncio.gather(
            *(self._run(d, frame) for d in active), return_exceptions=True
        )

        raw: List[Detection] = []
        per_source: Dict[str, int] = {}
        failed: Dict[str, str] = {}
        for detector, out in zip(active, outputs):
            if isinstance(out, BaseException):
                msg = f"{type(out).__name__}: {out!r}"
                log.warning("Detector %s failed: %s", detector.name, msg)
                detector.consecutive_failures += 1
                detector.last_error = msg
                per_source[detector.name] = -1
                failed[detector.name] = msg
                continue
            detector.consecutive_failures = 0
            detector.last_error = None
            per_source[detector.name] = len(out)
            raw.extend(out)

        # Apply each detection's own acceptance threshold BEFORE label
        # resolution, so a weak candidate can't win a conflict and then be
        # dropped, taking a valid rival label down with it.
        eligible: List[Detection] = []
        discarded: List[Discarded] = []
        for d in raw:
            if d.label in BLOCKER_LABELS:
                eligible.append(d)
                continue
            threshold = self._single_threshold(d)
            if d.confidence >= threshold:
                eligible.append(d)
            else:
                discarded.append(Discarded(
                    d, f"below {'/'.join(d.sources)} acceptance threshold {threshold:.2f}"))

        merged, merge_discarded = merge_detections(
            eligible, self.cfg.merge_iou,
            self.cfg.person_blocker_conf,
            self.cfg.world_specific_min_conf,
        )
        discarded.extend(merge_discarded)

        # Safety net for merged detections (e.g. if labels ever overlap
        # between models and sources change after merging).
        kept: List[Detection] = []
        for d in merged:
            threshold = self._single_threshold(d)
            if d.confidence >= threshold:
                kept.append(d)
            else:
                log.info("Dropped detection %s %.2f from %s (< %.2f)",
                         d.label, d.confidence, d.sources, threshold)
                discarded.append(Discarded(
                    d, f"below confidence threshold {threshold:.2f} for sources {d.sources}"))

        kept.sort(key=lambda d: (d.confidence, d.votes), reverse=True)
        return DetectionResult(kept, per_source, raw, discarded, failed, attempted=len(active))


def build_ensemble(cfg: Settings) -> DetectorEnsemble:
    detectors: List[Detector] = []

    try:
        coco = CocoDetector(cfg)
        detectors.append(coco)
        # Record the mapping actually resolved from the loaded weights.
        try:
            with open(BASE_DIR / "class_mapping.json", "w") as fh:
                json.dump({str(k): v for k, v in sorted(coco.animal_ids.items())}, fh, indent=2)
        except OSError as exc:
            log.warning("Could not write class_mapping.json: %s", exc)
        log.info("Loaded COCO model: %s", cfg.model_path)
    except Exception as exc:
        log.error("Could not load COCO model %s: %s", cfg.model_path, exc)

    if cfg.world_enabled:
        try:
            detectors.append(WorldDetector(cfg))
            log.info("Loaded YOLO-World model: %s", cfg.world_model_path)
        except Exception as exc:
            log.exception("Could not load YOLO-World; continuing with other detectors: %s", exc)
    else:
        log.info("YOLO-World disabled by ENABLE_WORLD_DETECTOR=false")

    if not detectors:
        log.error("No detectors available; /detect will return 503")
    return DetectorEnsemble(detectors, cfg)
