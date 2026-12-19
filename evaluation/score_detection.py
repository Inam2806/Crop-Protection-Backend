
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
METHODS = ("coco", "world", "ensemble")


def box_iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / (aa + bb - intersection) if aa + bb > intersection else 0.0


def valid_box(box):
    return (isinstance(box, list) and len(box) == 4 and
            all(isinstance(v, (int, float)) and math.isfinite(v) for v in box) and
            box[2] > box[0] and box[3] > box[1])


def load_inputs(annotation_path, prediction_path):
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    rows = json.loads(Path(prediction_path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Predictions must be a JSON list")
    images = {i["id"]: i for i in data["images"]}
    cats = {c["id"]: c["name"] for c in data["categories"]}
    if len(images) != len(data["images"]) or len(cats) != len(data["categories"]):
        raise ValueError("Duplicate image or category IDs")
    if not images or not cats or len(set(cats.values())) != len(cats):
        raise ValueError("Require images and unique category names")
    truths = defaultdict(list)
    for a in data["annotations"]:
        if a.get("iscrowd") or a.get("ignore"):
            raise ValueError("Crowd and ignore annotations are unsupported")
        if a["image_id"] not in images or a["category_id"] not in cats:
            raise ValueError("Annotation references an unknown image or category")
        x, y, w, h = a["bbox"]
        b = [x, y, x + w, y + h]
        if not valid_box(b):
            raise ValueError("Invalid ground truth box")
        truths[(a["image_id"], cats[a["category_id"]])].append(b)
    for p in rows:
        if (p.get("method") not in METHODS or p.get("image_id") not in images or
                p.get("category") not in cats.values() or not valid_box(p.get("box")) or
                not isinstance(p.get("confidence"), (int, float)) or
                not math.isfinite(p["confidence"]) or not 0 <= p["confidence"] <= 1):
            raise ValueError("Invalid prediction or unknown method/image/category")
    return images, cats, truths, rows


def match(preds, truths, threshold):
    """Confidence ordered, one-to-one match within each image and class."""
    used = defaultdict(set)
    tp, fp = [], []
    for p in sorted(preds, key=lambda r: -r["confidence"]):
        key = (p["image_id"], p["category"])
        choices = [(box_iou(p["box"], b), j) for j, b in enumerate(truths[key])
                   if j not in used[key]]
        overlap, index = max(choices, default=(0.0, -1))
        hit = index >= 0 and overlap >= threshold
        if hit:
            used[key].add(index)
        tp.append(int(hit))
        fp.append(int(not hit))
    return tp, fp


def average_precision(tp, fp, n_gt):
    if not n_gt:
        return None
    cum_tp = cum_fp = 0
    recalls, precisions = [], []
    for hit, false in zip(tp, fp):
        cum_tp += hit
        cum_fp += false
        recalls.append(cum_tp / n_gt)
        precisions.append(cum_tp / (cum_tp + cum_fp))
    return sum(max((p for r, p in zip(recalls, precisions) if r >= step / 100),
                   default=0.0) for step in range(101)) / 101


def score(images, cats, truths, predictions):
    present = sorted({cat for _, cat in truths})
    if not present:
        raise ValueError("No annotated objects; cannot compute recall or AP")
    summary = {"images": len(images), "annotated_objects": sum(map(len, truths.values())),
               "classes_with_ground_truth": present, "methods": {}}
    for method in METHODS:
        rows = [p for p in predictions if p["method"] == method]
        class_ap = {}
        total_tp = total_fp = total_gt = 0
        for cat in present:
            gt_count = sum(len(v) for (image_id, label), v in truths.items() if label == cat)
            cat_rows = [p for p in rows if p["category"] == cat]
            aps = []
            for iou in THRESHOLDS:
                tp, fp = match(cat_rows, truths, iou)
                aps.append(average_precision(tp, fp, gt_count))
                if iou == 0.50:
                    total_tp += sum(tp)
                    total_fp += sum(fp)
                    total_gt += gt_count
            class_ap[cat] = {"gt": gt_count, "ap50": aps[0], "ap50_95": sum(aps) / 10}
        # False detections in classes with zero GT are counted in micro precision.
        total_fp += sum(p["category"] not in present for p in rows)
        summary["methods"][method] = {
            "predictions": len(rows), "tp50": total_tp, "fp50": total_fp,
            "fn50": total_gt - total_tp,
            "precision50": total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0,
            "recall50": total_tp / total_gt,
            "map50": sum(c["ap50"] for c in class_ap.values()) / len(class_ap),
            "map50_95": sum(c["ap50_95"] for c in class_ap.values()) / len(class_ap),
            "per_class": class_ap,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    images, cats, truths, predictions = load_inputs(args.annotations, args.predictions)
    result = score(images, cats, truths, predictions)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, m in result["methods"].items():
        print(f"{name:8} P50={m['precision50']:.3f} R50={m['recall50']:.3f} "
              f"mAP50={m['map50']:.3f} mAP50:95={m['map50_95']:.3f}")


if __name__ == "__main__":
    main()
