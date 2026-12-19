
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

# Direct execution from backend/evaluation must still find backend/config.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def image_files(images):
    return sorted(p for p in images.rglob("*") if p.is_file() and
                  p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})

#one yolo .txt file contains multiple lines, each line is a box with format: class cx cy w h
def parse_label(path):
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_no}: expected 'class cx cy w h' (YOLO boxes)")
        try:
            index = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: invalid number") from exc
        if index < 0 or not all(math.isfinite(v) for v in (cx, cy, w, h)):
            raise ValueError(f"{path}:{line_no}: invalid class ID or coordinate")
        if not all(0 <= v <= 1 for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f"{path}:{line_no}: expected normalized nonzero boxes")
        records.append((index, cx, cy, w, h))
    return records

#	Checks whether any edge extends beyond the image
def box_crosses_boundary(row):
    _, cx, cy, w, h = row
    return cx - w / 2 < 0 or cy - h / 2 < 0 or cx + w / 2 > 1 or cy + h / 2 > 1

#Clips the box to the image and converts it to pixel [x, y, width, height]
def clipped_box(row, width, height):
    """Clamp normalized YOLO extents to the actual image before converting."""
    _, cx, cy, w, h = row
    x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
    x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Box is entirely outside the image")
    return [x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height]

#Counts files and class IDs; reports missing, invalid, and boundary-crossing labels
def inspect(root, split):
    images_dir, labels_dir = root / split / "images", root / split / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError(f"Missing images/ or labels/ in {root / split}")
    images = image_files(images_dir)
    labels = sorted(labels_dir.rglob("*.txt"))
    if not images:
        raise ValueError("No supported images found")
    ids = Counter()
    crossing = 0
    crossing_examples = []
    invalid = []
    for path in labels:
        try:
            rows = parse_label(path)
        except ValueError as exc:
            invalid.append(str(exc))
            continue
        ids.update(row[0] for row in rows)
        for row in rows:
            if box_crosses_boundary(row):
                crossing += 1
                if len(crossing_examples) < 5:
                    crossing_examples.append({"file": str(path.relative_to(root)),
                                              "box": list(row)})
    pairs = []
    missing = []
    for path in images:
        rel = path.relative_to(images_dir).with_suffix(".txt")
        if (labels_dir / rel).is_file():
            if len(pairs) < 5:
                pairs.append({"image": str(path.relative_to(root)), "label": str((labels_dir / rel).relative_to(root))})
        else:
            missing.append(str(path.relative_to(root)))
    descriptor_files = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                              if p.is_file() and p.suffix.lower() in {".yaml", ".yml"})
    result = {"split": split, "images": len(images), "labels": len(labels),
              "class_id_counts": dict(sorted(ids.items())),
              "images_missing_label_file": len(missing),
              "missing_label_examples": missing[:5], "paired_examples": pairs,
              "yaml_files": descriptor_files[:20],
              "boxes_crossing_image_boundary": crossing,
              "crossing_examples": crossing_examples,
              "invalid_label_files": len(invalid),
              "invalid_examples": invalid[:5]}
    return result

#Saves sample test images with boxes marked by numeric class ID
def review(root, output, per_class):
    """Draw box ID overlays so a human can verify which animal each ID means."""
    import cv2
    images_dir, labels_dir = root / "test" / "images", root / "test" / "labels"
    counts = Counter()
    for path in image_files(images_dir):
        rel = path.relative_to(images_dir)
        label = labels_dir / rel.with_suffix(".txt")
        if not label.is_file():
            continue
        rows = parse_label(label)
        ids = {r[0] for r in rows}
        chosen = [index for index in sorted(ids) if counts[index] < per_class]
        if not chosen:
            continue
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode {path}")
        h, w = frame.shape[:2]
        for index, cx, cy, bw, bh in rows:
            x, y, bw_px, bh_px = clipped_box((index, cx, cy, bw, bh), w, h)
            x1, y1 = round(x), round(y)
            x2, y2 = round(x + bw_px), round(y + bh_px)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f"ID {index}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        for index in chosen:
            folder = output / f"id_{index}"
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"example_{counts[index] + 1}.jpg"
            if not cv2.imwrite(str(target), frame):
                raise OSError(f"Could not write {target}")
            counts[index] += 1
    if not counts:
        raise ValueError("No YOLO boxes found in the test split")
    print(f"Wrote review images to {output}; inspect ALL IDs, then create class-map.json "
          "using the verified original class IDs. Boxes are labeled ID <number>.")
    print(json.dumps(dict(sorted(counts.items())), indent=2))

#Creates COCO-style ground truth, excluding IDs mapped to null
def convert(root, split, mapping_path, output, allow_missing=False):
    if split != "test":
        raise ValueError("Evaluation conversion only accepts the untouched test split")
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Supply a JSON object mapping original numeric class IDs to app labels or null")
    # Import inside convert so inspect works even before project dependencies are installed.
    from config import COCO_LABELS, WORLD_SPECIES
    from models import normalize_label
    allowed = COCO_LABELS | WORLD_SPECIES
    for key, name in mapping.items():
        if not key.isdecimal() or (name is not None and
                                    (not isinstance(name, str) or name not in allowed or normalize_label(name) != name)):
            raise ValueError(f"Invalid mapping for class ID {key!r}; use a canonical app label or null")
    import cv2
    images_dir, labels_dir = root / "test" / "images", root / "test" / "labels"
    images, annotations = [], []
    missing = []
    clipped_count = 0
    for path in image_files(images_dir):
        rel = path.relative_to(images_dir)
        label = labels_dir / rel.with_suffix(".txt")
        if not label.is_file():
            missing.append(str(rel))
            if not allow_missing:
                continue
        boxes = parse_label(label) if label.is_file() else []
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode image: {path}")
        height, width = frame.shape[:2]
        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": rel.as_posix(),
                       "width": width, "height": height})
        for class_id, cx, cy, w, h in boxes:
            key = str(class_id)
            if key not in mapping:
                raise ValueError(f"Unknown class ID {class_id} in {label}; verify mapping before scoring")
            category = mapping[key]
            if category is None:
                continue  # explicitly out-of-scope animal class
            row = (class_id, cx, cy, w, h)
            if box_crosses_boundary(row):
                clipped_count += 1
            bbox = clipped_box(row, width, height)
            annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                "category_id": sorted(allowed).index(category) + 1,
                                "bbox": bbox,
                                "area": bbox[2] * bbox[3], "iscrowd": 0})
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} images have no label .txt, e.g. {missing[:3]}; "
                         "review them as truly empty before using --allow-missing-labels")
    if not annotations:
        raise ValueError("No in-scope boxes found; class mapping and test labels need checking")
    result = {"images": images, "categories": [
        {"id": i + 1, "name": name} for i, name in enumerate(sorted(allowed))],
        "annotations": annotations}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return len(images), len(annotations), clipped_count

#Chooses which of the three commands to run
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("inspect", help="List available YOLO IDs and paired files")
    check.add_argument("--dataset", type=Path, required=True)
    check.add_argument("--split", choices=("train", "val", "test"), default="test")
    visual = sub.add_parser("review", help="Draw class IDs on test images for mapping review")
    visual.add_argument("--dataset", type=Path, required=True)
    visual.add_argument("--output-dir", type=Path, required=True)
    visual.add_argument("--per-class", type=int, default=3)
    export = sub.add_parser("convert", help="Convert test YOLO labels to COCO JSON")
    export.add_argument("--dataset", type=Path, required=True)
    export.add_argument("--split", choices=("test",), default="test")
    export.add_argument("--class-map", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--allow-missing-labels", action="store_true")
    args = parser.parse_args()
    if args.command == "inspect":
        print(json.dumps(inspect(args.dataset, args.split), indent=2))
    elif args.command == "review":
        if args.per_class < 1:
            parser.error("--per-class must be positive")
        review(args.dataset, args.output_dir, args.per_class)
    else:
        n, m, clipped = convert(args.dataset, args.split, args.class_map, args.output,
                                args.allow_missing_labels)
        print(f"Converted {n} test images and {m} in-scope animal boxes to {args.output}; "
              f"clipped {clipped} boxes at image edges")


if __name__ == "__main__":
    main()
