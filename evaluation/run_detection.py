"""Run the project's COCO, YOLO-World and fusion outputs on identical images."""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Settings  # noqa: E402
from detectors import CocoDetector, DetectorEnsemble, WorldDetector  # noqa: E402
from models import normalize_label  # noqa: E402


async def evaluate(args):
    dataset = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    images = dataset["images"]
    if not images or len({i["id"] for i in images}) != len(images):
        raise ValueError("Require uniquely identified test images")
    classes = {c["name"] for c in dataset["categories"]}
    if len(classes) != len(dataset["categories"]) or any(
            label != normalize_label(label) for label in classes):
        raise ValueError("Use unique canonical lower-case category names from config.py")
    cfg = Settings.from_env()
    coco = CocoDetector(cfg)
    world = WorldDetector(cfg)
    fused = DetectorEnsemble([coco, world], cfg)
    output = []
    timing = {name: [] for name in ("coco", "world", "ensemble")}
    root = Path(args.images).resolve()
    for image in images:
        # COCO file_name is a relative path inside --images, never an absolute path.
        relative = Path(image["file_name"])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or unsafe image path: {relative}")
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode {relative}")
        if frame.shape[1] != image["width"] or frame.shape[0] != image["height"]:
            raise ValueError(f"Image dimensions differ from annotation: {relative}")
        for method, runner in (("coco", coco.predict), ("world", world.predict),
                               ("ensemble", fused.detect)):
            start = time.perf_counter()
            if method == "ensemble":
                response = await runner(frame)
                if response.partial or response.all_failed:
                    raise RuntimeError(f"Ensemble detector failure on {relative}: {response.failed}")
                detections = response.detections
            else:
                detections = runner(frame)
            timing[method].append((time.perf_counter() - start) * 1000)
            for det in detections:
                if det.label in classes:
                    output.append({"method": method, "image_id": image["id"],
                                   "category": det.label, "confidence": det.confidence,
                                   "box": det.box})
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    timings = {name: {"mean_ms": sum(v) / len(v), "images": len(v)}
               for name, v in timing.items()}
    dest.with_suffix(".timing.json").write_text(json.dumps({
        "timing": timings, "weights": {"coco": cfg.model_path,
                                       "world": cfg.world_model_path},
        "thresholds": {"detection_conf": cfg.detection_conf,
                       "specialist_min_conf": cfg.specialist_min_conf,
                       "single_model_min_conf": cfg.single_model_min_conf,
                       "min_box_area": cfg.min_box_area},
        "warning": "Sequential cold/warm inference timing; rerun after warmup for latency claims."
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(output)} detections from {len(images)} images to {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--output", required=True)
    asyncio.run(evaluate(ap.parse_args()))
