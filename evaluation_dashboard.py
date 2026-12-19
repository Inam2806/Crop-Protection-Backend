"""Read saved offline detection metrics for the frontend, without serving images."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
METHODS = ("coco", "world", "ensemble")


def _read_metrics(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError(f"Metric file is unexpectedly large: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_evaluation_dashboard(results_dir=RESULTS):
    """Return method summaries; require a matching baseline for union results."""
    results_dir = Path(results_dir)
    metrics_path = results_dir / "detection_metrics.json"
    if not metrics_path.is_file():
        return {"available": False, "message": "Run the offline detection scoring command to create detection_metrics.json."}

    metrics = _read_metrics(metrics_path)
    originals = metrics["methods"]
    if not all(isinstance(originals.get(key), dict) for key in METHODS):
        raise ValueError("Detection metrics are missing one or more methods")

    methods = {"coco": originals["coco"], "world": originals["world"],
               "existing_fusion": originals["ensemble"]}
    union_status = "missing"
    union_path = results_dir / "union_diagnostic.json"
    if union_path.is_file():
        try:
            union = _read_metrics(union_path)
            previous = union["results"]
            matching = (union["images"] == metrics["images"] and
                        previous["coco"] == originals["coco"] and
                        previous["world"] == originals["world"] and
                        previous["existing_fusion"] == originals["ensemble"])
            if matching and isinstance(previous.get("unfiltered_union"), dict):
                methods["unfiltered_union"] = previous["unfiltered_union"]
                union_status = "exploratory"
            else:
                union_status = "stale"
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            union_status = "unreadable"

    return {
        "available": True,
        "dataset": {
            "images": metrics["images"],
            "annotated_objects": metrics["annotated_objects"],
            "classes_with_ground_truth": metrics["classes_with_ground_truth"],
        },
        "methods": methods,
        "union_status": union_status,
        "protocol": "Custom 101-point AP; class-matched boxes; IoU 0.50 and 0.50–0.95.",
        "scope": "Offline Animal Intrusion test split. Only classes with verified ground truth count toward mAP.",
        "limitations": "Union was proposed after viewing this test set; confirm on fresh held-out data. No real farm trial results are included.",
    }
