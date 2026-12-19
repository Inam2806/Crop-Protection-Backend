
import argparse
import json
from pathlib import Path

from score_detection import load_inputs, score


def compare(annotations, predictions):
    images, cats, truths, rows = load_inputs(annotations, predictions)
    originals = score(images, cats, truths, rows)["methods"]
    individual = [p for p in rows if p["method"] in ("coco", "world")]
    if not any(p["method"] == "coco" for p in individual) or not any(
            p["method"] == "world" for p in individual):
        raise ValueError("Need saved predictions from both individual models")
    # Reuse the scorer's third method slot for the candidate; retain both
    # original model rows to keep the same target classes and false positives.
    candidate_rows = individual + [dict(p, method="ensemble") for p in individual]
    union = score(images, cats, truths, candidate_rows)["methods"]["ensemble"]
    return {
        "scope": "exploratory test-set ablation; not independent validation",
        "method": "unfiltered union of saved COCO and YOLO-World predictions",
        "images": len(images),
        "results": {"coco": originals["coco"], "world": originals["world"],
                    "existing_fusion": originals["ensemble"], "unfiltered_union": union},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = compare(args.annotations, args.predictions)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, metrics in result["results"].items():
        print(f"{name:17} P50={metrics['precision50']:.3f} "
              f"R50={metrics['recall50']:.3f} mAP50={metrics['map50']:.3f} "
              f"mAP50:95={metrics['map50_95']:.3f}")
    print("Exploratory only: inspect validation data and confirm on fresh held-out data.")


if __name__ == "__main__":
    main()
