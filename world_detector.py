from __future__ import annotations

from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np
from ultralytics import YOLOWorld


PROMPTS_TO_LABELS: Dict[str, str] = {
    "wild boar": "boar",
    "monkey": "monkey",
    "deer": "deer",
    "nilgai": "nilgai",
    "water buffalo": "buffalo",
    "goat": "goat",
    "peacock": "peacock",
    "leopard": "leopard",
    "tiger": "tiger",
}


class IndianWildlifeModel:
    def __init__(
        self,
        weights: str | None = None,
        confidence: float = 0.30,
        min_box_area: float = 1000.0,
        image_size: int = 640,
    ) -> None:
        self.weights = weights or os.getenv("WORLD_MODEL_NAME", "yolov8s-worldv2.pt")
        self.confidence = confidence
        self.min_box_area = min_box_area
        self.image_size = image_size
        self.prompts = list(PROMPTS_TO_LABELS)
        self.labels = list(PROMPTS_TO_LABELS.values())
        self.model = YOLOWorld(self.weights)
        self.model.set_classes(self.prompts)

    def predict(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        result = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence,
            iou=0.45,
            verbose=False,
        )[0]
        predictions: List[Dict[str, Any]] = []
        if result.boxes is None:
            return predictions

        for box in result.boxes:
            idx = int(box.cls[0].item())
            prompt = self.model.names[idx]
            label = PROMPTS_TO_LABELS.get(str(prompt).lower().strip())
            if label is None:
                continue
            xyxy = [float(x) for x in box.xyxy[0].tolist()]
            area = max(0.0, xyxy[2] - xyxy[0]) * max(0.0, xyxy[3] - xyxy[1])
            if area < self.min_box_area:
                continue
            predictions.append({
                "label": label,
                "confidence": float(box.conf[0].item()),
                "box": xyxy,
            })
        return predictions
