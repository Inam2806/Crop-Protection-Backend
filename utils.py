"""Small helpers: snapshot drawing and JSON file reading."""
import json
import os
import uuid
import tempfile
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import SNAPSHOT_DIR
from models import Detection


def save_snapshot(frame: np.ndarray, detections: List[Detection]) -> Optional[str]:
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    # Best-effort TTL cleanup on each saved frame; snapshots are publicly linked
    # if PUBLIC_BASE_URL is configured. Do not retain images indefinitely.
    ttl = max(3600, int(os.getenv('SNAPSHOT_TTL_HOURS', '24')) * 3600)
    cutoff = time.time() - ttl
    try:
        for candidate in os.scandir(SNAPSHOT_DIR):
            if candidate.is_file() and candidate.name.endswith('.jpg') and candidate.stat().st_mtime < cutoff:
                os.unlink(candidate.path)
    except OSError:
        pass
    canvas = frame.copy()
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(canvas, f"{d.label} {d.confidence:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
    name = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex}.jpg"
    if cv2.imwrite(os.path.join(SNAPSHOT_DIR, name), canvas):
        return f"/static/detections/{name}"
    return None


def read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.json_', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(data, fh, indent=2)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
