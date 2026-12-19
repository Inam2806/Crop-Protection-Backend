"""Configuration, constants and label vocabularies for the crop protection API."""
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)

API_VERSION = "5.1.0-farmer-learning"

MODEL_WEIGHTS: Dict[str, float] = {
    "coco": 1.00,
    "world": 1.05,
}
DEFAULT_MODEL_WEIGHT = 0.80

# Standard COCO category indices - valid only for COCO-pretrained YOLO weights.
COCO_ANIMALS: Dict[int, str] = {
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep",
    19: "cow", 20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe",
}
COCO_LABELS = set(COCO_ANIMALS.values())
COCO_LOOKALIKES = {"cat", "dog", "bear", "horse", "cow", "sheep"}
COCO_BLOCKERS: Dict[int, str] = {0: "person"}
BLOCKER_LABELS = {"person"}

# YOLO-World labels as defined in world_detector.py.  These are separate
# from COCO and must not be converted to a generic COCO animal.
WORLD_SPECIES = {
    "boar", "monkey", "deer", "nilgai", "buffalo", "goat",
    "peacock", "leopard", "tiger",
}

# Labels selected for an immediate human safety warning in an Indian farm
# setting. This is a conservative rule, not a prediction of attack or a
# statement that every sighting is dangerous. Other animals still follow the
# farmer-reported crop alert rule.
HUMAN_SAFETY_ANIMALS = frozenset({
    "elephant", "bear", "boar", "monkey", "leopard", "tiger",
})

LABEL_ALIASES: Dict[str, str] = {
    "cattle": "cow", "bull": "cow", "ox": "cow",
    "water buffalo": "buffalo", "buffalo": "buffalo",
    "wild boar": "boar", "wild_boar": "boar", "pig": "boar", "hog": "boar",
    "macaque": "monkey", "langur": "monkey",
    "goat": "goat", "peacock": "peacock", "crow": "bird", "parrot": "bird",
    "human": "person", "people": "person", "man": "person", "woman": "person",
    "boy": "person", "girl": "person",
    "elephantidae": "elephant", "pachyderm": "elephant",
    "hyna": "hyena", "hyena": "hyena",
    "indianwilddog": "dhole", "indian wild dog": "dhole",
    "indian black buck": "blackbuck", "black buck": "blackbuck",
    "nilgiri thar": "nilgiri_tahr", "nilgiri tahr": "nilgiri_tahr",
    "redpanda": "red_panda", "red panda": "red_panda",
    "rhinoceros": "rhino", "wildanimals": "wild_animal",
}

DEFAULT_ORIGINS = [
    f"http://{host}:{port}"
    for host in ("localhost", "127.0.0.1")
    for port in (3000, 5000, 5173, 8000)
]
# Comma-delimited explicit list, never a wildcard with credentials.
ALLOWED_ORIGINS = [
    value.strip() for value in os.getenv("CORS_ORIGINS", ",".join(DEFAULT_ORIGINS)).split(",")
    if value.strip()
]
FARM_LOCATION_FILE = str(BASE_DIR / "farm_location.json")
STATIC_DIR = str(BASE_DIR / "static")
SNAPSHOT_DIR = str(BASE_DIR / "static" / "detections")



def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    model_path: str
    detection_conf: float
    person_blocker_conf: float
    min_box_area: float
    merge_iou: float
    single_model_min_conf: float
    max_upload_bytes: int
    save_snapshots: bool
    specialist_min_conf: float
    coco_lookalike_min_conf: float
    world_enabled: bool
    world_model_path: str
    world_specific_min_conf: float

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_path=os.environ.get("MODEL_NAME", "yolo26n.pt"),
            detection_conf=float(os.environ.get("DETECTION_CONF", 0.30)),
            person_blocker_conf=float(os.environ.get("PERSON_BLOCKER_CONF", 0.25)),
            min_box_area=float(os.environ.get("MIN_BOX_AREA", 1000)),
            merge_iou=float(os.environ.get("MERGE_IOU", 0.50)),
            single_model_min_conf=float(os.environ.get("SINGLE_MODEL_MIN_CONF", 0.40)),
            max_upload_bytes=int(float(os.environ.get("MAX_UPLOAD_MB", 10)) * 1024 * 1024),
            save_snapshots=_env_bool("SAVE_SNAPSHOTS", False),
            specialist_min_conf=float(os.environ.get("SPECIALIST_MIN_CONF", 0.30)),
            coco_lookalike_min_conf=float(os.environ.get("COCO_LOOKALIKE_MIN_CONF", 0.60)),
            world_enabled=_env_bool("ENABLE_WORLD_DETECTOR", True),
            world_model_path=os.environ.get("WORLD_MODEL_NAME", "yolov8s-worldv2.pt"),
            world_specific_min_conf=float(os.environ.get("WORLD_SPECIFIC_MIN_CONF", 0.55)),
        )


settings = Settings.from_env()
