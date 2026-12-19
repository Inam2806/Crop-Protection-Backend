
from dataclasses import dataclass, field
from typing import Any, Dict, List

from config import LABEL_ALIASES


@dataclass
class Detection:
    label: str
    confidence: float
    box: List[float]
    # Models that predicted THIS label for this object (agreement on the label).
    sources: List[str] = field(default_factory=list)
    # Every model that saw an object at this location, under any label.
    detected_by: List[str] = field(default_factory=list)
    # Other labels that competed for this object and lost.
    alternatives: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])

    @property
    def votes(self) -> int:
        """Number of models that agree on the final label."""
        return len(self.sources)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "class": self.label,
            "confidence": round(self.confidence, 3),
            "box": [round(v, 1) for v in self.box],
            "area": round(self.area, 1),
            "sources": list(self.sources),
            "votes": self.votes,
        }
        if self.detected_by:
            out["detected_by"] = list(self.detected_by)
            out["label_conflict"] = bool(self.alternatives)
        if self.alternatives:
            out["alternatives"] = list(self.alternatives)
        return out


@dataclass
class Discarded:
    """A detection that did not make it to the final output, and why."""
    detection: Detection
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        out = self.detection.to_dict()
        out["reason"] = self.reason
        return out


def normalize_label(name: str) -> str:
    name = (name or "").strip().lower()
    return LABEL_ALIASES.get(name, name)
