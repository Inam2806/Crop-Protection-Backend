
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Optional


def iou(a: list, b: list) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0., x2 - x1) * max(0., y2 - y1)
    area_a = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    area_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.


def match_score(a: list, b: list) -> Optional[float]:
    """Return positive association quality or None for an implausible jump."""
    import math
    aw, ah = max(1., a[2] - a[0]), max(1., a[3] - a[1])
    bw, bh = max(1., b[2] - b[0]), max(1., b[3] - b[1])
    area_ratio = (aw * ah) / (bw * bh)
    if not 0.20 <= area_ratio <= 5.0:
        return None
    dx = (a[0] + a[2] - b[0] - b[2]) / 2
    dy = (a[1] + a[3] - b[1] - b[3]) / 2
    dist = math.hypot(dx, dy)
    scale = max(math.hypot(aw, ah), math.hypot(bw, bh), 1.)
    overlap = iou(a, b)
    if overlap < 0.08 and dist / scale > 0.85:
        return None
    return 2. * overlap + 1. / (1. + dist / scale)


@dataclass
class Track:
    track_id: int
    label: str
    box: list
    last_seen: float
    first_qualified: Optional[float] = None
    last_qualified: Optional[float] = None
    alerted: bool = False
    retry_after: float = 0.


def reported_alert_level(detection: dict) -> bool:
    """Only this farmer's Medium/High report can arm an alert."""
    return (detection.get('harm_status') == 'farmer_report_unverified'
            and detection.get('harm_level') in ('medium', 'high'))


class TemporalHarmTracker:
    def __init__(self, *, dwell_seconds: float = 10.,
                 max_gap_seconds: float = 2.):
        self.dwell_seconds = dwell_seconds
        self.max_gap_seconds = max_gap_seconds
        self._sessions: dict[tuple, dict] = {}
        self._next_id = 1
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls):
        return cls(
            dwell_seconds=max(0., float(os.getenv('META_DWELL_SECONDS', '10'))),
            max_gap_seconds=max(.1, float(os.getenv('TRACK_MAX_GAP_SEC', '2'))),
        )

    def observe(self, camera_id: str, session_id: str, crop: Optional[str],
                detections: list[dict], min_confidence: float,
                now: Optional[float] = None, farmer_id: Optional[str] = None,
                human_in_field: bool = False) -> dict:
        now = time.monotonic() if now is None else float(now)
        key = (camera_id, session_id)
        with self._lock:
            # Avoid unbounded growth after camera tabs close. Monotonic time
            # is used so date/timezone changes do not affect presence checks.
            for old_key, session in list(self._sessions.items()):
                if now - session['last_update'] > 120:
                    del self._sessions[old_key]
            session = self._sessions.get(key)
            if (session is None or session['crop'] != crop or session['farmer_id'] != farmer_id
                    or session.get('human_in_field', False) != human_in_field):
                session = {'crop': crop, 'farmer_id': farmer_id,
                           'human_in_field': human_in_field,
                           'tracks': [], 'last_update': now}
                self._sessions[key] = session
            tracks = [t for t in session['tracks'] if now - t.last_seen <= self.max_gap_seconds]
            session['tracks'] = tracks
            session['last_update'] = now
            # Greedy one-to-one matching, preferring high-overlap geometry.
            candidates = []
            for di, d in enumerate(detections):
                for ti, t in enumerate(tracks):
                    if d.get('class') != t.label:
                        continue
                    score = match_score(t.box, d.get('box', [])) if len(d.get('box', [])) == 4 else None
                    if score is not None:
                        candidates.append((score, ti, di))
            used_tracks, used_detections = set(), set()
            associations = {}
            for _quality, ti, di in sorted(candidates, reverse=True):
                if ti not in used_tracks and di not in used_detections:
                    associations[di] = tracks[ti]
                    used_tracks.add(ti)
                    used_detections.add(di)
            ready_ids = []
            qualifying_now = 0
            remaining = []
            for di, d in enumerate(detections):
                t = associations.get(di)
                if t is None:
                    t = Track(self._next_id, str(d.get('class', 'unknown')),
                              list(d.get('box', [0, 0, 1, 1])), now)
                    self._next_id += 1
                    tracks.append(t)
                else:
                    t.box = list(d['box'])
                    t.last_seen = now
                qualified = (reported_alert_level(d)
                             and float(d.get('confidence', 0)) >= min_confidence)
                if qualified:
                    qualifying_now += 1
                    if t.last_qualified is None or now - t.last_qualified > self.max_gap_seconds:
                        t.first_qualified = now
                        t.alerted = False
                    t.last_qualified = now
                else:
                    # A Low/Unknown report or low-confidence sighting ends the
                    # previous qualifying observation immediately.
                    t.first_qualified = None
                    t.last_qualified = None
                    t.alerted = False
                visible_seconds = (max(0., now - t.first_qualified) if t.first_qualified is not None else 0.)
                d['track_id'] = t.track_id
                d['visible_seconds'] = round(visible_seconds, 1)
                d['harm_gate_qualified'] = qualified
                is_due = (qualified and visible_seconds > self.dwell_seconds
                          and not t.alerted and now >= t.retry_after)
                d['alert_due'] = is_due
                if is_due:
                    ready_ids.append(t.track_id)
                elif qualified and not t.alerted:
                    remaining.append(max(0., self.dwell_seconds - visible_seconds))
            return {
                'ready_track_ids': ready_ids,
                'tracking': {
                    'active_tracks': len(tracks),
                    'qualifying_now': qualifying_now,
                    'ready_count': len(ready_ids),
                    'alert_levels': ['medium', 'high'],
                    'dwell_seconds': self.dwell_seconds,
                    'next_alert_in_seconds': round(min(remaining), 1) if remaining else None,
                    'rule': 'selected farmer reported Medium/High for this animal/crop AND confidence >= minimum AND observed > dwell time',
                    'note': 'Heuristic bounding-box association; farmer reports are not independently verified.',
                },
            }

    def mark_alerted(self, camera_id: str, session_id: str, track_ids: list[int]) -> None:
        with self._lock:
            session = self._sessions.get((camera_id, session_id))
            if session:
                chosen = set(track_ids)
                for t in session['tracks']:
                    if t.track_id in chosen:
                        t.alerted = True

    def release_alert(self, camera_id: str, session_id: str, track_ids: list[int]) -> None:
        with self._lock:
            session = self._sessions.get((camera_id, session_id))
            if session:
                chosen = set(track_ids)
                for t in session['tracks']:
                    if t.track_id in chosen:
                        t.alerted = False
                        t.retry_after = time.monotonic() + 30.
