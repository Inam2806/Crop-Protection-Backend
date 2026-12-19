
from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from config import BASE_DIR
from farmer_store import ANIMALS, CROPS, get_data

log = logging.getLogger('crop-protection.harm')
CROP_CONFIG_PATH = BASE_DIR / 'farm_crop.json'  # legacy fallback for non-profile camera setups
VALID_STATUSES = {'missing', 'farmer_report_unverified', 'community_reports_unverified'}
# Historic global compatibility name; no fake entries are preloaded.
HARM_MATRIX = {}


def get_harm_record(animal: str, crop: Optional[str], farmer_id: Optional[str] = None,
                    data: Optional[dict] = None) -> dict:
    a = str(animal or '').strip().lower()
    c = str(crop or '').strip().lower().replace(' ', '_')
    blank = {'animal': a, 'crop': c or None, 'harm_score': None, 'harm_level': None,
             'harm_status': 'missing',
             'evidence_ref': None, 'method': None, 'notes': 'No relevant farmer reports yet',
             'support_count': 0}
    if a not in ANIMALS or c not in CROPS:
        return {**blank, 'notes': 'Unknown animal or crop'}
    if data is None:
        data = get_data()
    reports = [r for r in data['reports'] if r['animal'] == a and r['crop'] == c]
    personal = [r for r in reports if r['farmer_id'] == farmer_id] if farmer_id else []
    if personal:
        # A new observation supersedes an older one for the same farmer/pair.
        latest = personal[-1]
        return {**blank, 'harm_score': float(latest['damage_score']),
                'harm_level': latest['damage_level'],
                'harm_status': 'farmer_report_unverified',
                'evidence_ref': latest['id'], 'method': 'latest_selected_farmer_report',
                'notes': 'Latest observation by selected farmer; not independently verified',
                'support_count': len(personal)}
    # Without an assigned farmer, display the community's descriptive mean.
    # Another farmer's report is never used as the selected farmer's alert rule.
    if not farmer_id and reports:
        score = round(sum(float(r['damage_score']) for r in reports) / len(reports), 3)
        return {**blank, 'harm_score': score, 'harm_status': 'community_reports_unverified',
                'method': 'mean_of_community_reports',
                'notes': 'Combined farmer reports, not scientifically verified',
                'support_count': len(reports)}
    return blank


def get_harm_score(animal: str, crop: Optional[str], farmer_id: Optional[str] = None) -> Optional[float]:
    return get_harm_record(animal, crop, farmer_id)['harm_score']


def compute_risk_score(confidence: float, animal: str, crop: Optional[str],
                       farmer_id: Optional[str] = None) -> Optional[float]:
    score = get_harm_score(animal, crop, farmer_id)
    if score is None:
        return None
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError('Confidence must be between 0 and 1')
    return round(float(confidence) * score, 3)


def rank_detections_by_risk(detections: list[dict], crop: Optional[str],
                            farmer_id: Optional[str] = None) -> list[dict]:
    data = get_data()  # one consistent snapshot per image/frame
    enriched = []
    for det in detections:
        record = get_harm_record(det.get('class', ''), crop, farmer_id, data)
        priority = (round(float(det['confidence']) * record['harm_score'], 3)
                    if record['harm_score'] is not None else None)
        enriched.append({**det,
                         'harm_score': record['harm_score'],
                         'harm_level': record['harm_level'],
                         'harm_status': record['harm_status'],
                         'harm_evidence_ref': record['evidence_ref'],
                         'harm_method': record['method'],
                         'harm_support_count': record['support_count'],
                         'priority_score': priority,
                         'risk_score': priority,  # deprecated compatibility alias
                         'risk_score_kind': 'farmer_report_heuristic_not_probability'})
    return sorted(enriched, key=lambda d: (d['priority_score'] is not None,
                                           d['priority_score'] or -1,
                                           d['confidence']), reverse=True)


def list_crop_harm(crop: str, farmer_id: Optional[str] = None) -> list[dict]:
    if crop not in CROPS:
        raise ValueError('Invalid crop')
    data = get_data()
    return [get_harm_record(a, crop, farmer_id, data) for a in ANIMALS]


def coverage(crop: Optional[str] = None, farmer_id: Optional[str] = None) -> dict:
    data = get_data()
    relevant = [crop] if crop else CROPS
    entries = [get_harm_record(a, c, farmer_id, data) for a in ANIMALS for c in relevant]
    statuses = {k: sum(1 for p in entries if p['harm_status'] == k) for k in sorted(VALID_STATUSES)}
    return {'total_pairs': len(entries), 'statuses': statuses,
            'farmer_reports': len(data['reports'])}


def save_farm_crop(crop: str) -> dict:
    selected = str(crop or '').strip().lower().replace(' ', '_')
    if selected not in CROPS:
        raise ValueError('Unknown crop; select one of: ' + ', '.join(CROPS))
    CROP_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.farm_crop_', suffix='.tmp', dir=CROP_CONFIG_PATH.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump({'crop': selected}, f)
        os.replace(temp, CROP_CONFIG_PATH)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return {'crop': selected}


def load_farm_crop() -> Optional[str]:
    try:
        with CROP_CONFIG_PATH.open(encoding='utf-8') as f:
            crop = json.load(f).get('crop')
        return crop if crop in CROPS else None
    except (ValueError, OSError, TypeError) as exc:
        log.debug('Farm crop not configured or unreadable: %s', exc)
        return None
