"""Private JSON persistence for farmer-entered crop/animal observations.

Frontend forms are the input. An optional CSV copy is generated automatically for
spreadsheet review; CSV is never required as input.
This is a local/demo store, NOT an authentication or multi-tenant solution.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config import BASE_DIR, COCO_LABELS, WORLD_SPECIES

log = logging.getLogger('crop-protection.farmer-store')
ANIMALS = sorted(COCO_LABELS | WORLD_SPECIES)
CROPS = ['wheat', 'rice', 'maize', 'sugarcane', 'cotton', 'pulses',
         'vegetables', 'fruits_orchard', 'groundnut', 'sunflower']
DAMAGE_LEVELS = {'none': 0, 'low': 1, 'medium': 2, 'high': 3}
CSV_COLUMNS = ['farmer_name', 'crop_name', 'animal_name', 'damage_level',
               'damage_score', 'notes', 'reported_at', 'farmer_id', 'report_id']

DATA_FILE = Path(os.getenv('FARMER_DATA_FILE', str(BASE_DIR / 'data' / 'farmer_data.json')))
CSV_EXPORT_FILE = Path(os.getenv('FARMER_CSV_EXPORT_FILE', str(BASE_DIR / 'data' / 'farmer_reports.csv')))
_LOCK = threading.RLock()
_NAME_RE = re.compile(r"^[^\x00-\x1f<>]{2,80}$")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_crop(value: str) -> str:
    crop = str(value or '').strip().lower().replace(' ', '_')
    if crop not in CROPS:
        raise ValueError('Select a valid crop: ' + ', '.join(CROPS))
    return crop


def _new_data() -> dict:
    return {'schema_version': 1, 'revision': 0, 'farmers': [], 'reports': []}


def _load() -> dict:
    if not DATA_FILE.is_file():
        return _new_data()
    with DATA_FILE.open(encoding='utf-8') as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or data.get('schema_version') != 1 or not isinstance(data.get('farmers'), list) or not isinstance(data.get('reports'), list):
        raise ValueError('Farmer JSON has an invalid schema; refusing to discard any existing data')
    return data


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.farmer_', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _safe_csv_text(value: Any) -> str:
    # Prevent spreadsheet applications treating an entered name/note as a formula.
    s = str(value or '')
    if s.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + s
    return s


def _csv_bytes(data: dict, farmer_id: Optional[str] = None) -> bytes:
    farmers = {f['id']: f['name'] for f in data['farmers']}
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for r in data['reports']:
        if farmer_id and r['farmer_id'] != farmer_id:
            continue
        row = {
            'farmer_name': _safe_csv_text(farmers.get(r['farmer_id'], 'Unknown')),
            'crop_name': r['crop'],
            'animal_name': r['animal'],
            'damage_level': r['damage_level'],
            'damage_score': r['damage_score'],
            'notes': _safe_csv_text(r.get('notes', '')),
            'reported_at': r['reported_at'],
            'farmer_id': r['farmer_id'],
            'report_id': r['id'],
        }
        writer.writerow(row)
    return out.getvalue().encode('utf-8-sig')


def _write(data: dict) -> None:
    data['revision'] = int(data.get('revision', 0)) + 1
    _atomic_bytes(DATA_FILE, json.dumps(data, indent=2, ensure_ascii=False).encode('utf-8'))
    try:
        _atomic_bytes(CSV_EXPORT_FILE, _csv_bytes(data))
    except OSError:
        # JSON is authoritative. An export can be generated again later.
        log.exception('JSON saved, but derived CSV export could not be refreshed')


def get_data() -> dict:
    with _LOCK:
        return _load()


def _find_farmer(data: dict, farmer_id: str) -> dict:
    return next((f for f in data['farmers'] if f['id'] == farmer_id), None)


def get_farmer(farmer_id: str) -> dict:
    data = get_data()
    farmer = _find_farmer(data, farmer_id)
    if farmer is None:
        raise ValueError('Unknown farmer ID; register or select an existing farmer')
    return dict(farmer)


def list_farmers() -> list[dict]:
    data = get_data()
    counts: dict[str, int] = {}
    for report in data['reports']:
        counts[report['farmer_id']] = counts.get(report['farmer_id'], 0) + 1
    return [{**f, 'reports_count': counts.get(f['id'], 0)} for f in data['farmers']]


def create_farmer(name: str, crop: str) -> dict:
    clean_name = ' '.join(str(name or '').strip().split())
    if not _NAME_RE.fullmatch(clean_name):
        raise ValueError('Farmer name must be 2-80 readable characters')
    selected_crop = _normalize_crop(crop)
    with _LOCK:
        data = _load()
        farmer = {'id': uuid.uuid4().hex, 'name': clean_name, 'crop': selected_crop,
                  'created_at': _utcnow()}
        data['farmers'].append(farmer)
        _write(data)
        return dict(farmer)


def update_farmer_crop(farmer_id: str, crop: str) -> dict:
    selected_crop = _normalize_crop(crop)
    with _LOCK:
        data = _load()
        farmer = _find_farmer(data, farmer_id)
        if not farmer:
            raise ValueError('Unknown farmer ID')
        farmer['crop'] = selected_crop
        _write(data)
        return dict(farmer)


def add_report(farmer_id: str, animal: str, damage_level: str, notes: str = '', crop: Optional[str] = None) -> dict:
    label = str(animal or '').strip().lower()
    level = str(damage_level or '').strip().lower()
    if label not in ANIMALS:
        raise ValueError('Select an animal from the supported animal classes')
    if level not in DAMAGE_LEVELS:
        raise ValueError('Damage level must be none, low, medium or high')
    if len(str(notes or '')) > 500:
        raise ValueError('Notes cannot exceed 500 characters')
    with _LOCK:
        data = _load()
        farmer = _find_farmer(data, farmer_id)
        if not farmer:
            raise ValueError('Unknown farmer ID')
        selected_crop = _normalize_crop(crop or farmer['crop'])
        report = {'id': uuid.uuid4().hex, 'farmer_id': farmer_id,
                  'crop': selected_crop, 'animal': label,
                  'damage_level': level,
                  'damage_score': round(DAMAGE_LEVELS[level] / 3.0, 3),
                  'notes': str(notes or '').strip(), 'reported_at': _utcnow(),
                  'source': 'farmer_self_report_unverified'}
        data['reports'].append(report)
        _write(data)
        return {**report, 'farmer_name': farmer['name']}


def list_reports(farmer_id: Optional[str] = None) -> list[dict]:
    data = get_data()
    if farmer_id and not _find_farmer(data, farmer_id):
        raise ValueError('Unknown farmer ID')
    names = {f['id']: f['name'] for f in data['farmers']}
    return [{**r, 'farmer_name': names.get(r['farmer_id'], 'Unknown')}
            for r in data['reports'] if not farmer_id or r['farmer_id'] == farmer_id]


def export_csv(farmer_id: Optional[str] = None) -> bytes:
    data = get_data()
    if farmer_id and not _find_farmer(data, farmer_id):
        raise ValueError('Unknown farmer ID')
    return _csv_bytes(data, farmer_id)


def delete_report(farmer_id: str, report_id: str) -> dict:
    """Remove a mistaken self-report and refresh the derived CSV."""
    with _LOCK:
        data = _load()
        if not _find_farmer(data, farmer_id):
            raise ValueError('Unknown farmer ID')
        match = next((r for r in data['reports']
                      if r['id'] == report_id and r['farmer_id'] == farmer_id), None)
        if match is None:
            raise ValueError('Observation not found for this farmer')
        data['reports'] = [r for r in data['reports'] if r['id'] != report_id]
        _write(data)
        return {**match, 'deleted': True}
