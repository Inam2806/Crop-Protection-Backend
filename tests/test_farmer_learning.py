"""Offline integration tests: no YOLO weights, internet or Meta messages required."""
import io
import json
import sys
import types
from pathlib import Path

# Backend imports are before the fake model because we're keeping runtime deps
# outside the offline test container.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if 'ultralytics' not in sys.modules:
    fake = types.ModuleType('ultralytics')
    class Placeholder:
        def __init__(self, *a, **kw):
            raise RuntimeError('No model download in offline tests')
    fake.YOLO = fake.YOLOWorld = Placeholder
    sys.modules['ultralytics'] = fake

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
import farmer_store
import harm_matrix
import server
from detectors import DetectionResult
from models import Detection


class FakeEnsemble:
    names = ['coco', 'world']
    detectors = []
    disabled = {}
    status = {'coco': {'healthy': True}, 'world': {'healthy': True}}
    async def detect(self, frame):
        boxes = [Detection('boar', .87, [5, 5, 64, 64], ['world'])]
        return DetectionResult(boxes, {'world': 1, 'coco': 0}, boxes, [], attempted=2)


def image():
    ok, img = cv2.imencode('.jpg', np.zeros((120, 120, 3), dtype=np.uint8))
    assert ok
    return ('field.jpg', img.tobytes(), 'image/jpeg')


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(farmer_store, 'DATA_FILE', tmp_path / 'farmers.json')
    monkeypatch.setattr(farmer_store, 'CSV_EXPORT_FILE', tmp_path / 'farmers.csv')
    monkeypatch.setattr(harm_matrix, 'CROP_CONFIG_PATH', tmp_path / 'crop.json')
    monkeypatch.setattr(server, 'FARM_LOCATION_FILE', str(tmp_path / 'location.json'))
    with TestClient(server.app) as client:
        server.app.state.ensemble = FakeEnsemble()
        yield client, tmp_path


def test_register_report_csv_json_and_personalized_detection(api):
    client, temp = api
    created = client.post('/farmers', data={'name': 'Rohan', 'crop': 'wheat'})
    assert created.status_code == 200, created.text
    f1 = created.json()['farmer']
    assert f1['name'] == 'Rohan'
    rep = client.post('/farmer-reports', data={'farmer_id': f1['id'], 'animal': 'boar',
                                             'damage_level': 'high', 'notes': 'Trampled seedlings'})
    assert rep.status_code == 200, rep.text
    assert rep.json()['report']['damage_score'] == 1.0
    created2 = client.post('/farmers', data={'name': 'Asha', 'crop': 'rice'})
    assert created2.status_code == 200
    f2 = created2.json()['farmer']
    data = json.loads((temp / 'farmers.json').read_text())
    assert len(data['farmers']) == 2 and len(data['reports']) == 1
    csv_export = client.get('/farmer-reports.csv', params={'farmer_id': f1['id']})
    assert csv_export.status_code == 200
    assert 'farmer_name,crop_name,animal_name' in csv_export.text
    assert 'Rohan,wheat,boar,high' in csv_export.text
    assert b'Rohan' in (temp / 'farmers.csv').read_bytes()
    got = client.post('/detect', data={'farmer_id': f1['id']}, files={'file': image()})
    assert got.status_code == 200, got.text
    d = got.json()
    assert d['farmer']['name'] == 'Rohan'
    assert d['detections'][0]['harm_status'] == 'farmer_report_unverified'
    assert d['detections'][0]['harm_score'] == 1.0
    assert d['detections'][0]['priority_score'] == .87
    other = client.post('/detect', data={'farmer_id': f2['id']}, files={'file': image()})
    assert other.status_code == 200, other.text
    assert other.json()['detections'][0]['harm_score'] is None
    assert other.json()['detections'][0]['harm_status'] == 'missing'
    assert other.json()['farm_crop'] == 'rice'


def test_human_in_field_immediate_wildlife_without_farmer_report(api, monkeypatch):
    client, _ = api
    queued, reservations = [], []
    async def capture_send(**kwargs):
        queued.append(kwargs)
    class SafetyConfig:
        enabled = True
        min_confidence = .55
        on_upload = False
        api_key = 'test'
        def problems(self): return []
    class SafetyNotifier:
        cfg = SafetyConfig()
        def _reserve(self, key):
            reservations.append(key)
            return 'ok'
    monkeypatch.setattr(server.app.state, 'notifier', SafetyNotifier())
    monkeypatch.setattr(server, '_send_queued_alert', capture_send)
    monkeypatch.setattr(server, 'save_snapshot', lambda *_: None)
    headers = {'X-API-Key': 'test'}
    off = client.post('/detect', headers=headers, data={'source': 'camera', 'human_in_field': 'false',
        'session_id': 'safety-test'}, files={'file': image()}).json()
    assert off['detections'][0]['human_safety_qualified'] is False
    assert not queued
    on = client.post('/detect', headers=headers, data={'source': 'camera', 'human_in_field': 'true',
        'session_id': 'safety-test'}, files={'file': image()}).json()
    assert on['detections'][0]['harm_status'] == 'missing'
    assert on['detections'][0]['visible_seconds'] == 0
    assert on['detections'][0]['human_safety_qualified'] is True
    assert on['alert']['human_safety'] is True
    assert on['alert']['status'] == 'queued'
    assert reservations == ['CAM-01:human']
    assert len(queued) == 1 and queued[0]['human_safety'] is True
    assert queued[0]['detections'][0]['class'] == 'boar'
    still = client.post('/detect', headers=headers, data={'source': 'upload', 'human_in_field': 'true'},
        files={'file': image()}).json()
    assert still['human_in_field'] is False
    assert still['detections'][0]['human_safety_qualified'] is False
    assert len(queued) == 1
    class PeacockEnsemble(FakeEnsemble):
        async def detect(self, frame):
            boxes = [Detection('peacock', .87, [5, 5, 64, 64], ['world'])]
            return DetectionResult(boxes, {'world': 1, 'coco': 0}, boxes, [], attempted=2)
    monkeypatch.setattr(server.app.state, 'ensemble', PeacockEnsemble())
    peacock = client.post('/detect', headers=headers, data={
        'source': 'camera', 'human_in_field': 'true', 'session_id': 'safety-test'},
        files={'file': image()}).json()
    assert peacock['detections'][0]['human_safety_qualified'] is False
    assert len(queued) == 1


def test_invalid_input_and_unknown_record(api):
    client, _ = api
    assert client.post('/farmers', data={'name': 'A', 'crop': 'wheat'}).status_code == 422
    assert client.post('/farmers', data={'name': 'Rohan', 'crop': 'potatoes'}).status_code == 422
    assert client.post('/farmer-reports', data={'farmer_id': 'unknown',
        'animal': 'boar', 'damage_level': 'high'}).status_code == 422
    assert client.post('/detect', data={'farmer_id': 'unknown'}, files={'file': image()}).status_code == 422
    assert client.get('/farmer-reports', params={'farmer_id': 'bad'}).status_code == 404
    assert client.get('/farmer-reports.csv', params={'farmer_id': 'bad'}).status_code == 404


def test_latest_personal_report_and_missing_pair(api):
    client, _ = api
    a = client.post('/farmers', data={'name': 'Rohan', 'crop': 'wheat'}).json()['farmer']['id']
    b = client.post('/farmers', data={'name': 'Asha', 'crop': 'rice'}).json()['farmer']['id']
    # The latest direct report is the active alert level for this farmer/pair.
    client.post('/farmer-reports', data={'farmer_id': a, 'animal': 'boar', 'damage_level': 'high'})
    client.post('/farmer-reports', data={'farmer_id': a, 'animal': 'boar', 'damage_level': 'none'})
    row = harm_matrix.get_harm_record('boar', 'wheat', a)
    assert row['harm_score'] == 0.
    assert row['harm_level'] == 'none'
    assert row['method'] == 'latest_selected_farmer_report'
    assert row['support_count'] == 2
    # Reports from other farmers and crops cannot create an alert for this farmer.
    combos = [('boar','wheat','high'), ('elephant','wheat','medium'), ('monkey','rice','low')]
    for n in range(12):
        animal, crop, severity = combos[n % 3]
        owner = a if crop == 'wheat' else b
        client.post('/farm-crop', data={'farmer_id': owner, 'crop': crop})
        response = client.post('/farmer-reports', data={
            'farmer_id': owner, 'animal': animal, 'damage_level': severity})
        assert response.status_code == 200, response.text
    out = harm_matrix.get_harm_record('elephant', 'wheat', b)
    assert out['harm_status'] == 'missing'
    assert out['harm_score'] is None
    unknown_crop = harm_matrix.get_harm_record('elephant', 'maize', b)
    assert unknown_crop['harm_status'] == 'missing'
    assert unknown_crop['harm_score'] is None
    assert unknown_crop['method'] is None
    assert client.get('/farmer-ml/status').status_code == 404


def test_csv_formula_injection_is_escaped(api):
    client, temp = api
    farmer = client.post('/farmers', data={'name': '=SUM(A1)', 'crop': 'wheat'}).json()['farmer']
    client.post('/farmer-reports', data={'farmer_id': farmer['id'], 'animal':'boar',
                                         'damage_level': 'low', 'notes': '=HYPERLINK("bad")'})
    content = (temp / 'farmers.csv').read_text(encoding='utf-8-sig')
    assert "'=SUM(A1)" in content and "'=HYPERLINK" in content


def test_delete_mistaken_report_refreshes_both_stores(api):
    client, temp = api
    farmer_id = client.post('/farmers',data={'name':'Rohan','crop':'wheat'}).json()['farmer']['id']
    report_id = client.post('/farmer-reports',data={'farmer_id':farmer_id,
        'animal':'boar','damage_level':'high'}).json()['report']['id']
    assert client.delete('/farmer-reports/'+report_id,params={'farmer_id':'wrong'}).status_code == 404
    gone = client.delete('/farmer-reports/'+report_id,params={'farmer_id':farmer_id})
    assert gone.status_code == 200
    assert client.get('/farmer-reports',params={'farmer_id':farmer_id}).json()['total'] == 0
    assert len(json.loads((temp/'farmers.json').read_text())['reports']) == 0
    assert b'boar' not in (temp/'farmers.csv').read_bytes()
    assert client.get('/farmer-ml/status').status_code == 404  # Removed Ridge ML endpoint
