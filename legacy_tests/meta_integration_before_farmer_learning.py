"""Offline tests. No YOLO downloads or WhatsApp messages are sent."""
import io
import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if 'ultralytics' not in sys.modules:
    fake = types.ModuleType('ultralytics')
    class Placeholder:
        def __init__(self, *args, **kwargs):
            raise RuntimeError('Do not load YOLO in offline tests')
    fake.YOLO = fake.YOLOWorld = Placeholder
    sys.modules['ultralytics'] = fake

import meta_alerts
import harm_matrix
import server
from detectors import DetectionResult
from models import Detection


def settings(**changes):
    result = meta_alerts.AlertSettings(
        enabled=True, access_token='not-a-real-access-token', phone_number_id='1234567891011',
        recipients=('+919999999999',), api_key='offline-test-key-12345678',
        mode='session', graph_version='v23.0', template_name='', template_language='en_US',
        template_image_header=False, cooldown_sec=300, min_confidence=.55,
        on_upload=False, timeout_sec=4,
    )
    return replace(result, **changes)


def sample():
    ok, bytes_ = cv2.imencode('.jpg', np.zeros((80, 100, 3), dtype=np.uint8))
    assert ok
    return ('frame.jpg', bytes_.tobytes(), 'image/jpeg')


class Ensemble:
    names = ['coco', 'world']
    detectors = [object(), object()]
    disabled = {}
    status = {'coco': {'loaded': True, 'healthy': True}, 'world': {'loaded': True, 'healthy': True}}

    async def detect(self, frame):
        dets = [Detection('elephant', .83, [1, 1, 50, 55], ['coco']),
                Detection('elephant', .73, [53, 2, 80, 40], ['coco']),
                Detection('boar', .65, [15, 42, 70, 78], ['world'])]
        return DetectionResult(dets, {'coco': 2, 'world': 1}, dets, [])


class FakeResponse:
    def __init__(self, obj, status_code=200):
        self.obj = obj
        self.status_code = status_code
        self.ok = status_code < 400
    def json(self):
        return self.obj


@pytest.fixture
def harness(monkeypatch, tmp_path):
    notifier = meta_alerts.MetaNotifier(settings())
    events = []

    def fake_upload(snapshot):
        events.append(('upload', snapshot))
        return 'test-media-id'

    def fake_send(payload):
        events.append(('message', payload))
        return {'type': payload['type'], 'id': 'wamid.fake', 'status': 'accepted_by_meta_not_delivered'}

    monkeypatch.setattr(notifier, '_upload_image', fake_upload)
    monkeypatch.setattr(notifier, '_post_message', fake_send)
    monkeypatch.setattr(server.app.state, 'ensemble', Ensemble(), raising=False)
    monkeypatch.setattr(server.app.state, 'notifier', notifier, raising=False)
    monkeypatch.setattr(server, 'save_snapshot', lambda *args: '/static/detections/sample.jpg')
    monkeypatch.setattr(harm_matrix, 'CROP_CONFIG_PATH', tmp_path / 'crop.json')
    monkeypatch.setattr(server, 'FARM_LOCATION_FILE', str(tmp_path / 'farm_location.json'))
    class MatureGate:
        """This fixture tests only Meta integration. Real dwell checks have separate tests."""
        harm_threshold = .6
        dwell_seconds = 10.
        max_gap_seconds = 2.
        def observe(self, camera_id, session_id, crop, detections, min_confidence, now=None):
            ready = []
            for i, detection in enumerate(detections):
                detection.update(track_id=i + 1, visible_seconds=11., harm_gate_qualified=True)
                if detection['confidence'] >= min_confidence:
                    ready.append(i + 1)
            return {'ready_track_ids': ready, 'tracking': {
                'active_tracks': len(detections), 'qualifying_now': len(ready),
                'ready_count': len(ready), 'harm_threshold': .6,
                'dwell_seconds': 10., 'next_alert_in_seconds': None}}
        def mark_alerted(self, *args):
            pass
        def release_alert(self, *args):
            pass
    with TestClient(server.app) as client:
        # lifespan may override app.state; restore our fakes afterwards.
        server.app.state.ensemble = Ensemble()
        server.app.state.notifier = notifier
        server.app.state.tracker = MatureGate()
        server.app.state.latest_alerts = {}
        yield client, events, notifier


def test_settings_validate():
    assert settings().problems() == []
    assert settings(mode='template').problems()
    assert settings(mode='template', template_name='field_intrusion').problems() == []
    assert settings(access_token='').problems()
    assert settings(enabled=False).problems() == []
    assert settings().safe_status()['media_upload_ready']


def test_camera_session_photo_caption_and_location(harness):
    client, events, notifier = harness
    fields = {'source': 'camera', 'camera_id': 'CAM-03', 'camera_name': 'West gate',
              'latitude': '12.345678', 'longitude': '75.456789'}
    assert client.post('/detect', data=fields, files={'file': sample()}).status_code == 401
    result = client.post('/detect', headers={'X-API-Key': notifier.cfg.api_key},
                         data=fields, files={'file': sample()})
    assert result.status_code == 200, result.text
    data = result.json()
    assert data['count'] == 3
    assert data['animal_counts'] == {'boar': 1, 'elephant': 2}
    assert data['alert']['status'] == 'queued'
    assert data['alert']['qualifying_count'] == 3
    final = client.get('/alert-status', headers={'X-API-Key': notifier.cfg.api_key},
                       params={'camera_id': 'CAM-03'}).json()['alert']
    assert final['status'] == 'accepted_by_meta' and final['accepted_count'] == 1
    assert data['alert']['image_url'] is None  # media ID upload, not public URL
    assert [t for t, _ in events] == ['upload', 'message', 'message']
    photo = events[1][1]
    assert photo['type'] == 'image' and photo['image']['id'] == 'test-media-id'
    assert 'CAM-03 (West gate)' in photo['image']['caption']
    assert '3 (1 boar, 2 elephant)' in photo['image']['caption']
    assert 'https://www.google.com/maps?q=12.345678,75.456789' in photo['image']['caption']
    loc = events[2][1]
    assert loc['type'] == 'location'
    assert loc['location']['latitude'] == 12.345678
    assert loc['location']['longitude'] == 75.456789
    second = client.post('/detect', headers={'X-API-Key': notifier.cfg.api_key},
                         data=fields, files={'file': sample()}).json()
    assert second['alert']['status'] == 'cooldown'
    assert len(events) == 3


def test_template_payload_has_exact_variables_and_optional_image(harness):
    client, events, notifier = harness
    notifier.cfg = replace(notifier.cfg, mode='template', template_name='crop_sighting',
                           template_image_header=True)
    data = client.post('/detect', headers={'X-API-Key': notifier.cfg.api_key},
                       data={'source': 'camera', 'camera_id': 'CAM-11',
                             'latitude': '11', 'longitude': '76'},
                       files={'file': sample()}).json()
    assert data['alert']['status'] == 'queued'
    assert client.get('/alert-status', headers={'X-API-Key': notifier.cfg.api_key},
        params={'camera_id': 'CAM-11'}).json()['alert']['status'] == 'accepted_by_meta'
    assert [x[0] for x in events] == ['upload', 'message']
    body = events[1][1]
    assert body['type'] == 'template'
    assert body['template']['name'] == 'crop_sighting'
    assert body['template']['components'][0]['type'] == 'header'
    assert body['template']['components'][0]['parameters'][0]['image']['id'] == 'test-media-id'
    params = body['template']['components'][1]['parameters']
    assert len(params) == 4
    assert params[0]['text'].startswith('CAM-11')
    assert params[1]['text'] == '1 boar, 2 elephant'
    assert params[3]['text'].startswith('https://www.google.com/maps?q=')
    assert len([e for e in events if e[0] == 'message']) == 1  # No session location pin


def test_graph_post_message_uses_bearer_and_endpoint(monkeypatch):
    capture = []
    def mock_post(url, **kw):
        capture.append((url, kw))
        return FakeResponse({'messages': [{'id': 'wamid.x'}]})
    monkeypatch.setattr(meta_alerts.requests, 'post', mock_post)
    notifier = meta_alerts.MetaNotifier(settings())
    outcome = notifier._post_message({'type': 'text', 'messaging_product': 'whatsapp',
                                       'to': '919999999999', 'text': {'body': 'Hello'}})
    assert outcome['id'] == 'wamid.x'
    assert capture[0][0].endswith('/v23.0/1234567891011/messages')
    assert capture[0][1]['headers']['Authorization'] == 'Bearer not-a-real-access-token'
    assert capture[0][1]['timeout'] == 4


def test_graph_upload_jpeg_without_ngrok(monkeypatch, tmp_path):
    monkeypatch.setattr(meta_alerts, 'SNAPSHOT_DIR', str(tmp_path))
    (tmp_path / 'photo.jpg').write_bytes(b'\xff\xd8test-image\xff\xd9')
    capture = []
    def mock_post(url, **kw):
        capture.append((url, kw['data'], kw['files']['file'][2]))
        return FakeResponse({'id': 'meta-media-id'})
    monkeypatch.setattr(meta_alerts.requests, 'post', mock_post)
    notifier = meta_alerts.MetaNotifier(settings())
    assert notifier._upload_image('/static/detections/photo.jpg') == 'meta-media-id'
    assert capture[0][0].endswith('/media')
    assert capture[0][1] == {'messaging_product': 'whatsapp', 'type': 'image/jpeg'}
    assert capture[0][2] == 'image/jpeg'
    with pytest.raises(RuntimeError):
        notifier._upload_image('/static/detections/../../file.jpg')


def test_meta_error_is_safe(monkeypatch):
    def reject(*a, **kw):
        return FakeResponse({'error': {'message': 'Your message could not be sent', 'code': 131047}},400)
    monkeypatch.setattr(meta_alerts.requests, 'post', reject)
    with pytest.raises(RuntimeError, match='131047'):
        meta_alerts.MetaNotifier(settings())._post_message({'type': 'text'})


def test_upload_blocked_and_location_is_optional(harness):
    client, events, notifier = harness
    headers = {'X-API-Key': notifier.cfg.api_key}
    resp = client.post('/detect', headers=headers, files={'file': sample()})
    assert resp.json()['alert']['status'] == 'upload_disabled'
    assert events == []
    resp = client.post('/detect', headers=headers, data={'source': 'camera', 'camera_id': 'CAM-22'},
                       files={'file': sample()})
    assert resp.json()['alert']['status'] == 'queued'
    assert [e[1]['type'] for e in events if e[0]=='message'] == ['image']


def test_upload_failure_falls_back_to_text_and_location(harness, monkeypatch):
    client, events, notifier = harness
    def fail(*args, **kwargs):
        raise RuntimeError('Meta rejected image')
    monkeypatch.setattr(notifier, '_upload_image', fail)
    result = client.post('/detect', headers={'X-API-Key': notifier.cfg.api_key},
        data={'source':'camera', 'camera_id':'FAIL-CAM', 'latitude': 12, 'longitude': 75},
        files={'file':sample()}).json()
    assert result['alert']['status'] == 'queued'
    final = client.get('/alert-status', headers={'X-API-Key': notifier.cfg.api_key},
        params={'camera_id': 'FAIL-CAM'}).json()['alert']
    assert final['status'] == 'partially_accepted'
    assert final['accepted_count'] == 1
    assert [e[1]['type'] for e in events if e[0] == 'message'] == ['text', 'location']
    assert final['errors']


def test_message_failure_does_not_trigger_cooldown(harness, monkeypatch):
    client, events, notifier = harness
    def fail(*args, **kwargs):
        raise RuntimeError('Meta rejected request')
    monkeypatch.setattr(notifier, '_post_message', fail)
    headers = {'X-API-Key': notifier.cfg.api_key}
    for _ in range(2):
        response = client.post('/detect', headers=headers,
            data={'source':'camera', 'camera_id':'MESSAGE-FAIL'}, files={'file':sample()})
        assert response.json()['alert']['status'] == 'queued'
        assert client.get('/alert-status', headers=headers, params={'camera_id':'MESSAGE-FAIL'}).json()['alert']['status'] == 'failed'


def test_harm_scores_retained():
    assert harm_matrix.coverage()['total_pairs'] == 190
    assert harm_matrix.coverage()['statuses']['provisional'] == 100
    assert harm_matrix.coverage()['statuses']['missing'] == 90


def test_live_camera_does_not_alert_until_over_ten_seconds(harness, monkeypatch):
    from temporal_tracking import TemporalHarmTracker
    client, events, notifier = harness
    gate = TemporalHarmTracker(harm_threshold=.6, dwell_seconds=10., max_gap_seconds=2.)
    original_observe = gate.observe
    clock = [0.]
    def observed(*args, **kwargs):
        return original_observe(*args, now=clock[0], **kwargs)
    monkeypatch.setattr(gate, 'observe', observed)
    server.app.state.tracker = gate
    harm_matrix.save_farm_crop('wheat')
    headers = {'X-API-Key': notifier.cfg.api_key}
    for half_sec in range(21):  # 0.0 through 10.0 seconds
        clock[0] = half_sec / 2
        result = client.post('/detect', headers=headers,
          data={'source':'camera','camera_id':'LIVE-CAM','session_id':'a'},
          files={'file':sample()})
        assert result.status_code == 200
        body = result.json()
        assert body['alert']['status'] == 'observing'
        assert body['tracking']['harm_threshold'] == .6
        assert body['tracking']['dwell_seconds'] == 10.
        assert events == []
    clock[0] = 10.5
    result = client.post('/detect', headers=headers,
      data={'source':'camera','camera_id':'LIVE-CAM','session_id':'a'},
      files={'file':sample()})
    body = result.json()
    assert body['alert']['status'] == 'queued'
    assert body['tracking']['ready_count'] == 2
    assert len(events) == 2   # image and caption only (location not set)
    assert 'Highest crop-harm score: 0.90' in events[1][1]['image']['caption']
    assert 'Observed for: 10.5s' in events[1][1]['image']['caption']
    final = client.get('/alert-status', headers=headers,
      params={'camera_id':'LIVE-CAM'}).json()['alert']
    assert final['status'] == 'accepted_by_meta'
    clock[0] = 11.
    later = client.post('/detect', headers=headers,
      data={'source':'camera','camera_id':'LIVE-CAM','session_id':'a'},
      files={'file':sample()}).json()
    assert later['alert']['status'] == 'observing'  # no duplicated alert
    assert len(events) == 2
