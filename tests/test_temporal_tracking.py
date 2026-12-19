"""Offline temporal and harm-gate tests; no camera or Meta account needed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_tracking import TemporalHarmTracker, iou, reported_alert_level


def sighting(label='elephant', level='high', confidence=.85, box=None,
             status='farmer_report_unverified'):
    return [{'class': label, 'harm_level': level, 'harm_status': status,
             'confidence': confidence,
             'box': list(box or [10, 20, 110, 120])}]


def test_overlap():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.


def test_requires_more_than_ten_seconds():
    t = TemporalHarmTracker(dwell_seconds=10.)
    for sec in (0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10.):
        detections = sighting()
        got = t.observe('CAM-01', 's1', 'wheat', detections, .55, now=sec)
        assert got['ready_track_ids'] == []
        assert detections[0]['track_id'] == 1
    d = sighting()
    got = t.observe('CAM-01', 's1', 'wheat', d, .55, now=10.1)
    assert got['ready_track_ids'] == [1]
    assert d[0]['visible_seconds'] == 10.1
    t.mark_alerted('CAM-01', 's1', [1])
    got = t.observe('CAM-01', 's1', 'wheat', sighting(), .55, now=10.4)
    assert got['ready_track_ids'] == []


def test_human_switch_resets_crop_observation_timer():
    t = TemporalHarmTracker(dwell_seconds=10.)
    for sec in range(12):
        t.observe('CAM-H', 's', 'wheat', sighting(), .55,
                  now=float(sec), human_in_field=True)
    fresh = sighting()
    result = t.observe('CAM-H', 's', 'wheat', fresh, .55,
                       now=12., human_in_field=False)
    assert result['ready_track_ids'] == []
    assert fresh[0]['visible_seconds'] == 0.


def test_no_minimum_detection_count_beyond_continuous_observation():
    # A longer configured tracking gap permits two sightings across 10 seconds;
    # the alert must not require a third qualifying detection.
    t = TemporalHarmTracker(dwell_seconds=10., max_gap_seconds=20.)
    first = sighting()
    assert not t.observe('CAM-T', 's', 'wheat', first, .55, now=0.)['ready_track_ids']
    second = sighting()
    result = t.observe('CAM-T', 's', 'wheat', second, .55, now=10.1)
    assert result['ready_track_ids'] == [first[0]['track_id']]


def test_low_none_unknown_and_community_never_alert():
    t = TemporalHarmTracker()
    for label, level, status in [
        ('buffalo', 'low', 'farmer_report_unverified'),
        ('cow', 'none', 'farmer_report_unverified'),
        ('goat', None, 'missing'),
        ('dog', 'high', 'community_reports_unverified'),
    ]:
        for sec in range(12):
            d = sighting(label, level, status=status)
            assert not t.observe('CAM-2', 's2', 'wheat', d, .55, now=sec)['ready_track_ids']
            assert not d[0]['harm_gate_qualified']
            assert not reported_alert_level(d[0])


def test_low_confidence_does_not_start_timer():
    t = TemporalHarmTracker()
    for sec in range(12):
        d = sighting(confidence=.4)
        assert not t.observe('CAM-3', 's3', 'wheat', d, .55, now=sec)['ready_track_ids']


def test_one_frame_and_short_visibility_never_alert():
    t = TemporalHarmTracker()
    assert not t.observe('CAM-4', 's4', 'wheat', sighting(), .55, now=0)['ready_track_ids']
    assert not t.observe('CAM-4', 's4', 'wheat', sighting(), .55, now=10.2)['ready_track_ids']


def test_track_follows_moving_boxes_with_stable_id():
    t = TemporalHarmTracker()
    ids = []
    for sec in range(12):
        d = sighting(box=[10 + 4*sec, 20, 110 + 4*sec, 120])
        t.observe('CAM-A', 'current', 'wheat', d, .55, now=sec)
        ids.append(d[0]['track_id'])
    assert len(set(ids)) == 1


def test_session_crop_and_long_gap_reset_timer():
    t = TemporalHarmTracker()
    for sec in (0, 1, 2):
        t.observe('CAM-Z', 'live-a', 'wheat', sighting(), .55, now=sec)
    d = sighting()
    t.observe('CAM-Z', 'live-a', 'wheat', d, .55, now=5.1)
    assert d[0]['visible_seconds'] == 0.
    d = sighting()
    t.observe('CAM-Z', 'live-b', 'wheat', d, .55, now=6)
    assert d[0]['visible_seconds'] == 0.
    d = sighting()
    t.observe('CAM-Z', 'live-b', 'rice', d, .55, now=7)
    assert d[0]['visible_seconds'] == 0.


def test_multiple_animals_keep_independent_tracks():
    t = TemporalHarmTracker()
    d1 = sighting(box=[0, 0, 100, 100])[0]
    d2 = sighting(box=[250, 50, 350, 150])[0]
    for sec in range(12):
        detections = [dict(d1), dict(d2)]
        res = t.observe('CAM-K', 's', 'wheat', detections, .55, now=sec)
    assert len(res['ready_track_ids']) == 2
    assert len({d['track_id'] for d in detections}) == 2


def test_medium_and_high_are_eligible_and_low_resets_timer():
    t = TemporalHarmTracker(dwell_seconds=10)
    for sec in (0, 1, 2):
        t.observe('CAM-R', 'A', 'wheat', sighting(level='medium'), .55, now=sec)
    low = sighting(level='low')
    t.observe('CAM-R', 'A', 'wheat', low, .55, now=3)
    assert low[0]['visible_seconds'] == 0
    for sec in range(4, 15):
        d = sighting(level='high')
        out = t.observe('CAM-R', 'A', 'wheat', d, .55, now=sec)
    assert not out['ready_track_ids']  # only ten seconds since High began
    out = t.observe('CAM-R', 'A', 'wheat', sighting(level='high'), .55, now=15)
    assert out['ready_track_ids']


def test_switching_farmer_resets_timer():
    t = TemporalHarmTracker(dwell_seconds=10)
    for sec in range(10):
        t.observe('CAM-F', 's', 'wheat', sighting(), .55, now=sec, farmer_id='a')
    fresh = sighting()
    t.observe('CAM-F', 's', 'wheat', fresh, .55, now=10, farmer_id='b')
    assert fresh[0]['visible_seconds'] == 0.
