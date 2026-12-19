import sys
import unittest
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_detection import average_precision, box_iou, match, score
from score_field import evaluate


class MetricTests(unittest.TestCase):
    def test_ap_penalizes_missed_objects_and_duplicate_predictions(self):
        gt = defaultdict(list, {(1, "deer"): [[0, 0, 10, 10], [20, 20, 30, 30]]})
        rows = [dict(image_id=1, category="deer", box=[0, 0, 10, 10], confidence=c)
                for c in (0.9, 0.8)]
        tp, fp = match(rows, gt, 0.5)
        self.assertEqual(tp, [1, 0])
        self.assertEqual(fp, [0, 1])
        self.assertAlmostEqual(average_precision(tp, fp, 2), 51 / 101)
        self.assertEqual(box_iou([0, 0, 10, 10], [10, 10, 20, 20]), 0)

    def test_missing_species_counts_against_baseline(self):
        gt = defaultdict(list, {(1, "deer"): [[0, 0, 10, 10]]})
        rows = [dict(method="ensemble", image_id=1, category="deer",
                     box=[0, 0, 10, 10], confidence=0.9)]
        result = score({1: {}}, {1: "deer"}, gt, rows)["methods"]
        self.assertEqual(result["coco"]["map50"], 0)
        self.assertEqual(result["ensemble"]["map50"], 1)

    def test_field_recall_deduplicates_alerts(self):
        sessions = [dict(session_id="s", start_utc="2026-01-01T00:00:00Z",
                         end_utc="2026-01-01T01:00:00Z")]
        events = [dict(event_id="e", session_id="s", start_utc="2026-01-01T00:10:00Z")]
        alerts = [dict(session_id="s", trigger_utc="2026-01-01T00:10:05Z",
                       matched_event_id="e", delivered="yes") for _ in range(2)]
        result = evaluate(sessions, events, alerts)
        self.assertEqual(result["found_events"], 1)
        self.assertEqual(result["false_alerts"], 0)
        self.assertEqual(result["median_event_to_alert_seconds"], 5)


if __name__ == "__main__":
    unittest.main()
