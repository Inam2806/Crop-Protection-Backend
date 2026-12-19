import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_yolo_dataset import box_crosses_boundary, clipped_box, convert, inspect, parse_label


class YoloPreparationTests(unittest.TestCase):
    def test_inspect_reports_class_ids_without_guessing_names(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "test/images").mkdir(parents=True)
            (root / "test/labels").mkdir(parents=True)
            (root / "test/images/deer.jpg").write_bytes(b"image placeholder")
            (root / "test/labels/deer.txt").write_text("4 0.5 0.5 0.2 0.4\n")
            result = inspect(root, "test")
            self.assertEqual(result["class_id_counts"], {4: 1})
            self.assertEqual(result["images_missing_label_file"], 0)

    def test_rejects_pixel_coordinates_as_normalized(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "box.txt"
            p.write_text("4 50 50 20 20\n")
            with self.assertRaisesRegex(ValueError, "normalized"):
                parse_label(p)

    def test_boundary_crossing_box_is_reported_and_clipped(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "test/images").mkdir(parents=True)
            (root / "test/labels").mkdir(parents=True)
            (root / "test/images/dog.jpg").write_bytes(b"image placeholder")
            (root / "test/labels/dog.txt").write_text("2 0.98 0.5 0.1 0.2\n")
            result = inspect(root, "test")
            self.assertEqual(result["boxes_crossing_image_boundary"], 1)
            self.assertEqual(result["invalid_label_files"], 0)
            row = parse_label(root / "test/labels/dog.txt")[0]
            self.assertTrue(box_crosses_boundary(row))
            box = clipped_box(row, 200, 100)
            self.assertAlmostEqual(box[0], 186)
            self.assertAlmostEqual(box[2], 14)

    def test_verified_mapping_converts_normalized_box(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "test/images").mkdir(parents=True)
            (root / "test/labels").mkdir(parents=True)
            (root / "test/images/img.jpg").write_bytes(b"image placeholder")
            (root / "test/labels/img.txt").write_text("4 0.5 0.5 0.2 0.4\n4 0.98 0.5 0.1 0.2\n")
            mapping = root / "map.json"
            mapping.write_text('{"4": "deer"}')
            fake_config = types.ModuleType("config")
            fake_config.COCO_LABELS = {"cat"}
            fake_config.WORLD_SPECIES = {"deer"}
            fake_models = types.ModuleType("models")
            fake_models.normalize_label = lambda x: x
            fake_cv2 = types.ModuleType("cv2")
            fake_cv2.imread = lambda path: types.SimpleNamespace(shape=(100, 200, 3))
            with patch.dict(sys.modules, config=fake_config, models=fake_models, cv2=fake_cv2):
                n, boxes, clipped = convert(root, "test", mapping, root / "gt.json")
            self.assertEqual((n, boxes, clipped), (1, 2, 1))
            annotations = json.loads((root / "gt.json").read_text())["annotations"]
            annotation = annotations[0]
            for actual, expected in zip(annotation["bbox"], [80.0, 30.0, 40.0, 40.0]):
                self.assertAlmostEqual(actual, expected)
            for actual, expected in zip(annotations[1]["bbox"], [186.0, 40.0, 14.0, 20.0]):
                self.assertAlmostEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
