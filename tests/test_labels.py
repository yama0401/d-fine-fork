import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import iou, map_prediction
from vehicle_data import convert_label_file, open_images_box_to_yolo, polygon_to_box


class LabelConversionTest(unittest.TestCase):
    def test_polygon_becomes_extent_box(self):
        box = polygon_to_box([0.1, 0.2, 0.4, 0.2, 0.4, 0.8, 0.1, 0.8])
        self.assertIsNotNone(box)
        cx, cy, width, height = box
        self.assertAlmostEqual(cx, 0.25)
        self.assertAlmostEqual(cy, 0.5)
        self.assertAlmostEqual(width, 0.3)
        self.assertAlmostEqual(height, 0.6)

    def test_pallet_classes_merge_and_boxes_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            label = Path(tmp) / "sample.txt"
            label.write_text(
                "2 0.5 0.5 0.2 0.4\n"
                "0 0.1 0.1 0.2 0.2\n"
                "1 0.0 0.0 0.5 0.0 0.5 0.5 0.0 0.5\n",
                encoding="utf-8",
            )
            rows = convert_label_file(label, ["box", "pallet", "pallet_truck"], {"pallet_truck"})
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].startswith("1 "))

    def test_open_images_box(self):
        row = open_images_box_to_yolo(0.2, 0.6, 0.1, 0.5)
        self.assertEqual(row, "0 0.400000 0.300000 0.400000 0.400000")

    def test_coco_car_maps_and_person_does_not(self):
        self.assertEqual(map_prediction("truck"), 0)
        self.assertEqual(map_prediction("forklift"), 1)
        self.assertIsNone(map_prediction("person"))

    def test_iou_of_identical_boxes(self):
        box = (0.0, 0.0, 10.0, 10.0)
        self.assertAlmostEqual(iou(box, box), 1.0)

    def test_predict_stops_when_weights_path_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "one.jpg"
            image.write_bytes(b"not-an-image")
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "predict.py"),
                    "--image",
                    str(image),
                    "--weights",
                    str(Path(tmp) / "missing" / "best.pt"),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("重みがありません", result.stderr + result.stdout)

    def test_predict_stops_when_image_is_missing(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "predict.py"), "--image", "missing.jpg"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("画像がありません", result.stderr + result.stdout)

    def test_train_help_does_not_require_eval_dir(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "train.py"), "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("[--eval-dir EVAL_DIR]", result.stdout)


if __name__ == "__main__":
    unittest.main()
