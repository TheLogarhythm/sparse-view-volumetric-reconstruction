import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from camera_layout import load_camera_poses


class CameraLayoutTests(unittest.TestCase):
    def test_converts_world_to_camera_extrinsics_to_center_and_optical_axis(self) -> None:
        calibration = '''%YAML:1.0
---
names:
  - "01"
Rot_01: !!opencv-matrix
  rows: 3
  cols: 3
  dt: d
  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]
T_01: !!opencv-matrix
  rows: 3
  cols: 1
  dt: d
  data: [-1, -2, -3]
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "extri.yml"
            path.write_text(calibration)
            pose = load_camera_poses(path)[1]

        self.assertEqual(pose.center, (1.0, 2.0, 3.0))
        self.assertEqual(pose.forward, (0.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
