import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multiview_preview import common_time_bounds, grid_shape, nearest_frame_index, sample_common_times


class MultiviewPreviewTests(unittest.TestCase):
    def test_grid_shape_uses_compact_rows_and_columns(self) -> None:
        self.assertEqual(grid_shape(6), (3, 2))
        self.assertEqual(grid_shape(14), (4, 4))

    def test_common_time_sampling_respects_camera_offsets(self) -> None:
        first, last = common_time_bounds(
            {"left": (0, 9), "right": (1, 10)},
            {"left": 0.0, "right": 0.02},
            fps=10.0,
        )
        self.assertAlmostEqual(first, 0.08)
        self.assertAlmostEqual(last, 0.9)
        self.assertEqual(sample_common_times(first, last, fps=10.0, frame_step=2), [0.08, 0.28, 0.48, 0.68, 0.88])

    def test_nearest_frame_index_uses_render_time_convention(self) -> None:
        self.assertEqual(
            nearest_frame_index([900, 901, 902], time_seconds=15.0, offset_seconds=0.01, fps=60.0),
            901,
        )


if __name__ == "__main__":
    unittest.main()
