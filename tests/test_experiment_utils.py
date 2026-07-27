import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from experiment_utils import choose_spatially_distributed_subset, validate_experiment


class ChooseSpatiallyDistributedSubsetTests(unittest.TestCase):
    def setUp(self) -> None:
        # Six cameras placed uniformly on a ring.  The optimum three-view
        # subset is every other camera, rather than three adjacent cameras.
        self.cameras = [0, 1, 2, 3, 4, 5]
        self.centers = {
            0: (1.0, 0.0, 0.0),
            1: (0.5, 0.8660254, 0.0),
            2: (-0.5, 0.8660254, 0.0),
            3: (-1.0, 0.0, 0.0),
            4: (-0.5, -0.8660254, 0.0),
            5: (0.5, -0.8660254, 0.0),
        }

    def test_selects_evenly_spaced_three_camera_subset_deterministically(self) -> None:
        selected = choose_spatially_distributed_subset(self.cameras, self.centers, 3)

        self.assertEqual(selected, [0, 2, 4])

    def test_rejects_experiment_that_changes_held_out_views(self) -> None:
        with self.assertRaisesRegex(ValueError, "held-out cameras"):
            validate_experiment(
                {
                    "official_train_cameras": [12, 15, 28, 29, 47, 51],
                    "heldout_cameras": [2, 10, 17],
                    "train_cameras": [12, 28, 47],
                    "eval_cameras": [2, 10],
                }
            )


if __name__ == "__main__":
    unittest.main()
