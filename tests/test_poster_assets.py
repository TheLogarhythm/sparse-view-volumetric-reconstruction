import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from poster_assets import load_metric_summaries


class MetricSummaryTests(unittest.TestCase):
    def test_loads_and_orders_view_counts_descending(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for view_count, psnr in ((2, 12.0), (6, 24.0), (3, 18.0)):
                (root / f"summary_scene_views_{view_count}.json").write_text(
                    json.dumps(
                        {
                            "experiment": {
                                "scene": "scene",
                                "view_count": view_count,
                                "train_cameras": [view_count],
                                "heldout_cameras": [1, 2],
                                "frames": {"start": 0, "stop": 10},
                            },
                            "num_images": 20,
                            "metrics": {"psnr": psnr, "ssim": 0.8, "lpips": 0.2},
                        }
                    )
                )

            summaries = load_metric_summaries(root, "scene")

        self.assertEqual([row["view_count"] for row in summaries], [6, 3, 2])
        self.assertEqual(summaries[0]["psnr"], 24.0)
        self.assertEqual(summaries[0]["camera_ids"], "6")


if __name__ == "__main__":
    unittest.main()
