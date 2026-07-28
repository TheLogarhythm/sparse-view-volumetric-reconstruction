import json
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from poster_assets import load_metric_summaries


def load_poster_asset_script():
    path = PROJECT_ROOT / "scripts" / "create_poster_assets.py"
    spec = importlib.util.spec_from_file_location("create_poster_assets", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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

    def test_metric_plot_export_includes_combined_three_panel_figure(self) -> None:
        script = load_poster_asset_script()
        summaries = [
            {"view_count": 6, "psnr": 22.28, "ssim": 0.874, "lpips": 0.158},
            {"view_count": 4, "psnr": 18.85, "ssim": 0.818, "lpips": 0.244},
            {"view_count": 3, "psnr": 17.34, "ssim": 0.780, "lpips": 0.326},
            {"view_count": 2, "psnr": 13.51, "ssim": 0.654, "lpips": 0.458},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            script.plot_metrics(summaries, output_dir)
            self.assertTrue((output_dir / "metrics_vs_views_combined.png").is_file())
            self.assertTrue((output_dir / "metrics_vs_views_combined.pdf").is_file())

    def test_multirow_grid_uses_a_shared_cell_size_for_every_image(self) -> None:
        from PIL import Image

        script = load_poster_asset_script()
        rows = [
            ("Frame 000097", [Image.new("RGB", (8, 4), "red") for _ in range(5)]),
            ("Frame 000155", [Image.new("RGB", (8, 4), "blue") for _ in range(5)]),
        ]
        grid = script.multirow_labeled_grid(rows, ["GT", "6 Views", "4 Views", "3 Views", "2 Views"], cell_width=100)

        self.assertEqual(grid.size, (660, 170))


if __name__ == "__main__":
    unittest.main()
