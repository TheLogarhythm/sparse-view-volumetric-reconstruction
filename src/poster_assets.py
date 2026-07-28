"""Metadata helpers shared by reproducible poster-asset generation scripts."""

from __future__ import annotations

import json
from pathlib import Path


def load_metric_summaries(metrics_dir: Path, scene: str) -> list[dict[str, object]]:
    """Load completed experiment summaries in descending input-view order."""
    summaries: list[dict[str, object]] = []
    for path in metrics_dir.glob(f"summary_{scene}_views_*.json"):
        payload = json.loads(path.read_text())
        experiment = payload["experiment"]
        metrics = payload["metrics"]
        summaries.append(
            {
                "scene": experiment["scene"],
                "view_count": int(experiment["view_count"]),
                "psnr": float(metrics["psnr"]),
                "ssim": float(metrics["ssim"]),
                "lpips": float(metrics["lpips"]),
                "camera_ids": ",".join(map(str, experiment["train_cameras"])),
                "heldout_cameras": ",".join(map(str, experiment["heldout_cameras"])),
                "frame_start": int(experiment["frames"]["start"]),
                "frame_stop": int(experiment["frames"]["stop"]),
                "num_images": int(payload["num_images"]),
                "source_path": str(path),
            }
        )
    if not summaries:
        raise FileNotFoundError(f"no metric summaries for scene {scene!r} in {metrics_dir}")
    return sorted(summaries, key=lambda row: int(row["view_count"]), reverse=True)
