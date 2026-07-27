#!/usr/bin/env python3
"""Evaluate an FTGSPP run per held-out frame with official metric classes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from experiment_utils import validate_experiment


def read_runtime(run_root: Path) -> float | None:
    metadata = run_root / "run_metadata.json"
    if not metadata.exists():
        return None
    return float(json.loads(metadata.read_text()).get("runtime_seconds", 0))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--run-path", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--frame-interval", type=int, default=1)
    parser.add_argument("--num-workers", type=int)
    return parser


def main() -> None:
    args = make_parser().parse_args()

    experiment = json.loads(args.experiment.read_text())
    validate_experiment(experiment)
    # These imports deliberately use the official baseline environment.  They
    # are inside main so config utilities remain usable without CUDA packages.
    import torch
    from torchmetrics.image import (
        LearnedPerceptualImagePatchSimilarity,
        PeakSignalNoiseRatio,
        StructuralSimilarityIndexMeasure,
    )

    from ftgspp.config import load_run_config
    from ftgspp.data.utils import load_multiview_dataset, make_mvdataset_eval_loader
    from ftgspp.models.gaussians import Gaussians

    config = load_run_config(args.run_path)
    if list(config.data.train_cameras) != experiment["train_cameras"]:
        raise ValueError("run config training cameras do not match experiment manifest")
    if list(config.data.eval_cameras) != experiment["eval_cameras"]:
        raise ValueError("run config held-out cameras do not match experiment manifest")

    dataset = load_multiview_dataset(config)
    num_workers = config.eval.num_workers if args.num_workers is None else args.num_workers
    if num_workers < 0:
        raise ValueError("num_workers must not be negative")
    views = make_mvdataset_eval_loader(
        dataset.at(config.data.frames.into_slice(), dataset.eval_cameras),
        frame_interval=args.frame_interval,
        num_workers=num_workers,
        prefetch_factor=config.eval.prefetch_factor,
        pin_memory=config.eval.pin_memory,
    )
    gaussians = Gaussians.load(args.run_path / "gaussians.pt").cuda().eval()
    metrics = {
        "psnr": PeakSignalNoiseRatio(data_range=1).cuda(),
        "ssim": StructuralSimilarityIndexMeasure(data_range=1).cuda(),
        "lpips": LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=False).cuda(),
    }
    started = time.monotonic()
    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for view in views:
            camera = int(view.camera[0])
            frame = Path(view.path[0]).stem
            view = view.cuda(non_blocking=config.eval.pin_memory)
            gt = view.rgb.float() / 255
            pred, _, _ = gaussians(
                t=view.time[0], w2c=view.w2c, intrinsic=view.intrinsic,
                shape=(view.height, view.width),
            )
            pred_chw, gt_chw = pred.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)
            values = {}
            for name, metric in metrics.items():
                values[name] = float(metric(pred_chw.clamp(0, 1), gt_chw.clamp(0, 1)))
                metric.reset()
            rows.append({
                "scene": experiment["scene"], "view_count": experiment["view_count"],
                "camera_ids": ",".join(map(str, experiment["train_cameras"])),
                "eval_camera": camera, "frame": frame, **values,
                "train_time_seconds": read_runtime(args.run_path.parent),
                "render_time_seconds": None, "experiment_path": str(args.experiment.resolve()),
            })

    render_time = time.monotonic() - started
    for row in rows:
        row["render_time_seconds"] = render_time
    args.results_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["scene", "view_count", "camera_ids", "eval_camera", "frame", "psnr", "ssim", "lpips", "train_time_seconds", "render_time_seconds", "experiment_path"]
    per_frame = args.results_dir / f"metrics_{experiment['scene']}_views_{experiment['view_count']}.csv"
    with per_frame.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    means = {metric: sum(float(row[metric]) for row in rows) / len(rows) for metric in ("psnr", "ssim", "lpips")} if rows else {}
    summary = {"experiment": experiment, "run_path": str(args.run_path), "frame_interval": args.frame_interval, "num_images": len(rows), "render_time_seconds": render_time, "metrics": means}
    (args.results_dir / f"summary_{experiment['scene']}_views_{experiment['view_count']}.json").write_text(json.dumps(summary, indent=2) + "\n")
    consolidated = args.results_dir / "metrics.csv"
    write_header = not consolidated.exists()
    with consolidated.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header: writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
