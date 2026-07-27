#!/usr/bin/env python3
"""Generate deterministic six/four/three/two-view experiment manifests.

The source scene is never modified.  FTGSPP receives explicit training-camera
overrides while its original test calibration remains the fixed evaluation set.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from experiment_utils import choose_spatially_distributed_subset, validate_experiment


def camera_names(path: Path) -> list[int]:
    text = path.read_text()
    match = re.search(r"^names:\s*$(.*?)(?=^[A-Za-z_]+_[^:]+:)", text, re.MULTILINE | re.DOTALL)
    if match is None:
        raise ValueError(f"could not read camera names from {path}")
    names = re.findall(r'^\s*-\s*"?(\d+)"?\s*$', match.group(1), re.MULTILINE)
    if not names:
        raise ValueError(f"no camera names found in {path}")
    return [int(name) for name in names]


def camera_centers(extri_path: Path, cameras: list[int]) -> dict[int, tuple[float, float, float]]:
    text = extri_path.read_text()
    centers: dict[int, tuple[float, float, float]] = {}
    for camera in cameras:
        name = f"{camera:02d}"
        rotation = re.search(
            rf"^Rot_{name}:.*?data:\s*\[([^]]+)\]", text, re.MULTILINE | re.DOTALL
        )
        translation = re.search(
            rf"^T_{name}:.*?data:\s*\[([^]]+)\]", text, re.MULTILINE | re.DOTALL
        )
        if rotation is None or translation is None:
            raise ValueError(f"missing Rot/T calibration for camera {name} in {extri_path}")
        rot = [float(value.strip()) for value in rotation.group(1).split(",")]
        trans = [float(value.strip()) for value in translation.group(1).split(",")]
        if len(rot) != 9 or len(trans) != 3:
            raise ValueError(f"unexpected calibration matrix size for camera {name}")
        centers[camera] = tuple(
            -sum(rot[row * 3 + column] * trans[row] for row in range(3))
            for column in range(3)
        )
    return centers


def build_experiment(
    *,
    scene: str,
    scene_root: Path,
    official_train: list[int],
    heldout: list[int],
    train_cameras: list[int],
    view_count: int,
    frames_start: int,
    frames_stop: int,
    scale: float,
    iterations: int,
    init_num_gaussians: int,
) -> dict[str, object]:
    experiment = {
        "schema_version": 1,
        "scene": scene,
        "scene_root": str(scene_root.resolve()),
        "view_count": view_count,
        "official_train_cameras": official_train,
        "heldout_cameras": heldout,
        "train_cameras": train_cameras,
        "eval_cameras": heldout,
        "camera_selection": "maximin_camera_center_distance",
        "seed": 0,
        "frames": {"start": frames_start, "stop": frames_stop},
        "scale": scale,
        "train_iterations": iterations,
        "init_num_gaussians": init_num_gaussians,
        "eval_frame_interval": 10,
        "baseline": "FTGSPP official challenge baseline",
    }
    validate_experiment(experiment)
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene", help="defaults to the final scene-root component")
    parser.add_argument("--frames-start", type=int, default=0)
    parser.add_argument("--frames-stop", type=int, default=300)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--init-num-gaussians", type=int, default=2000000)
    args = parser.parse_args()

    root = args.scene_root.resolve()
    if not (root / "images").is_dir():
        raise FileNotFoundError(f"expected extracted scene images at {root / 'images'}")
    official_train = camera_names(root / "train_intri.yml")
    heldout = camera_names(root / "test_intri.yml")
    centers = camera_centers(root / "extri.yml", official_train)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for view_count in (6, 4, 3, 2):
        selected = (
            official_train
            if view_count == len(official_train)
            else choose_spatially_distributed_subset(official_train, centers, view_count)
        )
        experiment = build_experiment(
            scene=args.scene or root.name,
            scene_root=root,
            official_train=official_train,
            heldout=heldout,
            train_cameras=selected,
            view_count=view_count,
            frames_start=args.frames_start,
            frames_stop=args.frames_stop,
            scale=args.scale,
            iterations=args.iterations,
            init_num_gaussians=args.init_num_gaussians,
        )
        output = args.output_dir / f"views_{view_count}.json"
        output.write_text(json.dumps(experiment, indent=2) + "\n")
        print(f"views_{view_count}: train={selected}; held_out={heldout}; config={output}")


if __name__ == "__main__":
    main()
