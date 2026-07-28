#!/usr/bin/env python3
"""Plot calibrated 2/3/4/6-view camera layouts for the poster setup panel."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


os.environ.setdefault("MPLCONFIGDIR", "/tmp/siga2026-vvc-matplotlib")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from camera_layout import CameraPose, load_camera_poses


VIEW_COUNTS = (2, 3, 4, 6)


def load_selected_cameras(config_dir: Path) -> dict[int, set[int]]:
    selections: dict[int, set[int]] = {}
    for view_count in VIEW_COUNTS:
        path = config_dir / f"views_{view_count}.json"
        experiment = json.loads(path.read_text())
        if int(experiment["view_count"]) != view_count:
            raise ValueError(f"view-count mismatch in {path}")
        selections[view_count] = {int(camera) for camera in experiment["train_cameras"]}
    return selections


def horizontal_axis_limit(poses: dict[int, CameraPose]) -> float:
    extent = max(max(abs(pose.center[0]), abs(pose.center[2])) for pose in poses.values())
    return math.ceil((extent + 0.65) * 2) / 2


def write_setup_readme(output_dir: Path, scene: str, selections: dict[int, set[int]]) -> None:
    lines = [
        "# Calibrated camera layout",
        "",
        f"- **Scene:** `{scene}`",
        "- **Calibration source:** `extri.yml` from the extracted SIGA sparse validation sequence.",
        "- **Camera center:** `C = -R^T T`, using the dataset world-to-camera `Rot` and `T` extrinsics.",
        "- **Viewing arrow:** projection of the true camera +Z optical axis `R^T[0,0,1]` onto the world X-Z plane.",
        "- **Top-down axes:** world X (horizontal) and world Z (vertical); the scene center is shown at the world origin.",
        "- **Scale:** identical X-Z limits in all four panels.",
        "",
        "| Panel | Selected calibrated training cameras |",
        "| --- | --- |",
    ]
    for view_count in VIEW_COUNTS:
        lines.append(f"| {view_count} Views | {', '.join(map(str, sorted(selections[view_count])))} |")
    lines.extend([
        "",
        "Filled blue circles are selected training cameras. Hollow blue circles are official six-view candidate cameras omitted by that panel. Faint gray circles are released held-out evaluation cameras. All markers and arrows use the dataset calibration directly.",
        "",
    ])
    (output_dir / "README.md").write_text("\n".join(lines))


def update_poster_readme(output_dir: Path, scene: str) -> None:
    """Add setup-figure provenance after the main asset script has run."""
    readme = output_dir.parent / "README.md"
    if not readme.exists():
        return
    marker = "## Camera layout"
    text = readme.read_text()
    if marker in text:
        return
    text += f"""
{marker}

- **Files:** `setup/camera_layout.png` and `.pdf`
- **Scene:** `{scene}`
- **Panels:** 2, 3, 4, and 6 calibrated training views; selected IDs are read from `configs/experiments/{scene}/views_{{2,3,4,6}}.json`.
- **Calibration:** camera centers and viewing arrows are derived directly from the dataset `extri.yml` (`C=-R^T T`; optical axis `R^T[0,0,1]`). All panels share world X-Z limits and place the scene origin at `(0,0)`.

Recreate it with:

```bash
data/SiggraphAsia2026VVC/baseline_code/.venv/bin/python scripts/create_camera_layout.py --scene {scene}
```
"""
    readme.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="001_1_seq0")
    parser.add_argument("--extri", type=Path, default=PROJECT_ROOT / "data" / "SiggraphAsia2026VVC" / "siga" / "sparse" / "val" / "001_1_seq0" / "extri.yml")
    parser.add_argument("--config-dir", type=Path, default=PROJECT_ROOT / "configs" / "experiments" / "001_1_seq0")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "poster_assets" / "setup")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    poses = load_camera_poses(args.extri)
    selections = load_selected_cameras(args.config_dir)
    official_candidates = set().union(*selections.values())
    all_cameras = set(poses)
    if not official_candidates <= all_cameras:
        raise ValueError(f"configured cameras absent from calibration: {sorted(official_candidates - all_cameras)}")
    heldout = all_cameras - official_candidates
    limit = horizontal_axis_limit(poses)

    figure, axes = plt.subplots(1, 4, figsize=(19, 5.8), sharex=True, sharey=True)
    for axis, view_count in zip(axes, VIEW_COUNTS, strict=True):
        selected = selections[view_count]
        omitted = official_candidates - selected
        for camera_id in sorted(heldout):
            pose = poses[camera_id]
            axis.scatter(pose.center[0], pose.center[2], s=38, facecolors="none", edgecolors="#c7c7c7", linewidths=1.0, alpha=0.7, zorder=2)
        for camera_id in sorted(omitted):
            pose = poses[camera_id]
            axis.scatter(pose.center[0], pose.center[2], s=70, facecolors="white", edgecolors="#7f8c9b", linewidths=1.7, zorder=3)
        for camera_id in sorted(selected):
            pose = poses[camera_id]
            axis.scatter(pose.center[0], pose.center[2], s=88, color="#0072B2", edgecolors="white", linewidths=0.9, zorder=5)
            axis.annotate(str(camera_id), (pose.center[0], pose.center[2]), xytext=(5, 6), textcoords="offset points", fontsize=12, fontweight="bold", color="#003f5c", zorder=7)

        for camera_id, pose in poses.items():
            dx, dz = pose.forward[0], pose.forward[2]
            norm = math.hypot(dx, dz)
            if norm == 0:
                continue
            color = "#0072B2" if camera_id in selected else "#a6a6a6"
            alpha = 0.95 if camera_id in selected else 0.42
            axis.arrow(pose.center[0], pose.center[2], 0.50 * dx / norm, 0.50 * dz / norm, width=0.018, head_width=0.12, head_length=0.14, length_includes_head=True, color=color, alpha=alpha, zorder=4)

        axis.scatter(0, 0, marker="*", s=160, color="#d55e00", edgecolors="white", linewidths=0.7, zorder=8)
        axis.annotate("Scene center\n(origin)", (0, 0), xytext=(7, 8), textcoords="offset points", fontsize=10, color="#6a2e00", zorder=9)
        axis.set_title(f"{view_count} Views", fontsize=19, fontweight="bold", pad=12)
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(color="#e6e6e6", linewidth=0.7, zorder=0)
        axis.tick_params(labelsize=11)
        axis.set_xlabel("World X", fontsize=13)
    axes[0].set_ylabel("World Z", fontsize=13)

    from matplotlib.lines import Line2D
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#0072B2", markeredgecolor="white", markersize=9, label="Selected training camera"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#7f8c9b", markersize=9, label="Unselected six-view candidate"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#c7c7c7", markersize=7, label="Held-out evaluation camera"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#d55e00", markeredgecolor="white", markersize=12, label="Scene center (origin)"),
    ]
    figure.subplots_adjust(left=0.05, right=0.995, top=0.90, bottom=0.23, wspace=0.03)
    figure.legend(handles=legend, loc="lower center", ncol=4, fontsize=11, bbox_to_anchor=(0.5, 0.035), frameon=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_dir / "camera_layout.png", dpi=300, bbox_inches="tight")
    figure.savefig(args.output_dir / "camera_layout.pdf", dpi=300, bbox_inches="tight")
    plt.close(figure)
    write_setup_readme(args.output_dir, args.scene, selections)
    update_poster_readme(args.output_dir, args.scene)
    print(f"camera layout written to {args.output_dir}")


if __name__ == "__main__":
    main()
