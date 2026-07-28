#!/usr/bin/env python3
"""Turn completed sparse-view results into reproducible poster assets.

Run with the official baseline Python environment because it provides Pillow,
NumPy, and Matplotlib:

  data/SiggraphAsia2026VVC/baseline_code/.venv/bin/python \
    scripts/create_poster_assets.py
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/siga2026-vvc-matplotlib")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from poster_assets import load_metric_summaries


VIEW_COUNTS = (6, 4, 3, 2)
DEFAULT_CASES = (
    ("motion_pose", 870, 130, 560, 850),
    ("face_hair_hand", 940, 150, 380, 350),
    ("clothing_silhouette", 900, 330, 500, 520),
)
DEFAULT_QUALITATIVE_FRAMES = ("000097", "000155")


def font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def load_image(path: Path, size: tuple[int, int] | None = None):
    from PIL import Image

    image = Image.open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def render_path(outputs_root: Path, scene: str, view_count: int, camera: str, frame: str) -> Path:
    return outputs_root / scene / f"views_{view_count}" / "run_30000" / "test_render" / camera / f"{frame}.png"


def make_error_map(prediction, ground_truth):
    """Return a colorized, four-times-amplified absolute RGB error map."""
    from PIL import Image
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colormaps

    pred = np.asarray(prediction, dtype=np.float32) / 255.0
    gt = np.asarray(ground_truth, dtype=np.float32) / 255.0
    error = np.clip(np.abs(pred - gt).mean(axis=2) * 4.0, 0.0, 1.0)
    colored = (colormaps["magma"](error)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(colored, mode="RGB")


def labeled_grid(images: Iterable, labels: Iterable[str], cell_width: int):
    from PIL import Image, ImageDraw

    images = list(images)
    labels = list(labels)
    if len(images) != len(labels):
        raise ValueError("images and labels must have the same length")
    cell_height = round(cell_width * images[0].height / images[0].width)
    label_height = max(70, round(cell_width * 0.055))
    canvas = Image.new("RGB", (cell_width * len(images), cell_height + label_height), "white")
    draw = ImageDraw.Draw(canvas)
    label_font = font(max(24, round(cell_width * 0.033)))
    for index, (image, text) in enumerate(zip(images, labels, strict=True)):
        panel = image.resize((cell_width, cell_height), Image.Resampling.LANCZOS)
        x = index * cell_width
        canvas.paste(panel, (x, label_height))
        box = draw.textbbox((0, 0), text, font=label_font)
        draw.text((x + (cell_width - (box[2] - box[0])) / 2, (label_height - (box[3] - box[1])) / 2 - 3), text, fill="black", font=label_font)
    return canvas


def multirow_labeled_grid(rows: Iterable[tuple[str, Iterable]], labels: Iterable[str], cell_width: int):
    """Create an aligned multi-frame grid without cropping or image adjustments."""
    from PIL import Image, ImageDraw

    rows = [(row_label, list(images)) for row_label, images in rows]
    labels = list(labels)
    if not rows or not labels:
        raise ValueError("rows and labels must be non-empty")
    if any(len(images) != len(labels) for _, images in rows):
        raise ValueError("every row must contain one image per label")
    cell_height = round(cell_width * rows[0][1][0].height / rows[0][1][0].width)
    header_height = max(70, round(cell_width * 0.055))
    row_label_width = max(160, round(cell_width * 0.27))
    canvas = Image.new("RGB", (row_label_width + cell_width * len(labels), header_height + cell_height * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    header_font = font(max(24, round(cell_width * 0.033)))
    row_font = font(max(22, round(cell_width * 0.027)))
    for column, text in enumerate(labels):
        box = draw.textbbox((0, 0), text, font=header_font)
        x = row_label_width + column * cell_width + (cell_width - (box[2] - box[0])) / 2
        y = (header_height - (box[3] - box[1])) / 2 - 3
        draw.text((x, y), text, fill="black", font=header_font)
    for row_index, (row_label, images) in enumerate(rows):
        y = header_height + row_index * cell_height
        box = draw.textbbox((0, 0), row_label, font=row_font)
        label_x = (row_label_width - (box[2] - box[0])) / 2
        label_y = y + (cell_height - (box[3] - box[1])) / 2 - 3
        draw.text((label_x, label_y), row_label, fill="black", font=row_font)
        for column, image in enumerate(images):
            panel = image.resize((cell_width, cell_height), Image.Resampling.LANCZOS)
            canvas.paste(panel, (row_label_width + column * cell_width, y))
    return canvas


def write_metrics_tables(metrics_dir: Path, output_dir: Path, scene: str, summaries: list[dict[str, object]]) -> None:
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fields = ("view_count", "psnr", "ssim", "lpips")
    with (tables_dir / "metrics_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({metric: row[metric] for metric in fields})

    with (tables_dir / "metrics_per_frame.csv").open("w", newline="") as handle:
        fields = ("frame", "view_count", "psnr", "ssim", "lpips", "eval_camera")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for view_count in VIEW_COUNTS:
            path = metrics_dir / f"metrics_{scene}_views_{view_count}.csv"
            with path.open() as source:
                for row in csv.DictReader(source):
                    writer.writerow({
                        "frame": row["frame"], "view_count": row["view_count"],
                        "psnr": row["psnr"], "ssim": row["ssim"], "lpips": row["lpips"],
                        "eval_camera": row["eval_camera"],
                    })

    tex_lines = ["\\begin{tabular}{rrrr}", "\\toprule", "Views & PSNR $\\uparrow$ & SSIM $\\uparrow$ & LPIPS $\\downarrow$ \\\\", "\\midrule"]
    for row in summaries:
        tex_lines.append(f"{row['view_count']} & {row['psnr']:.2f} & {row['ssim']:.3f} & {row['lpips']:.3f} \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (tables_dir / "metrics_summary.tex").write_text("\n".join(tex_lines) + "\n")


def plot_metrics(summaries: list[dict[str, object]], output_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/siga2026-vvc-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(summaries, key=lambda row: int(row["view_count"]))
    xs = [int(row["view_count"]) for row in ordered]
    specifications = (
        ("psnr", "PSNR (dB)", "#1f4e79"),
        ("ssim", "SSIM", "#2a7f62"),
        ("lpips", "LPIPS (Alex; lower is better)", "#a23b72"),
    )
    for metric, ylabel, color in specifications:
        values = [float(row[metric]) for row in ordered]
        figure, axis = plt.subplots(figsize=(7.0, 5.0), constrained_layout=True)
        axis.plot(xs, values, color=color, linewidth=3, marker="o", markersize=9)
        axis.set_xlabel("Number of Input Views", fontsize=16)
        axis.set_ylabel(ylabel, fontsize=16)
        axis.set_xticks(xs)
        axis.tick_params(labelsize=13)
        axis.grid(axis="y", color="#d9d9d9", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        padding = max((max(values) - min(values)) * 0.15, 0.01)
        axis.set_ylim(min(values) - padding, max(values) + padding)
        for x, value in zip(xs, values, strict=True):
            axis.annotate(f"{value:.2f}" if metric == "psnr" else f"{value:.3f}", (x, value), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=12)
        figure.savefig(output_dir / f"{metric}_vs_views.png", dpi=300, bbox_inches="tight")
        figure.savefig(output_dir / f"{metric}_vs_views.pdf", bbox_inches="tight")
        plt.close(figure)

    combined_specifications = (
        ("psnr", "PSNR \u2191", "PSNR (dB)", "#1f4e79", ".2f"),
        ("ssim", "SSIM \u2191", "SSIM", "#2a7f62", ".3f"),
        ("lpips", "LPIPS \u2193", "LPIPS-Alex", "#a23b72", ".3f"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(16.5, 5.6))
    figure.subplots_adjust(left=0.065, right=0.99, bottom=0.19, top=0.84, wspace=0.30)
    for axis, (metric, title, ylabel, color, value_format) in zip(axes, combined_specifications, strict=True):
        values = [float(row[metric]) for row in ordered]
        axis.plot(xs, values, color=color, linewidth=3.2, marker="o", markersize=10, markeredgecolor="white", markeredgewidth=1.4)
        axis.set_title(title, fontsize=22, fontweight="bold", pad=14)
        axis.set_xlabel("Number of Input Views", fontsize=18, labelpad=8)
        axis.set_ylabel(ylabel, fontsize=18, labelpad=8)
        axis.set_xlim(1.7, 6.3)
        axis.set_xticks(xs)
        axis.tick_params(axis="both", labelsize=15, width=1.2, length=5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_linewidth(1.2)
        axis.spines["bottom"].set_linewidth(1.2)
        padding = max((max(values) - min(values)) * 0.24, 0.01)
        axis.set_ylim(min(values) - padding, max(values) + padding)
        for x, value in zip(xs, values, strict=True):
            offset_x, alignment = (8, "left") if x == xs[0] else (0, "center")
            axis.annotate(format(value, value_format), (x, value), xytext=(offset_x, 12), textcoords="offset points", ha=alignment, va="bottom", fontsize=15, fontweight="semibold", color="#202124")
    figure.savefig(output_dir / "metrics_vs_views_combined.png", dpi=300)
    figure.savefig(output_dir / "metrics_vs_views_combined.pdf")
    plt.close(figure)


def export_comparison_assets(
    *, scene_root: Path, outputs_root: Path, output_dir: Path, scene: str, camera: str, frame: str, cell_width: int, cases: tuple[tuple[str, int, int, int, int], ...],
) -> None:
    ground_truth_path = scene_root / "images" / camera / f"{frame}.jpg"
    reference_path = render_path(outputs_root, scene, 6, camera, frame)
    if not ground_truth_path.is_file() or not reference_path.is_file():
        raise FileNotFoundError(f"missing primary image: {ground_truth_path} or {reference_path}")
    reference = load_image(reference_path)
    ground_truth = load_image(ground_truth_path, reference.size)
    predictions = {count: load_image(render_path(outputs_root, scene, count, camera, frame), reference.size) for count in VIEW_COUNTS}
    labels = ["Ground Truth", "6 Views", "4 Views", "3 Views", "2 Views"]
    qualitative = labeled_grid([ground_truth, *(predictions[count] for count in VIEW_COUNTS)], labels, cell_width)
    qualitative_dir = output_dir / "qualitative"
    qualitative_dir.mkdir(parents=True, exist_ok=True)
    qualitative.save(qualitative_dir / "view_comparison_grid.png")
    qualitative.save(qualitative_dir / "view_comparison_grid.pdf", resolution=300)

    frame_rows = []
    for comparison_frame in DEFAULT_QUALITATIVE_FRAMES:
        comparison_gt_path = scene_root / "images" / camera / f"{comparison_frame}.jpg"
        comparison_reference_path = render_path(outputs_root, scene, 6, camera, comparison_frame)
        if not comparison_gt_path.is_file() or not comparison_reference_path.is_file():
            raise FileNotFoundError(f"missing two-frame grid image: {comparison_gt_path} or {comparison_reference_path}")
        comparison_reference = load_image(comparison_reference_path)
        comparison_gt = load_image(comparison_gt_path, comparison_reference.size)
        comparison_predictions = [load_image(render_path(outputs_root, scene, count, camera, comparison_frame), comparison_reference.size) for count in VIEW_COUNTS]
        frame_rows.append((f"Frame {comparison_frame}", [comparison_gt, *comparison_predictions]))
    two_frame_grid = multirow_labeled_grid(frame_rows, ["GT", "6 Views", "4 Views", "3 Views", "2 Views"], cell_width)
    two_frame_grid.save(qualitative_dir / "view_comparison_grid_two_frames.png", dpi=(300, 300))
    two_frame_grid.save(qualitative_dir / "view_comparison_grid_two_frames.pdf", resolution=300)

    errors = [make_error_map(predictions[count], ground_truth) for count in VIEW_COUNTS]
    error_dir = output_dir / "error_maps"
    error_dir.mkdir(parents=True, exist_ok=True)
    error_grid = labeled_grid(errors, [f"{count} Views absolute error" for count in VIEW_COUNTS], cell_width)
    error_grid.save(error_dir / "error_comparison_grid.png")
    error_grid.save(error_dir / "error_comparison_grid.pdf", resolution=300)

    selected = qualitative_dir / "selected_frames"
    selected_errors = error_dir / "selected_error_cases"
    selected.mkdir(parents=True, exist_ok=True)
    selected_errors.mkdir(parents=True, exist_ok=True)
    for name, x, y, width, height in cases:
        box = (x, y, x + width, y + height)
        case_dir = selected / f"{name}_cam{camera}_frame{frame}"
        case_dir.mkdir(parents=True, exist_ok=True)
        scale = 2
        def save_crop(image, filename: str) -> None:
            from PIL import Image
            image.crop(box).resize((width * scale, height * scale), Image.Resampling.LANCZOS).save(case_dir / filename)
        save_crop(ground_truth, "gt.png")
        for count in VIEW_COUNTS:
            save_crop(predictions[count], f"prediction_{count}views.png")
        save_crop(errors[-1], "error.png")
        error_case = labeled_grid([error.crop(box) for error in errors], [f"{count} Views" for count in VIEW_COUNTS], max(360, width))
        error_case.save(selected_errors / f"{name}_cam{camera}_frame{frame}.png")


def write_readme(output_dir: Path, summaries: list[dict[str, object]], scene: str, camera: str, frame: str, command: str) -> None:
    primary = next(row for row in summaries if int(row["view_count"]) == 6)
    table = "\n".join(f"| {row['view_count']} | {row['psnr']:.2f} | {row['ssim']:.3f} | {row['lpips']:.3f} | {row['camera_ids']} |" for row in summaries)
    text = f"""# Poster assets: sparse-view volumetric reconstruction

## Experiment

- **Scene:** `{scene}`
- **Training settings:** 30,000 iterations, seed 0, 0.5 image scale.
- **Held-out evaluation cameras:** `{primary['heldout_cameras']}`
- **Evaluated images per setting:** {primary['num_images']} (300 frames × 8 held-out cameras).
- **Metric source:** `results/metrics_{scene}_views_{{2,3,4,6}}.csv`, computed with the official FTGSPP evaluation pipeline.

| Input views | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Training camera IDs |
| ---: | ---: | ---: | ---: | --- |
{table}

## Main qualitative figure

- **Files:** `qualitative/view_comparison_grid.png` and `.pdf`
- **Camera / frame:** `{camera}` / `{frame}`
- **Layout:** Ground Truth | 6 Views | 4 Views | 3 Views | 2 Views.
- **Selection rationale:** moving pose with raised hand, face/hair, clothing boundaries, and a large measured degradation between six and two input views.

## Error and failure figures

- **Error grid:** `error_maps/error_comparison_grid.png` and `.pdf`; each map is four-times-amplified mean absolute RGB error with a perceptually ordered magma color scale.
- **Failure crops:** `qualitative/selected_frames/`; each crop includes GT, 6/4/3/2-view predictions, and the 2-view absolute-error map. The crop folders target the overall moving pose, face/hair/hand, and clothing silhouette.

## Reproduction

```bash
{command}
```

The script only reads completed renders and metric CSV/JSON files. It does not retrain or modify the official baseline.
"""
    (output_dir / "README.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="001_1_seq0")
    parser.add_argument("--scene-root", type=Path, default=PROJECT_ROOT / "data" / "SiggraphAsia2026VVC" / "siga" / "sparse" / "val" / "001_1_seq0")
    parser.add_argument("--outputs-root", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--metrics-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "poster_assets")
    parser.add_argument("--camera", default="33")
    parser.add_argument("--frame", default="000155")
    parser.add_argument("--cell-width", type=int, default=1400)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing poster-assets directory")
    args = parser.parse_args()

    summaries = load_metric_summaries(args.metrics_dir, args.scene)
    found = {int(row["view_count"]) for row in summaries}
    if found != set(VIEW_COUNTS):
        raise ValueError(f"expected summaries for {VIEW_COUNTS}, found {sorted(found)}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"output directory exists; use --overwrite to replace it: {args.output_dir}")
    if args.output_dir.exists() and args.overwrite:
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)
    write_metrics_tables(args.metrics_dir, args.output_dir, args.scene, summaries)
    plot_metrics(summaries, args.output_dir / "quantitative")
    export_comparison_assets(
        scene_root=args.scene_root, outputs_root=args.outputs_root, output_dir=args.output_dir,
        scene=args.scene, camera=args.camera, frame=args.frame, cell_width=args.cell_width,
        cases=DEFAULT_CASES,
    )
    command = (
        "data/SiggraphAsia2026VVC/baseline_code/.venv/bin/python "
        "scripts/create_poster_assets.py --scene 001_1_seq0 --camera 33 --frame 000155 --overwrite"
    )
    write_readme(args.output_dir, summaries, args.scene, args.camera, args.frame, command)
    print(f"poster assets written to {args.output_dir}")


if __name__ == "__main__":
    main()
