#!/usr/bin/env python3
"""Create poster-ready qualitative, error-map, crop, and metric figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def label(image, text, font, *, height: int = 36):
    from PIL import Image, ImageDraw
    canvas = Image.new("RGB", (image.width, image.height + height), "white")
    canvas.paste(image, (0, height))
    ImageDraw.Draw(canvas).text((8, 8), text, fill="black", font=font)
    return canvas


def load_rgb(path: Path):
    from PIL import Image
    return Image.open(path).convert("RGB")


def error_map(pred, target):
    from PIL import Image, ImageChops, ImageEnhance
    pred = pred.resize(target.size)
    return ImageEnhance.Contrast(ImageChops.difference(pred, target)).enhance(4.0)


def metric_plot(summaries: list[dict], output: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (1500, 500), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    colors = {"psnr": "#1f77b4", "ssim": "#2ca02c", "lpips": "#d62728"}
    for panel, metric in enumerate(("psnr", "ssim", "lpips")):
        left, top, width, height = 70 + panel * 490, 60, 370, 340
        values = sorted((item["experiment"]["view_count"], item["metrics"][metric]) for item in summaries)
        low, high = min(value for _, value in values), max(value for _, value in values)
        padding = max((high - low) * 0.1, 1e-6)
        low, high = low - padding, high + padding
        draw.rectangle((left, top, left + width, top + height), outline="black")
        draw.text((left, 25), metric.upper(), fill="black", font=font)
        points = []
        for view_count, value in values:
            x = left + (view_count - 2) / 4 * width
            y = top + height - (value - low) / (high - low) * height
            points.append((x, y)); draw.text((x - 8, top + height + 10), str(view_count), fill="black", font=font)
        if len(points) > 1: draw.line(points, fill=colors[metric], width=4)
        for point in points: draw.ellipse((point[0] - 5, point[1] - 5, point[0] + 5, point[1] + 5), fill=colors[metric])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth-root", type=Path, required=True, help="scene images directory")
    parser.add_argument("--render", action="append", required=True, metavar="LABEL=PATH", help="e.g. 6=/.../test_render")
    parser.add_argument("--camera", required=True)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--crop", help="optional x,y,width,height")
    parser.add_argument("--summary", action="append", type=Path, default=[])
    args = parser.parse_args()

    from PIL import Image, ImageFont
    font = ImageFont.load_default()
    target = load_rgb(args.ground_truth_root / args.camera / f"{args.frame}.jpg")
    panels = [label(target, "Ground Truth", font)]
    errors = []
    for item in sorted(args.render, key=lambda entry: int(entry.split("=", 1)[0]), reverse=True):
        view_count, root = item.split("=", 1)
        prediction = load_rgb(Path(root) / args.camera / f"{args.frame}.png")
        panels.append(label(prediction.resize(target.size), f"{view_count} Views", font))
        errors.append(label(error_map(prediction, target), f"{view_count} Views absolute error", font))
    qualitative = Image.new("RGB", (sum(panel.width for panel in panels), max(panel.height for panel in panels)), "white")
    x = 0
    for panel in panels: qualitative.paste(panel, (x, 0)); x += panel.width
    args.output_dir.mkdir(parents=True, exist_ok=True)
    qualitative.save(args.output_dir / f"qualitative_cam{args.camera}_frame{args.frame}.png")
    error_strip = Image.new("RGB", (sum(panel.width for panel in errors), max(panel.height for panel in errors)), "white")
    x = 0
    for panel in errors: error_strip.paste(panel, (x, 0)); x += panel.width
    error_strip.save(args.output_dir / f"error_maps_cam{args.camera}_frame{args.frame}.png")
    if args.crop:
        x, y, width, height = map(int, args.crop.split(","))
        qualitative.crop((x, y, x + width, y + height)).resize((width * 3, height * 3)).save(args.output_dir / f"crop_cam{args.camera}_frame{args.frame}.png")
    if args.summary:
        metric_plot([json.loads(path.read_text()) for path in args.summary], args.output_dir / "metrics_vs_views.png")


if __name__ == "__main__":
    main()
