#!/usr/bin/env python3
"""Create time-synchronized mosaic preview videos for extracted sparse sequences.

The output contains one MP4 per sequence.  Each camera is sampled on a common
timeline using the dataset convention ``t = frame / fps - offset`` from
``t_offsets.json``.  This is a visual inspection tool, not an evaluation or
reconstruction step.

Example:
  data/SiggraphAsia2026VVC/baseline_code/.venv/bin/python \
    scripts/create_multiview_previews.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multiview_preview import common_time_bounds, grid_shape, nearest_frame_index, sample_common_times


def numeric_images(view_dir: Path) -> dict[int, Path]:
    images = {
        int(path.stem): path
        for path in view_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.stem.isdigit()
    }
    if not images:
        raise FileNotFoundError(f"no numbered images in {view_dir}")
    return images


def load_offsets(path: Path, cameras: list[str]) -> dict[str, float]:
    offsets = json.loads(path.read_text())
    missing = [camera for camera in cameras if camera not in offsets]
    if missing:
        raise KeyError(f"missing offsets in {path}: {', '.join(missing)}")
    return {camera: float(offsets[camera]) for camera in cameras}


def font(size: int):
    from PIL import ImageFont

    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_mosaic(images: list, cameras: list[str], *, tile_width: int):
    """Return a compact labelled image mosaic without cropping source images."""
    from PIL import Image, ImageDraw

    if len(images) != len(cameras):
        raise ValueError("images and cameras must have the same length")
    columns, rows = grid_shape(len(images))
    tile_height = round(tile_width * images[0].height / images[0].width)
    label_height = max(24, round(tile_width * 0.085))
    canvas = Image.new("RGB", (columns * tile_width, rows * (tile_height + label_height)), "#111111")
    draw = ImageDraw.Draw(canvas)
    label_font = font(max(16, round(tile_width * 0.062)))
    for index, (image, camera) in enumerate(zip(images, cameras, strict=True)):
        column, row = index % columns, index // columns
        x, y = column * tile_width, row * (tile_height + label_height)
        panel = Image.new("RGB", (tile_width, tile_height), "black")
        source = image.copy()
        source.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
        panel.paste(source, ((tile_width - source.width) // 2, (tile_height - source.height) // 2))
        canvas.paste(panel, (x, y))
        text = f"Camera {camera}"
        text_box = draw.textbbox((0, 0), text, font=label_font)
        text_x = x + (tile_width - (text_box[2] - text_box[0])) / 2
        text_y = y + tile_height + (label_height - (text_box[3] - text_box[1])) / 2 - 2
        draw.text((text_x, text_y), text, fill="white", font=label_font)
    return canvas


def encode_sequence(
    scene_dir: Path, output_path: Path, *, source_fps: float, frame_step: int, tile_width: int, crf: int, max_frames: int | None
) -> dict[str, object]:
    from PIL import Image

    image_root = scene_dir / "images"
    cameras = sorted(path.name for path in image_root.iterdir() if path.is_dir())
    camera_images = {camera: numeric_images(image_root / camera) for camera in cameras}
    camera_indices = {camera: sorted(images) for camera, images in camera_images.items()}
    offsets = load_offsets(scene_dir / "t_offsets.json", cameras)
    frame_ranges = {camera: (indices[0], indices[-1]) for camera, indices in camera_indices.items()}
    start, stop = common_time_bounds(frame_ranges, offsets, fps=source_fps)
    times = sample_common_times(start, stop, fps=source_fps, frame_step=frame_step)
    if max_frames is not None:
        times = times[:max_frames]
    if not times:
        raise ValueError(f"no preview frames for {scene_dir}")

    first_images = [Image.open(camera_images[camera][camera_indices[camera][0]]).convert("RGB") for camera in cameras]
    try:
        first_mosaic = make_mosaic(first_images, cameras, tile_width=tile_width)
    finally:
        for image in first_images:
            image.close()
    width, height = first_mosaic.size
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(source_fps / frame_step), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for time_seconds in times:
            source_images = []
            try:
                for camera in cameras:
                    frame = nearest_frame_index(
                        camera_indices[camera], time_seconds=time_seconds, offset_seconds=offsets[camera], fps=source_fps
                    )
                    source_images.append(Image.open(camera_images[camera][frame]).convert("RGB"))
                mosaic = make_mosaic(source_images, cameras, tile_width=tile_width)
                process.stdin.write(mosaic.tobytes())
            finally:
                for image in source_images:
                    image.close()
        process.stdin.close()
        return_code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed for {scene_dir}: exit code {return_code}")
    return {
        "scene": str(scene_dir), "output": str(output_path), "cameras": cameras,
        "source_fps": source_fps, "frame_step": frame_step, "preview_fps": source_fps / frame_step,
        "frames": len(times), "size": [width, height], "common_time_seconds": [start, stop],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "SiggraphAsia2026VVC")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "multiview_previews")
    parser.add_argument("--scene", action="append", help="relative scene path, e.g. siga/sparse/val/001_1_seq0; repeat to select scenes")
    parser.add_argument("--source-fps", type=float, default=60.0, help="dataset source fps; matches the FTGSPP baseline default")
    parser.add_argument("--frame-step", type=int, default=4, help="use every Nth source-time frame (default: 15 fps preview)")
    parser.add_argument("--tile-width", type=int, default=320)
    parser.add_argument("--crf", type=int, default=23, help="H.264 quality; lower is higher quality")
    parser.add_argument("--max-frames", type=int, help="limit frames for a quick preview check")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("ffmpeg is required to encode previews")
    scenes = [args.data_root / scene for scene in args.scene] if args.scene else sorted(
        scene for scene in args.data_root.glob("*/sparse/*/*") if (scene / "images").is_dir()
    )
    if not scenes:
        raise FileNotFoundError("no extracted sparse sequences found")

    manifest = []
    for scene in scenes:
        relative = scene.relative_to(args.data_root)
        output_path = args.output_root / relative.with_suffix(".mp4")
        if output_path.exists() and not args.overwrite:
            print(f"skip existing {output_path}")
            continue
        print(f"encoding {relative} -> {output_path}", flush=True)
        metadata = encode_sequence(
            scene, output_path, source_fps=args.source_fps, frame_step=args.frame_step,
            tile_width=args.tile_width, crf=args.crf, max_frames=args.max_frames,
        )
        manifest.append(metadata)
        print(f"wrote {output_path} ({metadata['frames']} frames at {metadata['preview_fps']:g} fps)", flush=True)
    if manifest:
        args.output_root.mkdir(parents=True, exist_ok=True)
        (args.output_root / "preview_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
