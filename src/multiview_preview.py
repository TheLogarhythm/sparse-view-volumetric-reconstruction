"""Utilities for time-synchronized multi-camera dataset previews."""

from __future__ import annotations

from bisect import bisect_left
from math import ceil, sqrt
from typing import Mapping, Sequence


def grid_shape(num_views: int) -> tuple[int, int]:
    """Return compact (columns, rows) suitable for a camera mosaic."""
    if num_views <= 0:
        raise ValueError("num_views must be positive")
    columns = ceil(sqrt(num_views))
    rows = ceil(num_views / columns)
    return columns, rows


def common_time_bounds(
    frame_ranges: Mapping[str, tuple[int, int]], offsets_seconds: Mapping[str, float], *, fps: float
) -> tuple[float, float]:
    """Return the shared time interval for all cameras under t=frame/fps-offset."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not frame_ranges:
        raise ValueError("frame_ranges must be non-empty")
    starts = []
    stops = []
    for camera, (first, last) in frame_ranges.items():
        if first > last:
            raise ValueError(f"invalid frame range for camera {camera}: {first}..{last}")
        if camera not in offsets_seconds:
            raise KeyError(f"missing time offset for camera {camera}")
        offset = float(offsets_seconds[camera])
        starts.append(first / fps - offset)
        stops.append(last / fps - offset)
    start, stop = max(starts), min(stops)
    if start > stop:
        raise ValueError("camera time ranges do not overlap")
    return start, stop


def sample_common_times(start: float, stop: float, *, fps: float, frame_step: int) -> list[float]:
    """Sample the common interval at an integer multiple of the source period."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if frame_step <= 0:
        raise ValueError("frame_step must be positive")
    if stop < start:
        raise ValueError("stop must be greater than or equal to start")
    period = frame_step / fps
    count = int((stop - start) // period) + 1
    return [round(start + index * period, 12) for index in range(count)]


def nearest_frame_index(
    indices: Sequence[int], *, time_seconds: float, offset_seconds: float, fps: float
) -> int:
    """Select the available source frame nearest to a common timeline time."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not indices:
        raise ValueError("indices must be non-empty")
    target = int(round((time_seconds + offset_seconds) * fps))
    insertion = bisect_left(indices, target)
    if insertion == 0:
        return indices[0]
    if insertion == len(indices):
        return indices[-1]
    before, after = indices[insertion - 1], indices[insertion]
    return before if target - before <= after - target else after
