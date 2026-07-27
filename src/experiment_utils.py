"""Small, dependency-light helpers for reproducible view-count experiments."""

from __future__ import annotations

from itertools import combinations
from math import dist
from typing import Mapping, Sequence


def choose_spatially_distributed_subset(
    cameras: Sequence[int], centers: Mapping[int, Sequence[float]], count: int
) -> list[int]:
    """Choose a deterministic max-min camera subset from calibrated centers.

    All combinations are practical for the official six-camera sparse split.
    We first maximize the smallest pairwise camera-center distance, then the
    sum of pairwise distances, then choose the lexicographically first tie.
    """
    candidates = sorted({int(camera) for camera in cameras})
    if not 1 <= count <= len(candidates):
        raise ValueError(f"count must be in [1, {len(candidates)}], got {count}")
    missing = [camera for camera in candidates if camera not in centers]
    if missing:
        raise ValueError(f"missing calibrated centers for cameras: {missing}")
    if count == 1:
        return [candidates[0]]

    def score(subset: tuple[int, ...]) -> tuple[float, float]:
        pair_distances = [
            dist(centers[first], centers[second])
            for first, second in combinations(subset, 2)
        ]
        return min(pair_distances), sum(pair_distances)

    return list(max(combinations(candidates, count), key=lambda subset: (*score(subset), tuple(-camera for camera in subset))))


def validate_experiment(experiment: Mapping[str, object]) -> None:
    """Reject malformed experiments, especially changed held-out evaluation sets."""
    official_train = [int(camera) for camera in experiment["official_train_cameras"]]  # type: ignore[index]
    heldout = [int(camera) for camera in experiment["heldout_cameras"]]  # type: ignore[index]
    train = [int(camera) for camera in experiment["train_cameras"]]  # type: ignore[index]
    evaluation = [int(camera) for camera in experiment["eval_cameras"]]  # type: ignore[index]

    if not train:
        raise ValueError("experiment has no training cameras")
    unknown = sorted(set(train) - set(official_train))
    if unknown:
        raise ValueError(f"training cameras are not in the official six-view split: {unknown}")
    if evaluation != heldout:
        raise ValueError("experiment changes the fixed held-out cameras")
    overlap = sorted(set(train) & set(evaluation))
    if overlap:
        raise ValueError(f"training and held-out cameras overlap: {overlap}")
