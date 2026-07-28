"""Read EasyMocap camera extrinsics for calibrated layout figures."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CameraPose:
    camera_id: int
    center: tuple[float, float, float]
    forward: tuple[float, float, float]


def _matrix(text: str, key: str, rows: int, columns: int) -> list[list[float]]:
    match = re.search(rf"^{re.escape(key)}:.*?data:\s*\[([^]]+)\]", text, re.MULTILINE | re.DOTALL)
    if match is None:
        raise ValueError(f"missing {key} matrix")
    values = [float(value.strip()) for value in match.group(1).split(",")]
    if len(values) != rows * columns:
        raise ValueError(f"expected {rows * columns} entries in {key}, got {len(values)}")
    return [values[index * columns:(index + 1) * columns] for index in range(rows)]


def load_camera_poses(extri_path: Path) -> dict[int, CameraPose]:
    """Load camera centers and +Z optical axes from EasyMocap world-to-camera poses."""
    text = extri_path.read_text()
    names_block = re.search(r"^names:\s*$(.*?)(?=^[A-Za-z_]+_[^:]+:)", text, re.MULTILINE | re.DOTALL)
    if names_block is None:
        raise ValueError(f"missing camera names in {extri_path}")
    names = re.findall(r'^\s*-\s*"?(\d+)"?\s*$', names_block.group(1), re.MULTILINE)
    poses: dict[int, CameraPose] = {}
    for name in names:
        camera_id = int(name)
        rotation = _matrix(text, f"Rot_{name}", 3, 3)
        translation = [row[0] for row in _matrix(text, f"T_{name}", 3, 1)]
        # w2c is x_cam = R x_world + T.  Thus C = -R^T T and camera +Z in
        # world coordinates is R^T [0, 0, 1].
        center = tuple(-sum(rotation[row][column] * translation[row] for row in range(3)) for column in range(3))
        forward = tuple(rotation[2][column] for column in range(3))
        poses[camera_id] = CameraPose(camera_id=camera_id, center=center, forward=forward)
    return poses
