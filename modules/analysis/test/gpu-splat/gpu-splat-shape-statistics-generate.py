#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate fixed shape statistics fixtures with float64 NumPy and SciPy."""

from pathlib import Path
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation


def calculate(positions, scales, rotations, opacities, mask, settings):
    """Measure the Gaussian axes using SciPy's quaternion rotation."""
    result = {name: [] for name in ("normals", "sortedScales", "shapes", "measures", "status")}
    for position, scale, quaternion, opacity, keep in zip(
        positions, scales, rotations, opacities, mask
    ):
        valid = (
            np.isfinite(np.r_[position, scale, quaternion, opacity]).all()
            and np.all(scale > 0)
            and np.any(quaternion != 0)
            and 0 <= opacity <= 1
        )
        if not keep or not valid:
            for name in ("normals", "sortedScales", "shapes", "measures"):
                result[name].extend([0, 0, 0])
            result["status"].append(32 if not keep else 1)
            continue

        largest, middle, smallest = sorted(scale, reverse=True)
        basis = np.eye(3)[np.argmin(scale)]
        normal = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).apply(basis)
        mode = settings["orientation"]
        if mode == "viewpoint" and normal @ (np.array(settings["viewpoint"]) - position) < 0:
            normal *= -1
        if mode == "up" and normal[2] < 0:
            normal *= -1
        result["normals"].extend(normal.tolist())
        result["sortedScales"].extend([largest, middle, smallest])
        result["shapes"].extend(
            [(largest - middle) / largest, (middle - smallest) / largest, smallest / largest]
        )
        scale_product = math.prod(scale)
        result["measures"].extend([
            min(4 * math.pi / 3 * scale_product, FLOAT32_MAX),
            min(math.pi * largest * middle, FLOAT32_MAX),
            min(opacity * (2 * math.pi) ** 1.5 * scale_product, FLOAT32_MAX),
        ])
        flags = 0
        if middle / largest < np.float32(settings["needleThreshold"]):
            flags |= 2
        if largest > np.float32(settings["oversizedThreshold"]):
            flags |= 4
        if opacity < np.float32(settings["nearTransparentThreshold"]):
            flags |= 8
        if middle == smallest or (
            middle - smallest
        ) / largest < np.float32(settings["ambiguousNormalThreshold"]):
            flags |= 16
        result["status"].append(flags)

    result["count"] = sum(status != 0 for status in result["status"])
    result["invalidCount"] = result["status"].count(1)
    return result


def as_float32_inputs(values):
    """Match upload rounding without rounding the scientific calculations."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


FLOAT32_MAX = float(np.finfo(np.float32).max)


def main():
    """Emit a TypeScript fixture so NaN can be represented explicitly."""
    positions = as_float32_inputs([
        [0, 0, 1], [0, 0, 2], [0, 0, 3], [2, 0, 4], [0, 0, 5],
        [math.nan, 0, 6], [2, 0, 7], [1, 0, 8], [1, 2, 9], [0, 0, 10],
    ])
    scales = as_float32_inputs([
        [3, 2, 1], [3, 2, 1], [2, 2, 2], [0.2, 10, 0.1], [3, -2, 1],
        [2, 1, 3], [3, 2, 1], [1e18, 1e-20, 1e30], [1e-35, 1e-36, 3e-36], [3, 1, 1],
    ])
    rotations = as_float32_inputs([
        [1, 0, 0, 0], [2, 2, 0, 0], [1, 0, 0, 0], [1, 3, 2, -1], [1, 0, 0, 0],
        [1, 0, 0, 0], [0, 1, 0, 0], [1e38, 1e38, 0, 0], [1e-38, 0, 0, 0], [1, 0, 0, 0],
    ])
    # Smallest normal float32 is ~1.175e-38. Keep this quaternion in the normal range.
    rotations[8, 0] = float(np.float32(1.5e-38))
    opacities = as_float32_inputs([0.5, 1, 0.5, 0.03125, 1, 1, 0, 0.25, 0.75, 0.5])
    frames = [
        {
            "mask": [1, 1, 1, 3, 1, 0, 1, 1, 1, 1],
            "settings": {
                "orientation": "viewpoint",
                "viewpoint": [0, 10, -10],
                "needleThreshold": 0.125,
                "oversizedThreshold": 8,
                "nearTransparentThreshold": 0.0625,
                "ambiguousNormalThreshold": 0.02,
            },
        },
        {
            "mask": [1, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            "settings": {
                "orientation": "up",
                "needleThreshold": 0,
                "oversizedThreshold": 1e31,
                "nearTransparentThreshold": 0,
                "ambiguousNormalThreshold": 0,
            },
        },
    ]
    for frame in frames:
        frame["expected"] = calculate(
            positions, scales, rotations, opacities, frame["mask"], frame["settings"]
        )
    fixture = {
        "positions": positions.flatten().tolist(),
        "scales": scales.flatten().tolist(),
        "rotations": rotations.flatten().tolist(),
        "opacities": opacities.tolist(),
        "frames": frames,
    }
    output = Path(__file__).with_name("gpu-splat-shape-statistics-fixture.ts")
    output.write_text(
        "// SPDX-License-Identifier: MIT\n"
        "// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors\n\n"
        "// Generated by gpu-splat-shape-statistics-generate.py.\n"
        "/** Fixed float32 inputs and independent float64 shape oracles. */\n"
        f"export const shapeFixture = {json.dumps(fixture, indent=2)} as const;\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
