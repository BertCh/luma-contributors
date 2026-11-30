# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate float64 RGBA8 expectations for the hand-derived orthomosaic scenes."""

import json
from pathlib import Path

import numpy as np


def pack_colors(rgb, opacity, srgb=False):
    linear = np.clip(np.array(rgb, dtype=np.float64), 0, 1)
    if srgb:
        linear = np.where(
            linear > 0.0031308,
            1.055 * linear ** (1 / 2.4) - 0.055,
            12.92 * linear,
        )
    red, green, blue, alpha = np.floor(
        255 * np.append(linear, opacity) + 0.5
    ).astype(int).tolist()
    return red | (green << 8) | (blue << 16) | (alpha << 24)


if __name__ == "__main__":
    opacity = 0.4 + (1 - 0.4) * 0.9
    red_blue = np.array([0.4, 0.0, 0.54])
    extended_rgb = np.array([1.5, 0.002, -0.1])
    values = {
        "premultipliedLinear": pack_colors(red_blue, opacity),
        "straightSrgb": pack_colors(red_blue / opacity, opacity, srgb=True),
        "blueOnlyLinear": pack_colors([0, 0, 0.875], 0.875),
        "blueOnlySrgb": pack_colors([0, 0, 1], 0.875, srgb=True),
        "extendedSrgb": pack_colors(extended_rgb, opacity, srgb=True),
    }
    output = Path(__file__).with_name("gpu-splat-orthomosaic-oracle.json")
    output.write_text(json.dumps(values, indent=2) + "\n")
