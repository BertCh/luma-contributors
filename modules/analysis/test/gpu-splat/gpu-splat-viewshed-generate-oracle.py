#!/usr/bin/env python3
# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Generate the independent float64 closed forms for the two centered sheets and narrow Gaussian."""

import json
from pathlib import Path

import numpy as np


def main():
    # The narrow sheet has sigma 1/16 scene units across x and y. With focal length
    # 4 and centre depth 2, its projected one-sigma displacement is 1/8 pixel.
    sigma_pixels = 4 * (1 / 16) / 2
    displacements = np.array([1 / 8, 3 / 8], dtype=np.float64)
    alphas = 0.9 * np.exp(-0.5 * np.square(displacements / sigma_pixels))
    oracle = {
        "opaqueSheet": 1 - 0.9,
        "clear": 1,
        "twoSheets": float(np.prod(1 - np.array([0.4, 0.5], dtype=np.float64))),
        "narrowSheet": (1 - alphas).tolist(),
    }
    Path(__file__).with_name("gpu-splat-viewshed-oracle.json").write_text(
        json.dumps(oracle, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
