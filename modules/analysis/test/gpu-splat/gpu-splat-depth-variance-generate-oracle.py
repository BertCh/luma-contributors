#!/usr/bin/python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the close-depth float64 oracle from float32 scene columns with NumPy."""

import json
from pathlib import Path

import numpy as np


def main():
    depths = np.array([1000, 1000.01, 1000.02], dtype=np.float32).astype(np.float64)
    opacities = np.array([0.4, 0.9, 0], dtype=np.float32).astype(np.float64)
    alphas = np.minimum(opacities, 0.99)
    transmittance = np.cumprod(np.r_[1, 1 - alphas[:-1]])
    weights = transmittance * alphas
    mean = np.average(depths, weights=weights)
    variance = np.average(np.square(depths - mean), weights=weights)
    fixture = {
        "depths": depths.tolist(),
        "opacities": opacities.tolist(),
        "variance": float(variance),
    }
    target = Path(__file__).with_name("gpu-splat-depth-variance-oracle.json")
    target.write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
