# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Direct isotropic-Gaussian integral and pixel samples for the contribution spec."""

import json
from pathlib import Path

import numpy as np


def main():
    width = height = 65
    sigma = 5
    amplitude = 0.75
    minimum_alpha = 1e-6
    # Unit-sized orthographic pixels. The origin projects to the centre sample.
    horizontal = np.arange(width, dtype=np.float64) - width // 2
    vertical = np.arange(height, dtype=np.float64) - height // 2
    alpha = amplitude * np.exp(
        -(horizontal[None, :] ** 2 + vertical[:, None] ** 2) / (2 * sigma**2)
    )
    accepted = alpha[alpha >= minimum_alpha]
    result = {
        "width": width,
        "height": height,
        "sigma": sigma,
        "amplitude": amplitude,
        "minimumAlpha": minimum_alpha,
        "weights": float(accepted.sum(dtype=np.float64)),
        "pixelCounts": int(accepted.size),
        "maximumWeights": float(accepted.max()),
        "continuousIntegral": float(2 * np.pi * amplitude * sigma**2),
    }
    path = Path(__file__).with_name("gpu-splat-contribution-oracle.json")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
