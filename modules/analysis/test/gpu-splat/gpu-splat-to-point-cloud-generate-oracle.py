# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Generate the float64 covariance and radial-moment oracle for a rotated, truncated Gaussian."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2


def main() -> None:
    """Use chi-squared CDF ratios to evaluate truncated radial moments independently."""
    rotation = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    covariance = rotation @ np.diag(np.square([3, 1, 2])) @ rotation.T
    cases = []
    for maximum_sigma in (2, 3):
        radius_squared = maximum_sigma**2
        mass = chi2.cdf(radius_squared, df=3)
        variance_factor = chi2.cdf(radius_squared, df=5) / mass
        fourth_moment_factor = chi2.cdf(radius_squared, df=7) / mass
        cases.append(
            {
                "maximumSigma": maximum_sigma,
                "varianceFactor": variance_factor,
                "fourthMomentFactor": fourth_moment_factor,
                "covariance": np.round(variance_factor * covariance, 14).ravel().tolist(),
            }
        )

    target = Path(__file__).with_name("gpu-splat-to-point-cloud-oracle.json")
    target.write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    main()
