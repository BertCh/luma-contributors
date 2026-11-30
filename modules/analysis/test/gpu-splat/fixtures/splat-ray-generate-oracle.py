#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the ray oracle with NumPy least squares and SciPy density quadrature."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import erf
from scipy.spatial.transform import Rotation


def main():
    random = np.random.default_rng(20261127)
    row_count = 20
    centres = random.uniform(-2, 2, (row_count, 3))
    scales = random.uniform(0.2, 1.1, (row_count, 3))
    quaternions = random.normal(size=(row_count, 4))
    axes = Rotation.from_quat(quaternions).as_matrix()
    factors = axes * scales[:, None, :]
    covariance = factors @ factors.transpose(0, 2, 1)
    cholesky = np.linalg.cholesky(covariance)
    opacities = random.uniform(0.02, 1, row_count)
    support_sigma = 3.33
    minimum_alpha = 0.075
    rays = []

    for target in centres:
        direction = random.normal(size=3)
        unit = direction / np.linalg.norm(direction)
        origin = target - 2 * unit + random.uniform(-0.65, 0.65, size=3)
        lower = random.uniform(-0.75, 2.25)
        upper = lower + random.uniform(0.3, 3.5)
        closest = []
        responses = []
        integrals = []
        for row, (centre, factor, opacity) in enumerate(zip(centres, cholesky, opacities)):
            # Solve a 3x1 least-squares problem in the covariance's Cholesky metric.
            design = np.linalg.solve(factor, unit)[:, None]
            target_offset = np.linalg.solve(factor, centre - origin)
            solution, residuals, _, _ = np.linalg.lstsq(design, target_offset, rcond=None)
            distance = float(solution[0])
            squared_distance = float(residuals[0])
            integral = 0.0
            if squared_distance <= support_sigma**2:
                # Integrate the original scene-space density over the segment. No erf or completed
                # square is used here. The stationary point only supplies a quadrature breakpoint.
                def density(parameter):
                    residual = np.linalg.solve(factor, origin + parameter * unit - centre)
                    return opacity * math.exp(-0.5 * float(residual @ residual))

                integral, _ = quad(
                    density, lower, upper,
                    points=[distance] if lower < distance < upper else None,
                    epsabs=1e-14, epsrel=1e-13,
                )
                if lower <= distance <= upper and opacity * math.exp(-0.5 * squared_distance) >= minimum_alpha:
                    responses.append((distance, row))
            closest.append([distance, squared_distance, integral])
            integrals.append(integral)
        rays.append({
            "origin": origin.tolist(),
            "direction": direction.tolist(),
            "tMin": lower,
            "tMax": upper,
            "densityIntegral": math.fsum(integrals),
            "responseRows": [row for _, row in sorted(responses)],
            "closest": closest,
        })

    erf_arguments = np.unique(np.r_[
        -np.geomspace(1e-15, 6, 17), np.linspace(-4, 4, 41), np.geomspace(1e-15, 6, 17),
        np.nextafter(math.sqrt(1.5), 0), math.sqrt(1.5), np.nextafter(math.sqrt(1.5), math.inf),
    ])
    fixture = {
        "scene": {
            "positions": centres.ravel().tolist(),
            "scales": scales.ravel().tolist(),
            "rotations": np.roll(quaternions, 1, axis=1).ravel().tolist(),
            "opacities": opacities.tolist(),
        },
        "options": {"supportSigma": support_sigma, "minimumAlpha": minimum_alpha},
        "rays": rays,
        "errorFunction": np.column_stack((erf_arguments, erf(erf_arguments))).tolist(),
    }
    path = Path(__file__).with_name("splat-ray-oracle.json")
    path.write_text(json.dumps(fixture, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
