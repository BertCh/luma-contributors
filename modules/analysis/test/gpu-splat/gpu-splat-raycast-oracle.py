# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Generate finite-segment tabulations using direct SciPy quadrature of a rotated Gaussian."""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation


def pack(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


position = pack([0.12, 2.1, -0.18])
scales = pack([0.9, 0.027, 0.55])
half_angle = 0.29
quaternion = pack([np.cos(half_angle), 0, 0, np.sin(half_angle)])
opacity = float(np.float32(0.78))
orientation = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
scenes = {
    "positions": position.tolist(),
    "scales": scales.tolist(),
    "rotations": quaternion.tolist(),
    "opacities": [opacity],
}
cases = []
for vertical in (-0.28, -0.08, 0.37):
    origin = pack([-0.1, 0.24, vertical])
    direction = pack([0.26, 1.0, 0.04])
    unit = direction / np.linalg.norm(direction)

    def energy(distance):
        displacement = origin + distance * unit - position
        local = orientation.apply(displacement, inverse=True) / scales
        return float(local @ local)

    peak = minimize_scalar(energy, bounds=(0, 4), method="bounded", options={"xatol": 1e-13})
    assert peak.success
    for offset_start, offset_end in ((-0.4, 0.4), (-0.00001, 0.00002), (0.014, 0.075), (-0.095, -0.07)):
        start, end = pack([peak.x + offset_start, peak.x + offset_end])
        density = quad(lambda distance: opacity * np.exp(-energy(distance) / 2), start, end,
                       epsabs=5e-14)[0]
        has_peak = bool(start <= peak.x <= end)
        transmission = 1 - min(0.99, opacity * np.exp(-peak.fun / 2)) if has_peak else 1
        cases.append({
            "origin": origin.tolist(), "direction": direction.tolist(),
            "tMin": float(start), "tMax": float(end), "density": density,
            "transmittance": float(transmission),
            "distance": float(peak.x) if has_peak else None,
        })

destination = Path(__file__).with_suffix(".json")
destination.write_text(json.dumps({"scene": scenes, "cases": cases}, indent=2) + "\n")
