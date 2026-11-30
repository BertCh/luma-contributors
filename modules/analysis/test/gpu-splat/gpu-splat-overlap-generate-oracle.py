# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Generate a SciPy check on the seeded overlap spec's independent float64 oracle."""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.transform import Rotation

state = 0x51A72E19


def random_sample():
    global state
    state = (1664525 * state + 1013904223) & 0xFFFFFFFF
    return state / (2**32)


def column(count, base, span):
    return np.array([base + span * random_sample() for _ in range(count)],
                    dtype=np.float32).astype(np.float64)


positions = column(300, -3, 6).reshape(100, 3)
scales = column(300, 0.15, 1.1).reshape(100, 3)
rotations = column(400, -1, 2).reshape(100, 4)
opacities = column(100, 0.2, 0.8)
axes = Rotation.from_quat(rotations[:, [1, 2, 3, 0]]).as_matrix()
factors = axes * scales[:, None, :]
covariances = factors @ np.transpose(factors, (0, 2, 1))


def coefficient(first, second):
    difference = positions[first] - positions[second]
    mean = (covariances[first] + covariances[second]) * 0.5
    logarithms = [np.linalg.slogdet(matrix)[1]
                  for matrix in (covariances[first], covariances[second], mean)]
    exponent = ((logarithms[0] + logarithms[1]) * 0.25 - logarithms[2] * 0.5
                - difference @ solve(mean, difference, assume_a='pos') / 8)
    return float(np.exp(exponent) * opacities[first] * opacities[second])


samples = []
for first in (0, 5, 17, 39, 63, 81, 99):
    distance_squared = np.sum((positions[first] - positions) ** 2, axis=1)
    ordered = [int(second) for second in np.argsort(distance_squared)
               if second != first and distance_squared[second] <= 2.2**2][:8]
    for second in ordered[:2]:
        samples.append({"first": first, "second": second, "weightedOverlap": coefficient(first, second)})

target = Path(__file__).with_name("gpu-splat-overlap-oracle.json")
target.write_text("[\n" + ",\n".join(f"  {json.dumps(sample)}" for sample in samples) + "\n]\n")
