#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Measure finite-direction error against independent angular integrals for ideal hard blockers."""

import json
from math import atan, pi, sqrt
from pathlib import Path

import numpy
from scipy.integrate import quad


def directions(count):
    """Build the ideal Fibonacci spiral without the implementation's modular integer encoding."""
    index = numpy.arange(count)
    height = (index + 0.5) / count
    azimuth = index * pi * (3 - sqrt(5))
    east = numpy.sqrt(1 - height * height) * numpy.cos(azimuth)
    return height, east


def make_oracle():
    slope = 1.0  # h / half-width.
    # Along each azimuth, the canyon opens above z / sqrt(1 - z^2) = slope * |cos(phi)|.
    def horizon(azimuth):
        ratio = slope * abs(numpy.cos(azimuth))
        return ratio / numpy.hypot(1, ratio)

    # d omega = d azimuth dz. Integrate z analytically and azimuth with SciPy.
    cosine = quad(lambda angle: 1 - horizon(angle) ** 2, 0, pi / 2)[0] * 2 / pi
    uniform = quad(lambda angle: 1 - horizon(angle), 0, pi / 2)[0] * 2 / pi
    assert abs(cosine - 1 / sqrt(1 + slope**2)) < 1e-12
    assert abs(uniform - (1 - 2 * atan(slope) / pi)) < 1e-12
    canyon_count = 8192
    canyon_height, canyon_east = directions(canyon_count)
    canyon_open = canyon_height >= slope * numpy.abs(canyon_east)

    half_plane_count = 512
    half_height, half_east = directions(half_plane_count)
    shade_west = half_east < 0
    return {
        "canyon": {
            "directionCount": canyon_count,
            "cosine": cosine,
            "uniform": uniform,
            "sampledCosine": float(numpy.sum(canyon_height[canyon_open]) / numpy.sum(canyon_height)),
            "sampledUniform": float(numpy.mean(canyon_open)),
        },
        "halfPlane": {
            "directionCount": half_plane_count,
            "sampledCosine": float(numpy.sum(half_height[shade_west]) / numpy.sum(half_height)),
        },
    }


if __name__ == "__main__":
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(json.dumps(make_oracle(), indent=2) + "\n")
