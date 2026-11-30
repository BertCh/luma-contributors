#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate finite-thickness ray maxima for the elevation-profile tilted-plane fixture."""

import json
from pathlib import Path

import numpy as np

angle = -np.arctan(0.5)
cosine = np.cos(angle)
sine = np.sin(angle)
rotation = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
scales = np.array([1, 1, 0.001])
precision = rotation @ np.diag(scales**-2) @ rotation.T
direction = np.array([0, 0, -1])
centers = np.array([[-1, 0, 1.5], [1, 0, 2.5]])
stations = np.array([[-1.35, 0], [-0.65, 0], [0.65, 0], [1.35, 0]])
top_elevation = 12

elevations = []
for station, center in zip(stations, centers[[0, 0, 1, 1]]):
    origin = np.append(station, top_elevation)
    depth = direction @ precision @ (center - origin) / (direction @ precision @ direction)
    elevations.append(top_elevation - depth)

fixture = {
    'stations': stations.ravel().tolist(),
    'positions': centers.ravel().tolist(),
    'scales': np.tile(scales, 2).tolist(),
    'rotations': [float(np.cos(angle / 2)), 0, float(np.sin(angle / 2)), 0] * 2,
    'topElevation': top_elevation,
    'rayMaximumElevations': elevations,
}
Path(__file__).with_name('gpu-splat-elevation-profile-oracle.json').write_text(
    json.dumps(fixture, indent=2) + '\n'
)
