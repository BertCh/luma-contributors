# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate a float64 two-view TSDF fixture. Run with /usr/bin/python3 and NumPy."""
import json
from pathlib import Path

import numpy as np

dimensions = (4, 3, 4)
origin = (-2, -1.5, 1)
width, height = 4, 3
with_nadir = {
    'depth': [2.75, 3, 3.25, 3.5, 2.5, None, None, 3.25, 2, 2.75, 3, 3.5],
    'validity': [1, 1, 2, 1, 1, 1, 0, 1, 1, 1, 1, 1],
    'truncation': 1.25,
    'maximumWeight': 4,
}
with_pinhole = {
    'depth': [2.25, 2, 2.5, 3, 1.75, 2.5, 3, 2, 1.5, 2.75, None, 3],
    'validity': [1, 1, 1, 0, 1, 2, 1, 1, 1, 1, 1, 1],
    'pixelWeights': [1, 0, 2.5, 1, -1, 3, 4, 2.5, 1, None, 1, 2],
    'truncation': 1.5,
    'maximumWeight': 4,
}
layers, rows, columns = np.indices(dimensions[::-1])
x, y, z = (origin[axis] + indices.ravel() + 0.5
           for axis, indices in enumerate((columns, rows, layers)))
distances = np.ones(x.shape, dtype=np.float64)
weights = np.zeros(x.shape, dtype=np.float64)


def fuse(frame, horizontal, vertical, camera_depth):
    """Form an independent double-precision per-voxel weighted average for one view."""
    inside = ((horizontal >= 0) & (horizontal < width)
              & (vertical >= 0) & (vertical < height))
    hit = np.flatnonzero(inside)
    pixels = np.floor(horizontal[hit]).astype(int) + width * np.floor(vertical[hit]).astype(int)
    visible = np.asarray(frame['validity'])[pixels] != 0
    hit, pixels = hit[visible], pixels[visible]
    observed = np.asarray(frame['depth'], dtype=np.float64)[pixels]
    confidence = np.asarray(frame.get('pixelWeights', [1] * (width * height)), dtype=np.float64)[pixels]
    residual = observed - camera_depth[hit]
    truncation = frame['truncation']
    usable = np.isfinite(observed) & np.isfinite(confidence) & (confidence > 0) & (residual >= -truncation)
    cells = hit[usable]
    confidence = confidence[usable]
    samples = np.clip(residual[usable] / truncation, -1, 1)
    distances[cells] = np.average(np.stack((distances[cells], samples)), axis=0,
                                  weights=np.stack((weights[cells], confidence)))
    weights[cells] = np.minimum(weights[cells] + confidence, frame['maximumWeight'])
    return {'count': int(cells.size), 'invalidCount': int(np.count_nonzero(~np.isfinite(observed)))}


nadir_status = fuse(with_nadir, x + 2, 1.5 - y, 6 - z)
camera_z = z - 0.75
pinhole_status = fuse(with_pinhole, 2 + 2.5 * (x - 0.25) / camera_z,
                      1.5 + 2 * y / camera_z, camera_z)

fixture = {
    'nadir': with_nadir,
    'perspective': with_pinhole,
    'distances': distances.tolist(),
    'weights': weights.tolist(),
    'nadirStatus': nadir_status,
    'perspectiveStatus': pinhole_status,
}
Path(__file__).with_name('gpu-splat-tsdf-fusion-oracle.json').write_text(
    json.dumps(fixture, indent=2, allow_nan=False) + '\n'
)
