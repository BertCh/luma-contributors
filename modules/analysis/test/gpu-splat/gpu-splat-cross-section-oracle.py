# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Regenerate the section's seeded 3D Gaussian field oracle with NumPy and SciPy."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def random_scene(seed):
    """Mirror the shared fixed scene generator, rounding only the uploaded columns."""
    state = seed
    for _ in range(200):
        samples = []
        for _ in range(14):
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            samples.append(state / 2**32)
        position = [
            6 * samples[0] - 3,
            2 + 6 * samples[1],
            4 * samples[2] - 2,
        ]
        scale = [0.06 + 0.4 * sample for sample in samples[3:6]]
        quaternion = [2 * sample - 1 for sample in samples[6:10]]
        opacity = 0.15 + 0.75 * samples[10]
        yield np.array([*position, *scale, *quaternion, opacity], dtype=np.float32)


def main():
    seed = 0x5A172027
    width, height = 13, 9
    pixel_size = 0.4
    origin = [-1.85, 3.4, 1.75]
    column_direction = [0.6, 0.8, 0]
    row_direction = [0, 0, -1]
    rows = np.array(list(random_scene(seed)), dtype=np.float32).astype(np.float64)
    axes = Rotation.from_quat(rows[:, [7, 8, 9, 6]]).as_matrix()

    samples = np.array(
        [
            np.array(origin)
            + (column + 0.5) * pixel_size * np.array(column_direction)
            + (row + 0.5) * pixel_size * np.array(row_direction)
            for row in range(height)
            for column in range(width)
        ]
    )
    # Rotate each scene-space offset into the Gaussian's local axes. Evaluate the
    # full 3D formula without a slice covariance, projection, tile list or alpha cutoff.
    offsets = samples[:, np.newaxis, :] - rows[np.newaxis, :, :3]
    local = np.einsum('pji,jik->pjk', offsets, axes) / rows[np.newaxis, :, 3:6]
    density = np.exp(-0.5 * np.sum(local**2, axis=2)) @ rows[:, 10]
    result = {'density': density.tolist()}
    Path(__file__).with_name('gpu-splat-cross-section-oracle.json').write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8'
    )


if __name__ == '__main__':
    main()
