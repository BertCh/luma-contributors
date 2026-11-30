# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate independent float64 similarity and spatial-selection oracles with SciPy."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def rotation_from_scalar_first(values):
    return Rotation.from_quat(np.roll(values, -1, axis=-1))


def float32_input(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def generate():
    random = np.random.default_rng(421)
    positions = float32_input(random.uniform(-2.4, 2.4, (25, 3)))
    scales = float32_input(random.uniform(0.12, 0.98, (25, 3)))
    rotations = float32_input(random.uniform(-1, 1, (25, 4)))
    opacities = float32_input(random.uniform(0.1, 0.9, 25))
    semantic_ids = np.resize(np.array([1, 0xfffffffe, 0xffffffff, 7, 4]), 25)
    mask = np.where(np.arange(25) % 6 == 0, 0, 7)
    positions[1:3] = float32_input([[0.25, 0, 0], [2.375, 0.25, 0]])
    scales[1:3] = float32_input([[0.65, 0.75, 0.25], [0.625, 0.75, 0.25]])
    opacities[1:3] = 0.5
    frame_quaternion = [2, -3, 1, 4]
    multiplier = 1.625
    translation = [-0.5, 2, 3]
    frame = rotation_from_scalar_first(frame_quaternion)
    transformed_quaternions = np.roll(
        (frame * rotation_from_scalar_first(rotations)).as_quat(), 1, axis=-1
    )
    transformed_quaternions[transformed_quaternions[:, 0] < 0] *= -1
    transformed_positions = multiplier * frame.apply(positions) + translation
    transformed_scales = multiplier * scales

    box_center = [0.5, 0.25, -0.5]
    box_half_sizes = [1.5, 1.125, 1.75]
    box_rotation = [3, -1, 0, 2]
    sphere_center = [0.25, -0.5, 0.25]
    sphere_radius = 1.875
    opacity_range = [0.25, 0.75]
    largest_scale_range = [0.5, 0.875]
    class_ids = [1, 0xfffffffe, 0xffffffff, 4]
    support_sigma = 1.25
    local = rotation_from_scalar_first(box_rotation).inv().apply(positions - box_center)
    nearest_box_displacement = np.maximum(np.abs(local) - box_half_sizes, 0)
    sphere_displacement = positions - sphere_center
    largest = scales.max(axis=1)
    attributes = ((mask != 0) & np.isin(semantic_ids, class_ids) &
                  (opacities >= opacity_range[0]) & (opacities <= opacity_range[1]) &
                  (largest >= largest_scale_range[0]) & (largest <= largest_scale_range[1]))
    results = {}
    for mode, support in (('centers', 0), ('extent', support_sigma * largest)):
        intersects = ((np.linalg.norm(nearest_box_displacement, axis=1) <= support) &
                      (np.linalg.norm(sphere_displacement, axis=1) <= sphere_radius + support))
        results[mode] = (attributes & intersects).astype(int).tolist()
    assert 0 < sum(results['centers']) < sum(results['extent']) < len(mask)

    transformed_positions[mask == 0] = positions[mask == 0]
    transformed_scales[mask == 0] = scales[mask == 0]
    transformed_quaternions[mask == 0] = rotations[mask == 0]
    return {
        'positions': positions.ravel().tolist(),
        'scales': scales.ravel().tolist(),
        'rotations': rotations.ravel().tolist(),
        'opacities': opacities.tolist(),
        'semanticIds': semantic_ids.tolist(),
        'mask': mask.tolist(),
        'transform': {
            'settings': {
                'rotation': frame_quaternion,
                'scale': multiplier,
                'translation': translation,
            },
            'positions': transformed_positions.ravel().tolist(),
            'scales': transformed_scales.ravel().tolist(),
            'rotations': transformed_quaternions.ravel().tolist(),
        },
        'selection': {
            'settings': {
                'box': {'center': box_center, 'halfSizes': box_half_sizes, 'rotation': box_rotation},
                'sphere': {'center': sphere_center, 'radius': sphere_radius},
                'opacityRange': opacity_range,
                'largestScaleRange': largest_scale_range,
                'classIds': class_ids,
                'supportSigma': support_sigma,
            },
            **results,
        },
    }


if __name__ == '__main__':
    path = Path(__file__).with_name('gpu-splat-transform-oracle.json')
    path.write_text(json.dumps(generate(), separators=(',', ':')) + '\n', encoding='utf-8')
