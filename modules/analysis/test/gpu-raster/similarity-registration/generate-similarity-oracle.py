# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the compact CPU oracle with Python 3 and NumPy.

Follows the scikit-image log-polar registration example: sample the Fourier magnitude
with the warp_polar log-radius map and recover signed shifts as in phase_cross_correlation.
https://scikit-image.org/docs/stable/auto_examples/registration/plot_register_rotation.html

The reference uses centered Fourier storage, NumPy FFTs and an explicitly zero-padded
inverse FFT for the subpixel grid. The half turn, frequency annulus, radial taper, DC and
weak-frequency rejection, and positive-peak scoring match the contributor's stated method.
The synthetic truth and affine landmarks are computed directly from the generating transform.
No data or source code from scikit-image is required.
"""

import base64
import json
from pathlib import Path
from random import Random

import numpy as np


SIZE = 128
CENTER = (SIZE - 1) / 2
AFFINE = np.array([[3.0, 0.5, 100.0], [-0.25, -2.0, 500.0], [0.0, 0.0, 1.0]])
POINTS = [[0.5, 0.5], [64.0, 64.0], [110.5, 27.5]]
TILES = [
    {"id": "stable", "column": 8, "row": 8, "width": 16, "height": 16},
    {"id": "shifted", "column": 104, "row": 8, "width": 16, "height": 16},
    {"id": "changed", "column": 104, "row": 104, "width": 16, "height": 16},
    {"id": "no-support", "column": 8, "row": 104, "width": 16, "height": 16},
]
# Sparse noncentrosymmetric texture; the local shift fits entirely inside a tile.
PATCH = [[3, 3, 0.7], [10, 4, -1.2], [9, 10, 0.5], [5, 9, 1.5], [11, 7, 0.9]]
RADIAL_BINS = 128
ANGULAR_BINS = 256
UPSAMPLE_FACTOR = 8


def coordinate_grid(width, height):
    row, column = np.indices((height, width))
    return np.stack((column, row), axis=-1)


def sample(image, positions, *, missing=np.nan):
    """Bilinear interpolation over finite in-bounds support, honoring zero weights."""
    columns, rows = positions[..., 0], positions[..., 1]
    column, row = np.floor(columns).astype(int), np.floor(rows).astype(int)
    fraction_column, fraction_row = columns - column, rows - row
    value = np.zeros(columns.shape)
    for horizontal, vertical in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        current_column, current_row = column + horizontal, row + vertical
        inside = (
            (current_column >= 0) & (current_column < image.shape[1])
            & (current_row >= 0) & (current_row < image.shape[0])
        )
        weight = (fraction_column if horizontal else 1 - fraction_column) * (
            fraction_row if vertical else 1 - fraction_row
        )
        corner = image[
            current_row.clip(0, image.shape[0] - 1),
            current_column.clip(0, image.shape[1] - 1),
        ]
        value += np.where(weight == 0, 0, np.where(inside, corner, missing) * weight)
    if np.isnan(missing):
        inside = (
            (columns >= 0) & (columns <= image.shape[1] - 1)
            & (rows >= 0) & (rows <= image.shape[0] - 1)
        )
        value = np.where(inside, value, missing)
    return value


def rotation(radians):
    cosine, sine = np.cos(radians), np.sin(radians)
    # Make cardinal landmarks exact.
    if abs(cosine) < 1e-14:
        cosine = 0.0
    if abs(sine) < 1e-14:
        sine = 0.0
    return np.array([[cosine, -sine], [sine, cosine]])


def signal(features, positions):
    result = np.zeros(positions.shape[:-1])
    for column, row, spread_column, spread_row, amplitude in features:
        delta = positions - (column, row)
        result += amplitude * np.exp(
            -((delta[..., 0] + 0.25 * delta[..., 1]) / spread_column) ** 2
            -(delta[..., 1] / spread_row) ** 2
        )
    return result


def make_pair(features, scenario):
    positions = coordinate_grid(SIZE, SIZE) - CENTER
    reference = signal(features, positions).astype(np.float32)
    angle = np.deg2rad(scenario["rotationDegrees"])
    origin = np.array(scenario["translation"])
    transformed = (positions - origin) @ rotation(angle) / scenario["scale"] + CENTER
    moving = sample(reference, transformed, missing=0).astype(np.float32)
    if scenario["local"]:
        for tile in TILES:
            column, row = tile["column"], tile["row"]
            region = np.s_[row:row + 16, column:column + 16]
            reference[region] = 0
            moving[region] = 0
            shift = (2, -1) if tile["id"] == "shifted" else (0, 0)
            for x, y, value in PATCH:
                reference[row + y, column + x] = value
                moving[row + y + shift[1], column + x + shift[0]] = value
            if tile["id"] == "changed":
                moving[region] += 0.75
            if tile["id"] == "no-support":
                moving[region] = np.nan
    return reference, moving


def normalize(image):
    valid = image[np.isfinite(image)]
    if valid.size == 0:
        return image
    limits = float(valid.min()), float(valid.max())
    amplitude = max(abs(value) for value in limits)
    return image.astype(np.float64) if amplitude == 0 else (
        image.astype(np.float64) - sum(limits) / 2
    ) / amplitude


def log_step(width, height):
    return np.log((min(width, height) / 2 - 1) / 2) / RADIAL_BINS


def log_polar(image):
    height, width = image.shape
    shape = np.array([width, height])
    radius = np.linalg.norm((coordinate_grid(width, height) - (shape - 1) / 2) / shape, axis=-1)
    taper = np.clip((radius - 0.26) / 0.24, 0, 1)
    window = 0.05 + 0.95 * (1 + np.cos(np.pi * taper)) / 2
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(np.nan_to_num(image) * window)))
    radii = 2 * np.exp(np.arange(RADIAL_BINS) * log_step(width, height))[None, :]
    angles = np.arange(ANGULAR_BINS)[:, None] * np.pi / ANGULAR_BINS
    positions = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1)
    weights = radii**2 / (radii**2 + 16)
    radial = np.arange(RADIAL_BINS)
    radial_taper = np.clip(
        np.minimum(radial, RADIAL_BINS - 1 - radial) / (0.15 * RADIAL_BINS), 0, 1
    )
    return np.sqrt(sample(magnitude, positions * (shape / min(shape)) + shape // 2) * weights) * (
        1 - np.cos(np.pi * radial_taper)
    ) / 2


def phase_cross_correlation(reference, moving):
    first = np.nan_to_num(reference)
    second = np.nan_to_num(moving)
    if np.ptp(first) == 0 or np.ptp(second) == 0:
        return None
    cross_power = np.fft.fft2(first) * np.fft.fft2(second).conj()
    cross_power[0, 0] = 0
    magnitudes = np.abs(cross_power)
    cross_power = np.divide(
        cross_power, magnitudes, out=np.zeros_like(cross_power),
        where=magnitudes > max(1e-20, magnitudes.max() * 1e-6),
    )
    correlation = np.fft.ifft2(cross_power).real
    peak = np.array(np.unravel_index(correlation.argmax(), correlation.shape))
    shape = np.array(correlation.shape)
    distance = np.abs(coordinate_grid(shape[1], shape[0]) - peak[::-1])
    nonadjacent = np.max(np.minimum(distance, shape[::-1] - distance), axis=-1) > 1
    if correlation.max() <= 0 or correlation.max() - correlation[nonadjacent].max() <= 1e-4 * correlation.max():
        return None
    coarse = np.where(peak > shape / 2, peak - shape, peak)
    centered = np.fft.fftshift(cross_power)
    padding = [(int(length * (UPSAMPLE_FACTOR - 1) // 2),) * 2 for length in shape]
    finer = np.fft.ifft2(np.fft.ifftshift(np.pad(centered, padding))).real * UPSAMPLE_FACTOR**2
    offsets = np.arange(-UPSAMPLE_FACTOR // 2, UPSAMPLE_FACTOR // 2 + 1)
    fine_y, fine_x = (
        (coarse[:, None] * UPSAMPLE_FACTOR + offsets[None, :]) % (shape[:, None] * UPSAMPLE_FACTOR)
    )
    neighborhood = finer[np.ix_(fine_y, fine_x)]
    refined = np.array(np.unravel_index(neighborhood.argmax(), neighborhood.shape))
    return (coarse + offsets[refined] / UPSAMPLE_FACTOR)[::-1], float(neighborhood.max())


def real_space_match(reference, moving, positions, phase, minimum_overlap, mapping):
    """Resolve the phase result modulo both sides on paired finite support."""
    if phase is None:
        return None
    shift, peak = phase
    shape = np.array(reference.shape[::-1])
    alternate = shift + np.where(shift > 0, -shape, shape)
    candidates = []
    for horizontal in (shift[0], alternate[0]):
        for vertical in (shift[1], alternate[1]):
            displacement = np.array([horizontal, vertical])
            match = sample(moving, mapping(positions - displacement))
            support = np.isfinite(reference) & np.isfinite(match)
            if support.mean() < minimum_overlap:
                continue
            first_differences, second_differences = [], []
            for axis in (0, 1):
                lower = [slice(None), slice(None)]
                upper = lower.copy()
                lower[axis] = slice(0, -1)
                upper[axis] = slice(1, None)
                edges = support[tuple(lower)] & support[tuple(upper)]
                first_differences.extend(np.diff(reference, axis=axis)[edges])
                second_differences.extend(np.diff(match, axis=axis)[edges])
            first_differences = np.array(first_differences)
            second_differences = np.array(second_differences)
            norm = np.linalg.norm(first_differences) * np.linalg.norm(second_differences)
            if norm == 0:
                first_paired, second_paired = reference[support], match[support]
                if first_paired.size < 2 or np.ptp(first_paired) == 0 or np.ptp(second_paired) == 0:
                    continue
                first_differences = first_paired - first_paired.mean()
                second_differences = second_paired - second_paired.mean()
                norm = np.linalg.norm(first_differences) * np.linalg.norm(second_differences)
            if norm > 0:
                score = np.dot(first_differences, second_differences) / norm
                candidates.append((score, displacement, peak, int(support.sum())))
    candidates.sort(key=lambda candidate: -candidate[0])
    if not candidates:
        return None
    score, displacement, peak, support = candidates[0]
    runner_up = max(0, candidates[1][0]) if len(candidates) > 1 else 0
    if score - runner_up <= 1e-4:
        return None
    return displacement, peak, support


def estimate_similarity(reference, moving, minimum_overlap):
    normalized_reference, normalized_moving = normalize(reference), normalize(moving)
    polar_phase = phase_cross_correlation(log_polar(normalized_reference), log_polar(normalized_moving))
    if polar_phase is None:
        return None
    height, width = reference.shape
    shape = np.array([width, height])
    center = (shape - 1) / 2
    step = log_step(width, height)
    (radial_shift, angular_shift), _ = polar_phase
    log_scale = -radial_shift * step
    if abs(log_scale) > np.log(2) + step / (2 * UPSAMPLE_FACTOR):
        return None
    scale = np.clip(np.exp(log_scale), 0.5, 2)
    base_rotation = angular_shift * np.pi / ANGULAR_BINS
    positions = coordinate_grid(width, height)
    candidates = []
    for angle in [base_rotation, (base_rotation + 2 * np.pi) % (2 * np.pi) - np.pi]:
        inverse_linear = rotation(angle) / scale

        def inverse(points):
            return (points - center) @ inverse_linear + center

        warped = sample(normalized_moving, inverse(positions))
        phase = phase_cross_correlation(normalized_reference, warped)
        fit = real_space_match(normalized_reference, normalized_moving, positions, phase, minimum_overlap, inverse)
        if fit is not None:
            shift, peak, _ = fit
            candidates.append((peak, angle, shift))
    candidates.sort(key=lambda candidate: -candidate[0])
    if not candidates or candidates[0][0] < 0.12:
        return None
    confidence, angle, shift = candidates[0]
    if len(candidates) > 1 and confidence - candidates[1][0] <= 0.001 * confidence:
        return None
    return scale, angle, shift, confidence


def refine_coarse_similarity(reference, moving, minimum_overlap):
    height, width = reference.shape

    def downsample(image):
        return image.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))

    coarse_reference, coarse_moving = downsample(reference), downsample(moving)
    estimate = estimate_similarity(coarse_reference, coarse_moving, minimum_overlap)
    if estimate is None:
        return None

    scale, angle, coarse_shift, _ = estimate
    seed = 2 * coarse_shift
    positions = coordinate_grid(width, height)
    center = (np.array([width, height]) - 1) / 2
    coarse_positions = np.clip((positions - 0.5) / 2, 0, [width // 2 - 1, height // 2 - 1])
    first = sample(normalize(coarse_reference), coarse_positions)
    second = sample(normalize(coarse_moving), coarse_positions)
    inverse_linear = rotation(angle) / scale

    def inverse(points):
        return (points - seed - center) @ inverse_linear + center

    phase = phase_cross_correlation(first, sample(second, inverse(positions)))
    fit = real_space_match(first, second, positions, phase, minimum_overlap, inverse)
    if fit is None or fit[1] < 0.12:
        return None
    residual, peak, _ = fit
    return scale, angle, seed + residual, peak


def solve(reference, moving, tiles=TILES, minimum_overlap=0.5, *, use_coarse=True):
    estimate = estimate_similarity(reference, moving, minimum_overlap)
    if estimate is None and use_coarse:
        estimate = refine_coarse_similarity(reference, moving, minimum_overlap)
    if estimate is None:
        return {"transform": None, "confidence": None, "tiles": [None] * len(tiles)}
    scale, angle, shift, confidence = estimate
    height, width = reference.shape
    positions = coordinate_grid(width, height)
    center = (np.array([width, height]) - 1) / 2
    inverse_linear = rotation(angle) / scale
    aligned = sample(moving, (positions - shift - center) @ inverse_linear + center).astype(np.float32)

    results = []
    for tile in tiles:
        column, row, tile_width, tile_height = (tile[key] for key in ("column", "row", "width", "height"))
        region = np.s_[row:row + tile_height, column:column + tile_width]
        lower = np.array([column, row])
        upper = lower + (tile_width - 1, tile_height - 1)
        target = reference[region]
        normalized_tile = normalize(target)
        normalized_aligned = normalize(aligned[region])
        phase = phase_cross_correlation(normalized_tile, normalized_aligned)
        fit = real_space_match(normalized_tile, normalized_aligned, positions[region] - lower, phase,
                               minimum_overlap, lambda points: points)
        tile_result = None
        if fit is not None:
            local_shift, peak, _ = fit
            corrected = positions[region] - local_shift
            interior = np.all((corrected >= lower) & (corrected <= upper), axis=-1)
            values = sample(moving, (corrected - shift - center) @ inverse_linear + center)
            support = interior & np.isfinite(values) & np.isfinite(target)
            count = int(support.sum())
            if support.mean() >= minimum_overlap and peak >= 0.2:
                target_valid, aligned_valid = target[support], values[support]
                energy = (np.abs(target_valid) + np.abs(aligned_valid)).sum()
                difference = np.abs(target_valid - aligned_valid).sum()
                if energy > 0:
                    tile_result = {
                        "displacement": local_shift.tolist(), "overlap": count,
                        "confidence": peak, "residualError": float(difference / energy),
                    }
        results.append(tile_result)
    return {"transform": [scale, angle, *shift], "confidence": confidence, "tiles": results}


def truth(scenario):
    angle = -np.deg2rad(scenario["rotationDegrees"])
    scale = 1 / scenario["scale"]
    linear = scale * rotation(angle)
    translation = -linear @ scenario["translation"]
    transform = np.eye(3)
    transform[:2, :2] = linear
    pivot = np.array([SIZE / 2, SIZE / 2])
    transform[:2, 2] = pivot - linear @ pivot + translation
    point_matrix = np.pad(np.array(POINTS), ((0, 0), (0, 1)), constant_values=1)
    return {
        "transform": [scale, angle, *translation],
        "worldPoints": (point_matrix @ transform.T @ AFFINE.T)[:, :2].tolist()
    }


REVIEW_TILE_PATCH = [[2, 3, 1], [5, 5, 2], [3, 9, 3], [4, 10, 4]]


def seeded_features(seed, count, column_bounds, row_bounds, spread_bounds):
    random = Random(seed)
    return [
        [random.uniform(*column_bounds), random.uniform(*row_bounds),
         random.uniform(*spread_bounds), random.uniform(*spread_bounds), random.uniform(-3, 3)]
        for _ in range(count)
    ]


def make_regression_pair(features, endpoint_features, wrap_features, noise_signs, case):
    width, height = case["width"], case["height"]
    positions = coordinate_grid(width, height)
    center = (np.array([width, height]) - 1) / 2
    absolute = positions - center
    base = signal(features, absolute).astype(np.float32)
    first_tile = case["tiles"][0]
    column, row = first_tile["column"], first_tile["row"]
    region = np.s_[row:row + first_tile["height"], column:column + first_tile["width"]]
    kind = case["kind"]
    if kind == "flat":
        return np.zeros_like(base), np.zeros_like(base)
    if kind == "tied":
        symmetric = (base + base[::-1, ::-1]).astype(np.float32)
        return symmetric, symmetric.copy()
    if kind == "rectangle":
        rectangular = np.zeros_like(base)
        for patch_column, patch_row, value in REVIEW_TILE_PATCH:
            signed = -4 if value == 2 else value
            rectangular[row + patch_row, column + patch_column] = signed
        return rectangular, rectangular.copy()
    if kind == "wrap-global":
        reference = signal(wrap_features, absolute).astype(np.float32)
        return reference, sample(reference, positions - [64, 0], missing=0).astype(np.float32)
    if kind == "checkerboard-mask":
        masked = np.where(positions.sum(axis=-1) % 2 == 0, base, np.nan)
        return masked, masked.copy()
    if kind in ("scale-minimum", "scale-maximum", "scale-translation"):
        narrow = signal(endpoint_features, absolute).astype(np.float32)
        wide = signal(endpoint_features, absolute / 2).astype(np.float32)
        if kind == "scale-translation":
            return wide, sample(narrow, positions + [2, 0], missing=0).astype(np.float32)
        return (narrow, wide) if kind == "scale-minimum" else (wide, narrow)
    if kind in ("wrap-tile", "dynamic-range", "residual-range", "calibration"):
        if kind == "wrap-tile":
            # Match sharp landmarks elsewhere in the raster so the local move cannot win
            # the global Fourier phase peak against a smooth background.
            for anchor_column, anchor_row, _, _, amplitude in features:
                base[height // 2 + int(np.floor(anchor_row)),
                     width // 2 + int(np.floor(anchor_column))] += amplitude * 4
        if kind in ("dynamic-range", "residual-range"):
            exponent = 30 if kind == "dynamic-range" else 100
            base = (np.maximum(base, 0) / base.max() * 2.0**exponent).astype(np.float32)
        if kind == "calibration":
            base = np.round(base * 32).astype(np.float32)
        reference, moving = base.copy(), base.copy()
        reference[region] = 0
        moving[region] = 0
        delta = 8 if kind == "wrap-tile" else 0 if kind == "calibration" else 2
        for patch_column, patch_row, value in REVIEW_TILE_PATCH:
            if kind == "residual-range":
                value *= 2.0**-70
            reference[row + patch_row, column + patch_column] = value
            moving[row + patch_row, column + patch_column + delta] = (
                value * 1.25 if kind == "residual-range" else value
            )
        if kind == "calibration":
            # The GPU fixtures encode finite moving values as raw = 4 * value + 16 and use
            # a raw nodata sentinel for this pixel. Oracle values here are pre-calibrated.
            moving[row + 3, column + 8] = np.nan
        return reference, moving
    local = base.copy()
    if kind == "nonidentity-tile":
        local[region] = sample(base, positions[region] - [-2, 2], missing=0)
    angle = np.pi / 2 if kind == "quarter-turn" else np.deg2rad(17)
    shift = [0, 0] if kind == "quarter-turn" else [-3, 2]
    scale = 1 if kind == "quarter-turn" else 1.25
    inverse = (absolute - shift) @ rotation(angle) / scale + center
    moving = sample(local, inverse, missing=0).astype(np.float32)
    if kind == "coarse-noise":
        for image, signs in zip((base, moving), noise_signs):
            image += np.kron(signs, [[2, -2], [-2, 2]])
    return base, moving


def build_regressions(features, endpoint_features, wrap_features, noise_signs):
    def tile(id, column, row, size=16):
        return {"id": id, "column": column, "row": row, "width": size, "height": size}

    outer = [tile("review", 8, 8)]
    central = [tile("interior", 48, 48, 32)]
    cases = [
        ("wrap-tile", 128, 128, 0.5, outer),
        ("wrap-global", 128, 128, 0.5, outer),
        ("dynamic-range", 128, 128, 0.5, outer),
        ("singular-affine", 128, 128, 0.5, central),
        ("rectangle", 512, 32, 1, [tile("off-axis", 92, 8)]),
        ("scale-minimum", 128, 128, 0.2, central),
        ("scale-maximum", 128, 128, 0.2, central),
        ("nonidentity-tile", 128, 128, 0.5, [tile("displaced", 40, 48, 32), *outer]),
        ("quarter-turn", 128, 128, 1, central),
        ("calibration", 128, 128, 0.5, outer),
        ("flat", 128, 128, 0.5, central),
        ("tied", 128, 128, 0.5, central),
        ("checkerboard-mask", 128, 128, 0.5, central),
        ("scale-translation", 128, 128, 1, central),
        ("coarse-noise", 128, 128, 0.5, central),
        ("residual-range", 128, 128, 0.5, outer),
    ]
    regressions = []
    for kind, width, height, minimum_overlap, tiles in cases:
        case = {"kind": kind, "width": width, "height": height,
                "minimumOverlap": minimum_overlap, "tiles": tiles}
        reference, moving = make_regression_pair(features, endpoint_features, wrap_features, noise_signs, case)
        case["oracle"] = solve(reference, moving, tiles, minimum_overlap)
        if kind == "coarse-noise":
            case["directOracle"] = solve(reference, moving, tiles, minimum_overlap, use_coarse=False)
        if kind in ("scale-minimum", "scale-maximum"):
            phase = phase_cross_correlation(log_polar(normalize(reference)), log_polar(normalize(moving)))
            case["polarRadialShift"] = phase[0][0]
        if kind == "singular-affine":
            # Exact rank of the output's float32 coefficients, independently computed in f64.
            scale, angle, _, _ = case["oracle"]["transform"]
            basis = (np.float32(scale) * rotation(float(np.float32(angle))).astype(np.float32))
            linear = np.array([[1, 0], [1, 2**-30]]) @ basis.astype(np.float64)
            rounded = linear.astype(np.float32).astype(np.float64)
            case["roundedAffineDeterminant"] = float(
                rounded[0, 0] * rounded[1, 1] - rounded[0, 1] * rounded[1, 0]
            )
        regressions.append(case)
    return regressions


def main():
    random = Random(231)
    features = [
        [random.uniform(-37, 37), random.uniform(-37, 37),
         random.uniform(0.8, 3.7), random.uniform(0.8, 3.7), random.uniform(-3, 3)]
        for _ in range(60)
    ]
    scenarios = [
        {"name": "rotation and scale", "rotationDegrees": 17, "scale": 1.25, "translation": [-3, 2], "local": False},
        {"name": "translation alone", "rotationDegrees": 0, "scale": 1, "translation": [7, -5], "local": False},
        {"name": "half-turn ambiguity", "rotationDegrees": 197, "scale": 1.25, "translation": [3, -2], "local": False},
        {"name": "local displacement and change", "rotationDegrees": 0, "scale": 1, "translation": [0, 0], "local": True},
    ]
    for scenario in scenarios:
        scenario.update(truth=truth(scenario), oracle=solve(*make_pair(features, scenario)))
    endpoint_features = seeded_features(6, 30, (-9, 9), (-9, 9), (0.5, 1.7))
    wrap_features = seeded_features(1, 12, (-40, -24), (-9, 9), (0.8, 3))
    noise = np.random.default_rng(2026)
    noise_signs = np.stack([noise.choice([-1, 1], (SIZE // 2, SIZE // 2)) for _ in range(2)])
    payload = {
        "size": SIZE, "affine": AFFINE[:2].reshape(-1).tolist(), "landmarks": POINTS,
        "features": features, "patch": PATCH, "tiles": TILES, "scenarios": scenarios,
        "endpointFeatures": endpoint_features, "wrapFeatures": wrap_features,
        "reviewPatch": REVIEW_TILE_PATCH,
        "coarseNoiseSigns": base64.b64encode(np.packbits(noise_signs > 0)).decode(),
        "regressions": build_regressions(features, endpoint_features, wrap_features, noise_signs),
    }
    path = Path(__file__).with_name("similarity-oracle.json")
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
