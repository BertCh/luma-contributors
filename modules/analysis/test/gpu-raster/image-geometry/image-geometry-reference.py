# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Independent float64 MoGe-2 forward fixtures. Uses raw checkpoint tensor order."""

import base64
from contextlib import nullcontext
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
SMALL_MODEL = {
    "embeddingWidth": 384, "headCount": 6, "blockCount": 12, "feedForwardWidth": 1536,
    "positionGridSize": 37, "featureBlocks": [5, 11], "decoderWidths": [384, 256, 128, 64, 32],
    "scaleHiddenWidth": 384,
}
SYNTHETIC_MODEL = {
    "embeddingWidth": 8, "headCount": 2, "blockCount": 2, "feedForwardWidth": 13,
    "positionGridSize": 3, "featureBlocks": [0, 1], "decoderWidths": [6, 5, 4, 3, 4],
    "scaleHiddenWidth": 5,
}
HEADS = ["points_head", "normal_head", "mask_head"]
BACKBONE = "encoder.backbone"


def load_extractor():
    spec = importlib.util.spec_from_file_location("moge_checkpoint_metadata", HERE / "extract-moge-weights.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module


def resize_linear(image, height, width, antialias=False):
    def weights(source, target):
        centers = (np.arange(target) + .5) * source / target - .5
        if not antialias:
            centers = np.clip(centers, 0, source - 1)
        radius = max(1., source / target) if antialias else 1.
        triangle = np.maximum(1. - np.abs(centers[:, None] - np.arange(source)) / radius, 0.)
        return triangle / triangle.sum(axis=1, keepdims=True)

    return np.einsum("ay,yxc,bx->abc", weights(image.shape[0], height), image,
                     weights(image.shape[1], width), optimize=True)


def resize_position(image, rows, columns):
    def cubic_grid(length):
        center = (np.arange(length) + .5) * image.shape[0] / (length + .1) - .5
        indexes = np.floor(center[:, None]).astype(int) + np.arange(-1, 3)
        delta = np.abs(center[:, None] - indexes)
        weight = np.where(delta <= 1, 1 - 2.25 * delta**2 + 1.25 * delta**3,
                          np.where(delta < 2, 3 - 6 * delta + 3.75 * delta**2 - .75 * delta**3, 0))
        result = np.zeros((length, image.shape[0]))
        np.add.at(result, (np.arange(length)[:, None], np.clip(indexes, 0, image.shape[0] - 1)), weight)
        return result

    if image.shape[:2] == (rows, columns):
        return image
    return np.einsum("ay,yxc,bx->abc", cubic_grid(rows), image, cubic_grid(columns), optimize=True)


def uv_grid(height, width, image_height, image_width):
    horizontal = (2 * (np.arange(width) + .5) / width - 1) * image_width
    vertical = (2 * (np.arange(height) + .5) / height - 1) * image_height
    return np.stack(np.meshgrid(horizontal, vertical), axis=-1) / math.hypot(image_width, image_height)


def layer_norm(rows, gain, bias):
    return (rows - rows.mean(axis=-1, keepdims=True)) / np.sqrt(rows.var(axis=-1, keepdims=True) + 1e-6) * gain + bias


def attention(projections, heads):
    count, all_channels = projections.shape
    channels = all_channels // 3
    query, key, value = projections.reshape(count, 3, heads, channels // heads).transpose(1, 2, 0, 3)
    score = (query @ np.swapaxes(key, -2, -1)) / np.sqrt(channels // heads)
    scale = np.exp(score - score.max(axis=-1, keepdims=True))
    return ((scale / scale.sum(axis=-1, keepdims=True)) @ value).transpose(1, 0, 2).reshape(count, channels)


def convolution(image, weights, bias):
    radius = weights.shape[-1] // 2
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    neighborhoods = sliding_window_view(padded, weights.shape[-2:], axis=(0, 1))
    return np.einsum("hwikl,oikl->hwo", neighborhoods, weights, optimize=True) + bias


def transpose_convolution(image, weights, bias):
    height, width, _ = image.shape
    tiles = np.einsum("hwi,ioyx->hywxo", image, weights, optimize=True)
    return tiles.reshape(height * 2, width * 2, len(bias)) + bias


def keep_mask(logits):
    logits = np.asarray(logits, dtype=np.float32)
    # Round the exponent, addition and reciprocal separately as in the float32 sigmoid.
    exponent = np.exp(-logits.astype(np.float64)).astype(np.float32)
    return np.isfinite(logits) & (np.float32(1) / (np.float32(1) + exponent) > np.float32(.5))


def gelu(hidden):
    # erfc retains the negative tail when 1 + erf would cancel to zero.
    return hidden * .5 * np.vectorize(math.erfc)(-hidden / math.sqrt(2))


def recover_camera(points, mask, maximum_iterations=28):
    """Solve with a dense golden-section oracle and independently check Jacobian rank by QR."""
    height, width = mask.shape
    sample_x = np.arange(64) * width // 64
    sample_y = np.arange(64) * height // 64
    rows = np.ix_(sample_y, sample_x)
    selected = mask[rows] & np.isfinite(points[rows]).all(axis=-1) & (points[rows][..., 2] > 0)
    position = points[rows][selected]
    target = uv_grid(height, width, height, width)[rows][selected]
    if len(position) < 2:
        return np.zeros(7)
    z = position[:, 2]
    magnitude = z.max()
    nearest = z.min()
    depth = (z - nearest) / magnitude
    lateral_magnitude = np.abs(position[:, :2]).max()
    if nearest == magnitude or lateral_magnitude <= 0:
        return np.zeros(7)
    xy = position[:, :2] / lateral_magnitude

    def evaluate(log_distance):
        coordinates = xy / (depth + math.exp(log_distance))[:, None]
        divisor = np.sum(coordinates**2)
        focal = np.sum(coordinates * target) / divisor
        if focal <= 0:
            return math.inf, 0.
        return np.sum((focal * coordinates - target)**2), focal

    low, high = np.log([1e-6, 128.])
    coarse = np.linspace(low, high, 25)
    coarse_index = int(np.argmin([evaluate(probe)[0] for probe in coarse]))
    has_coarse_fit = np.isfinite(evaluate(coarse[coarse_index])[0])
    # The dense oracle searches independently of the GPU's initial probe locations.
    probes = np.linspace(low, high, 257 if has_coarse_fit else 1025)
    best_index = int(np.argmin([evaluate(probe)[0] for probe in probes]))
    if has_coarse_fit:
        seed = coarse[coarse_index]
        bracket_step = coarse[1] - coarse[0]
    elif np.isfinite(evaluate(probes[best_index])[0]):
        seed = probes[best_index]
        bracket_step = (coarse[1] - coarse[0]) / 8
    else:
        return np.zeros(7)
    # A ternary refinement shrinks the winning coarse bracket by two-thirds each round.
    lower, upper = max(low, seed - bracket_step), min(high, seed + bracket_step)
    bracket = upper - lower
    required = math.ceil(math.log(1e-4 / bracket) / math.log(2 / 3))
    iterations = min(maximum_iterations, required)

    if iterations < required:
        left, right = lower, upper
        candidates = [seed]
        for _ in range(iterations):
            first, second = np.linspace(left, right, 4)[1:-1]
            candidates.extend([first, second])
            first_cost, second_cost = evaluate(first)[0], evaluate(second)[0]
            if first_cost == second_cost == math.inf:
                best = min(candidates, key=lambda value: evaluate(value)[0])
                left, right = min(first, best), max(second, best)
            elif first_cost <= second_cost:
                right = second
            else:
                left = first
    else:
        if not np.isfinite(evaluate(probes[best_index])[0]):
            probes, best_index = coarse, coarse_index
        left = probes[max(0, best_index - 1)]
        right = probes[min(len(probes) - 1, best_index + 1)]
        ratio = (math.sqrt(5) - 1) / 2
        for _ in range(48):
            first = right - ratio * (right - left)
            second = left + ratio * (right - left)
            if evaluate(first)[0] < evaluate(second)[0]:
                right = second
            else:
                left = first
        candidates = [probes[best_index], (left + right) / 2]

    best_log_distance = min(candidates, key=lambda value: evaluate(value)[0])
    distance = math.exp(best_log_distance)
    denominator = depth + distance
    focal_column = (xy / denominator[:, None]).ravel()
    shift_column = (xy / denominator[:, None]**2).ravel()
    jacobian = np.column_stack([focal_column, shift_column])
    _, upper = np.linalg.qr(jacobian, mode="reduced")
    if (upper[1, 1] / np.linalg.norm(shift_column))**2 <= 1e-10:
        return np.array([0., 0., 0., 0., 0., iterations, 0.])
    focal = evaluate(best_log_distance)[1] * magnitude / lateral_magnitude
    limited = iterations < required
    boundary = not limited and min(best_log_distance - low, high - best_log_distance) <= 1e-4
    return np.array([focal, nearest, 1., float(limited), float(boundary), iterations, distance * magnitude])


def forward(image, token_budget, config, tensor, record):
    height, width, _ = image.shape
    rows = max(1, round(math.sqrt(token_budget * height / width)))
    columns = max(1, round(math.sqrt(token_budget * width / height)))
    embedding = config["embeddingWidth"]
    positions = config["positionGridSize"]

    def affine(name, data):
        return data @ tensor(name + ".weight").reshape(-1, data.shape[-1]).T + tensor(name + ".bias")

    def norm(name, data):
        return layer_norm(data, tensor(name + ".weight"), tensor(name + ".bias"))

    def conv(name, data):
        return convolution(data, tensor(name + ".weight"), tensor(name + ".bias"))

    resized = resize_linear(image, rows * 14, columns * 14, antialias=True)
    normalized = (resized - tensor("encoder.image_mean").ravel()) / tensor("encoder.image_std").ravel()
    patches = normalized.reshape(rows, 14, columns, 14, 3).transpose(0, 2, 4, 1, 3).reshape(rows * columns, 588)
    record("patches", patches)
    embedded = affine(BACKBONE + ".patch_embed.proj", patches)
    record("patch-embedding", embedded)
    position = tensor(BACKBONE + ".pos_embed").reshape(-1, embedding)
    grid = resize_position(position[1:].reshape(positions, positions, embedding), rows, columns)
    tokens = np.concatenate([tensor(BACKBONE + ".cls_token").reshape(1, embedding) + position[:1],
                             embedded + grid.reshape(-1, embedding)], axis=0)
    record("positioned-tokens", tokens)
    features = []
    for block in range(config["featureBlocks"][-1] + 1):
        prefix = f"{BACKBONE}.blocks.{block}"
        value = norm(prefix + ".norm1", tokens)
        record(f"block-{block}-norm1", value)
        qkv = affine(prefix + ".attn.qkv", value)
        record(f"block-{block}-qkv", qkv)
        attended = attention(qkv, config["headCount"])
        record(f"block-{block}-attention", attended)
        tokens = tokens + tensor(prefix + ".ls1.gamma") * affine(prefix + ".attn.proj", attended)
        intermediate = norm(prefix + ".norm2", tokens)
        record(f"block-{block}-norm2", intermediate)
        hidden = affine(prefix + ".mlp.fc1", intermediate)
        tokens = tokens + tensor(prefix + ".ls2.gamma") * affine(prefix + ".mlp.fc2", gelu(hidden))
        record(f"block-{block}-output", tokens)
        if block in config["featureBlocks"]:
            readout = norm(BACKBONE + ".norm", tokens)
            index = len(features)
            record(f"tap-{index}", readout[1:])
            projected = affine(f"encoder.output_projections.{index}", readout[1:])
            record(f"feature-{index}", projected)
            features.append(projected.reshape(rows, columns, -1))

    record("class-normalization", readout[:1])
    scale = affine("scale_head.4", np.maximum(0, affine("scale_head.2",
                   np.maximum(0, affine("scale_head.0", readout[:1]))))).item()
    record("scale-logit", [scale])
    planes = [uv_grid(rows * 2**level, columns * 2**level, height, width) for level in range(5)]
    planes[0] = np.concatenate([sum(features), planes[0]], axis=-1)
    record("neck-input-0", planes[0])

    def decode(name, inputs):
        result = []
        for level, source in enumerate(inputs):
            projected = conv(f"{name}.input_blocks.{level}", source)
            value = projected if level == 0 else projected + upsampled
            if 1 <= level <= 3:
                base = f"{name}.res_blocks.{level}.0.layers"
                value = value + conv(base + ".5", np.maximum(0, conv(base + ".2", np.maximum(0, value))))
                record(f"{name}-level-{level}-output", value)
            result.append(value)
            if level < 4:
                prefix = f"{name}.resamplers.{level}"
                if level < 3:
                    transition = transpose_convolution(value, tensor(prefix + ".0.weight"), tensor(prefix + ".0.bias"))
                else:
                    transition = resize_linear(value, value.shape[0] * 2, value.shape[1] * 2)
                upsampled = conv(prefix + ".1", transition)
        return result

    neck = decode("neck", planes)
    logits = []
    for name in HEADS:
        result = conv(name + ".output_blocks.4", decode(name, neck)[-1])
        record(name + "-logits", result)
        resized = resize_linear(result, height, width)
        record(name + "-resized", resized)
        logits.append(resized)
    points, normals, mask_logits = logits
    mask_logits = mask_logits[..., 0]
    points = np.concatenate([points[..., :2], np.ones_like(points[..., 2:])], axis=-1) * np.exp(points[..., 2:])
    record("affine-points", np.concatenate([points, mask_logits[..., None]], axis=-1))
    mask = keep_mask(mask_logits)
    camera = recover_camera(points, mask)
    record("camera-fit", camera)
    focal, nearest_raw_depth, available, limited, boundary, iterations, nearest_fitted_depth = camera
    if not available:
        return {"pointMap": np.full_like(points, np.nan), "depth": np.full((height, width), np.nan),
                "normals": np.zeros_like(normals), "validity": np.zeros((height, width), dtype=int),
                "fieldOfView": [math.nan, math.nan], "complete": 0, "approximation": 0, "converged": 0,
                "iterationLimitReached": 0, "cameraBoundary": 0, "iterationCount": int(iterations)}
    depth = ((points[..., 2] - nearest_raw_depth) + nearest_fitted_depth) * math.exp(scale)
    surface = np.concatenate([uv_grid(height, width, height, width) / focal, np.ones((height, width, 1))],
                             axis=-1) * depth[..., None]
    normal_lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    usable = np.isfinite(points).all(axis=-1) & np.isfinite(surface).all(axis=-1) & np.isfinite(mask_logits)
    usable &= np.isfinite(normals).all(axis=-1) & (~mask | (normal_lengths[..., 0] >= 1e-12))
    valid = (depth > 0) & mask & usable
    return {
        "pointMap": np.where(valid[..., None], surface, np.nan), "depth": np.where(valid, depth, np.nan),
        "normals": np.where(valid[..., None], normals / np.maximum(1e-12, normal_lengths), 0.),
        "validity": valid.astype(int), "fieldOfView": np.degrees(2 * np.arctan(np.array([width, height]) / math.hypot(width, height) / focal)),
        "complete": int(valid.any() and usable.all() and not limited and not boundary), "approximation": 1,
        "converged": int(not limited and not boundary), "iterationLimitReached": int(limited),
        "cameraBoundary": int(boundary), "iterationCount": int(iterations),
    }


def synthetic_weights(config):
    rng = np.random.default_rng(7452031)
    weights = {}
    embed, widths = config["embeddingWidth"], config["decoderWidths"]

    def assign(name, values):
        weights[name] = np.asarray(values, dtype="<f4").astype(np.float64)

    def linear(name, shape, output):
        assign(name + ".weight", rng.normal(0, .27 / math.sqrt(math.prod(shape) / output), shape))
        assign(name + ".bias", rng.normal(0, .025, output))

    def norm(name):
        assign(name + ".weight", 1 + rng.normal(0, .08, embed))
        assign(name + ".bias", rng.normal(0, .03, embed))

    assign("encoder.image_mean", np.array([.485, .456, .406]).reshape(1, 3, 1, 1))
    assign("encoder.image_std", np.array([.229, .224, .225]).reshape(1, 3, 1, 1))
    assign(BACKBONE + ".cls_token", rng.normal(0, .15, (1, 1, embed)))
    assign(BACKBONE + ".mask_token", np.zeros((1, embed)))
    assign(BACKBONE + ".pos_embed", rng.normal(0, .11, (1, config["positionGridSize"]**2 + 1, embed)))
    linear(BACKBONE + ".patch_embed.proj", (embed, 3, 14, 14), embed)
    norm(BACKBONE + ".norm")
    for block in range(config["blockCount"]):
        name = f"{BACKBONE}.blocks.{block}"
        norm(name + ".norm1")
        norm(name + ".norm2")
        assign(name + ".ls1.gamma", rng.uniform(.25, 1, embed))
        assign(name + ".ls2.gamma", rng.uniform(.25, 1, embed))
        linear(name + ".attn.qkv", (3 * embed, embed), 3 * embed)
        linear(name + ".attn.proj", (embed, embed), embed)
        hidden = config["feedForwardWidth"]
        linear(name + ".mlp.fc1", (hidden, embed), hidden)
        linear(name + ".mlp.fc2", (embed, hidden), embed)

    for tap in range(2):
        linear(f"encoder.output_projections.{tap}", (widths[0], embed, 1, 1), widths[0])
    hidden = config["scaleHiddenWidth"]
    linear("scale_head.0", (hidden, embed), hidden)
    linear("scale_head.2", (hidden, hidden), hidden)
    linear("scale_head.4", (1, hidden), 1)
    assign("scale_head.4.bias", [0.27])
    for name in ["neck", *HEADS]:
        for level, channels in enumerate(widths):
            count = (widths[0] + 2 if level == 0 else 2) if name == "neck" else channels
            linear(f"{name}.input_blocks.{level}", (channels, count, 1, 1), channels)
            if level in (1, 2, 3):
                for layer in (2, 5):
                    linear(f"{name}.res_blocks.{level}.0.layers.{layer}", (channels, channels, 3, 3), channels)
            if level < 3:
                following = widths[level + 1]
                linear(f"{name}.resamplers.{level}.0", (channels, following, 2, 2), following)
                linear(f"{name}.resamplers.{level}.1", (following, following, 3, 3), following)
            if level == 3:
                linear(f"{name}.resamplers.3.1", (widths[4], channels, 3, 3), widths[4])
        if name != "neck":
            count = 1 if name == "mask_head" else 3
            linear(f"{name}.output_blocks.4", (count, widths[4], 1, 1), count)

    # Keep random upstream signals while making the final depth varying and the camera identifiable.
    assign("neck.input_blocks.4.weight", np.array([[1, 0], [0, 1], [0.4, -.2], [-.1, .3]])[:, :, None, None])
    assign("neck.input_blocks.4.bias", [0, 0, 0, 0])
    assign("neck.resamplers.3.1.bias", [0, 0, 0, 0])
    for name in ("points_head", "mask_head"):
        assign(f"{name}.input_blocks.4.weight", (np.eye(4) + rng.normal(0, .01, (4, 4)))[:, :, None, None])
        assign(f"{name}.input_blocks.4.bias", np.zeros(4))
        assign(f"{name}.resamplers.3.1.bias", np.zeros(4))
    assign("points_head.output_blocks.4.weight",
           np.array([[1.1, 0, .01, 0], [0, 1.1, 0., -.01], [.4, -.22, .15, 0]])[:, :, None, None])
    assign("points_head.output_blocks.4.bias", [0, 0, .05])
    assign("mask_head.output_blocks.4.weight", np.array([[.6, .15, 0., 0.]])[:, :, None, None])
    assign("mask_head.output_blocks.4.bias", [.18])
    return weights


def pack_synthetic(weights):
    helper = load_extractor()
    lengths, data = [], []
    shard = bytearray()
    for name, value in sorted(weights.items()):
        source = value.astype("<f4")
        _, payload = helper.matrix_payload(name, source.shape, source.tobytes())
        pad = -len(shard) % 256
        if len(shard) + pad + len(payload) > 24576:
            lengths.append(len(shard) // 4)
            data.append(base64.b64encode(shard).decode())
            shard.clear()
            pad = 0
        shard.extend(bytes(pad))
        shard.extend(payload)
    lengths.append(len(shard) // 4)
    data.append(base64.b64encode(shard).decode())
    return lengths, data


def make_image(width, height):
    column, row = np.meshgrid(np.arange(width), np.arange(height))
    grid = np.stack([(17 * column + 7 * row + 5) % 79, (9 * column + 19 * row + 2) % 79,
                     (3 * column + 29 * row + 37) % 79], axis=-1)
    return (grid / 78.).astype("<f4").astype(np.float64)


def encode(values):
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode()


def hand_checks():
    # Asymmetric projection and varying Z independently determine focal and shift.
    uv = uv_grid(2, 3, 2, 3)
    z = np.array([[.6, 1., 1.3], [1.5, 2., 2.8]])
    points = np.concatenate([uv * (z[..., None] + .75) / 1.4, z[..., None]], axis=-1)
    mask = np.ones((2, 3), dtype=bool)
    mask[0, 1] = False
    points[0, 1, :2] = 999
    alternating_uv = uv_grid(64, 128, 64, 128)
    alternating_z = 1 + np.arange(64)[:, None] / 64 + np.arange(128) / 256
    alternating_mask = np.broadcast_to(np.arange(128) % 2 == 0, (64, 128))
    alternating = np.dstack([alternating_uv * (alternating_z[..., None] + .75) / 1.4, alternating_z])
    line_uv = uv_grid(1, 3, 1, 3)
    line_mask = np.ones((1, 3), dtype=bool)
    rank_deficient = np.dstack([line_uv, [[1., 2., 1.]]])
    close_z = np.array([[1 + 2**-18, 1 + 2**-18 + 2**-21]])
    near_uv = uv_grid(1, 2, 1, 2)
    near = np.dstack([near_uv * (close_z[..., None] - 1), close_z])
    interior_points = np.array([[[.4, 0., 1.], [-6.6, 0., 1.5], [0., 0., 1.], [-6.4 / 3, 0., 2.]]])
    interior_mask = np.array([[True, True, False, True]])
    beyond_upper = np.dstack([uv * (z[..., None] + 600) / 1.4, z])
    boundary_logits = np.array([0, 2**-26, np.uint32(0x33c00000).view(np.float32),
                               np.uint32(0x33c00001).view(np.float32), 2**-23])
    return {
        "camera": recover_camera(points, mask).tolist(),
        "alternatingCamera": recover_camera(alternating, alternating_mask).tolist(),
        "rankDeficientCamera": recover_camera(rank_deficient, line_mask).tolist(),
        "nearDepthCamera": recover_camera(near, np.ones_like(close_z, dtype=bool)).tolist(),
        "interiorCamera": recover_camera(interior_points, interior_mask).tolist(),
        "interiorPoints": interior_points.ravel().tolist(),
        "interiorMask": interior_mask.ravel().tolist(),
        "geluTailProjection": (gelu(np.array([-9.])) @ np.array([float(np.float32(1e18))])).item(),
        "boundaryCamera": recover_camera(beyond_upper, np.ones_like(mask)).tolist(),
        "exhaustedCamera": recover_camera(points, mask, maximum_iterations=3).tolist(),
        "boundaryMask": keep_mask(boundary_logits).tolist(),
        "constantDepthCamera": recover_camera(np.dstack([uv, np.ones((2, 3))]), mask).tolist(),
        "transpose": transpose_convolution(np.array([[[2., 3.]]]), np.arange(1., 9.).reshape(2, 1, 2, 2), [1]).ravel().tolist(),
        "replicate": convolution(np.array([[[1.], [3.], [7.]]]), np.arange(1., 10.).reshape(1, 1, 3, 3), [2]).ravel().tolist(),
        "maskedPoints": points.ravel().tolist(),
        "mask": mask.astype(int).ravel().tolist(),
    }


def build_fixture(checkpoint=None, weight_directory=None):
    # 43×19 downsamples both axes to a rectangular 2×1 patch grid; the final heads resize back.
    width, height, budget = (43, 19, 2) if checkpoint is None else (27, 17, 6)
    stages = {}
    only_real_stages = {"positioned-tokens", "feature-1", "scale-logit", "points_head-resized",
                        "normal_head-resized", "mask_head-resized", "camera-fit"}

    def record(name, value):
        if checkpoint is None or name in only_real_stages:
            stages[name] = encode(value)

    converter = load_extractor()
    archive_context = nullcontext() if checkpoint is None else converter.open_checkpoint(checkpoint)
    with archive_context as archive:
        if archive is None:
            config = SYNTHETIC_MODEL
            weights = synthetic_weights(config)
            lengths, shards = pack_synthetic(weights)
            fixture = {"model": config, "bufferLengths": lengths, "shards": shards, "handChecks": hand_checks()}
            tensor = weights.__getitem__
        else:
            config = SMALL_MODEL
            records, _ = converter.get_checkpoint_metadata(archive)

            def tensor(name):
                record = records[name]
                return np.frombuffer(converter.get_tensor_payload(archive, record), dtype="<f4").reshape(record.shape).astype(np.float64)

            with (weight_directory / "moge-2-vits-normal-layout.json").open() as source:
                metadata = json.load(source)
            fixture = {"sha256": metadata["sha256"], "bufferLengths": metadata["bufferLengths"],
                       "checkpointSha256": metadata["checkpointSha256"], "parameterCount": metadata["parameterCount"]}

        geometry = forward(make_image(width, height), budget, config, tensor, record)

    fixture.update({"width": width, "height": height, "tokenBudget": budget, "stages": stages,
                    "outputs": {name: encode(value) if name in {"pointMap", "depth", "normals", "fieldOfView"}
                                else np.asarray(value).ravel().tolist() for name, value in geometry.items()}})
    label = "synthetic" if checkpoint is None else "checkpoint"
    destination = HERE / f"{label}-expected.json"
    destination.write_text(json.dumps(fixture, indent=2) + "\n")
    print(label, "camera", np.frombuffer(base64.b64decode(stages["camera-fit"]), dtype="<f4"),
          "valid pixels", sum(fixture["outputs"]["validity"]), "complete", fixture["outputs"]["complete"],
          "fixture bytes", destination.stat().st_size)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        build_fixture()
    elif len(sys.argv) == 3:
        build_fixture(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        raise SystemExit("usage: image-geometry-reference.py [CHECKPOINT WEIGHT_DIRECTORY]")
