# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Independent float64 sparse XFeat oracle, using explicit NumPy padding and tensor contractions."""

import base64
import itertools
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np

CHECKPOINT_CHANNELS = (4, 8, 24, 64, 128, 64)
REDUCED_CHANNELS = (2, 3, 4, 5, 6, 7)


def convolution(image, layer, step=1, activation=None):
    weights, bias, *normalization = layer
    _, _, size, _ = weights.shape
    border = size // 2
    padded = np.pad(image, ((border, border), (border, border), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(0, 1))
    result = np.einsum("hwcij,ocij->hwo", windows[::step, ::step], weights, optimize=True) + bias
    if normalization:
        mean, variance = normalization
        result = (result - mean) / np.sqrt(variance + 1e-5)
    if activation == "relu":
        return np.maximum(result, 0)
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-result))
    return result


def bilinear(image, coordinates, clamp=False):
    column, row = np.moveaxis(coordinates, -1, 0)
    left = np.floor(column).astype(int)
    top = np.floor(row).astype(int)
    height, width = image.shape[:2]

    def pixel(x, y):
        values = image[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)]
        if clamp:
            return values
        mask = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        return np.where(mask[..., None], values, 0)

    horizontal = (column - left)[..., None]
    vertical = (row - top)[..., None]
    top_values = (1 - horizontal) * pixel(left, top) + horizontal * pixel(left + 1, top)
    bottom_values = (1 - horizontal) * pixel(left, top + 1) + horizontal * pixel(left + 1, top + 1)
    return (1 - vertical) * top_values + vertical * bottom_values


def resize(image, height, width):
    if image.shape[:2] == (height, width):
        return image
    rows, columns = np.indices((height, width), dtype=np.float64)
    space = np.stack((columns, rows), axis=-1)
    coordinates = (space + 0.5) * np.array([image.shape[1] / width, image.shape[0] / height]) - 0.5
    return bilinear(image, coordinates, clamp=True)


def unfold(image):
    height, width = image.shape[:2]
    return image.reshape(height // 8, 8, width // 8, 8).transpose(0, 2, 1, 3).reshape(
        height // 8, width // 8, 64
    )


def spatial_softmax(logits):
    cell_height, cell_width, _ = logits.shape
    exponent = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probability = exponent / exponent.sum(axis=-1, keepdims=True)
    return probability[..., :64].reshape(cell_height, cell_width, 8, 8).transpose(
        0, 2, 1, 3
    ).reshape(cell_height * 8, cell_width * 8)


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def forward(image, weights):
    if not np.all(np.isfinite(image) & (image >= 0) & (image <= 1)):
        raise ValueError("XFeat fixture samples must be finite and in [0, 1]")
    original_height, original_width = image.shape[:2]
    height, width = original_height // 32 * 32, original_width // 32 * 32
    intensity = resize(image.astype(np.float64).mean(axis=-1, keepdims=True), height, width)
    normalized = (intensity - intensity.mean()) / np.sqrt(intensity.var() + 1e-5)

    def block(source, name, strides, final_activation="relu"):
        for index, stride in enumerate(strides):
            activation = final_activation if index + 1 == len(strides) else "relu"
            source = convolution(source, weights[f"{name}.{index}"], stride, activation)
        return source

    skip = convolution(normalized.reshape(height // 4, 4, width // 4, 4, 1).mean((1, 3)), weights["skip1.1"])
    residual = block(normalized, "block1", (1, 2, 1, 2)) + skip
    second = block(residual, "block2", (1, 1))
    third = block(second, "block3", (2, 1, 1))
    fourth = block(third, "block4", (2, 1, 1))
    fifth = block(fourth, "block5", (2, 1, 1, 1))
    pyramid = third + resize(fourth, *third.shape[:2]) + resize(fifth, *third.shape[:2])
    descriptors = block(pyramid, "block_fusion", (1, 1, 1), None)
    reliability = block(descriptors, "heatmap_head", (1, 1, 1), "sigmoid")
    logits = block(unfold(normalized), "keypoint_head", (1, 1, 1, 1), None)
    return {
        "normalized": normalized,
        "residual": residual,
        "block2": second,
        "block3": third,
        "block4": fourth,
        "block5": fifth,
        "pyramid": pyramid,
        "descriptors": descriptors,
        "reliability": reliability,
        "logits": logits,
        "heatmap": spatial_softmax(logits),
        "unit-descriptors": unit(descriptors),
    }


def sparse(stages, original_shape, threshold, maximum):
    heatmap = stages["heatmap"]
    height, width = heatmap.shape
    padded = np.pad(heatmap, 2, constant_values=-np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (5, 5))
    keep = (heatmap == windows.max(axis=(-2, -1))) & (heatmap > threshold)
    positions = np.argwhere(keep)[:, ::-1]
    normalized_coordinates = positions / [width - 1, height - 1] * [width // 8, height // 8] - 0.5
    scores = heatmap[keep] * bilinear(stages["reliability"], normalized_coordinates)[:, 0]
    accepted = np.flatnonzero(scores > 0)
    selected = accepted[np.argsort(-scores[accepted], kind="stable")[:maximum]]
    first_descriptors = bilinear(stages["unit-descriptors"], normalized_coordinates[selected])
    valid = np.linalg.norm(first_descriptors, axis=-1) > 1e-12
    descriptors = np.where(valid[:, None], unit(first_descriptors), 0)
    return {
        "coordinates": (positions[selected] + 0.5) * (np.array(original_shape[:2][::-1]) / [width, height]) - 0.5,
        "scores": scores[selected],
        "descriptors": descriptors,
        "validity": valid,
        "requiredCount": len(accepted),
    }


def mutual_nearest(first, second, threshold):
    scores = first["descriptors"] @ second["descriptors"].T
    if not scores.size:
        return {"leftRows": [], "rightRows": [], "scores": []}
    scores[~first["validity"], :] = -np.inf
    scores[:, ~second["validity"]] = -np.inf
    forward_rows = scores.argmax(axis=1)
    backward_rows = scores.argmax(axis=0)
    first_rows = np.arange(len(forward_rows))
    best = scores[first_rows, forward_rows]
    keep = np.isfinite(best) & (np.clip(best, -1, 1) >= threshold) & (backward_rows[forward_rows] == first_rows)
    return {
        "leftRows": first_rows[keep].tolist(),
        "rightRows": forward_rows[keep].tolist(),
        "scores": np.clip(best[keep], -1, 1).tolist(),
    }


def reference_affine(first, second, radius):
    """Independent exhaustive three-point consensus on an evenly sampled subset."""
    selected = np.linspace(0, len(first) - 1, min(len(first), 22), dtype=int)
    design = np.column_stack((first, np.ones(len(first))))
    best_count = 0
    best = None
    for sample in itertools.combinations(selected, 3):
        indices = list(sample)
        try:
            model = np.linalg.solve(design[indices], second[indices])
        except np.linalg.LinAlgError:
            continue
        inliers = np.linalg.norm(design @ model - second, axis=1) <= radius
        if np.count_nonzero(inliers) > best_count:
            best_count = int(np.count_nonzero(inliers))
            best = model.T.ravel().tolist()
    return best, best_count


def sized_stages(channels):
    stem, downsample, residual, pyramid, deep, keypoint = channels
    return (
        ("skip1", 1, (1, residual), (1,)),
        ("block1", 0, (1, stem, downsample, downsample, residual), (3, 3, 3, 3)),
        ("block2", 0, (residual, residual, residual), (3, 3)),
        ("block3", 0, (residual, pyramid, pyramid, 64), (3, 3, 1)),
        ("block4", 0, (64, pyramid, pyramid, 64), (3, 3, 3)),
        ("block5", 0, (64, deep, deep, deep, 64), (3, 3, 3, 1)),
        ("block_fusion", 0, (64, pyramid, pyramid, 64), (3, 3, 1)),
        ("heatmap_head", 0, (64, pyramid, pyramid, 1), (1, 1, 1)),
        ("keypoint_head", 0, (64, keypoint, keypoint, keypoint, 65), (1, 1, 1, 1)),
    )


def hash_words(words):
    words = np.asarray(words).astype(np.uint32)
    words = (words ^ (words >> 16)) * np.uint32(0x7FEB352D)
    words = (words ^ (words >> 15)) * np.uint32(0x846CA68B)
    return words ^ (words >> 16)


def random_weights():
    weights = {}
    offset = 0
    for stage, start, widths, kernels in sized_stages(REDUCED_CHANNELS):
        for index, (inputs, outputs, kernel) in enumerate(zip(widths[:-1], widths[1:], kernels), start):
            count = inputs * outputs * kernel ** 2
            samples = (hash_words(np.arange(offset, offset + count + outputs)) & 65535) / 32768 - 1
            weight = (samples[:count] * (1.6 / math.sqrt(inputs * kernel ** 2))).astype(np.float32)
            bias = (samples[count:] * 0.2).astype(np.float32)
            weights[f"{stage}.{index}"] = (
                weight.astype(np.float64).reshape(outputs, inputs, kernel, kernel),
                bias.astype(np.float64),
            )
            offset += count + outputs
    return weights


def real_weights(folder):
    entries = json.loads((folder / "checkpoint-tensors.json").read_text())
    flattened = np.fromfile(folder / "checkpoint-flat.f32", dtype="<f4").astype(np.float64)

    def tensor(name):
        shape = entries[name]["shape"]
        start = entries[name]["flatOffset"]
        return flattened[start:start + math.prod(shape)].reshape(shape)

    weights = {}
    for stage, start, widths, kernels in sized_stages(CHECKPOINT_CHANNELS):
        for index, (inputs, outputs, size) in enumerate(zip(widths[:-1], widths[1:], kernels), start):
            name = f"{stage}.{index}"
            if name + ".weight" in entries:
                weights[name] = (tensor(name + ".weight"), tensor(name + ".bias"))
            else:
                weights[name] = (
                    tensor(name + ".layer.0.weight"),
                    np.zeros(outputs),
                    tensor(name + ".layer.1.running_mean"),
                    tensor(name + ".layer.1.running_var"),
                )
            if weights[name][0].shape != (outputs, inputs, size, size):
                raise ValueError(f"Unexpected checkpoint shape for {name}")
    return weights


def synthetic_image(width, height, channels, variant):
    rows, columns, band = np.indices((height, width, channels))
    return ((13 * columns + 7 * rows + (band + 1) * rows * columns + 7 * band ** 2 + variant * (
        7 * columns + 9 * rows ** 2 + 21
    )) % 257 / 256).astype(np.float32)


def textured_image(width, height, horizontal, vertical, warped=False):
    rows, columns = np.indices((height, width))
    x, y = columns - horizontal, rows - vertical
    fine = hash_words(x * 719 + y * 93251) & 255
    coarse = hash_words((x // 5) * 631 + (y // 5) * 56807 + 47) & 255
    signal = (fine + 3 * coarse + ((7 * x + 13 * y) & 127)) / 1152
    if warped:
        signal = np.where((x >= 0) & (x < width) & (y >= 0) & (y < height), signal, 0.5)
    return signal.astype(np.float32)[..., None]


def encode(values):
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode()


def features_payload(features, complete):
    payload = {name: np.asarray(features[name]).ravel().tolist() for name in ("coordinates", "scores", "validity")}
    payload["requiredCount"] = features["requiredCount"]
    if complete:
        payload["descriptors"] = encode(features["descriptors"])
    return payload


def sparse_stages(stages):
    result = {}
    for name, tensor in stages.items():
        indices = np.unique(np.linspace(0, tensor.size - 1, num=19, dtype=int))
        result[name] = {"indices": indices.tolist(), "values": tensor.ravel()[indices].tolist()}
    return result


def hand_checks():
    logits = np.zeros((1, 1, 65))
    logits[0, 0, 64] = np.log(2.0)
    image = np.array([[[4.0], [8.0]], [[12.0], [16.0]]])
    first = dict(descriptors=np.array([[1., 0.], [1., 0.], [0., 1.], [0., -1.]]), validity=np.ones(4, dtype=bool))
    second = dict(descriptors=np.array([[1., 0.], [0.6, 0.8]]), validity=np.ones(2, dtype=bool))
    return {
        "dustbinPixel": spatial_softmax(logits)[0, 0],
        "bilinearMiddle": bilinear(image, np.array([0.5, 0.5]))[0],
        "bilinearBorder": bilinear(image, np.array([-0.5, -0.5]))[0],
        "mutual": mutual_nearest(first, second, 0.8),
        "threshold": mutual_nearest(first, second, 0.81),
    }


def main(folder):
    directory = Path(__file__).parent / "fixtures"
    first_image = synthetic_image(37, 35, 3, 0)
    second_image = synthetic_image(32, 32, 1, 1)
    weights = random_weights()
    first_stages, second_stages = (forward(image, weights) for image in (first_image, second_image))
    threshold, maximum, cosine = 0.014, 12, 0.98
    first = sparse(first_stages, first_image.shape, threshold, maximum)
    second = sparse(second_stages, second_image.shape, threshold, maximum)
    synthetic = {
        "keypointCount": maximum,
        "detectionThreshold": threshold,
        "cosineThreshold": cosine,
        "stages": {name: {stage: encode(values) for stage, values in stages.items()}
                   for name, stages in (("first", first_stages), ("second", second_stages))},
        "first": features_payload(first, True),
        "second": features_payload(second, True),
        "matches": mutual_nearest(first, second, cosine),
        "handChecks": hand_checks(),
    }
    (directory / "synthetic.json").write_text(json.dumps(synthetic, separators=(",", ":")) + "\n")
    weights = real_weights(folder)
    width, height, horizontal, vertical = 96, 96, 8, -8
    first_image = textured_image(width, height, 0, 0)
    second_image = textured_image(width, height, horizontal, vertical, warped=True)
    first_stages, second_stages = (forward(image, weights) for image in (first_image, second_image))
    threshold, maximum, cosine, radius = 0.04, 96, 0.82, 1.5
    first = sparse(first_stages, first_image.shape, threshold, maximum)
    second = sparse(second_stages, second_image.shape, threshold, maximum)
    pairs = mutual_nearest(first, second, cosine)
    target = second["coordinates"][pairs["rightRows"]]
    source = first["coordinates"][pairs["leftRows"]]
    affine, inliers = reference_affine(source, target, radius)
    checkpoint = {
        "width": width, "height": height, "translation": [horizontal, vertical],
        "keypointCount": maximum, "detectionThreshold": threshold, "cosineThreshold": cosine,
        "inlierRadius": radius, "sha256": json.loads((folder / "sha256.json").read_text()),
        "stages": {"first": sparse_stages(first_stages), "second": sparse_stages(second_stages)},
        "first": features_payload(first, False), "second": features_payload(second, False),
        "matches": pairs, "affine": affine, "inlierCount": inliers,
    }
    (directory / "checkpoint.json").write_text(json.dumps(checkpoint, separators=(",", ":")) + "\n")
    print("Reduced:", synthetic["first"]["requiredCount"],
          synthetic["second"]["requiredCount"], len(synthetic["matches"]["leftRows"]))
    print("Checkpoint:", len(pairs["leftRows"]), "mutual matches,", inliers, "inliers,", affine)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
