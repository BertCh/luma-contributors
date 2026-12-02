# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Independent NumPy float64 Depth Anything V2 forward oracle and fixture generator."""

import base64
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys
import zipfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


SMALL = {
    "blockCount": 2, "embeddingWidth": 64, "headCount": 2, "positionGridSize": 3,
    "reassemblyChannels": [4, 6, 8, 10], "fusionChannels": 8, "headChannels": 6,
}
FULL = {
    "blockCount": 12, "embeddingWidth": 384, "headCount": 6, "positionGridSize": 37,
    "reassemblyChannels": [48, 96, 192, 384], "fusionChannels": 64, "headChannels": 32,
}
PATCH = 14
DPT = "depth_head.scratch"


def synthetic_image(width, height, distinct_last_patch=False):
    pixel = np.arange(width * height).reshape(height, width)
    row, column = np.divmod(pixel, width)
    channels = [(pixel * 13 + row * 29 + column * 7 + 53 * band + row * column * (band + 1)) % 251
                for band in range(3)]
    image = (np.stack(channels, axis=-1) / 250).astype(np.float32).astype(np.float64)
    if distinct_last_patch:
        image[-PATCH:, -PATCH:] = [1, 0, 1]
    return image


def model_weights(model, get_tensor):
    """Declare PyTorch layer layouts independently of the contributor's shard planner."""
    specs = {}
    width = model["embeddingWidth"]
    fusion = model["fusionChannels"]
    head = model["headChannels"]

    def linear(name, source, target):
        specs[name + ".weight"] = (target, source)
        specs[name + ".bias"] = (target,)

    def norm(name):
        specs[name + ".weight"] = (width,)
        specs[name + ".bias"] = (width,)

    def convolution(name, source, target, side, bias=True):
        specs[name + ".weight"] = (target, source, side, side)
        specs[name + ".bias"] = (target,)
        if not bias:
            zero_biases.add(name + ".bias")

    zero_biases = set()
    specs["pretrained.cls_token"] = (1, 1, width)
    specs["pretrained.mask_token"] = (1, width)
    specs["pretrained.pos_embed"] = (1, 1 + model["positionGridSize"] ** 2, width)
    convolution("pretrained.patch_embed.proj", 3, width, PATCH)
    for block in range(model["blockCount"]):
        name = f"pretrained.blocks.{block}"
        norm(name + ".norm1")
        norm(name + ".norm2")
        linear(name + ".attn.qkv", width, width * 3)
        linear(name + ".attn.proj", width, width)
        linear(name + ".mlp.fc1", width, width * 4)
        linear(name + ".mlp.fc2", width * 4, width)
        specs[name + ".ls1.gamma"] = (width,)
        specs[name + ".ls2.gamma"] = (width,)
    norm("pretrained.norm")
    for index, channels in enumerate(model["reassemblyChannels"]):
        convolution(f"depth_head.projects.{index}", width, channels, 1)
        if index != 2:
            convolution(f"depth_head.resize_layers.{index}", channels, channels, [4, 2, 0, 3][index])
        convolution(f"{DPT}.layer{index + 1}_rn", channels, fusion, 3, bias=False)
        refine = f"{DPT}.refinenet{index + 1}"
        convolution(refine + ".out_conv", fusion, fusion, 1)
        for unit in (1, 2):
            for layer in (1, 2):
                convolution(f"{refine}.resConfUnit{unit}.conv{layer}", fusion, fusion, 3)
    convolution(DPT + ".output_conv1", fusion, fusion // 2, 3)
    convolution(DPT + ".output_conv2.0", fusion // 2, head, 3)
    convolution(DPT + ".output_conv2.2", head, 1, 1)
    return {name: get_tensor(name, shape, name in zero_biases) for name, shape in sorted(specs.items())}


def tensor_samples(name, shape, zero):
    if zero:
        return np.zeros(shape)
    original_shape = shape
    patch_embedding = name == "pretrained.patch_embed.proj.weight"
    dense = name.startswith("pretrained.") and name.endswith(".weight") and len(shape) == 2
    if patch_embedding or dense:
        # Reproduce deterministic test uploads, then expose their original checkpoint ordering.
        shape = (math.prod(shape[1:]), shape[0])
    state = 2166136261
    for value in name.encode("ascii"):
        state = (16777619 * (state ^ value)) & 0xffffffff
    numbers = np.empty(math.prod(shape))
    for index in range(numbers.size):
        state = (1664525 * state + 1013904223) & 0xffffffff
        numbers[index] = (state >> 8) / (1 << 24) * 2 - 1
    if ".norm" in name and name.endswith(".weight"):
        numbers = 1 + 0.2 * numbers
    elif name.endswith(".gamma"):
        numbers = 0.8 + 0.2 * numbers
    elif name == DPT + ".output_conv2.2.bias":
        numbers = 0.2 * numbers + 0.5
    elif name.endswith(".weight") and len(shape) > 1:
        receptive_width = shape[0] if len(shape) == 2 else math.prod(shape[1:])
        numbers *= 1.35 / math.sqrt(receptive_width)
    else:
        numbers *= 0.2
    values = numbers.reshape(shape).astype(np.float32).astype(np.float64)
    return values.T.reshape(original_shape) if patch_embedding or dense else values


def interpolate_axis(values, dimension, count, scale):
    """Bicubic, half-pixel coordinates, independent separable interpolation."""
    coefficients = []
    length = values.shape[dimension]
    for destination in range(count):
        coordinate = (destination + 0.5) / scale - 0.5
        first = math.floor(coordinate) - 1
        indices = np.arange(first, first + 4)
        distance = np.abs(indices - coordinate)
        near = (1.25 * distance - 2.25) * distance ** 2 + 1
        far = ((-0.75 * distance + 3.75) * distance - 6) * distance + 3
        weights = np.where(distance <= 1, near, np.where(distance < 2, far, 0))
        endpoints = np.take(values, indices.clip(0, length - 1), axis=dimension)
        coefficients.append(np.tensordot(weights, np.moveaxis(endpoints, dimension, 0), axes=1))
    return np.stack(coefficients, axis=dimension)


def bicubic(values, shape, scales):
    return interpolate_axis(interpolate_axis(values, 1, shape[1], scales[1]), 0, shape[0], scales[0])


def bilinear(values, shape):
    height, width = shape
    first_y = np.linspace(0, values.shape[0] - 1, height)
    first_x = np.linspace(0, values.shape[1] - 1, width)
    horizontal = np.apply_along_axis(lambda row: np.interp(first_x, np.arange(row.size), row), 1, values)
    return np.apply_along_axis(lambda column: np.interp(first_y, np.arange(column.size), column), 0, horizontal)


def convolution(values, weights, bias, stride=1):
    kernel = weights.shape[-1]
    padding = kernel // 2
    padded = np.pad(values, ((padding, padding), (padding, padding), (0, 0)))
    windows = sliding_window_view(padded, (kernel, kernel), axis=(0, 1))[::stride, ::stride]
    return np.tensordot(windows, weights, axes=((2, 3, 4), (1, 2, 3))) + bias


def transpose_convolution(values, weights, bias):
    height, width, _ = values.shape
    channels, stride, _ = weights.shape[1:]
    blocks = np.einsum("yxi,ioab->yaxbo", values, weights)
    return blocks.reshape(height * stride, width * stride, channels) + bias


def layer_norm(values, gain, bias):
    centered = values - values.mean(axis=-1, keepdims=True)
    return centered / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-6) * gain + bias


def attention(projections, heads, key_count=None):
    tokens, triple_width = projections.shape
    width = triple_width // 3
    queries, keys, values = projections.reshape(tokens, 3, heads, width // heads).transpose(1, 2, 0, 3)
    keys, values = keys[:, :key_count, :], values[:, :key_count, :]
    scores = (queries / math.sqrt(width // heads)) @ keys.transpose(0, 2, 1)
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return ((scores / scores.sum(axis=-1, keepdims=True)) @ values).transpose(1, 0, 2).reshape(tokens, width)


def gelu(values):
    error = np.vectorize(math.erf, otypes=[np.float64])
    return values * 0.5 * (1 + error(values / math.sqrt(2)))


def forward(raw, model, weights, key_count=None):
    height, width, _ = raw.shape
    patch_height, patch_width = (max(1, math.floor(axis / PATCH + 0.5)) for axis in (height, width))
    fitted = (patch_height * PATCH, patch_width * PATCH)
    stages = {}

    def linear(source, name):
        weight = weights[name + ".weight"]
        return source @ weight.reshape(weight.shape[0], -1).T + weights[name + ".bias"]

    def norm(source, name):
        return layer_norm(source, weights[name + ".weight"], weights[name + ".bias"])

    def spatial(source, name, stride=1):
        return convolution(source, weights[name + ".weight"], weights[name + ".bias"], stride)

    def residual(source, name):
        first = spatial(np.maximum(source, 0), name + ".conv1")
        return source + spatial(np.maximum(first, 0), name + ".conv2")

    rgb = bicubic(raw, fitted, (fitted[0] / height, fitted[1] / width)) if fitted != (height, width) else raw
    normalized = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    patches = normalized.reshape(patch_height, PATCH, patch_width, PATCH, 3).transpose(0, 2, 4, 1, 3)
    embedded = linear(patches.reshape(patch_height * patch_width, -1), "pretrained.patch_embed.proj")
    stages["patch-embedding"] = embedded
    positional = weights["pretrained.pos_embed"][0]
    side = model["positionGridSize"]
    patch_positions = positional[1:].reshape(side, side, -1)
    patch_shape = (patch_height, patch_width)
    if patch_shape != (side, side):
        patch_positions = bicubic(patch_positions, patch_shape, ((patch_height + 0.1) / side, (patch_width + 0.1) / side))
    position_rows = np.concatenate((positional[:1], patch_positions.reshape(patch_height * patch_width, -1)))
    hidden = np.concatenate((weights["pretrained.cls_token"][0], embedded)) + position_rows
    stages["tokens"] = hidden
    taps = [math.ceil(index * model["blockCount"] / 4) - 1 for index in range(1, 5)]
    features = {}
    for index in range(model["blockCount"]):
        name = f"pretrained.blocks.{index}"
        values = attention(linear(norm(hidden, name + ".norm1"), name + ".attn.qkv"), model["headCount"], key_count)
        stages[f"block-{index}-attention"] = values
        hidden = hidden + linear(values, name + ".attn.proj") * weights[name + ".ls1.gamma"]
        hidden = hidden + linear(gelu(linear(norm(hidden, name + ".norm2"), name + ".mlp.fc1")), name + ".mlp.fc2") * weights[name + ".ls2.gamma"]
        stages[f"block-{index}"] = hidden
        if index in taps:
            feature = norm(hidden, "pretrained.norm")[1:]
            stages[f"features-{index}"] = feature
            features[index] = feature.reshape(patch_height, patch_width, -1)

    reassembled = []
    for level, tap in enumerate(taps):
        projected = spatial(features[tap], f"depth_head.projects.{level}")
        resize_name = f"depth_head.resize_layers.{level}"
        if level <= 1:
            projected = transpose_convolution(projected, weights[resize_name + ".weight"], weights[resize_name + ".bias"])
        elif level == 3:
            projected = spatial(projected, resize_name, 2)
        output = spatial(projected, f"{DPT}.layer{level + 1}_rn")
        reassembled.append(output)
        stages[f"reassemble-{level}"] = output

    path = reassembled[3]
    for level in reversed(range(4)):
        name = f"{DPT}.refinenet{level + 1}"
        if level < 3:
            path = path + residual(reassembled[level], name + ".resConfUnit1")
        path = residual(path, name + ".resConfUnit2")
        size = (path.shape[0] * 2, path.shape[1] * 2) if level == 0 else reassembled[level - 1].shape[:2]
        path = spatial(bilinear(path, size), name + ".out_conv")
        stages[f"fusion-{level}"] = path

    depth = spatial(path, DPT + ".output_conv1")
    depth = np.maximum(spatial(bilinear(depth, fitted), DPT + ".output_conv2.0"), 0)
    depth = np.maximum(spatial(depth, DPT + ".output_conv2.2"), 0)
    stages["model-depth"] = depth
    return bilinear(depth, (height, width))[:, :, 0], stages


def hand_checks():
    scalar = np.array([[[2.]], [[6.]]])
    scores = np.array([[0., 0., 2.], [0., 0., 6.]])
    return {
        "attention": attention(scores, 1).flatten().tolist(),
        "transpose": transpose_convolution(np.array([[[3.]]]), np.arange(1, 5).reshape(1, 1, 2, 2), np.array([2.])).flatten().tolist(),
        "bilinear": bilinear(scalar, (3, 1)).flatten().tolist(),
        "normalized": layer_norm(np.array([[1e9 + 1, 1e9 - 1]]), np.ones(2), np.zeros(2)).flatten().tolist(),
        "gelu": gelu(np.array([-1., 0., 1.])).tolist(),
        "stridePadding": convolution(scalar, np.ones((1, 1, 3, 3)), np.zeros(1), 2).flatten().tolist(),
    }


def encode(values):
    return base64.b64encode(values.astype("<f4").tobytes()).decode("ascii")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_checkpoint_weights(checkpoint):
    # Reuse only the inert opcode decoder. Interpret storage and tensor layout independently
    # of the converter, which emits transposed matrices and device-aligned offsets.
    extractor = runpy.run_path(str(Path(__file__).with_name("extract-depth-anything-small.py")))
    if sha256(checkpoint) != extractor["CHECKPOINT_SHA256"]:
        raise ValueError("The original checkpoint must match the pinned Small SHA-256")
    with zipfile.ZipFile(checkpoint) as archive:
        prefix = "depth_anything_v2_vits/"
        byteorder = prefix + "byteorder"
        if byteorder in archive.namelist() and archive.read(byteorder) != b"little":
            raise ValueError("The original checkpoint must contain little-endian storage")
        state = extractor["read_tensor_records"](archive.read(prefix + "data.pkl"))

        def get_tensor(name, shape, zero):
            if zero:
                return np.zeros(shape, dtype=np.float64)
            ((key, storage_length), offset, stored_shape, strides) = state[name]
            if stored_shape != shape or len(strides) != len(shape):
                raise ValueError(f"Wrong checkpoint tensor shape for {name}: {stored_shape}")
            storage = archive.read(prefix + "data/" + key)
            if len(storage) != 4 * storage_length:
                raise ValueError(f"Wrong checkpoint storage length for {name}")
            tensor = np.ndarray(shape, dtype="<f4", buffer=storage, offset=4 * offset,
                                strides=tuple(4 * stride for stride in strides))
            return tensor.astype(np.float64)

        return model_weights(FULL, get_tensor)


def generate_synthetic():
    fixtures = Path(__file__).with_name("fixtures")
    width, height = 39, 26
    depth, stages = forward(synthetic_image(width, height), SMALL, model_weights(SMALL, tensor_samples))
    write_json(fixtures / "synthetic-expected.json", {
        "width": width, "height": height, "model": SMALL,
        "stages": {key: encode(value) for key, value in stages.items()},
        "depth": encode(depth), "handChecks": hand_checks()
    })

    side = 112
    native = {**SMALL, "positionGridSize": 8}
    image = synthetic_image(side, side, distinct_last_patch=True)
    weights = model_weights(native, tensor_samples)
    depth, stages = forward(image, native, weights)
    _, truncated = forward(image, native, weights, key_count=64)
    effect = np.max(np.abs(stages["block-0-attention"] - truncated["block-0-attention"]))
    if effect < 0.01:
        raise ValueError("Native-grid fixture must distinguish the last attention key")
    names = ("tokens", "block-0-attention", "block-1-attention")
    write_json(fixtures / "native-grid-expected.json", {
        "width": side, "height": side, "positionGridSize": native["positionGridSize"],
        "stages": {name: encode(stages[name]) for name in names},
        "depth": encode(depth), "lastKeyEffect": float(effect)
    })


def generate_checkpoint(checkpoint, checkpoint_directory):
    fixtures = Path(__file__).with_name("fixtures")
    width, height = 27, 17
    image = synthetic_image(width, height)
    weights = read_checkpoint_weights(checkpoint)
    depth, _ = forward(image, FULL, weights)

    # The packed metadata below authenticates the GPU test input only. Expected depth was
    # already produced using the original ZIP. Verify that a square-matrix orientation error
    # confined to the packed side would produce a finite result far outside the GPU tolerance.
    layout = json.loads((checkpoint_directory / "depth-anything-small-layout.json").read_text())
    shards = [checkpoint_directory / f"depth-anything-small-{index}.f32" for index in range(len(layout["bufferLengths"]))]
    projection = "pretrained.blocks.0.attn.proj.weight"
    tensor = layout["tensors"][projection]
    offset, shape = tensor["offset"], tensor["shape"]
    packed = np.memmap(shards[tensor["buffer"]], dtype="<f4", mode="r",
                       offset=4 * offset, shape=tuple(shape))
    # A corrupted upload transposes K×N on the packed side. The oracle consumes N×K.
    np.testing.assert_array_equal(packed.T, weights[projection])
    mutated_upload = np.ascontiguousarray(packed.T)
    corrupted = mutated_upload.T.astype(np.float64)
    mutated, _ = forward(image, FULL, {**weights, projection: corrupted})
    error_ratio = np.max(np.abs(mutated - depth) / (4e-3 + 2e-3 * np.abs(depth)))
    if not np.isfinite(error_ratio) or error_ratio < 2:
        raise ValueError(f"Square projection mutation must fail parity comfortably: {error_ratio}")
    write_json(fixtures / "checkpoint-expected.json", {
        "width": width, "height": height, "sha256": [sha256(shard) for shard in shards],
        "bufferLengths": layout["bufferLengths"], "depth": encode(depth),
        "projectionMutation": projection, "mutationErrorRatio": float(error_ratio)
    })


if __name__ == "__main__":
    if len(sys.argv) == 1:
        generate_synthetic()
    elif len(sys.argv) == 3:
        generate_checkpoint(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        raise SystemExit("usage: monocular-depth-reference.py [ORIGINAL_CHECKPOINT SHARD_DIRECTORY]")
