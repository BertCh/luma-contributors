# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Independent NumPy float64 ViT oracles and pinned checkpoint extraction.

Run under python3 -I with NumPy installed. The optional checkpoint route uses the
depth stream's allowlisted pickletools metadata parser and raw little-endian ZIP storage.
"""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import runpy
import shutil
import tempfile
import zipfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


MEAN = np.array([0.485, 0.456, 0.406])
DEVIATION = np.array([0.229, 0.224, 0.225])
SYNTHETIC = {"patchSize": 2, "embeddingWidth": 16, "headCount": 2, "blockCount": 2}
CHECKPOINT = {
    "variant": "dinov2", "patchSize": 14, "embeddingWidth": 384, "headCount": 6,
    "blockCount": 12, "registerCount": 0, "positionGridSize": 37, "positionInterpolation": "legacy",
}
SHARD_BYTES = 32 * 1024 * 1024
CHECKPOINT_SPLIT = 8
CHECKPOINT_POINTER = "dino-depth-small-current.json"
CHECKPOINT_ORACLE = "checkpoint-expected.json"


def image_samples(width, height):
    row, column = np.indices((height, width))
    channel = np.arange(3)
    values = (17 * column[..., None] + 31 * row[..., None] + 47 * channel
              + (channel + 1) * row[..., None] * column[..., None]) % 251
    return (values / 250).astype(np.float32).astype(np.float64)


def tensor_shapes(model):
    """Declare source checkpoint layouts ([output, input] for affine weights)."""
    width = model["embeddingWidth"]
    patch = model["patchSize"]
    yield "cls_token", (1, 1, width)
    if model["registerCount"]:
        yield "register_tokens", (1, model["registerCount"], width)
    if model["variant"] == "dinov2":
        yield "pos_embed", (1, 1 + model["positionGridSize"] ** 2, width)
    yield "patch_embed.proj.weight", (width, 3, patch, patch)
    yield "patch_embed.proj.bias", (width,)
    for block in range(model["blockCount"]):
        name = f"blocks.{block}"
        yield name + ".norm1.weight", (width,)
        yield name + ".norm1.bias", (width,)
        yield name + ".attn.qkv.weight", (3 * width, width)
        yield name + ".attn.qkv.bias", (3 * width,)
        yield name + ".attn.proj.weight", (width, width)
        yield name + ".attn.proj.bias", (width,)
        yield name + ".ls1.gamma", (width,)
        yield name + ".norm2.weight", (width,)
        yield name + ".norm2.bias", (width,)
        yield name + ".mlp.fc1.weight", (4 * width, width)
        yield name + ".mlp.fc1.bias", (4 * width,)
        yield name + ".mlp.fc2.weight", (width, 4 * width)
        yield name + ".mlp.fc2.bias", (width,)
        yield name + ".ls2.gamma", (width,)
    yield "norm.weight", (width,)
    yield "norm.bias", (width,)


def random_tensor(name, shape):
    """Use fixed integer arithmetic reproducible in the TypeScript upload fixture."""
    state = 2166136261
    for character in name.encode("ascii"):
        state = ((state ^ character) * 16777619) & 0xffffffff
    floating = []
    for _ in range(math.prod(shape)):
        state = (1664525 * state + 1013904223) & 0xffffffff
        floating.append((state >> 8) / 8388608 - 1)
    values = np.array(floating)
    if name.endswith(".gamma") or name.endswith("norm.weight") or ".norm" in name and name.endswith(".weight"):
        values = 0.8 + 0.35 * values
    elif name.endswith(".weight") and len(shape) >= 2:
        values *= 0.9 / math.sqrt(math.prod(shape[1:]))
    else:
        values *= 0.32
    return values.reshape(shape).astype(np.float32).astype(np.float64)


def cubic_resize(values, output_shape, offset):
    """Build independent separable interpolation matrices in float64."""
    def coordinates(source_length, target_length):
        centers = (np.arange(target_length) + 0.5) * source_length / (target_length + offset) - 0.5
        first = np.floor(centers).astype(int)
        indices = first[:, None] + np.arange(-1, 3)
        distance = abs(indices - centers[:, None])
        near = 1 + distance ** 2 * (1.25 * distance - 2.25)
        far = -0.75 * distance ** 3 + 3.75 * distance ** 2 - 6 * distance + 3
        weights = np.where(distance <= 1, near, np.where(distance < 2, far, 0))
        matrix = np.zeros((target_length, source_length))
        np.add.at(matrix, (np.arange(target_length)[:, None], indices.clip(0, source_length - 1)), weights)
        return matrix

    rows = coordinates(values.shape[0], output_shape[0])
    columns = coordinates(values.shape[1], output_shape[1])
    return np.einsum("ry,cx,yxd->rcd", rows, columns, values)


def antialiased_position_grid(values, output_shape):
    """Build dense separable resize matrices, including scale-expanded filter support."""
    def coefficients(source_size, destination_size):
        scale = source_size / destination_size
        centres = (np.arange(destination_size, dtype=float) + 0.5) * scale - 0.5
        distance = np.abs(np.arange(source_size) - centres[:, None]) / max(scale, 1)
        # Keys cubic with a = -1/2. The matrix omits out-of-grid contributions.
        near = 1 + 1.5 * distance ** 3 - 2.5 * distance ** 2
        far = -0.5 * distance ** 3 + 2.5 * distance ** 2 - 4 * distance + 2
        weight = np.where(distance < 1, near, np.where(distance < 2, far, 0))
        return weight / weight.sum(axis=1, keepdims=True)

    row_weights = coefficients(values.shape[0], output_shape[0])
    column_weights = coefficients(values.shape[1], output_shape[1])
    return np.einsum("ri,cj,ijd->rcd", row_weights, column_weights, values)


def interpolate_pixels(values, patch_size):
    rows, columns, _ = values.shape
    horizontal = np.apply_along_axis(
        lambda series: np.interp((np.arange(columns * patch_size) + 0.5) / patch_size - 0.5,
                                 np.arange(columns), series), 1, values
    )
    return np.apply_along_axis(
        lambda series: np.interp((np.arange(rows * patch_size) + 0.5) / patch_size - 0.5,
                                 np.arange(rows), series), 0, horizontal
    )


def layer_norm(values, gain, shift, epsilon=1e-6):
    centered = values - values.mean(axis=-1, keepdims=True)
    return centered * gain / np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True) + epsilon) + shift


def rotary_phases(rows, columns, width):
    row, column = np.meshgrid((np.arange(rows) + 0.5) * 2 / rows - 1,
                              (np.arange(columns) + 0.5) * 2 / columns - 1, indexing="ij")
    frequencies = 100 ** (-np.arange(width // 4) / (width // 4))
    phase = 2 * math.pi * np.concatenate((row[..., None] * frequencies, column[..., None] * frequencies), axis=-1)
    return phase.reshape(rows * columns, width // 2)


def rotate(values, phase):
    """Complex multiplication pairs corresponding components in the two halves."""
    first, second = np.split(values, 2, axis=-1)
    product = (first + 1j * second) * np.exp(1j * phase)
    return np.concatenate((product.real, product.imag), axis=-1)


def attention(projections):
    query, key, value = np.moveaxis(projections, 1, 0)
    query = np.swapaxes(query, 0, 1)
    key = np.swapaxes(key, 0, 1)
    value = np.swapaxes(value, 0, 1)
    scores = query @ np.swapaxes(key, -1, -2) / math.sqrt(query.shape[-1])
    probability = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probability /= probability.sum(axis=-1, keepdims=True)
    return np.swapaxes(probability @ value, 0, 1).reshape(query.shape[1], -1)


def gelu(values):
    erfc = np.vectorize(math.erfc, otypes=[float])
    return 0.5 * values * erfc(-values / math.sqrt(2))


def forward(model, image, weights, publish_pixels):
    patch = model["patchSize"]
    width = model["embeddingWidth"]
    heads = model["headCount"]
    head_width = width // heads
    registers = model["registerCount"]
    prefix = registers + 1
    rotary = model["variant"] == "dinov3"
    height, columns, _ = image.shape
    patch_grid = height // patch, columns // patch

    def linear(values, layer):
        return values @ weights[layer + ".weight"].T + weights[layer + ".bias"]

    def norm(values, layer):
        return layer_norm(values, weights[layer + ".weight"], weights[layer + ".bias"],
                          epsilon=1e-5 if rotary else 1e-6)

    image = (image - MEAN) / DEVIATION
    patches = sliding_window_view(image, (patch, patch), axis=(0, 1))[::patch, ::patch]
    projected = np.tensordot(patches, weights["patch_embed.proj.weight"],
                             axes=((2, 3, 4), (1, 2, 3))) + weights["patch_embed.proj.bias"]
    projected = projected.reshape(-1, width)
    stages = {"patch-input": patches, "patch-embedding": projected}
    class_token = weights["cls_token"].reshape(1, width)
    if rotary:
        phases = rotary_phases(*patch_grid, head_width)
        stages["rotary-table"] = np.stack([np.cos(phases), np.sin(phases)], axis=-1)
    else:
        position = weights["pos_embed"].reshape(-1, width)
        side = model["positionGridSize"]
        grid = position[1:].reshape(side, side, width)
        if patch_grid != (side, side):
            if model["positionInterpolation"] == "antialiased":
                grid = antialiased_position_grid(grid, patch_grid)
            else:
                offset = 0.1 if model["positionInterpolation"] == "legacy" else 0
                grid = cubic_resize(grid, patch_grid, offset)
        class_token = class_token + position[:1]
        projected = projected + grid.reshape(-1, width)
    register_values = weights.get("register_tokens", np.empty((0, width))).reshape(-1, width)
    hidden = np.concatenate((class_token, register_values, projected))
    stages["tokens"] = hidden

    for block in range(model["blockCount"]):
        layer = f"blocks.{block}"
        stage = f"block-{block}"
        normalized = norm(hidden, layer + ".norm1")
        qkv_layer = layer + ".attn.qkv"
        projections = normalized @ weights[qkv_layer + ".weight"].T
        bias = weights[qkv_layer + ".bias"].reshape(3, width).copy()
        if rotary:
            bias[1] = 0
        projections = (projections + bias.flatten()).reshape(-1, 3, heads, head_width)
        if rotary:
            projections[prefix:, :2] = rotate(projections[prefix:, :2], phases[:, None, None, :])
        attended = attention(projections)
        hidden = hidden + weights[layer + ".ls1.gamma"] * linear(attended, layer + ".attn.proj")
        second_norm = norm(hidden, layer + ".norm2")
        activated = gelu(linear(second_norm, layer + ".mlp.fc1"))
        stages.update({
            stage + "-norm1": normalized,
            stage + "-projections": projections,
            stage + "-attention": attended,
            stage + "-attention-residual": hidden,
            stage + "-norm2": second_norm,
            stage + "-gelu": activated,
        })
        hidden = hidden + weights[layer + ".ls2.gamma"] * linear(activated, layer + ".mlp.fc2")
        stages[stage] = hidden

    features = norm(hidden[prefix:], "norm").reshape(*patch_grid, width)
    stages["patch-features"] = features
    return stages, features, interpolate_pixels(features, patch) if publish_pixels else None


def encode(values):
    return base64.b64encode(np.asarray(values, dtype="<f8").tobytes()).decode("ascii")


def hand_checks():
    patches = np.array([[[1.0], [5.0]]])
    projections = np.array(
        [[0, 0, 0, 0, 2, 4], [0, 0, 0, 0, 6, 8]], dtype=float
    ).reshape(2, 3, 1, 2)
    common = np.array([
        [2, 2, 0, 0, 2**25, 0, 0, 0, 0, 0, 0, 0],
        [2, 2, 0, 0, 2**25, 1, 0, 0, 1, 0, 0, 0],
    ], dtype=float).reshape(2, 3, 1, 4)
    return {
        "attentionCommonKey": float(attention(common)[0, 0]),
        "geluTailScaled": float(gelu(np.array([-9.]))[0] * 1e18),
        "interpolation": interpolate_pixels(patches, 2).flatten().tolist(),
        "normalization": layer_norm(np.array([[3.0, 1.0]]), 1, 0).flatten().tolist(),
        "rotation": rotate(np.array([[1., 2., 3., 4.]]), np.array([[math.pi / 2, 0]])).flatten().tolist(),
        "attention": attention(projections).flatten().tolist(),
        "gelu": gelu(np.array([-1., 0., 1.])).tolist(),
    }


def synthetic_fixture():
    shapes = [
        ("rotary", 6, 4, {**SYNTHETIC, "variant": "dinov3", "registerCount": 2}),
        ("learned", 6, 4, {**SYNTHETIC, "variant": "dinov2", "registerCount": 1,
                           "positionGridSize": 3, "positionInterpolation": "legacy"}),
        ("native", 4, 4, {**SYNTHETIC, "variant": "dinov2", "registerCount": 0,
                           "positionGridSize": 2, "positionInterpolation": "bicubic"}),
        ("singleRow", 6, 2, {**SYNTHETIC, "variant": "dinov2", "registerCount": 0,
                              "positionGridSize": 2, "positionInterpolation": "bicubic"}),
    ]
    result = {}
    for name, width, height, model in shapes:
        weights = {key: random_tensor(key, shape) for key, shape in tensor_shapes(model)}
        stages, patches, pixels = forward(model, image_samples(width, height), weights, True)
        if name in {"native", "singleRow"}:
            stages = {key: stages[key] for key in ("tokens", "patch-features")}
        result[name] = {"width": width, "height": height, "model": model,
                        "stages": {stage: encode(values) for stage, values in stages.items()},
                        "patches": encode(patches), "pixels": encode(pixels)}

    model = {"variant": "dinov2", "patchSize": 14, "embeddingWidth": 4, "headCount": 1,
             "blockCount": 1, "registerCount": 4, "positionGridSize": 37,
             "positionInterpolation": "antialiased"}
    weights = {name: np.zeros(shape) for name, shape in tensor_shapes(model)}
    position = weights["pos_embed"][0]
    position[0, 1] = 2
    position[1 + 1 * 37 + 2, 0] = 1
    weights["register_tokens"][0, :, 2] = np.arange(1, 5)
    stages, _, _ = forward(model, image_samples(224, 224), weights, False)
    impulse = position[1:].reshape(37, 37, 4)
    antialiased = stages["tokens"][5:, 0].reshape(16, 16)
    ordinary = cubic_resize(impulse, (16, 16), 0)[:, :, 0]
    result["registerImpulse"] = {
        "width": 224, "height": 224, "model": model,
        "tokens": encode(stages["tokens"]),
        "ordinaryDifference": float(np.max(np.abs(antialiased - ordinary))),
    }

    model = {"variant": "dinov2", "patchSize": 2, "embeddingWidth": 4, "headCount": 1,
             "blockCount": 1, "registerCount": 0, "positionGridSize": 8,
             "positionInterpolation": "legacy"}
    weights = {name: np.zeros(shape) for name, shape in tensor_shapes(model)}
    weights["pos_embed"][0, -1] = [3, -1, -1, -1]
    weights["blocks.0.norm1.weight"].fill(1)
    weights["blocks.0.attn.qkv.weight"][8, 0] = 65
    weights["blocks.0.attn.proj.weight"] = np.eye(4)
    weights["blocks.0.ls1.gamma"].fill(1)
    weights["norm.weight"].fill(1)
    stages, patches, _ = forward(model, image_samples(16, 16), weights, False)
    result["lastKey"] = {
        "width": 16, "height": 16, "model": model,
        "attentionFirstPatch": stages["block-0-attention"][1].tolist(),
        "patches": encode(patches),
    }
    return {"handChecks": hand_checks(), **result}


def read_checkpoint(checkpoint):
    decoder_file = Path(__file__).resolve().parents[1] / "monocular-depth" / "extract-depth-anything-small.py"
    decoder = runpy.run_path(str(decoder_file))
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != decoder["CHECKPOINT_SHA256"]:
            raise ValueError("Expected the pinned Depth Anything V2 Small checkpoint SHA-256")

    weights = {}
    packed_tensors = {}
    prefix = "depth_anything_v2_vits/"
    with zipfile.ZipFile(checkpoint) as archive:
        if prefix + "byteorder" in archive.namelist() and archive.read(prefix + "byteorder") != b"little":
            raise ValueError("Expected little-endian checkpoint storage")
        records = decoder["read_tensor_records"](archive.read(prefix + "data.pkl"))
        if len(records) != decoder["CHECKPOINT_TENSORS"]:
            raise ValueError("Unexpected checkpoint tensor count")
        for name, expected in tensor_shapes(CHECKPOINT):
            archive_name = "pretrained." + name
            record = records[archive_name]
            (storage_key, storage_length), offset, shape, strides = record
            if shape != expected or len(shape) != len(strides) or offset < 0 or min(strides) < 0:
                raise ValueError(f"Invalid extent, shape or strides for {archive_name}")
            last = offset + sum((axis - 1) * stride for axis, stride in zip(shape, strides, strict=True))
            member = archive.getinfo(prefix + "data/" + storage_key)
            if last >= storage_length or member.file_size != 4 * storage_length:
                raise ValueError(f"Storage range exceeded by {archive_name}")
            raw = archive.read(member)
            original = np.ndarray(shape, dtype="<f4", buffer=raw, offset=4 * offset,
                                  strides=tuple(4 * stride for stride in strides))
            weights[name] = original.astype(np.float64)

            # Pack with the depth stream's independent tensor writer and keep the raw-layout
            # NumPy reads above as the oracle for GPU layout and transpose errors.
            packed_shape, payload = decoder["tensor_bytes"](archive, prefix, archive_name, record)
            if name in {"cls_token", "pos_embed"}:
                packed_shape = packed_shape[1:]
            packed_tensors[name] = packed_shape, payload

    return weights, packed_tensors


def stage_checkpoint_segment(destination, packed_tensors, stem, first, count):
    model = {**CHECKPOINT, "blockCount": count}
    layout = {}
    shards = [bytearray()]
    for name, _ in tensor_shapes(model):
        source_name = name
        if name.startswith("blocks."):
            _, index, tensor = name.split(".", maxsplit=2)
            source_name = f"blocks.{first + int(index)}.{tensor}"
        packed_shape, payload = packed_tensors[source_name]
        if len(payload) > SHARD_BYTES:
            raise ValueError(f"{source_name} exceeds the configured shard size")
        padding = -len(shards[-1]) % 256
        if len(shards[-1]) + padding + len(payload) > SHARD_BYTES:
            shards.append(bytearray())
            padding = 0
        shards[-1].extend(bytes(padding))
        layout[name] = {"buffer": len(shards) - 1, "offset": len(shards[-1]) // 4,
                        "shape": list(packed_shape)}
        shards[-1].extend(payload)
    lengths = [len(shard) // 4 for shard in shards]
    digests = []
    for index, shard in enumerate(shards):
        path = destination / f"{stem}-{index}.f32"
        digest = hashlib.sha256(shard).hexdigest()
        path.write_bytes(shard)
        with path.open("rb") as stream:
            if path.stat().st_size != len(shard) or hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise OSError(f"Checkpoint shard failed verification: {path.name}")
        digests.append(digest)
    write_json(destination / f"{stem}-layout.json", {
        "maximumBufferBytes": SHARD_BYTES, "bufferLengths": lengths, "tensors": layout,
    })
    return {"stem": stem, "firstBlock": first, "blockCount": count, "bufferLengths": lengths,
            "sha256": digests}


def checkpoint_fixture(checkpoint, destination):
    weights, packed_tensors = read_checkpoint(checkpoint)
    width, height = 28, 42
    stages, features, _ = forward(CHECKPOINT, image_samples(width, height), weights, False)
    destination.mkdir(parents=True, exist_ok=True)
    generation = Path(tempfile.mkdtemp(prefix="dino-depth-small-", dir=destination))
    staged_pointer = generation / CHECKPOINT_POINTER
    try:
        leading = stage_checkpoint_segment(generation, packed_tensors, "dino-depth-small",
                                           0, CHECKPOINT_SPLIT)
        trailing = stage_checkpoint_segment(generation, packed_tensors, "dino-depth-small-tail",
                                            CHECKPOINT_SPLIT, CHECKPOINT["blockCount"] - CHECKPOINT_SPLIT)
        fixture = {"width": width, "height": height, "model": CHECKPOINT,
                   "segments": [leading, trailing],
                   "splitTokens": encode(stages[f"block-{CHECKPOINT_SPLIT - 1}"]),
                   "patches": encode(features)}
        write_json(generation / CHECKPOINT_ORACLE, fixture)
        write_json(staged_pointer, {"generation": generation.name})
    except BaseException:
        shutil.rmtree(generation, ignore_errors=True)
        raise
    # Keep published generations available to readers that resolved the previous pointer.
    staged_pointer.replace(destination / CHECKPOINT_POINTER)
    return fixture


def write_json(destination, contents):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--extracted", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.synthetic:
        write_json(args.synthetic, synthetic_fixture())
    if args.checkpoint:
        if not args.extracted or not args.fixture:
            parser.error("--checkpoint needs --extracted and --fixture")
        fixture = checkpoint_fixture(args.checkpoint, args.extracted)
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        # The checked-in oracle is a separate export of the published generation's metadata.
        with tempfile.TemporaryDirectory(dir=args.fixture.parent) as directory:
            staged_fixture = Path(directory) / CHECKPOINT_ORACLE
            write_json(staged_fixture, fixture)
            staged_fixture.replace(args.fixture)
