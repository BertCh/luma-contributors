# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Independent float64 Nano forward pass and small fixture generator.

Run with python3 -I. NumPy is the only non-standard-library dependency.
"""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


WIDTH = 144
HEADS = 4
FEED_FORWARD_WIDTH = 384
OUTPUT_WIDTH = 128
BIN_LIMIT = 256
WEIGHT_SEED = 0x3134759
STATS = (
    (
        (1633.0042, 1341.1090, 1539.5536, 3054.8269, 3117.4658,
         2004.1648, 2694.7275, 2945.1504, 2266.6079, 1657.3094),
        (1999.4603, 2014.7549, 1929.2201, 1754.2493, 1649.9807,
         1936.8988, 1748.6041, 1708.6991, 1207.5250, 1108.6046),
    ),
    ((5909.3921, 3405.0322), (1507.1750, 1531.2615)),
    ((5816.1382, 3277.7576), (1554.6475, 1546.4733)),
)


def padded_indices(indices: np.ndarray) -> np.ndarray:
    length = indices.size
    if length == 0:
        return indices
    capacity = next((edge for edge in range(8, BIN_LIMIT + 1, 8) if edge >= length), BIN_LIMIT)
    if capacity <= length:
        return indices[np.linspace(0, length - 1, capacity, dtype=np.int64)]
    extra = capacity - length
    if extra <= length:
        appended = [group[len(group) // 2] for group in np.array_split(indices, extra)]
        return np.r_[indices, appended]
    return np.resize(indices, capacity)


def pack_sequence(rows, valid, sensor, standardize):
    kept = rows[padded_indices(np.flatnonzero(valid))].astype(np.float64)
    if standardize:
        mean, deviation = np.array(STATS[sensor], dtype=np.float32).astype(np.float64)
        kept[:, :-1] = (kept[:, :-1] - mean) / deviation
    return kept


def preprocess(optical, optical_mask, ascending, descending, standardize=True):
    optical_tokens = pack_sequence(optical, optical_mask, 0, standardize)
    radar = np.concatenate((ascending, descending))
    radar_valid = np.any(radar[:, :2] != 0.0, axis=1)
    # Normalize each original orbit before gathering the common padded sequence.
    radar = radar.astype(np.float64)
    if standardize:
        for sensor, rows in ((1, radar[:len(ascending)]), (2, radar[len(ascending):])):
            mean, deviation = np.array(STATS[sensor], dtype=np.float32).astype(np.float64)
            rows[:, :2] = (rows[:, :2] - mean) / deviation
    radar_tokens = radar[padded_indices(np.flatnonzero(radar_valid))]
    observed = len(optical_tokens) + len(radar_tokens) > 0
    if len(optical_tokens) == 0:
        optical_tokens = np.zeros((1, 11))
    if len(radar_tokens) == 0:
        radar_tokens = np.zeros((1, 3))
    return optical_tokens, radar_tokens, observed


def softmax(values, axis=-1):
    shifted = np.exp(values - values.max(axis=axis, keepdims=True))
    return shifted / shifted.sum(axis=axis, keepdims=True)


def layer_norm(values):
    centered = values - np.mean(values, axis=-1, keepdims=True)
    return centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + 1e-5)


def pixel_embedding(optical, radar, weights, qk_norm):
    def linear(values, name):
        return values @ weights[name + ".weight"] + weights[name + ".bias"]

    def affine_norm(values, name):
        return layer_norm(values) * weights[name + ".weight"] + weights[name + ".bias"]

    def backbone(tokens, name):
        frequencies = 10000.0 ** (-np.arange(0, WIDTH, 2) / WIDTH)
        phase = tokens[:, -1, np.newaxis] * frequencies
        position = np.stack((np.sin(phase), np.cos(phase)), axis=-1).reshape(-1, WIDTH)
        bands = linear(tokens[:, :-1], name + ".embedFirst")
        hidden = linear(np.maximum(0.0, bands), name + ".embedSecond") + position
        for layer in range(2):
            prefix = f"{name}.layer{layer}"
            projections = linear(hidden, prefix + ".queryKeyValue")
            queries, keys, values = (
                part.reshape(-1, HEADS, WIDTH // HEADS).transpose(1, 0, 2)
                for part in np.split(projections, 3, axis=-1)
            )
            if qk_norm:
                epsilon = np.finfo(np.float32).eps
                queries = queries / np.sqrt(np.mean(queries**2, axis=-1, keepdims=True) + epsilon)
                keys = keys / np.sqrt(np.mean(keys**2, axis=-1, keepdims=True) + epsilon)
                queries *= weights[prefix + ".queryNorm"]
                keys *= weights[prefix + ".keyNorm"]
            scores = (queries @ keys.transpose(0, 2, 1)) / np.sqrt(WIDTH // HEADS)
            context = (softmax(scores) @ values).transpose(1, 0, 2).reshape(-1, WIDTH)
            hidden = affine_norm(
                hidden + linear(context, prefix + ".attentionOutput"), prefix + ".attentionNorm"
            )
            feed_forward = np.maximum(0.0, linear(hidden, prefix + ".expand"))
            hidden = affine_norm(
                hidden + linear(feed_forward, prefix + ".contract"), prefix + ".feedForwardNorm"
            )
        if len(hidden) == 1:
            return hidden[0]
        pooling = softmax(linear(hidden, name + ".pool"), axis=0)
        return np.sum(pooling * hidden, axis=0)

    combined = np.r_[backbone(optical, "s2"), backbone(radar, "s1")]
    fused = np.maximum(0.0, affine_norm(linear(combined, "fusion.expand"), "fusion.norm"))
    return layer_norm(linear(fused, "fusion.project"))


def checkpoint_pixel_embedding(optical, radar, state, qk_norm):
    """Evaluate named checkpoint tensors using the original [output, input] convention."""
    def project(values, name):
        return values @ state[name + ".weight"].T + state[name + ".bias"]

    def normalize(values, name):
        return layer_norm(values) * state[name + ".weight"] + state[name + ".bias"]

    pooled = []
    for tokens, backbone in ((optical, "s2_backbone"), (radar, "s1_backbone")):
        frequencies = np.exp(-np.arange(0, WIDTH, 2) * np.log(10000.0) / WIDTH)
        angles = np.outer(tokens[:, -1], frequencies)
        positions = np.empty((len(tokens), WIDTH), dtype=np.float64)
        positions[:, ::2], positions[:, 1::2] = np.sin(angles), np.cos(angles)
        initial = project(tokens[:, :-1], backbone + ".embedding.0").clip(min=0.0)
        hidden = project(initial, backbone + ".embedding.2") + positions
        for layer in range(2):
            encoder = backbone + ".transformer_encoder."
            if qk_norm:
                name = encoder + str(layer)
                query, key, value = (project(hidden, name + suffix)
                                     for suffix in (".q_proj", ".k_proj", ".v_proj"))
                attention_output = name + ".out_proj"
            else:
                name = encoder + f"layers.{layer}"
                attention = name + ".self_attn"
                projection = hidden @ state[attention + ".in_proj_weight"].T
                query, key, value = np.split(projection + state[attention + ".in_proj_bias"], 3, axis=1)
                attention_output = attention + ".out_proj"
            context = []
            for query_head, key_head, value_head in zip(*(np.split(item, HEADS, axis=1)
                                                         for item in (query, key, value))):
                if qk_norm:
                    epsilon = np.finfo(np.float32).eps
                    query_head = query_head * state[name + ".q_norm.weight"] / np.sqrt(
                        np.mean(query_head * query_head, axis=1, keepdims=True) + epsilon
                    )
                    key_head = key_head * state[name + ".k_norm.weight"] / np.sqrt(
                        np.mean(key_head * key_head, axis=1, keepdims=True) + epsilon
                    )
                scores = query_head @ key_head.T / np.sqrt(WIDTH // HEADS)
                context.append(softmax(scores) @ value_head)
            after_attention = normalize(
                hidden + project(np.concatenate(context, axis=1), attention_output), name + ".norm1"
            )
            expanded = project(after_attention, name + ".linear1").clip(min=0.0)
            hidden = normalize(after_attention + project(expanded, name + ".linear2"), name + ".norm2")
        if len(hidden) == 1:
            pooled.append(hidden[0])
        else:
            scores = project(hidden, backbone + ".attn_pool.query")[:, 0]
            pooled.append(softmax(scores) @ hidden)
    hidden = project(np.concatenate(pooled), "dim_reducer.0")
    activated = normalize(hidden, "dim_reducer.1").clip(min=0.0)
    return layer_norm(project(activated, "dim_reducer.4"))


def synthetic_weights(qk_norm):
    """Generate dense Nano-shaped weights from a small stable seed."""
    tensors = {}

    def store(name, shape, role):
        offset = sum(values.size for values in tensors.values())
        counters = np.arange(offset, offset + int(np.prod(shape)), dtype=np.uint32)
        counters += np.uint32(WEIGHT_SEED)
        counters = (counters ^ (counters >> 16)) * np.uint32(0x7FEB352D)
        counters = (counters ^ (counters >> 15)) * np.uint32(0x846CA68B)
        counters ^= counters >> 16
        noise = (counters & 0xFFFF).astype(np.int32) - 0x8000
        noise = noise / 32768.0
        if role == "gain":
            values = 1.0 + 0.15 * noise
        elif len(shape) == 2:
            values = (0.7 / np.sqrt(shape[0])) * noise
        else:
            values = 0.08 * noise
        tensors[name] = values.reshape(shape).astype(np.float32).astype(np.float64)

    def linear(name, rows, columns):
        store(name + ".weight", (rows, columns), "matrix")
        store(name + ".bias", (columns,), "bias")

    def norm(name, size):
        store(name + ".weight", (size,), "gain")
        store(name + ".bias", (size,), "bias")

    for sensor, band_count in (("s2", 10), ("s1", 2)):
        linear(sensor + ".embedFirst", band_count, WIDTH)
        linear(sensor + ".embedSecond", WIDTH, WIDTH)
        for layer in range(2):
            name = f"{sensor}.layer{layer}"
            linear(name + ".queryKeyValue", WIDTH, 3 * WIDTH)
            if qk_norm:
                store(name + ".queryNorm", (WIDTH // HEADS,), "gain")
                store(name + ".keyNorm", (WIDTH // HEADS,), "gain")
            linear(name + ".attentionOutput", WIDTH, WIDTH)
            linear(name + ".expand", WIDTH, FEED_FORWARD_WIDTH)
            linear(name + ".contract", FEED_FORWARD_WIDTH, WIDTH)
            norm(name + ".attentionNorm", WIDTH)
            norm(name + ".feedForwardNorm", WIDTH)
        linear(sensor + ".pool", WIDTH, 1)
    linear("fusion.expand", 2 * WIDTH, 4 * WIDTH)
    norm("fusion.norm", 4 * WIDTH)
    linear("fusion.project", 4 * WIDTH, OUTPUT_WIDTH)
    return tensors


def make_short_inputs():
    pixels = 4
    time = np.arange(9)
    optical = np.empty((pixels, 9, 11), dtype=np.float32)
    for pixel in range(pixels):
        for band in range(10):
            optical[pixel, :, band] = 700 + (
                time**2 * 79 + band**2 * 313 + time * band * 47 + pixel * 863
            ) % 8100
        optical[pixel, :, 10] = 4 + 39 * time + pixel * 7
    optical[2, 0, :10] = 0.0  # Zero optical bands still participate under a nonzero mask.
    mask = np.array(
        [[0, 1, 2, 0, 1, 0, 1, 0, 1], [0] * 9, [1] * 9, [0] * 9],
        dtype=np.uint32,
    )
    ascending = np.zeros((pixels, 3, 3), np.float32)
    descending = np.zeros((pixels, 2, 3), np.float32)
    ascending[0] = [[5800, 3200, 13], [0, 0, 15], [7400, 1800, 173]]
    descending[0] = [[0, 4400, 109], [0, 0, 221]]
    descending[1, 1] = [4900, 800, 358]
    # Raw values under a clear optical mask use independent per-pixel dates.
    return optical, mask, ascending, descending


def make_long_inputs():
    time = np.arange(295)
    bands = np.arange(10)
    optical = np.zeros((1, 295, 11), np.float32)
    optical[0, :, :10] = ((time[:, None] * 11 + bands * 19) % 125 - 62) / 32
    # 256-bin linspace keeps 97 and 195, but not the nominal integer positions 98 and 196.
    optical[0, [97, 195], :10] = 67.0 + bands * 6.0
    optical[0, [98, 196], :10] = -90.0 - bands * 9.0
    optical[0, :, 10] = 1 + (time * 13) % 365
    empty_radar = np.empty((1, 0, 3), dtype=np.float32)
    return optical, np.ones((1, 295), np.uint32), empty_radar, empty_radar


def quantize(embedding):
    scale = np.float32(max(np.max(np.abs(embedding)), np.float32(1e-12)) / np.float32(127))
    codes = np.rint(embedding / scale).clip(-127, 127).astype(np.int8)
    return codes.view(np.uint8).view("<u4").tolist(), float(scale)


def expected_outputs(inputs, embed, standardize):
    vectors, validity, words, scales = [], [], [], []
    for pixel_inputs in zip(*inputs):
        optical, radar, observed = preprocess(*pixel_inputs, standardize)
        result = embed(optical, radar).astype(np.float32) if observed else None
        usable = result is not None and bool(np.isfinite(result).all())
        validity.append(int(usable))
        if usable:
            code, scale = quantize(result)
            vectors.extend(result.tolist())
            words.extend(code)
            scales.append(scale)
        else:
            vectors.extend([None] * OUTPUT_WIDTH)
            words.extend([0x80808080] * (OUTPUT_WIDTH // 4))
            scales.append(0.0)
    return dict(vectors=vectors, validity=validity, invalidCount=validity.count(0), words=words, scales=scales)


def make_edge_fixture():
    optical = np.full((4, 2, 11), 1500.0, dtype=np.float32)
    optical[:, :, -1] = [29, 176]
    optical[1:3, 0, 3] = np.nan
    mask = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], np.uint32)
    empty_radar = np.empty((4, 0, 3), dtype=np.float32)
    weights = {name: np.zeros_like(array) for name, array in synthetic_weights(False).items()}
    bias = 1_048_579
    weights["fusion.project.bias"].fill(bias)
    output = expected_outputs(
        (optical, mask, empty_radar, empty_radar),
        lambda optical, radar: pixel_embedding(optical, radar, weights, False), True
    )
    assert output["validity"] == [1, 0, 1, 0] and output["invalidCount"] == 2
    assert output["vectors"] == ([0.0] * OUTPUT_WIDTH + [None] * OUTPUT_WIDTH) * 2
    assert output["words"] == ([0] * (OUTPUT_WIDTH // 4) + [0x80808080] * (OUTPUT_WIDTH // 4)) * 2
    return {
        "pixelCount": 4, "opticalCount": 2, "bias": bias,
        "optical": [float(value) if np.isfinite(value) else None for value in optical.ravel()],
        "mask": mask.ravel().tolist(), "output": output,
    }


def compare_checkpoint_mapping(short_inputs, raw, packed, qk_norm):
    """Compare before rounding so the mapping check detects differences below float32 precision."""
    for pixel_inputs in zip(*short_inputs):
        optical, radar, observed = preprocess(*pixel_inputs)
        if observed:
            np.testing.assert_allclose(
                pixel_embedding(optical, radar, packed, qk_norm),
                checkpoint_pixel_embedding(optical, radar, raw, qk_norm),
                atol=3e-12, rtol=2e-12,
            )


def check_reference(short_inputs):
    # Unequal group sizes choose the upper median of even groups.
    assert padded_indices(np.array([1, 2, 4, 6, 8])).tolist() == [1, 2, 4, 6, 8, 2, 6, 8]
    assert padded_indices(np.array([2, 7])).tolist() == [2, 7, 2, 7, 2, 7, 2, 7]
    assert padded_indices(np.arange(9)).tolist() == [*range(9), 1, 3, 4, 5, 6, 7, 8]
    assert padded_indices(np.arange(295))[[0, 85, 170, 255]].tolist() == [0, 97, 195, 294]
    np.testing.assert_allclose(layer_norm(np.array([1.0, 3.0])), [-1, 1] / np.sqrt(1 + 1e-5))
    np.testing.assert_allclose(softmax(np.array([1000.0, 1000.0 + np.log(3)])), [0.25, 0.75])
    optical, radar, observed = preprocess(*(part[0] for part in short_inputs))
    assert observed and optical[:, -1].tolist() == [43, 82, 160, 238, 316, 82, 238, 316]
    assert radar[:, -1].tolist() == [13, 173, 109, 13, 173, 109, 13, 173]
    assert radar[2, 0] < -3.7  # A single zero channel does not make a radar frame missing.
    codes, scale = quantize(np.r_[127.0, 1.5, 2.5, -1.5, np.zeros(124)].astype(np.float32))
    assert scale == 1.0 and codes[0] == 0xFE02027F


def write_fixture(name, values):
    directory = Path(__file__).resolve().parent
    fixture = {
        "SPDX-License-Identifier": "MIT",
        "SPDX-FileCopyrightText": "Copyright (c) vis.gl contributors",
        **values,
    }
    (directory / name).write_text(json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--layout", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(__file__).resolve().parents[5] / ".typecheck/gn/vendor/tessera-nano/ckpt/student_nano.pt",
    )
    args = parser.parse_args()
    if (args.weights is None) != (args.layout is None):
        parser.error("--weights and --layout must be supplied together")
    short_inputs = make_short_inputs()
    check_reference(short_inputs)
    short_weights = synthetic_weights(True)
    long_weights = synthetic_weights(False)
    short = expected_outputs(
        short_inputs, lambda optical, radar: pixel_embedding(optical, radar, short_weights, True), True
    )
    long = expected_outputs(
        make_long_inputs(), lambda optical, radar: pixel_embedding(optical, radar, long_weights, False), False
    )
    optical, mask, ascending, descending = short_inputs
    write_fixture("tessera-nano-synthetic.json", {
        "seed": WEIGHT_SEED,
        "inputs": {
            "pixelCount": len(optical), "opticalCount": optical.shape[1],
            "ascendingCount": ascending.shape[1], "descendingCount": descending.shape[1],
            "optical": optical.ravel().tolist(), "mask": mask.ravel().tolist(),
            "ascending": ascending.ravel().tolist(), "descending": descending.ravel().tolist(),
        },
        "short": short,
        "long": long,
        "edge": make_edge_fixture(),
    })
    if args.weights is not None:
        layout = json.loads(args.layout.read_text())
        flat = np.fromfile(args.weights, dtype="<f4")
        if flat.size != layout["elementCount"]:
            raise ValueError("weight buffer element count does not match layout")
        weights = {}
        for name, tensor in layout["tensors"].items():
            offset, shape = tensor["offset"], tensor["shape"]
            weights[name] = flat[offset:offset + int(np.prod(shape))].reshape(shape).astype(np.float64)
        extractor = runpy.run_path(str(Path(__file__).with_name("extract-tessera-nano.py")))
        original, qk_norm = extractor["read_checkpoint"](args.checkpoint)
        if layout["qkNorm"] != qk_norm:
            raise ValueError("flat layout and checkpoint disagree on QK normalization")
        raw = {name: values.astype(np.float64) for name, values in original.items()}
        compare_checkpoint_mapping(short_inputs, raw, weights, qk_norm)
        # This square transpose leaves the shape intact, so layout validation alone accepts it.
        matrix = "s2.embedSecond.weight"
        wrong = {**weights, matrix: weights[matrix].T}
        try:
            compare_checkpoint_mapping(short_inputs, raw, wrong, qk_norm)
        except AssertionError:
            pass
        else:
            raise AssertionError("checkpoint oracle missed the square-transpose regression")
        result = expected_outputs(
            short_inputs, lambda optical, radar: checkpoint_pixel_embedding(optical, radar, raw, qk_norm), True
        )
        write_fixture("tessera-nano-checkpoint.json", {
            "sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
            "qkNorm": qk_norm,
            "vectors": result["vectors"],
            "validity": result["validity"],
            "invalidCount": result["invalidCount"],
        })
        print("Named checkpoint forward matched packed weights and rejected a square-transpose mutation")
    print("NumPy reference passed hand-checked padding, masks, normalization, softmax and quantization")


if __name__ == "__main__":
    main()
