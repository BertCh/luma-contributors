# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Independent NumPy float64 inference for torchvision RAFT Small.

The network operates on CHW arrays and uses im2col and NumPy matrix products. Its weights and
test images are rounded to float32 before inference, matching the GPU inputs.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def mix_unsigned(numbers):
    numbers = np.asarray(numbers, dtype=np.int64).astype(np.uint32)
    numbers = (numbers ^ (numbers >> 16)) * np.uint32(0x7FEB352D)
    numbers = (numbers ^ (numbers >> 15)) * np.uint32(0x846CA68B)
    return numbers ^ (numbers >> 16)


def synthetic_parameters(layout):
    result = {}
    for name, tensor in layout["tensors"].items():
        shape = tensor["shape"]
        count = int(np.prod(shape))
        indices = np.arange(tensor["offset"], tensor["offset"] + count)
        signed = (mix_unsigned(indices) & 65535).astype(np.float64) / 32768 - 1
        scale = 0.95 / np.sqrt(np.prod(shape[1:])) if len(shape) == 4 else 0.04
        result[name] = (signed * scale).astype(np.float32).astype(np.float64).reshape(shape)
    return result


def actual_parameters(layout, contents):
    values = np.frombuffer(contents, dtype="<f4")
    result = {}
    for name, tensor in layout["tensors"].items():
        shape = tensor["shape"]
        start = tensor["offset"]
        result[name] = values[start:start + int(np.prod(shape))].reshape(shape).astype(np.float64)
    return result


def convolution(image, weights, bias, stride=1):
    kernel = weights.shape[-1]
    pad = (kernel - 1) // 2
    padded = np.pad(image, ((0, 0), (pad, pad), (pad, pad)))
    windows = sliding_window_view(padded, (kernel, kernel), axis=(1, 2))
    windows = windows[:, ::stride, ::stride].transpose(1, 2, 0, 3, 4)
    height, width = windows.shape[:2]
    matrix = windows.reshape(height * width, -1)
    return (matrix @ weights.reshape(len(bias), -1).T + bias).T.reshape(-1, height, width)


def instance_normalization(response):
    centered = response - response.mean(axis=(1, 2), keepdims=True)
    return centered / np.sqrt((centered ** 2).mean(axis=(1, 2), keepdims=True) + 1e-5)


def layer(image, parameters, key, stride=1, normalise=False, activate=False):
    response = convolution(image, parameters[key + ".weight"], parameters[key + ".bias"], stride)
    if normalise:
        response = instance_normalization(response)
    return np.maximum(response, 0) if activate else response


def encoder(image, parameters, feature):
    name = "feature_encoder" if feature else "context_encoder"
    encoded = layer(image, parameters, f"{name}.convnormrelu.0", 2, feature, True)
    for stage in range(1, 4):
        for block in range(2):
            prefix = f"{name}.layer{stage}.{block}"
            stride = 2 if stage > 1 and block == 0 else 1
            shortcut = encoded
            if stride == 2:
                shortcut = layer(encoded, parameters, f"{prefix}.downsample.0", 2, feature)
            residual = layer(encoded, parameters, f"{prefix}.convnormrelu1.0", 1, feature, True)
            residual = layer(residual, parameters, f"{prefix}.convnormrelu2.0", stride, feature, True)
            residual = layer(residual, parameters, f"{prefix}.convnormrelu3.0", 1, feature, True)
            encoded = np.maximum(shortcut + residual, 0)
    return layer(encoded, parameters, f"{name}.conv")


def correlation_pyramid(first, second, levels):
    channels, height, width = first.shape
    correlations = first.reshape(channels, -1).T @ second.reshape(channels, -1) / np.sqrt(channels)
    volumes = [correlations.reshape(-1, height, width)]
    for _ in range(1, levels):
        previous = volumes[-1]
        queries, height, width = previous.shape
        height //= 2
        width //= 2
        cropped = previous[:, :2 * height, :2 * width]
        volumes.append(cropped.reshape(queries, height, 2, width, 2).mean(axis=(2, 4)))
    return volumes


def correlation_samples(volumes, coordinates, radius=3):
    side = 2 * radius + 1
    dx, dy = np.meshgrid(np.arange(-radius, radius + 1), np.arange(-radius, radius + 1), indexing="ij")
    features = []
    for level, volume in enumerate(volumes):
        queries, height, width = volume.shape
        x, y = coordinates.reshape(2, queries, 1) / 2 ** level
        x = x + dx.reshape(1, side ** 2)
        y = y + dy.reshape(1, side ** 2)
        left, top = np.floor(x).astype(int), np.floor(y).astype(int)
        row = np.arange(queries)[:, None]
        sampled = np.zeros(x.shape)
        for horizontal in (0, 1):
            for vertical in (0, 1):
                columns, rows = left + horizontal, top + vertical
                valid = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
                values = volume[row, np.clip(rows, 0, height - 1), np.clip(columns, 0, width - 1)]
                sampled += np.where(valid, values, 0) * (1 - abs(x - columns)) * (1 - abs(y - rows))
        features.append(sampled.T)
    return np.concatenate(features).reshape(-1, *coordinates.shape[1:])


def recurrent_update(previous, features, parameters):
    prefix = "update_block.recurrent_block.convgru1"
    combined = np.concatenate((previous, features))
    update = 1 / (1 + np.exp(-layer(combined, parameters, prefix + ".convz")))
    reset = 1 / (1 + np.exp(-layer(combined, parameters, prefix + ".convr")))
    candidate = np.tanh(layer(np.concatenate((reset * previous, features)), parameters, prefix + ".convq"))
    return (1 - update) * previous + update * candidate


def upsample(flow, height, width, multiplier=8):
    result = np.empty((flow.shape[0], height, width))
    input_rows = np.linspace(0, 1, flow.shape[1])
    input_columns = np.linspace(0, 1, flow.shape[2])
    output_rows = np.linspace(0, 1, height)
    output_columns = np.linspace(0, 1, width)
    for component, source in enumerate(flow):
        horizontally_interpolated = np.stack(
            [np.interp(output_columns, input_columns, row) for row in source]
        )
        result[component] = np.stack(
            [np.interp(output_rows, input_rows, column) for column in horizontally_interpolated.T],
            axis=1
        )
    return result * multiplier


def infer(first, second, parameters, iterations):
    height, width = first.shape[1:]
    first_feature, second_feature = (encoder(image, parameters, True) for image in (first, second))
    pyramid = correlation_pyramid(first_feature, second_feature, 4)
    encoded_context = encoder(first, parameters, False)
    hidden = np.tanh(encoded_context[:96])
    context = np.maximum(encoded_context[96:], 0)
    reference = np.indices((height // 8, width // 8))[::-1].astype(np.float64)
    coordinates = reference.copy()
    stages = {"featureFirst": nhwc(first_feature), "featureSecond": nhwc(second_feature),
              "context": nhwc(encoded_context)}
    stages.update({f"correlation{index}": volume.flatten() for index, volume in enumerate(pyramid)})
    history = []
    motion = "update_block.motion_encoder"
    for iteration in range(iterations):
        flow = coordinates - reference
        samples = correlation_samples(pyramid, coordinates)
        corr_features = layer(samples, parameters, motion + ".convcorr1.0", activate=True)
        flow_features = layer(flow, parameters, motion + ".convflow1.0", activate=True)
        flow_features = layer(flow_features, parameters, motion + ".convflow2.0", activate=True)
        encoded_motion = layer(np.concatenate((corr_features, flow_features)),
                               parameters, motion + ".conv.0", activate=True)
        hidden = recurrent_update(hidden, np.concatenate((context, encoded_motion, flow)), parameters)
        if iteration == 0:
            stages["firstLookup"], stages["firstHidden"] = nhwc(samples), nhwc(hidden)
        if iteration == 1:
            stages["secondLookup"] = nhwc(samples)
        head = layer(hidden, parameters, "update_block.flow_head.conv1", activate=True)
        coordinates += layer(head, parameters, "update_block.flow_head.conv2")
        history.append(upsample(coordinates - reference, height, width))
    return stages, np.stack(history)


def nhwc(values):
    return np.moveaxis(values, 0, -1).flatten()


def synthetic_images(width, height):
    rows, columns = np.indices((height, width))
    first = np.stack([((13 + 3 * band) * columns + (9 + band) * rows +
                       columns * rows * (band + 1) + 31 * band) % 257
                      for band in range(3)]) / 256
    second = ((11 * columns + 5 * rows * rows + columns * rows + 53) % 257) / 256
    return first * 2 - 1, np.stack([second] * 3) * 2 - 1


def translated_images(width, height, horizontal, vertical):
    rows, columns = np.indices((height, width))
    maximum = 255 + 3 * 255 + 127

    def raster(x, y):
        channels = []
        for band in range(3):
            fine = mix_unsigned(x * 719 + y * 93251 + band * 15439) & 255
            coarse = mix_unsigned((x // 6) * 631 + (y // 6) * 56807 + band * 1327) & 255
            stripes = (11 * x + 7 * y + 33 * band) & 127
            channels.append(2 * (fine + 3 * coarse + stripes) / maximum - 1)
        return np.stack(channels).astype(np.float32).astype(np.float64)
    return raster(columns, rows), raster(columns - horizontal, rows - vertical)


def sample_of(values, count):
    values = np.asarray(values).flatten()
    rng = np.random.default_rng(39338)
    indices = sorted(set([0, len(values) - 1, *rng.choice(len(values), min(count, len(values)), replace=False).tolist()]))
    return {"length": len(values), "indices": indices, "values": values[indices].round(9).tolist()}


def packed(values):
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def hand_checks():
    plane = np.array([[[1., 2.], [3., 4.]]])
    corr = correlation_pyramid(plane, 2 * plane, 2)
    coordinates = np.full((2, 2, 2), -0.5)
    gruname = "update_block.recurrent_block.convgru1"
    params = {gruname + ".conv" + gate + ".weight": np.zeros((1, 2, 1, 1)) for gate in "zrq"}
    params.update({gruname + ".conv" + gate + ".bias": np.zeros(1) for gate in "zrq"})
    params[gruname + ".convq.weight"][0, 0, 0, 0] = 1
    alternating = 2.0 ** 68 + (np.indices((1, 32, 32))[2] % 2) * 2.0 ** 50
    normalized = instance_normalization(alternating)
    return {
        "convolution": convolution(plane, np.ones((1, 1, 3, 3)), np.array([-3.])).flatten().tolist(),
        "firstPairRow": corr[0][0].flatten().tolist(),
        "firstPooled": float(corr[1][0, 0, 0]),
        "zeroPaddedFirstLookup": float(correlation_samples(corr, coordinates, 0)[0, 0, 0]),
        "centerUpsample": float(upsample(plane, 3, 3)[0, 1, 1]),
        "instanceNormalization": normalized[0, 0, :2].tolist(),
        "resetBeforeCandidate": float(recurrent_update(np.ones((1, 1, 1)), np.zeros((1, 1, 1)), params)[0, 0, 0])
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hand-checks", action="store_true", help="print the small oracle cases as JSON")
    parser.add_argument("layout", type=Path, nargs="?")
    parser.add_argument("weights", type=Path, nargs="?")
    parser.add_argument("fixtures", type=Path, nargs="?")
    arguments = parser.parse_args()
    checks = hand_checks()
    if arguments.hand_checks:
        print(json.dumps(checks))
        return
    if not all((arguments.layout, arguments.weights, arguments.fixtures)):
        parser.error("layout, weights and fixtures are required when generating fixtures")
    layout = json.loads(arguments.layout.read_text())
    width, height, iterations = 72, 64, 3
    assert checks["convolution"] == [7.0] * 4
    assert checks["firstPairRow"] == [2.0, 4.0, 6.0, 8.0]
    assert checks["firstPooled"] == 5.0 and checks["zeroPaddedFirstLookup"] == 0.5
    assert checks["centerUpsample"] == 20.0
    assert checks["instanceNormalization"] == [-1.0, 1.0]
    assert abs(checks["resetBeforeCandidate"] - (0.5 + 0.5 * np.tanh(0.5))) < 1e-12
    stages, history = infer(*synthetic_images(width, height), synthetic_parameters(layout), iterations)
    synthetic = {
        "width": width, "height": height, "iterations": iterations, "handChecks": checks,
        "stages": {name: packed(data) for name, data in stages.items()},
        "u": packed(history[-1, 0]), "v": packed(history[-1, 1]),
        "historyU": packed(history[:, 0]), "historyV": packed(history[:, 1])
    }
    (arguments.fixtures / "synthetic-expected.json").write_text(json.dumps(synthetic, separators=(",", ":")) + "\n")

    width, height, iterations = 128, 128, 12
    horizontal, vertical = 5, -3
    contents = arguments.weights.read_bytes()
    images = translated_images(width, height, horizontal, vertical)
    for image in images:
        if not np.all(np.isfinite(image) & (image >= -1) & (image <= 1)):
            raise ValueError("Checkpoint test images must be finite and in [-1, 1]")
    _, history = infer(*images, actual_parameters(layout, contents), iterations)
    final = history[-1]
    interior = final[:, 24:-24, 24:-24]
    recovered = np.median(interior, axis=(1, 2))
    print(f"NumPy recovered interior translation ({recovered[0]:.4f}, {recovered[1]:.4f})")
    checkpoint = {
        "width": width, "height": height, "iterations": iterations,
        "translation": [horizontal, vertical], "referenceMedian": recovered.tolist(),
        "sha256": hashlib.sha256(contents).hexdigest(),
        "u": sample_of(final[0], 100), "v": sample_of(final[1], 100)
    }
    (arguments.fixtures / "checkpoint-expected.json").write_text(json.dumps(checkpoint, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
