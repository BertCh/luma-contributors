# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Independent float64 NumPy MobileSAM forward and small deterministic golden cases."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, __version__ as pillow_version

TINY = {
    "imageSize": 32,
    "stages": [
        {"channels": 4, "depth": 1, "heads": 1, "window": 1},
        {"channels": 8, "depth": 1, "heads": 2, "window": 3},
        {"channels": 8, "depth": 1, "heads": 2, "window": 3},
        {"channels": 12, "depth": 1, "heads": 2, "window": 2},
    ],
    "embeddingChannels": 16, "decoderHeads": 2, "decoderDepth": 2,
    "decoderFeedForwardChannels": 24,
}


def stable_values(name, size):
    mask = (1 << 32) - 1
    state = 2166136261
    for char in name:
        state = ((state ^ ord(char)) * 16777619) & mask
    values = np.empty(size)
    for index in range(size):
        state ^= (state << 13) & mask
        state ^= state >> 17
        state ^= (state << 5) & mask
        values[index] = ((state >> 24) - 128) / 512
    return values


class SyntheticWeights:
    def __init__(self):
        self.tensors, self.length = {}, 0

    def __call__(self, name, shape):
        count = math.prod(shape)
        if name not in self.tensors:
            self.tensors[name] = {"offset": self.length, "shape": shape}
            self.length += count
        if self.tensors[name]["shape"] != shape:
            raise ValueError(name)
        baseline = float(name.endswith(".running_var") or
                         (".norm" in name and name.endswith(".weight")) or
                         name.endswith(("neck.1.weight", "neck.3.weight", "upscaling.1.weight")))
        return (stable_values(name, count) + baseline).reshape(shape)


def gelu(values):
    return values * 0.5 * (1 + np.vectorize(math.erf, otypes=[float])(values / math.sqrt(2)))


def resize(values, height, width, kept_height=None, kept_width=None):
    source_height, source_width = values.shape[:2]

    def axis(source, target, kept):
        position = np.clip((np.arange(kept) + 0.5) * source / target - 0.5, 0, source - 1)
        low = position.astype(int)
        return low, np.minimum(low + 1, source - 1), position - low

    left, right, horizontal = axis(source_width, width, kept_width or width)
    top, bottom, vertical = axis(source_height, height, kept_height or height)
    rows = values[:, left] * (1 - horizontal[None, :, None]) + values[:, right] * horizontal[None, :, None]
    return rows[top] * (1 - vertical[:, None, None]) + rows[bottom] * vertical[:, None, None]


def dot_attention(query, key, value, bias=None):
    scores = query @ key.swapaxes(-2, -1) / math.sqrt(query.shape[-1])
    if bias is not None:
        scores += bias
    weights = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return (weights / weights.sum(axis=-1, keepdims=True)) @ value


def fourier(coordinates, gaussian):
    phase = 2 * np.pi * ((2 * np.asarray(coordinates) - 1) @ gaussian)
    return np.concatenate((np.sin(phase), np.cos(phase)), axis=-1)


class Model:
    def __init__(self, configuration, weights):
        self.config, self.weights = configuration, weights

    def linear(self, name, values, channels):
        return values @ self.weights(name + ".weight", (channels, values.shape[-1])).T + self.weights(name + ".bias", (channels,))

    def norm(self, name, values, epsilon=1e-5):
        shape = (values.shape[-1],)
        centered = values - values.mean(axis=-1, keepdims=True)
        return (centered / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + epsilon)
                * self.weights(name + ".weight", shape) + self.weights(name + ".bias", shape))

    def conv(self, name, image, channels, kernel, stride=1, batchnorm=False, depthwise=False):
        source_channels = image.shape[-1]
        spatial = np.pad(image, ((kernel // 2, kernel // 2), (kernel // 2, kernel // 2), (0, 0)))
        patches = sliding_window_view(spatial, (kernel, kernel), axis=(0, 1))[::stride, ::stride]
        weights = self.weights(name + (".c" if batchnorm else "") + ".weight",
                               (channels, 1 if depthwise else source_channels, kernel, kernel))
        if depthwise:
            result = np.einsum("hwcij,cij->hwc", patches, weights[:, 0])
        else:
            result = patches.reshape(-1, source_channels * kernel**2) @ weights.reshape(channels, -1).T
            result = result.reshape(*patches.shape[:2], channels)
        if not batchnorm:
            return result
        shape = (channels,)
        mean = self.weights(name + ".bn.running_mean", shape)
        variance = self.weights(name + ".bn.running_var", shape)
        return ((result - mean) / np.sqrt(variance + 1e-5) * self.weights(name + ".bn.weight", shape)
                + self.weights(name + ".bn.bias", shape))

    def window_block(self, name, image, heads, side):
        height, width, channels = image.shape
        padded_height, padded_width = math.ceil(height / side) * side, math.ceil(width / side) * side
        padded = np.pad(image, ((0, padded_height - height), (0, padded_width - width), (0, 0)))
        windows = padded.reshape(padded_height // side, side, padded_width // side, side, channels)
        windows = windows.swapaxes(1, 2).reshape(-1, side**2, channels)
        values = self.norm(name + ".attn.norm", windows)
        projections = self.linear(name + ".attn.qkv", values, channels * 3)
        projections = projections.reshape(len(values), side**2, heads, 3, channels // heads)
        query, key, value = np.moveaxis(projections, (3, 2), (0, 2))
        positions = np.stack(np.unravel_index(np.arange(side**2), (side, side)), axis=-1)
        offsets = np.abs(positions[:, None] - positions[None, :])
        table = self.weights(name + ".attn.attention_biases", (heads, side**2))
        bias = table[:, offsets[..., 0] * side + offsets[..., 1]]
        mixed = dot_attention(query, key, value, bias).swapaxes(1, 2).reshape(windows.shape)
        projected = self.linear(name + ".attn.proj", mixed, channels)
        projected = projected.reshape(padded_height // side, padded_width // side, side, side, channels).swapaxes(1, 2)
        local = self.conv(name + ".local_conv", image + projected.reshape(padded_height, padded_width, channels)[:height, :width],
                          channels, 3, batchnorm=True, depthwise=True)
        hidden = gelu(self.linear(name + ".mlp.fc1", self.norm(name + ".mlp.norm", local), channels * 4))
        return local + self.linear(name + ".mlp.fc2", hidden, channels)

    def encoder(self, image):
        height, width = image.shape[:2]
        side = self.config["imageSize"]
        scale = side / max(height, width)
        resized_shape = (max(1, math.floor(height * scale + 0.5)), max(1, math.floor(width * scale + 0.5)))
        resized = pillow_resize(image, *resized_shape).astype(np.float64)
        normalized = (resized - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
        padded = np.pad(normalized, ((0, side - resized_shape[0]), (0, side - resized_shape[1]), (0, 0)))
        stages = self.config["stages"]
        stem = stages[0]["channels"]
        features = gelu(self.conv("image_encoder.patch_embed.seq.0", padded, stem // 2, 3, 2, True))
        features = self.conv("image_encoder.patch_embed.seq.2", features, stem, 3, 2, True)
        for stage_index, stage in enumerate(stages):
            channels = stage["channels"]
            name = f"image_encoder.layers.{stage_index}"
            for layer in range(stage["depth"]):
                block = f"{name}.blocks.{layer}"
                if stage_index:
                    features = self.window_block(block, features, stage["heads"], stage["window"])
                else:
                    expanded = gelu(self.conv(block + ".conv1", features, channels * 4, 1, batchnorm=True))
                    spatial = gelu(self.conv(block + ".conv2", expanded, channels * 4, 3, batchnorm=True, depthwise=True))
                    features = gelu(features + self.conv(block + ".conv3", spatial, channels, 1, batchnorm=True))
            if stage_index + 1 < len(stages):
                next_channels = stages[stage_index + 1]["channels"]
                merged = gelu(self.conv(name + ".downsample.conv1", features, next_channels, 1, batchnorm=True))
                merged = gelu(self.conv(name + ".downsample.conv2", merged, next_channels, 3, 1 if stage_index == 2 else 2, True, True))
                features = self.conv(name + ".downsample.conv3", merged, next_channels, 1, batchnorm=True)
        channels = self.config["embeddingChannels"]
        features = self.norm("image_encoder.neck.1", self.conv("image_encoder.neck.0", features, channels, 1), 1e-6)
        return self.norm("image_encoder.neck.3", self.conv("image_encoder.neck.2", features, channels, 3), 1e-6), resized_shape

    def prompt(self, image, shape, resized_shape, points, labels, box):
        channels = image.shape[-1]
        side = self.config["imageSize"]
        gaussian = self.weights("prompt_encoder.pe_layer.positional_encoding_gaussian_matrix", (2, channels // 2))
        grid = (np.indices(image.shape[:2])[::-1].transpose(1, 2, 0) + 0.5) / image.shape[0]
        position = fourier(grid, gaussian).reshape(-1, channels)
        tags = [self.weights(f"prompt_encoder.point_embeddings.{tag}.weight", (1, channels)) for tag in range(4)]
        absent = self.weights("prompt_encoder.not_a_point_embed.weight", (1, channels))
        dense = self.weights("prompt_encoder.no_mask_embed.weight", (1, channels))
        tokens = [self.weights("mask_decoder.iou_token.weight", (1, channels)),
                  self.weights("mask_decoder.mask_tokens.weight", (4, channels))]
        scale = np.array(resized_shape[::-1]) / np.array(shape[::-1])

        def prompt_rows(coordinates):
            return fourier((np.asarray(coordinates) * scale + 0.5) / side, gaussian)

        if points:
            tokens.append(prompt_rows(points) + np.concatenate([tags[label] for label in labels]))
        if box:
            tokens.append(prompt_rows(np.asarray(box).reshape(2, 2)) + np.concatenate(tags[2:]))
        elif points:
            tokens.append(absent)
        return np.concatenate(tokens), position, image.reshape(-1, channels) + dense

    def decode_attention(self, name, query, key, values, shrink):
        heads = self.config["decoderHeads"]
        channels = query.shape[-1]
        inner = channels // shrink

        def project(tag, source):
            return self.linear(f"{name}.{tag}_proj", source, inner).reshape(-1, heads, inner // heads).swapaxes(0, 1)

        result = dot_attention(project("q", query), project("k", key), project("v", values))
        return self.linear(name + ".out_proj", result.swapaxes(0, 1).reshape(-1, inner), channels)

    def transposed_conv(self, name, image, channels):
        weights = self.weights(name + ".weight", (image.shape[-1], channels, 2, 2))
        blocks = np.einsum("hwc,coij->hiwjo", image, weights)
        return blocks.reshape(image.shape[0] * 2, image.shape[1] * 2, channels) + self.weights(name + ".bias", (channels,))

    def decoder(self, image, shape, resized_shape, points, labels, box, multimask):
        token_position, image_position, keys = self.prompt(image, shape, resized_shape, points, labels, box)
        queries = token_position
        prefix = "mask_decoder.transformer"
        for layer in range(self.config["decoderDepth"]):
            name = f"{prefix}.layers.{layer}"
            if layer == 0:
                response = self.decode_attention(name + ".self_attn", queries, queries, queries, 1)
            else:
                positioned = queries + token_position
                response = queries + self.decode_attention(name + ".self_attn", positioned, positioned, queries, 1)
            queries = self.norm(name + ".norm1", response)
            response = self.decode_attention(name + ".cross_attn_token_to_image", queries + token_position, keys + image_position, keys, 2)
            queries = self.norm(name + ".norm2", queries + response)
            hidden = np.maximum(self.linear(name + ".mlp.lin1", queries, self.config["decoderFeedForwardChannels"]), 0)
            queries = self.norm(name + ".norm3", queries + self.linear(name + ".mlp.lin2", hidden, queries.shape[-1]))
            response = self.decode_attention(name + ".cross_attn_image_to_token", keys + image_position, queries + token_position, queries, 2)
            keys = self.norm(name + ".norm4", keys + response)
        response = self.decode_attention(prefix + ".final_attn_token_to_image", queries + token_position, keys + image_position, keys, 2)
        queries = self.norm(prefix + ".norm_final_attn", queries + response)
        channels = image.shape[-1]
        upscaled = self.transposed_conv("mask_decoder.output_upscaling.0", keys.reshape(image.shape), channels // 4)
        upscaled = gelu(self.norm("mask_decoder.output_upscaling.1", upscaled, 1e-6))
        upscaled = gelu(self.transposed_conv("mask_decoder.output_upscaling.3", upscaled, channels // 8))

        def head(name, token, width):
            for layer in range(2):
                token = np.maximum(self.linear(f"{name}.layers.{layer}", token, channels), 0)
            return self.linear(name + ".layers.2", token, width)

        coefficients = np.array([head(f"mask_decoder.output_hypernetworks_mlps.{mask}", queries[mask + 1], channels // 8)
                                 for mask in range(4)])
        selection = slice(1, None) if multimask else slice(0, 1)
        logits = upscaled @ coefficients[selection].T
        iou = head("mask_decoder.iou_prediction_head", queries[0], 4)[selection]
        cropped = resize(logits, self.config["imageSize"], self.config["imageSize"], *resized_shape)
        masks = resize(cropped, *shape)
        return {"promptEmbedding": token_position, "lowResolutionLogits": logits.transpose(2, 0, 1),
                "maskLogits": masks.transpose(2, 0, 1), "iou": iou}


def synthetic():
    width, height = 19, 11
    grid_y, grid_x, channels = np.indices((height, width, 3))
    image = ((17 * grid_x + 11 * grid_y + 53 * channels + grid_x * grid_y) % 251).astype(float)
    weights = SyntheticWeights()
    model = Model(TINY, weights)
    embedding, resized_shape = model.encoder(image)
    cases = []
    for name, points, labels, box, multimask in [
        ("points-and-box", [[8.5, 4.5], [2, 7]], [1, 0], [2, 1, 16, 9], True),
        ("point-only", [[8.5, 4.5]], [1], None, False),
        ("box-only", [], [], [2, 1, 16, 9], False),
    ]:
        outputs = model.decoder(embedding, (height, width), resized_shape, points, labels, box, multimask)
        cases.append({"name": name, "points": points, "labels": labels, "box": box, "multimask": multimask,
                      "outputs": {name: output.flatten().tolist() for name, output in outputs.items()}})
    hand = {
        "fourierAtCenter": fourier([[0.5, 0.5]], np.array([[1., 2.], [3., 4.]])).flatten().tolist(),
        "attentionMean": dot_attention(np.array([[0.]]), np.array([[1.], [8.]]), np.array([[2.], [6.]])).item(),
        "asymmetricResize": resize(np.array([[[0.], [16.]]]), 1, 4).flatten().tolist(),
    }
    partition_grid = {"width": 29, "height": 17}
    partition_config = {**TINY, "imageSize": 192}
    partial_width, partial_height = partition_grid.values()
    partial_side = partition_config["imageSize"] // 16
    partial_embedding = stable_values("partitioned-decoder-input", partial_side**2 * TINY["embeddingChannels"])
    partial_embedding = partial_embedding.reshape(partial_side, partial_side, TINY["embeddingChannels"])
    partial_box = [3, 2, 11, 12]
    partitioned = Model(partition_config, weights).decoder(
        partial_embedding, (partial_height, partial_width),
        (math.floor(partial_height * 192 / partial_width + 0.5), 192),
        [[8.5, 4.5]], [1], partial_box, False)
    return {"grid": {"width": width, "height": height}, "configuration": TINY,
            "layout": {"elementCount": weights.length, "tensors": weights.tensors},
            "embedding": embedding.flatten().tolist(), "cases": cases, "hand": hand,
            "partitioned": {"grid": partition_grid, "imageSize": 192, "points": [[8.5, 4.5]],
                            "labels": [1], "box": partial_box, "multimask": False,
                            "outputs": {name: output.flatten().tolist() for name, output in partitioned.items()}}}


def pillow_resize(image, height, width):
    # The raster API maps float32 values to the nearest byte, with half ties rounded upward.
    lower = np.floor(image)
    byte_image = (lower + (image - lower >= 0.5)).astype(np.uint8)
    return np.asarray(Image.fromarray(byte_image).resize((width, height), Image.Resampling.BILINEAR))


def resize_fixtures():
    cases = []
    for name, width, height, image_size in [("enlarge", 512, 3, 1024), ("reduce", 64, 64, 16)]:
        rows, columns = np.indices((height, width))
        values = np.stack((
            255 * (columns % 2 == 1 if name == "enlarge" else columns % 4 == 0),
            (columns * 11 + rows * 29) % 251 + np.where(columns % 2 == 0, 0.49, 0.5),
            (columns * 7 + rows * 71) % 251 + np.where(rows % 2 == 0, 0.5, 0.25)
        ), axis=-1).astype(np.float32)
        scale = image_size / max(width, height)
        resized_height = max(1, math.floor(height * scale + 0.5))
        resized_width = max(1, math.floor(width * scale + 0.5))
        resized = pillow_resize(values, resized_height, resized_width)
        positions = ([(0, 0), (0, 1), (0, 2), (1, 1), (2, 4), (5, 1022), (6, 1)]
                     if name == "enlarge" else
                     [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (4, 6), (15, 15)])
        cases.append({"name": name, "width": width, "height": height, "imageSize": image_size,
                      "resizedHeight": resized_height, "resizedWidth": resized_width,
                      "samples": [{"row": row, "column": column,
                                   "rgb": resized[row, column].tolist() if row < resized_height else None}
                                  for row, column in positions]})
    return {"pillowVersion": pillow_version, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--resize-fixtures", action="store_true")
    arguments = parser.parse_args()
    contents = resize_fixtures() if arguments.resize_fixtures else synthetic()
    arguments.output.write_text(json.dumps(contents, separators=(",", ":"), allow_nan=False) + "\n")
