// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {ALIKED_WEIGHTS} from '../../../src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-parameters';

type Tensor = {values: Float32Array; width: number; height: number; channels: number};
export type AlikedReference = {
  coordinates: Float32Array;
  scores: Float32Array;
  descriptors: Float32Array;
  validity: Uint32Array;
  requiredCount: number;
  trace: Record<string, Float32Array>;
};

export function selu(value: number) {
  return 1.0507009873554805 * (value >= 0 ? value : 1.6732632423543772 * Math.expm1(value));
}

function tensor(
  width: number,
  height: number,
  channels: number,
  compute: (x: number, y: number, channel: number) => number
): Tensor {
  const values = new Float32Array(width * height * channels);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      for (let channel = 0; channel < channels; channel++) {
        values[(y * width + x) * channels + channel] = compute(x, y, channel);
      }
    }
  }
  return {values, width, height, channels};
}

function load(source: Tensor, x: number, y: number, channel: number) {
  return x < 0 || y < 0 || x >= source.width || y >= source.height
    ? 0
    : source.values[(y * source.width + x) * source.channels + channel];
}

/** CPU zero-extended bilinear interpolation used by deformable convolution and descriptor sampling. */
export function sample(source: Tensor, x: number, y: number, channel: number) {
  const left = Math.floor(x);
  const top = Math.floor(y);
  const horizontal = x - left;
  const vertical = y - top;
  return (
    (1 - vertical) *
      ((1 - horizontal) * load(source, left, top, channel) +
        horizontal * load(source, left + 1, top, channel)) +
    vertical *
      ((1 - horizontal) * load(source, left, top + 1, channel) +
        horizontal * load(source, left + 1, top + 1, channel))
  );
}

function clip(value: number, low: number, high: number) {
  return Math.min(high, Math.max(low, value));
}

function unit(values: ArrayLike<number>) {
  let squaredNorm = 0;
  for (let index = 0; index < values.length; index++) squaredNorm += values[index] ** 2;
  const norm = Math.sqrt(squaredNorm);
  return Float32Array.from(values, value => value / Math.max(norm, 1e-12));
}

/** Rigi's DKD center-and-moment calculation, with bilinear confidence at the refined point. */
export function refineAlikedKeypoint(score: Tensor, x: number, y: number) {
  let maximum = -Infinity;
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) maximum = Math.max(maximum, load(score, x + dx, y + dy, 0));
  }
  let horizontal = 0;
  let vertical = 0;
  let total = 0;
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      const mass = Math.exp((load(score, x + dx, y + dy, 0) - maximum) / 0.1);
      horizontal += dx * mass;
      vertical += dy * mass;
      total += mass;
    }
  }
  const column = x + horizontal / total;
  const row = y + vertical / total;
  return {column, row, score: sample(score, column, row, 0)};
}

/** Eager, Float64-accumulating port of Rigi's ALIKED CPU stages. Tensors round at stage boundaries. */
export function extractAlikedOnCPU(
  planes: readonly Float32Array[],
  width: number,
  height: number,
  weights: Float32Array,
  capacity: number,
  detectionThreshold: number
): AlikedReference {
  function parameter(name: string) {
    const {offset, length} = ALIKED_WEIGHTS.get(name);
    return weights.subarray(offset, offset + length);
  }
  const trace: Record<string, Float32Array> = {};
  function convolution(name: string, input: Tensor, offsets?: Tensor) {
    const [outputChannels, inputChannels, filter] = ALIKED_WEIGHTS.get(`${name}.w`).shape;
    const kernel = parameter(`${name}.w`);
    const bias = ALIKED_WEIGHTS.entries.has(`${name}.b`) ? parameter(`${name}.b`) : undefined;
    const padding = Math.floor(filter / 2);
    const limit = Math.max(input.width, input.height) / 4;
    const output = tensor(input.width, input.height, outputChannels, (x, y, outputChannel) => {
      let total = bias?.[outputChannel] ?? 0;
      for (let inputChannel = 0; inputChannel < inputChannels; inputChannel++) {
        for (let vertical = 0; vertical < filter; vertical++) {
          for (let horizontal = 0; horizontal < filter; horizontal++) {
            const position = vertical * filter + horizontal;
            const coefficient =
              kernel[
                ((outputChannel * inputChannels + inputChannel) * filter + vertical) * filter +
                  horizontal
              ];
            const baseX = x + horizontal - padding;
            const baseY = y + vertical - padding;
            if (offsets) {
              const offsetY = clip(load(offsets, x, y, 2 * position), -limit, limit);
              const offsetX = clip(load(offsets, x, y, 2 * position + 1), -limit, limit);
              total += coefficient * sample(input, baseX + offsetX, baseY + offsetY, inputChannel);
            } else {
              total += coefficient * load(input, baseX, baseY, inputChannel);
            }
          }
        }
      }
      return total;
    });
    return output;
  }

  const activate = (input: Tensor, activation = selu): Tensor => ({
    ...input,
    values: input.values.map(activation)
  });
  function pool(input: Tensor, stride: number) {
    return tensor(input.width / stride, input.height / stride, input.channels, (x, y, channel) => {
      let sum = 0;
      for (let row = 0; row < stride; row++) {
        for (let column = 0; column < stride; column++) {
          sum += load(input, stride * x + column, stride * y + row, channel);
        }
      }
      return sum / stride ** 2;
    });
  }
  const paddedWidth = Math.ceil(width / 32) * 32;
  const paddedHeight = Math.ceil(height / 32) * 32;
  const left = Math.floor((paddedWidth - width) / 2);
  const top = Math.floor((paddedHeight - height) / 2);
  const input = tensor(
    paddedWidth,
    paddedHeight,
    3,
    (x, y, channel) =>
      planes[planes.length === 1 ? 0 : channel][
        clip(y - top, 0, height - 1) * width + clip(x - left, 0, width - 1)
      ]
  );
  const first = activate(convolution('block1.conv2', activate(convolution('block1.conv1', input))));
  const encoder = [first];
  for (const [index, stride] of [2, 4, 4].entries()) {
    const block = `block${index + 2}`;
    const pooled = pool(encoder[index], stride);
    const shortcut = convolution(`${block}.down`, pooled);
    const firstName = `${block}.conv1`;
    const secondName = `${block}.conv2`;
    const firstProjection = convolution(
      firstName,
      pooled,
      index === 0 ? undefined : convolution(`${firstName}.offset`, pooled)
    );
    const hidden = activate(firstProjection);
    const secondProjection = convolution(
      secondName,
      hidden,
      index === 0 ? undefined : convolution(`${secondName}.offset`, hidden)
    );
    const next = {
      ...secondProjection,
      values: secondProjection.values.map((value, index) => selu(value + shortcut.values[index]))
    };
    if (index !== 0) {
      trace[`${firstName}-deformed`] = hidden.values;
      trace[`${secondName}-deformed`] = next.values;
    }
    encoder.push(next);
  }
  const branches = encoder.map((value, index) => {
    const branch = activate(convolution(`agg${index + 1}`, value));
    trace[`branch-${index}`] = branch.values;
    return branch;
  });
  const displaced = (value: Tensor, x: number, y: number, channel: number) =>
    sample(
      value,
      (x * (value.width - 1)) / (paddedWidth - 1),
      (y * (value.height - 1)) / (paddedHeight - 1),
      channel
    );
  const projected = branches.map((value, index) => convolution(`score.in${index + 1}`, value));
  const scoreInput = tensor(paddedWidth, paddedHeight, 8, (x, y, channel) =>
    selu(projected.reduce((sum, value) => sum + displaced(value, x, y, channel), 0))
  );
  const scoreMap = activate(
    convolution(
      'score.c3',
      activate(convolution('score.c2', activate(convolution('score.c1', scoreInput))))
    ),
    value => 1 / (1 + Math.exp(-value))
  );
  const score = tensor(width, height, 1, (x, y) => load(scoreMap, x + left, y + top, 0));
  trace['score'] = score.values;

  function neighbors(index: number) {
    const around: number[] = [];
    const column = index % width;
    const row = Math.floor(index / width);
    for (let y = Math.max(0, row - 2); y <= Math.min(height - 1, row + 2); y++) {
      for (let x = Math.max(0, column - 2); x <= Math.min(width - 1, column + 2); x++) {
        around.push(y * width + x);
      }
    }
    return around;
  }
  const landscape = Array.from(score.values, (_, index) => neighbors(index));
  let maxima = landscape.map((window, index) =>
    window.every(other => score.values[other] <= score.values[index])
  );
  for (let round = 0; round < 2; round++) {
    const suppressed = landscape.map(window => window.some(other => maxima[other]));
    const remaining = score.values.map((value, index) => (suppressed[index] ? 0 : value));
    maxima = maxima.map(
      (value, index) =>
        value ||
        (!suppressed[index] &&
          landscape[index].every(other => remaining[other] <= remaining[index]))
    );
  }
  const eligible = score.values.map((value, index) => {
    const x = index % width;
    const y = Math.floor(index / width);
    return maxima[index] && x >= 2 && x < width - 2 && y >= 2 && y < height - 2 ? value : 0;
  });
  trace['nms'] = eligible;
  const effective = eligible.some(value => value > detectionThreshold)
    ? detectionThreshold
    : Math.fround(score.values.reduce((sum, value) => sum + value, 0) / score.values.length);
  const detections = Array.from(eligible.keys())
    .filter(index => eligible[index] > effective)
    .sort((first, second) => eligible[second] - eligible[first] || first - second);
  const requiredCount = detections.length;
  const count = Math.min(capacity, requiredCount);
  const coordinates = new Float32Array(count * 2);
  const scores = new Float32Array(count);
  const descriptors = new Float32Array(count * 128);
  const validity = new Uint32Array(count);
  const offsetTrace = new Float32Array(count * 32);
  trace['offsets'] = offsetTrace;

  function feature(x: number, y: number) {
    if (x < 0 || y < 0 || x >= width || y >= height) return new Float32Array(128);
    return unit(
      Float32Array.from({length: 128}, (_, channel) =>
        displaced(branches[Math.floor(channel / 32)], x + left, y + top, channel % 32)
      )
    );
  }
  function linear(input: Float32Array, name: string, count: number) {
    const kernel = parameter(`${name}.w`);
    const bias = ALIKED_WEIGHTS.entries.has(`${name}.b`) ? parameter(`${name}.b`) : undefined;
    return Float32Array.from({length: count}, (_, column) =>
      input.reduce(
        (sum, value, index) => sum + value * kernel[column * input.length + index],
        bias?.[column] ?? 0
      )
    );
  }
  const aggregate = parameter('desc.agg.w');
  for (let row = 0; row < count; row++) {
    const pixel = detections[row];
    const point = refineAlikedKeypoint(score, pixel % width, Math.floor(pixel / width));
    coordinates.set([point.column, point.row], row * 2);
    scores[row] = point.score;
    const x = coordinates[row * 2];
    const y = coordinates[row * 2 + 1];
    const patchX = clip(Math.floor(x) - 1, 0, width - 4);
    const patchY = clip(Math.floor(y) - 1, 0, height - 4);
    const patch = new Float32Array(128 * 9);
    for (let position = 0; position < 9; position++) {
      const value = feature(patchX + (position % 3), patchY + Math.floor(position / 3));
      for (let channel = 0; channel < 128; channel++)
        patch[channel * 9 + position] = value[channel];
    }
    const offsets = linear(linear(patch, 'desc.offset1', 32).map(selu), 'desc.offset2', 32);
    offsetTrace.set(offsets, row * 32);
    const limit = Math.max(width, height) / 4;
    const transformed = new Float32Array(16 * 128);
    for (let position = 0; position < 16; position++) {
      const column = x + clip(offsets[position], -limit, limit);
      const line = y + clip(offsets[position + 16], -limit, limit);
      const baseX = Math.floor(column);
      const baseY = Math.floor(line);
      const dx = column - baseX;
      const dy = line - baseY;
      const corners = [
        feature(baseX, baseY),
        feature(baseX + 1, baseY),
        feature(baseX, baseY + 1),
        feature(baseX + 1, baseY + 1)
      ];
      const blended = Float32Array.from(
        {length: 128},
        (_, channel) =>
          (1 - dy) * ((1 - dx) * corners[0][channel] + dx * corners[1][channel]) +
          dy * ((1 - dx) * corners[2][channel] + dx * corners[3][channel])
      );
      transformed.set(linear(blended, 'desc.sf', 128).map(selu), position * 128);
    }
    const descriptor = Float32Array.from({length: 128}, (_, column) =>
      transformed.reduce((sum, value, index) => sum + value * aggregate[index * 128 + column], 0)
    );
    const norm = Math.sqrt(descriptor.reduce((sum, value) => sum + value ** 2, 0));
    if (norm > 1e-12 && Number.isFinite(norm)) {
      validity[row] = 1;
      descriptors.set(unit(descriptor), row * 128);
    }
  }
  return {coordinates, scores, descriptors, validity, requiredCount, trace};
}
