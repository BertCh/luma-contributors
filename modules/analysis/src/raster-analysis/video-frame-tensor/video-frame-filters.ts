// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  BYTE_FILTER_ROUNDING_BIAS,
  BYTE_FILTER_ROW_HEADER_WORD_COUNT,
  FINISH_BYTE_IMAGE_RESIZE_WGSL,
  getLanczos3Weight,
  getPillowLanczos3Axis,
  packByteResizeCoefficient
} from './byte-image-resize';
import type {GPUVideoFrameFilter, GPUVideoFrameTensorPlan} from './video-frame-tensor-parameters';

export type VideoFrameAxisFilter = {
  words: Uint32Array;
  stride: number;
};

/** Uploads shape-dependent filter coefficients only, with one row per retained coordinate. */
export function getVideoFrameFilters(
  id: string,
  plan: GPUVideoFrameTensorPlan
): readonly [horizontal: VideoFrameAxisFilter, vertical: VideoFrameAxisFilter] {
  const {sourceCrop, tensorContent} = plan.cropTransform;
  return [
    getAxisFilter(
      id,
      plan,
      sourceCrop.width,
      plan.resizedSize[0],
      plan.resizedOrigin[0],
      tensorContent.width
    ),
    getAxisFilter(
      id,
      plan,
      sourceCrop.height,
      plan.resizedSize[1],
      plan.resizedOrigin[1],
      tensorContent.height
    )
  ];
}

function getAxisFilter(
  id: string,
  plan: GPUVideoFrameTensorPlan,
  sourceSize: number,
  resizedSize: number,
  origin: number,
  count: number
): VideoFrameAxisFilter {
  if (plan.byteResize && plan.antialias && plan.filter === 'lanczos3') {
    const {table, rowWidth} = getPillowLanczos3Axis(
      id,
      'filter',
      sourceSize,
      resizedSize,
      origin,
      count
    );
    return {words: new Uint32Array(table.buffer), stride: rowWidth};
  }
  const spacing = sourceSize / resizedSize;
  const dilation = plan.antialias ? Math.max(1, spacing) : 1;
  const support = {bilinear: 1, bicubic: 2, lanczos3: 3}[plan.filter] * dilation;
  const stride =
    BYTE_FILTER_ROW_HEADER_WORD_COUNT + Math.min(sourceSize, 2 * Math.ceil(support) + 1);
  const words = new Uint32Array(count * stride);
  const floats = new Float32Array(words.buffer);
  const rowWeights = new Float64Array(stride - BYTE_FILTER_ROW_HEADER_WORD_COUNT);
  // Byte resize uses the PIL/ImageNet bicubic coefficient; floating cubic uses OpenCV's.
  const cubic = plan.antialias || plan.byteResize ? -0.5 : -0.75;
  for (let index = 0; index < count; index++) {
    const center = ((index + origin + 0.5) * sourceSize) / resizedSize - 0.5;
    const first = Math.ceil(center - support);
    const last = Math.floor(center + support);
    const boundedFirst = clampIndex(first, sourceSize);
    const boundedLast = clampIndex(last, sourceSize);
    const tapCount = boundedLast - boundedFirst + 1;
    const rowStart = index * stride;
    words[rowStart] = boundedFirst;
    words[rowStart + 1] = tapCount;
    rowWeights.fill(0, 0, tapCount);
    let total = 0;
    for (let tap = first; tap <= last; tap++) {
      if (plan.antialias && (tap < 0 || tap >= sourceSize)) continue;
      const weight = getWeight(plan.filter, (tap - center) / dilation, cubic);
      rowWeights[clampIndex(tap, sourceSize) - boundedFirst] += weight;
      total += weight;
    }
    let absoluteWeight = 0;
    for (let tap = 0; tap < tapCount; tap++) {
      const offset = rowStart + BYTE_FILTER_ROW_HEADER_WORD_COUNT + tap;
      const weight = rowWeights[tap] / total;
      if (plan.byteResize) {
        const coefficient = packByteResizeCoefficient(weight);
        words[offset] = coefficient;
        absoluteWeight += Math.abs(coefficient);
      } else {
        floats[offset] = weight;
        absoluteWeight += Math.abs(floats[offset]);
      }
    }
    // Signed rounding bias plus even the worst possible order of byte products fits in i32.
    validateRequirement(
      id,
      plan.byteResize
        ? 255 * absoluteWeight + BYTE_FILTER_ROUNDING_BIAS <= 0x7fffffff
        : absoluteWeight <= 2,
      plan.byteResize
        ? 'filter byte coefficient sum must fit signed 32-bit accumulation'
        : 'filter floating coefficient absolute sum must be at most 2'
    );
  }
  return {words, stride};
}

function clampIndex(index: number, size: number): number {
  return Math.min(size - 1, Math.max(0, index));
}

function getWeight(filter: GPUVideoFrameFilter, distance: number, cubic: number): number {
  const magnitude = Math.abs(distance);
  switch (filter) {
    case 'bilinear':
      return Math.max(0, 1 - magnitude);
    case 'bicubic':
      if (magnitude >= 2) return 0;
      if (magnitude <= 1) {
        return ((cubic + 2) * magnitude - (cubic + 3)) * magnitude * magnitude + 1;
      }
      return ((cubic * magnitude - 5 * cubic) * magnitude + 8 * cubic) * magnitude - 4 * cubic;
    case 'lanczos3':
      return getLanczos3Weight(distance);
  }
}

export function getVideoFrameFilterWGSL(byteResize: boolean, byteChannels: 3 | 4 = 3): string {
  return byteResize
    ? /* wgsl */ `
${FINISH_BYTE_IMAGE_RESIZE_WGSL}
fn videoByteColor(colour: vec${byteChannels}f) -> vec${byteChannels}i {
  return vec${byteChannels}i(floor(clamp(colour, vec${byteChannels}f(0.0), vec${byteChannels}f(1.0)) * 255.0 + 0.5));
}
fn finishVideoFilter(sum: vec${byteChannels}i) -> vec${byteChannels}f {
  let bytes = vec${byteChannels}i(finishByteImageResize(sum.r), finishByteImageResize(sum.g),
    finishByteImageResize(sum.b)${byteChannels === 4 ? ', finishByteImageResize(sum.a)' : ''});
  return vec${byteChannels}f(bytes) / 255.0;
}
`
    : '';
}

/** Generate the bounded serial tap walk for one axis, with one RGB result per invocation. */
export function getVideoFrameFilterBody(options: {
  byteResize: boolean;
  byteChannels?: 3 | 4;
  stride: number;
  coordinate: string;
  coefficientStart: number;
  readColor: string;
}): string {
  const {byteResize, byteChannels = 3, stride, coordinate, coefficientStart, readColor} = options;
  return /* wgsl */ `
  let filterRow = coefficientsOffset + ${coefficientStart}u + ${coordinate} * ${stride}u;
  let first = coefficients[filterRow];
  let tapCount = min(coefficients[filterRow + 1u], ${stride - BYTE_FILTER_ROW_HEADER_WORD_COUNT}u);
  var sum = ${byteResize ? `vec${byteChannels}i(0)` : 'vec3f(0.0)'};
  for (var tap = 0u; tap < ${stride - BYTE_FILTER_ROW_HEADER_WORD_COUNT}u; tap += 1u) {
    if (tap >= tapCount) { break; }
    let sourceTap = first + tap;
    let coefficient = coefficients[filterRow + ${BYTE_FILTER_ROW_HEADER_WORD_COUNT}u + tap];
    let colour = ${readColor};
    sum += ${byteResize ? 'videoByteColor(colour) * bitcast<i32>(coefficient)' : 'colour * bitcast<f32>(coefficient)'};
  }
  let filtered = ${byteResize ? 'finishVideoFilter(sum)' : 'sum'};
`;
}
