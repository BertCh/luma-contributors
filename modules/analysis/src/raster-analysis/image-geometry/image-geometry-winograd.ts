// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getImageGeometryMatrixKernel, IMAGE_GEOMETRY_BILINEAR_WGSL} from './image-geometry-kernels';

export const WINOGRAD_TILE_SIZE = 4;
const TRANSFORM_SIZE = WINOGRAD_TILE_SIZE + 2;

// F(4×4, 3×3) cross-correlation. Apply each one-dimensional transform on both axes.
const INPUT_TRANSFORM = [
  [4, 0, -5, 0, 1, 0],
  [0, -4, -4, 1, 1, 0],
  [0, 4, -4, -1, 1, 0],
  [0, -2, -1, 2, 1, 0],
  [0, 2, -1, -2, 1, 0],
  [0, 4, 0, -5, 0, 1]
];
const FILTER_TRANSFORM = [
  [1 / 4, 0, 0],
  [-1 / 6, -1 / 6, -1 / 6],
  [-1 / 6, 1 / 6, -1 / 6],
  [1 / 24, 1 / 12, 1 / 6],
  [1 / 24, -1 / 12, 1 / 6],
  [0, 0, 1]
];
const OUTPUT_TRANSFORM = [
  [1, 1, 1, 1, 1, 0],
  [0, 1, -1, 2, -2, 0],
  [0, 1, 1, 4, 4, 0],
  [0, 1, -1, 8, -8, 1]
];

type ConvolutionShape = {width: number; height: number; channels: number};

function range(length: number) {
  return Array.from({length}, (_, index) => index);
}

function getTransformWGSL(
  matrix: readonly (readonly number[])[],
  load: (row: number, column: number) => string,
  store: (row: number, column: number, coefficient: string) => string
) {
  const inputs = range(matrix[0].length);
  const outputs = range(matrix.length);
  const expressions = matrix.map(row => {
    const terms = new Map<number, string>();
    for (const [index, coefficient] of row.entries()) {
      if (coefficient === 0) continue;
      const magnitude = Math.abs(coefficient);
      const previous = terms.get(magnitude);
      const sign = coefficient < 0 ? '-' : previous ? '+' : '';
      terms.set(magnitude, `${previous ?? ''} ${sign} value${index}`.trim());
    }
    return [...terms]
      .map(([magnitude, sum]) => `(${sum})${magnitude === 1 ? '' : ` * ${magnitude}`}`)
      .join(' + ');
  });
  return {
    declaration: /* wgsl */ `
fn transform(${inputs.map(index => `value${index}: f32`).join(', ')}) -> array<f32, ${outputs.length}> {
  return array<f32, ${outputs.length}>(${expressions.join(', ')});
}`,
    body: /* wgsl */ `
${inputs.map(column => `let vertical${column} = transform(${inputs.map(row => load(row, column)).join(', ')});`).join('\n')}
${outputs
  .map(
    row => `let horizontal${row} = transform(${inputs.map(column => `vertical${column}[${row}]`).join(', ')});
${outputs.map(column => store(row, column, `horizontal${row}[${column}]`)).join('\n')}`
  )
  .join('\n')}`
  };
}

/** F(4×4, 3×3) cross-correlation, with a row-major matrix per transform coefficient. */
export function getImageGeometryWinograd4x4Kernels(
  source: ConvolutionShape,
  destination: ConvolutionShape,
  tileColumns: number,
  tileCount: number,
  options: {resize: boolean; rectify: boolean; addSkip: boolean}
) {
  const {width, height, channels: outputChannels} = destination;
  const {channels: inputChannels} = source;
  const inputPlane = tileCount * inputChannels;
  const weightPlane = inputChannels * outputChannels;
  const outputPlane = tileCount * outputChannels;
  const storeCoefficient = (planeSize: number) => (row: number, column: number, value: string) =>
    `destination[destinationOffset + ${row * TRANSFORM_SIZE + column}u * ${planeSize}u + index] = ${value};`;
  const inputTransform = getTransformWGSL(
    INPUT_TRANSFORM,
    (row, column) => `tap(x + ${column}, y + ${row}, channel)`,
    storeCoefficient(inputPlane)
  );
  const input = {
    invocationCount: inputPlane,
    declarations: /* wgsl */ `
${options.resize ? IMAGE_GEOMETRY_BILINEAR_WGSL : ''}
${inputTransform.declaration}
fn tap(x: i32, y: i32, channel: u32) -> f32 {
  let column = u32(clamp(x, 0, ${width - 1}));
  let row = u32(clamp(y, 0, ${height - 1}));
  let sample = ${
    options.resize
      ? `sampleLinear((vec2f(f32(column), f32(row)) + vec2f(0.5)) * 0.5 - vec2f(0.5),
    vec2u(${source.width}u, ${source.height}u), ${inputChannels}u, channel)`
      : `source[sourceOffset + (row * ${width}u + column) * ${inputChannels}u + channel]`
  };
  return ${options.rectify ? 'select(sample, 0.0, sample < 0.0)' : 'sample'};
}`,
    body: /* wgsl */ `
let channel = index % ${inputChannels}u;
let tile = index / ${inputChannels}u;
// Each tile produces 4×4 pixels. Load the 6×6 input with a replicated one-pixel halo.
let x = i32(tile % ${tileColumns}u) * ${WINOGRAD_TILE_SIZE} - 1;
let y = i32(tile / ${tileColumns}u) * ${WINOGRAD_TILE_SIZE} - 1;
${inputTransform.body}`
  };
  const filterTransform = getTransformWGSL(
    FILTER_TRANSFORM,
    (row, column) => `source[start + ${row * 3 + column}u]`,
    storeCoefficient(weightPlane)
  );
  const weights = {
    invocationCount: weightPlane,
    declarations: filterTransform.declaration,
    body: /* wgsl */ `
let inputChannel = index / ${outputChannels}u;
let outputChannel = index % ${outputChannels}u;
// Reorder OIHW as (coefficient, input channel, output channel) for the matrix kernel.
let start = sourceOffset + (outputChannel * ${inputChannels}u + inputChannel) * 9u;
${filterTransform.body}`
  };
  const matrix = getImageGeometryMatrixKernel(tileCount, inputChannels, outputChannels, {
    batchCount: TRANSFORM_SIZE ** 2
  });
  const outputTransform = getTransformWGSL(
    OUTPUT_TRANSFORM,
    (row, column) => `source[offset + ${row * TRANSFORM_SIZE + column}u * ${outputPlane}u]`,
    (row, column, value) =>
      `writePixel(x + ${column}u, y + ${row}u, channel, ${value} + channelBias);`
  );
  const output = {
    invocationCount: outputPlane,
    declarations: /* wgsl */ `
${outputTransform.declaration}
fn writePixel(column: u32, row: u32, channel: u32, value: f32) {
  ${
    width % WINOGRAD_TILE_SIZE || height % WINOGRAD_TILE_SIZE
      ? `if (column >= ${width}u || row >= ${height}u) { return; }`
      : ''
  }
  let outputIndex = (row * ${width}u + column) * ${outputChannels}u + channel;
  destination[destinationOffset + outputIndex] = value${options.addSkip ? ' + skip[skipOffset + outputIndex]' : ''};
}`,
    body: /* wgsl */ `
let channel = index % ${outputChannels}u;
let tile = index / ${outputChannels}u;
let x = (tile % ${tileColumns}u) * ${WINOGRAD_TILE_SIZE}u;
let y = (tile / ${tileColumns}u) * ${WINOGRAD_TILE_SIZE}u;
let offset = sourceOffset + index;
let channelBias = bias[biasOffset + channel];
${outputTransform.body}`
  };
  return {input, weights, matrix, output};
}
