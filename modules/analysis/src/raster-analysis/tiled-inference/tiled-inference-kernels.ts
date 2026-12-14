// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUTiledInferenceInputBand,
  GPUTiledInferenceOutput,
  GPUTiledInferenceStatus
} from './gpu-tiled-inference';
import {
  TILED_INFERENCE_DYNAMIC_CALIBRATION_LENGTH,
  type GPUTiledInferenceBlend,
  type GPUTiledInferenceTile,
  type GPUTiledInferenceWindow
} from './tiled-inference-parameters';

export const TILED_INFERENCE_OPERATION = 'GPUTiledInference';

export function createTilePredictionResetNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  prediction: GraphDataView<'float32'>
) {
  return createWGSLKernelNode(graph, {
    id,
    operation: TILED_INFERENCE_OPERATION,
    variant: 'reset-prediction',
    invocationCount: prediction.length,
    bindings: [{name: 'prediction', view: prediction, type: 'f32', access: 'read_write'}],
    declarations: GET_NAN_WGSL,
    body: 'prediction[predictionOffset + index] = getNaN();'
  });
}

export function createTileInputNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  band: GPUTiledInferenceInputBand,
  tileInput: GraphDataView<'float32'>,
  tileValidity: GraphDataView<'uint32'>,
  channel: number,
  tile: GPUTiledInferenceTile,
  window: GPUTiledInferenceWindow
) {
  const {width, height} = tile.grid;
  const tileCellCount = width * height;
  const scale = band.scale ?? 1;
  const offset = band.offset ?? 0;
  const dynamicNoData = band.calibration?.length === TILED_INFERENCE_DYNAMIC_CALIBRATION_LENGTH;
  const hasNoData =
    !dynamicNoData && band.noDataValue !== undefined && Number.isFinite(band.noDataValue);
  const staticCalibration = !band.calibration && (scale !== 1 || offset !== 0);
  const bindings: WGSLKernelBinding[] = [
    {name: 'sourceValues', view: band.storage.values, type: 'f32', access: 'read'},
    {name: 'tileInput', view: tileInput, type: 'f32', access: 'read_write'},
    {name: 'tileValidity', view: tileValidity, type: 'u32', access: 'read_write'}
  ];
  if (band.validity) {
    bindings.push({name: 'sourceValidity', view: band.validity, type: 'u32', access: 'read'});
  }
  if (band.calibration) {
    bindings.push({name: 'bandCalibration', view: band.calibration, type: 'f32', access: 'read'});
  }
  const adjusted = band.calibration
    ? 'raw * bandCalibration[bandCalibrationOffset] + bandCalibration[bandCalibrationOffset + 1u]'
    : staticCalibration
      ? 'raw * BAND_SCALE + BAND_OFFSET'
      : undefined;
  return createWGSLKernelNode(graph, {
    id,
    operation: TILED_INFERENCE_OPERATION,
    variant: 'extract',
    invocationCount: tileCellCount,
    bindings,
    constants: {
      TILE_WIDTH: width,
      SOURCE_WIDTH: window.inputGrid.width,
      SOURCE_LEFT: tile.bounds[0] - window.inputBounds[0],
      SOURCE_TOP: tile.bounds[1] - window.inputBounds[1],
      CHANNEL_OFFSET: channel * tileCellCount,
      ...(hasNoData ? {NO_DATA: Math.fround(band.noDataValue!)} : {}),
      ...(staticCalibration
        ? {BAND_SCALE: Math.fround(scale), BAND_OFFSET: Math.fround(offset)}
        : {})
    },
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
override TILE_WIDTH: u32;
override SOURCE_WIDTH: u32;
override SOURCE_LEFT: u32;
override SOURCE_TOP: u32;
override CHANNEL_OFFSET: u32;
${hasNoData ? 'override NO_DATA: f32;' : ''}
${staticCalibration ? 'override BAND_SCALE: f32; override BAND_OFFSET: f32;' : ''}`,
    body: /* wgsl */ `
let sourceIndex = (SOURCE_TOP + index / TILE_WIDTH) * SOURCE_WIDTH + SOURCE_LEFT + index % TILE_WIDTH;
let raw = sourceValues[sourceValuesOffset + sourceIndex];
var value = 0.0;
var valid = false;
if (isFiniteValue(raw)
  ${dynamicNoData ? '&& (bandCalibration[bandCalibrationOffset + 3u] == 0.0 || raw != bandCalibration[bandCalibrationOffset + 2u])' : ''}
  ${hasNoData ? '&& raw != NO_DATA' : ''}
  ${band.validity ? '&& sourceValidity[sourceValidityOffset + sourceIndex] != 0u' : ''}) {
  let calibrated = ${adjusted ?? 'raw'};
  valid = isFiniteValue(calibrated);
  value = select(0.0, calibrated, valid);
}
tileInput[tileInputOffset + CHANNEL_OFFSET + index] = value;
tileValidity[tileValidityOffset + CHANNEL_OFFSET + index] = u32(valid);`
  });
}

const BLEND_RAMP: Readonly<Record<Exclude<GPUTiledInferenceBlend, 'none'>, string>> = {
  linear: 'fraction',
  cosine: 'pow(sin(1.5707963267948966 * fraction), 2.0)',
  gaussian: 'exp(-4.0 * (1.0 - fraction) * (1.0 - fraction))'
};

export function createTileBlendNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  prediction: GraphDataView<'float32'>,
  output: GPUTiledInferenceOutput,
  correction: GraphDataView<'float32'>,
  channelCount: number,
  tile: GPUTiledInferenceTile,
  window: GPUTiledInferenceWindow,
  halo: number,
  guard: number,
  blend: GPUTiledInferenceBlend,
  rasterWidth: number,
  rasterHeight: number
) {
  const [tileLeft, tileTop, tileRight, tileBottom] = tile.bounds;
  const [windowLeft, windowTop, windowRight, windowBottom] = window.outputBounds;
  const left = Math.max(tileLeft, windowLeft);
  const top = Math.max(tileTop, windowTop);
  const width = Math.min(tileRight, windowRight) - left;
  const height = Math.min(tileBottom, windowBottom) - top;
  const hasRamp = halo > guard && blend !== 'none';
  const hasInternalEdge =
    tileLeft > 0 || tileTop > 0 || tileRight < rasterWidth || tileBottom < rasterHeight;

  const edges = [
    {internal: tileLeft > 0, distance: 'tileColumn'},
    {internal: tileRight < rasterWidth, distance: 'TILE_WIDTH - 1u - tileColumn'},
    {internal: tileTop > 0, distance: 'tileRow'},
    {internal: tileBottom < rasterHeight, distance: `${tile.grid.height - 1}u - tileRow`}
  ].filter(edge => edge.internal);

  return createWGSLKernelNode(graph, {
    id,
    operation: TILED_INFERENCE_OPERATION,
    variant: `stitch-${blend}`,
    invocationCount: width * height,
    bindings: [
      {name: 'prediction', view: prediction, type: 'f32', access: 'read'},
      {name: 'mosaic', view: output.values, type: 'f32', access: 'read_write'},
      {name: 'correction', view: correction, type: 'f32', access: 'read_write'},
      {name: 'weightSum', view: output.weightSum, type: 'f32', access: 'read_write'}
    ],
    constants: {
      INTERSECTION_WIDTH: width,
      TILE_WIDTH: tile.grid.width,
      TILE_LEFT: left - tileLeft,
      TILE_TOP: top - tileTop,
      WINDOW_WIDTH: window.outputGrid.width,
      WINDOW_LEFT: left - windowLeft,
      WINDOW_TOP: top - windowTop,
      TILE_CELL_COUNT: tile.grid.width * tile.grid.height,
      WINDOW_CELL_COUNT: window.outputGrid.width * window.outputGrid.height,
      CHANNEL_COUNT: channelCount
    },
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
override INTERSECTION_WIDTH: u32;
override TILE_WIDTH: u32;
override TILE_LEFT: u32;
override TILE_TOP: u32;
override WINDOW_WIDTH: u32;
override WINDOW_LEFT: u32;
override WINDOW_TOP: u32;
override TILE_CELL_COUNT: u32;
override WINDOW_CELL_COUNT: u32;
override CHANNEL_COUNT: u32;

// Recover the correction from integer significands. A float-only error transform can be
// reassociated to zero by the shader compiler, losing the small term before cancellation.
fn addWithRoundingCorrection(left: f32, right: f32) -> vec2<f32> {
  let sum = left + right;
  return vec2<f32>(sum, getAdditionRoundingError(left, right, sum));
}
${
  hasInternalEdge && hasRamp
    ? /* wgsl */ `
fn getEdgeWeight(distance: u32) -> f32 {
  if (distance >= ${halo}u) { return 1.0; }
  let fraction = f32(distance - ${guard}u + 1u) / f32(${halo - guard + 1}u);
  return ${BLEND_RAMP[blend]};
}`
    : ''
}`,
    body: /* wgsl */ `
let column = index % INTERSECTION_WIDTH;
let row = index / INTERSECTION_WIDTH;
let tileColumn = TILE_LEFT + column;
let tileRow = TILE_TOP + row;
${guard > 0 ? edges.map(({distance}) => `if ((${distance}) < ${guard}u) { return; }`).join('\n') : ''}
var weight = 1.0;
${hasRamp ? edges.map(({distance}) => `weight = weight * getEdgeWeight(${distance});`).join('\n') : ''}
if (weight <= 0.0) { return; }
let tileIndex = tileRow * TILE_WIDTH + tileColumn;
let windowIndex = (WINDOW_TOP + row) * WINDOW_WIDTH + WINDOW_LEFT + column;
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  if (!isFiniteValue(prediction[predictionOffset + channel * TILE_CELL_COUNT + tileIndex])) {
    return;
  }
}
let previousWeight = weightSum[weightSumOffset + windowIndex];
let combinedWeight = previousWeight + weight;
let incomingFraction = weight / combinedWeight;
let previousFraction = previousWeight / combinedWeight;
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  let value = prediction[predictionOffset + channel * TILE_CELL_COUNT + tileIndex];
  let destination = channel * WINDOW_CELL_COUNT + windowIndex;
  if (previousWeight == 0.0) {
    mosaic[mosaicOffset + destination] = value;
    correction[correctionOffset + destination] = 0.0;
  } else {
    let previous = mosaic[mosaicOffset + destination];
    let previousCorrection = correction[correctionOffset + destination];
    let valueBits = bitcast<u32>(value);
    let previousBits = bitcast<u32>(previous);
    // Bypass arithmetic for equal predictions, preserving a seam-free model's exact float bits.
    if (valueBits == previousBits) {
      correction[correctionOffset + destination] = previousCorrection * previousFraction;
    } else {
      // With the same sign, anchor the update at the value with the larger weight.
      // Across zero, calculate both ratios directly to avoid cancellation in a complement.
      var terms: vec2<f32>;
      var deltaCorrection = 0.0;
      if (((valueBits ^ previousBits) & 0x80000000u) == 0u) {
        if (weight <= previousWeight) {
          let delta = addWithRoundingCorrection(value, -previous);
          terms = vec2<f32>(previous, delta.x * incomingFraction);
          deltaCorrection = delta.y * incomingFraction;
        } else {
          let delta = addWithRoundingCorrection(previous, -value);
          terms = vec2<f32>(value, delta.x * previousFraction);
          deltaCorrection = delta.y * previousFraction;
        }
      } else {
        terms = vec2<f32>(previous * previousFraction, value * incomingFraction);
      }
      let updated = addWithRoundingCorrection(terms.x, terms.y);
      let carry = updated.y + (deltaCorrection + previousCorrection * previousFraction);
      let normalized = addWithRoundingCorrection(updated.x, carry);
      mosaic[mosaicOffset + destination] = normalized.x;
      correction[correctionOffset + destination] = normalized.y;
    }
  }
}
weightSum[weightSumOffset + windowIndex] = combinedWeight;`
  });
}

export function createTileFinalizeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPUTiledInferenceOutput,
  correction: GraphDataView<'float32'>,
  cellCount: number,
  channelCount: number
) {
  const bindings: WGSLKernelBinding[] = [
    {name: 'mosaic', view: output.values, type: 'f32', access: 'read_write'},
    {name: 'correction', view: correction, type: 'f32', access: 'read'},
    {name: 'weightSum', view: output.weightSum, type: 'f32', access: 'read'},
    {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
  ];
  if (output.labels) {
    bindings.push({name: 'labels', view: output.labels, type: 'u32', access: 'read_write'});
  }
  return createWGSLKernelNode(graph, {
    id,
    operation: TILED_INFERENCE_OPERATION,
    variant: 'finalize',
    invocationCount: cellCount,
    bindings,
    constants: {CELL_COUNT: cellCount, CHANNEL_COUNT: channelCount},
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
override CELL_COUNT: u32;
override CHANNEL_COUNT: u32;`,
    body: /* wgsl */ `
if (weightSum[weightSumOffset + index] == 0.0) {
  for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
    mosaic[mosaicOffset + channel * CELL_COUNT + index] = getNaN();
  }
  validity[validityOffset + index] = 0u;
  ${output.labels ? 'labels[labelsOffset + index] = 0xffffffffu;' : ''}
  return;
}
validity[validityOffset + index] = 1u;
${output.labels ? 'var bestChannel = 0u; var bestValue = 0.0;' : ''}
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  let destination = channel * CELL_COUNT + index;
  let low = correction[correctionOffset + destination];
  var value = mosaic[mosaicOffset + destination];
  if (low != 0.0) {
    value += low;
    mosaic[mosaicOffset + destination] = value;
  }
  ${
    output.labels
      ? `if (channel == 0u || value > bestValue) {
    bestChannel = channel;
    bestValue = value;
  }`
      : ''
  }
}
${output.labels ? 'labels[labelsOffset + index] = bestChannel;' : ''}`
  });
}

export function createTileStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  status: GPUTiledInferenceStatus,
  tileCount: number,
  batchCount: number,
  budgetLimitedBatchCount: number,
  complete: boolean,
  approximation: boolean,
  preserveApproximation: boolean
) {
  const fields = [
    {name: 'tileCount', view: status.tileCount, value: tileCount},
    {name: 'batchCount', view: status.batchCount, value: batchCount},
    {
      name: 'budgetLimitedBatchCount',
      view: status.budgetLimitedBatchCount,
      value: budgetLimitedBatchCount
    },
    {name: 'complete', view: status.complete, value: Number(complete)},
    {name: 'approximation', view: status.approximation, value: Number(approximation)}
  ];
  return createWGSLKernelNode(graph, {
    id,
    operation: TILED_INFERENCE_OPERATION,
    variant: 'batch-status',
    invocationCount: 1,
    bindings: fields.map(({name, view}) => ({name, view, type: 'u32', access: 'read_write'})),
    declarations: fields.map(({name}) => `override ${name}Value: u32;`).join('\n'),
    constants: Object.fromEntries(fields.map(({name, value}) => [`${name}Value`, value])),
    body: fields
      .map(
        ({name}) =>
          `${name}[${name}Offset] ${name === 'approximation' && preserveApproximation ? '|=' : '='} ${name}Value;`
      )
      .join('\n')
  });
}
