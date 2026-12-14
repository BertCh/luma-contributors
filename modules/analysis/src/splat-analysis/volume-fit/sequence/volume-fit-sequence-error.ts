// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {VOLUME_SPLAT_FIT_REDUCTION_NODE_ALLOWANCE} from '../volume-fit-nodes';
import type {GPUVolumeSplatFitSequenceOutput} from './gpu-volume-splat-fit-sequence';

export const VOLUME_SPLAT_FIT_SEQUENCE_ERROR_NODE_ALLOWANCE =
  2 + 4 * VOLUME_SPLAT_FIT_REDUCTION_NODE_ALLOWANCE;

const MAXIMUM_WORD = 0;
const SCALED_SQUARES_WORD = 1;
const VALID_COUNT_WORD = 2;
const PRECISION_LIMITED_WORD = 3;
export const VOLUME_SPLAT_FIT_SEQUENCE_ERROR_WORD_COUNT = PRECISION_LIMITED_WORD + 1;

/** @internal Aggregate clipped-tile error statistics without re-evaluating splats. */
export function getVolumeSplatFitSequenceErrorNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {densityScale, error, frameError}: GPUVolumeSplatFitSequenceOutput,
  tileScaledSquares: GraphDataView<'float32'>
): readonly GPUCommandNode<Parameters>[] {
  // Keep the reduced scalars in one binding for the publication kernel. Reductions write
  // one typed, non-overlapping word each, in separate dispatches.
  const metrics = createTransientView(
    graph,
    `${id}-reduced-error`,
    'uint32',
    VOLUME_SPLAT_FIT_SEQUENCE_ERROR_WORD_COUNT
  );
  const wordView = <Format extends 'float32' | 'uint32'>(format: Format, word: number) =>
    graph.createDataView(metrics.buffer, {
      format,
      length: 1,
      byteOffset: word * Uint32Array.BYTES_PER_ELEMENT
    });
  const weightedSquares = createTransientView(
    graph,
    `${id}-weighted-error-squares`,
    'float32',
    error.validCount.length
  );
  const binding = getWGSLKernelBinding;
  return [
    ...new GPUReduction({
      id: `${id}-maximum-error`,
      operation: 'max',
      input: error.maximumAbsoluteError,
      mask: error.validCount,
      output: wordView('float32', MAXIMUM_WORD)
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-error-valid-count`,
      operation: 'sum',
      input: error.validCount,
      output: wordView('uint32', VALID_COUNT_WORD)
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-error-precision-limited`,
      operation: 'max',
      input: error.precisionLimited,
      output: wordView('uint32', PRECISION_LIMITED_WORD)
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-weight-tile-errors`,
      operation: 'GPUVolumeSplatFitSequence',
      variant: 'weight-tile-errors',
      invocationCount: error.validCount.length,
      bindings: [
        binding('metrics', metrics),
        binding('tileMaximumError', error.maximumAbsoluteError),
        binding('tileScaledSquares', tileScaledSquares),
        binding('weightedSquares', weightedSquares, 'read_write')
      ],
      // Convert each tile's scaled sum of squares to units of the whole-frame maximum.
      // Empty or exact tiles have zero scaled squares. Limited tiles invalidate the full metric.
      body: `let maximum = bitcast<f32>(metrics[metricsOffset + ${MAXIMUM_WORD}u]);
  let squares = tileScaledSquares[tileScaledSquaresOffset + index];
  var weightedSquare = 0.0;
  if (squares > 0.0 && maximum > 0.0 && metrics[metricsOffset + ${PRECISION_LIMITED_WORD}u] == 0u) {
    let ratio = tileMaximumError[tileMaximumErrorOffset + index] / maximum;
    weightedSquare = squares * ratio * ratio;
  }
  weightedSquares[weightedSquaresOffset + index] = weightedSquare;`
    }),
    ...new GPUReduction({
      id: `${id}-error-scaled-squares`,
      operation: 'sum',
      input: weightedSquares,
      output: wordView('float32', SCALED_SQUARES_WORD)
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-frame-error`,
      operation: 'GPUVolumeSplatFitSequence',
      variant: 'publish-frame-error',
      invocationCount: 1,
      bindings: [
        binding('metrics', metrics),
        binding('densityScale', densityScale),
        binding('maximumError', frameError.maximumAbsoluteError, 'read_write'),
        binding('rootMeanSquaredError', frameError.rootMeanSquaredError, 'read_write'),
        binding('peakSignalToNoiseRatio', frameError.peakSignalToNoiseRatio, 'read_write'),
        binding('validCount', frameError.validCount, 'read_write'),
        binding('precisionLimited', frameError.precisionLimited, 'read_write')
      ],
      declarations: GET_NAN_WGSL,
      body: `let count = metrics[metricsOffset + ${VALID_COUNT_WORD}u];
  let maximumBits = metrics[metricsOffset + ${MAXIMUM_WORD}u];
  let maximum = bitcast<f32>(maximumBits);
  var limited = metrics[metricsOffset + ${PRECISION_LIMITED_WORD}u];
  var rmsFactor = 0.0;
  if (count != 0u && limited == 0u && maximumBits != 0u) {
    let scaledSquares = bitcast<f32>(metrics[metricsOffset + ${SCALED_SQUARES_WORD}u]);
    rmsFactor = sqrt(scaledSquares / f32(count));
    // Detect an RMSE below the float32 normal range before the product can flush to zero.
    let minimumNormal = bitcast<f32>(0x00800000u);
    if (rmsFactor == 0.0 || maximum < minimumNormal / min(rmsFactor, 1.0)) {
      limited = 1u;
    }
  }
  validCount[validCountOffset] = count;
  precisionLimited[precisionLimitedOffset] = limited;
  if (count == 0u || limited != 0u) {
    maximumError[maximumErrorOffset] = getNaN();
    rootMeanSquaredError[rootMeanSquaredErrorOffset] = getNaN();
    peakSignalToNoiseRatio[peakSignalToNoiseRatioOffset] = getNaN();
    return;
  }
  maximumError[maximumErrorOffset] = maximum;
  if (maximumBits == 0u) {
    rootMeanSquaredError[rootMeanSquaredErrorOffset] = 0.0;
    var infinityBits = 0x7f800000u;
    peakSignalToNoiseRatio[peakSignalToNoiseRatioOffset] = bitcast<f32>(infinityBits);
    return;
  }
  rootMeanSquaredError[rootMeanSquaredErrorOffset] = maximum * rmsFactor;
  peakSignalToNoiseRatio[peakSignalToNoiseRatioOffset] =
    6.020599913 * (log2(densityScale[densityScaleOffset]) - log2(maximum) - log2(rmsFactor));`
    })
  ];
}
