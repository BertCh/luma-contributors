// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {
  getSortKeyBits,
  SEGMENT_WORKGROUP_SIZE
} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import type {
  GPURasterPredictionConfidenceCalibrationOutput,
  GPURasterPredictionConfidenceOutput
} from './gpu-raster-prediction-confidence';
import {PREDICTION_CONFIDENCE_ID} from './prediction-confidence-parameters';

export const CALIBRATION_CONTRIBUTION_WORD_COUNT = 3;
export const CALIBRATION_SUM_WORD_COUNT = 5;
/** Sort, segment offsets and compensated bin reduction, with headroom for published sort internals. */
export const CALIBRATION_SEGMENT_NODE_ALLOWANCE = 140;

export function getConfidenceCalibrationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    cellCount: number;
    classCount: number;
    binCount: number;
    labels: GraphDataView<'float32'>;
    meanProbability: GraphDataView<'float32'>;
    surface: GPURasterPredictionConfidenceOutput;
    output: GPURasterPredictionConfidenceCalibrationOutput;
  }
): GPUCommandNode<Parameters>[] {
  const {id, cellCount, classCount, binCount, labels, meanProbability, surface, output} = options;
  const operation = PREDICTION_CONFIDENCE_ID;
  const binKeys = createTransientView(graph, `${id}-bin-keys`, 'uint32', cellCount);
  const rows = createTransientView(graph, `${id}-calibration-rows`, 'uint32', cellCount);
  const sortedKeys = createTransientView(
    graph,
    `${id}-calibration-sorted-keys`,
    'uint32',
    cellCount
  );
  const sortedRows = createTransientView(
    graph,
    `${id}-calibration-sorted-rows`,
    'uint32',
    cellCount
  );
  const segmentOffsets = createTransientView(
    graph,
    `${id}-calibration-offsets`,
    'uint32',
    binCount + 1
  );
  const contributions = createTransientView(
    graph,
    `${id}-calibration-contributions`,
    'float32',
    cellCount * CALIBRATION_CONTRIBUTION_WORD_COUNT
  );
  const sums = createTransientView(
    graph,
    `${id}-calibration-sums`,
    'float32',
    binCount * CALIBRATION_SUM_WORD_COUNT
  );
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-calibration-contribute`,
      operation,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('labels', labels),
        getWGSLKernelBinding('meanProbability', meanProbability),
        getWGSLKernelBinding('validity', surface.validity),
        getWGSLKernelBinding('argmaxClass', surface.argmaxClass),
        getWGSLKernelBinding('maximumProbability', surface.maximumProbability),
        getWGSLKernelBinding('binKeys', binKeys, 'read_write'),
        getWGSLKernelBinding('rows', rows, 'read_write'),
        getWGSLKernelBinding('contributions', contributions, 'read_write')
      ],
      declarations: `${RASTER_FINITE_WGSL}
const BIN_COUNT = ${binCount}u;
const CLASS_COUNT = ${classCount}u;
const CELL_COUNT = ${cellCount}u;
fn confidenceBin(confidence: f32) -> u32 {
  // Compute floor(BIN_COUNT * confidence) exactly for the stored f32 confidence.
  // At most 64 bins times a 24-bit significand fit in u32. A floating multiply
  // could round up to a bin boundary for a confidence immediately below it.
  let bits = bitcast<u32>(confidence);
  let exponent = (bits >> 23u) & 255u;
  if (exponent <= 119u) { return 0u; }
  let significand = (bits & 0x7fffffu) | 0x800000u;
  return min((significand * BIN_COUNT) >> (150u - exponent), BIN_COUNT - 1u);
}`,
      body: `
rows[rowsOffset + index] = index;
let label = labels[labelsOffset + index];
if (validity[validityOffset + index] == 0u || !finite(label) || label < 0.0 || label >= f32(CLASS_COUNT)) {
  binKeys[binKeysOffset + index] = BIN_COUNT;
  return;
}
let confidence = maximumProbability[maximumProbabilityOffset + index];
binKeys[binKeysOffset + index] = confidenceBin(confidence);
let labelIndex = u32(label);
let correct = f32(argmaxClass[argmaxClassOffset + index] == labelIndex);
var squaredOtherProbabilities = 0.0;
var otherProbabilityMass = 0.0;
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  if (classIndex != labelIndex) {
    let probability = meanProbability[meanProbabilityOffset + classIndex * CELL_COUNT + index];
    otherProbabilityMass += probability;
    squaredOtherProbabilities += probability * probability;
  }
}
// The other classes carry the true-class deficit even when the true-class probability rounds to 1.
let row = contributionsOffset + index * ${CALIBRATION_CONTRIBUTION_WORD_COUNT}u;
contributions[row] = confidence;
contributions[row + 1u] = correct;
contributions[row + 2u] = squaredOtherProbabilities + otherProbabilityMass * otherProbabilityMass;`
    }),
    ...new GPUSort({
      id: `${id}-calibration-sort`,
      keys: binKeys,
      values: rows,
      outputKeys: sortedKeys,
      outputValues: sortedRows,
      keyBits: getSortKeyBits(binCount)
    }).getCommandNodes(graph),
    createSortedSegmentOffsetsNode(graph, {
      id: `${id}-calibration-segment-offsets`,
      operation,
      segmentCount: binCount,
      sortedKeys,
      segmentOffsets
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-calibration-reduce`,
      operation,
      workgroupSize: SEGMENT_WORKGROUP_SIZE,
      invocationCount: binCount * SEGMENT_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        getWGSLKernelBinding('segmentOffsets', segmentOffsets),
        getWGSLKernelBinding('sortedRows', sortedRows),
        getWGSLKernelBinding('contributions', contributions),
        getWGSLKernelBinding('sums', sums, 'read_write')
      ],
      declarations: `${ADDITION_ROUNDING_ERROR_WGSL}
const BIN_COUNT = ${binCount}u;
const LANE_COUNT = ${SEGMENT_WORKGROUP_SIZE}u;
var<workgroup> partials: array<vec4f, LANE_COUNT>;
var<workgroup> residualCorrections: array<f32, LANE_COUNT>;`,
      body: `
if (workgroupIndex >= BIN_COUNT) { return; }
let bin = workgroupIndex;
let begin = segmentOffsets[segmentOffsetsOffset + bin];
let end = segmentOffsets[segmentOffsetsOffset + bin + 1u];
let upperEdge = f32(bin + 1u) / f32(BIN_COUNT);
var partial = vec4f(0.0);
var correction = 0.0;
for (var row = begin + localInvocationIndex; row < end; row += LANE_COUNT) {
  let source = contributionsOffset + sortedRows[sortedRowsOffset + row] * ${CALIBRATION_CONTRIBUTION_WORD_COUNT}u;
  let confidence = contributions[source];
  let correct = contributions[source + 1u];
  let residual = correct - confidence;
  let rounded = partial.w + residual;
  correction += getAdditionRoundingError(correct, -confidence, residual)
    + getAdditionRoundingError(partial.w, residual, rounded);
  partial += vec4f(upperEdge - confidence, correct, contributions[source + 2u], 0.0);
  partial.w = rounded;
}
partials[localInvocationIndex] = partial;
residualCorrections[localInvocationIndex] = correction;
workgroupBarrier();
for (var stride = LANE_COUNT / 2u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    let other = localInvocationIndex + stride;
    let first = partials[localInvocationIndex];
    let second = partials[other];
    let rounded = first + second;
    residualCorrections[localInvocationIndex] += residualCorrections[other]
      + getAdditionRoundingError(first.w, second.w, rounded.w);
    partials[localInvocationIndex] = rounded;
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u) {
  let sum = partials[0];
  sums[sumsOffset + bin] = f32(end - begin);
  sums[sumsOffset + BIN_COUNT + bin] = sum.x;
  sums[sumsOffset + 2u * BIN_COUNT + bin] = sum.y;
  sums[sumsOffset + 3u * BIN_COUNT + bin] = sum.w + residualCorrections[0];
  sums[sumsOffset + 4u * BIN_COUNT + bin] = sum.z;
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-calibration-publish`,
      operation,
      invocationCount: binCount,
      bindings: [
        getWGSLKernelBinding('sums', sums),
        getWGSLKernelBinding('binCounts', output.binCounts, 'read_write'),
        getWGSLKernelBinding('meanConfidence', output.meanConfidence, 'read_write'),
        getWGSLKernelBinding('accuracy', output.accuracy, 'read_write'),
        getWGSLKernelBinding('validCount', output.validCount, 'read_write'),
        getWGSLKernelBinding(
          'expectedCalibrationError',
          output.expectedCalibrationError,
          'read_write'
        ),
        getWGSLKernelBinding(
          'maximumCalibrationError',
          output.maximumCalibrationError,
          'read_write'
        ),
        getWGSLKernelBinding('brierScore', output.brierScore, 'read_write')
      ],
      declarations: `${RASTER_FINITE_WGSL}
const BIN_COUNT = ${binCount}u;`,
      body: `
let count = sums[sumsOffset + index];
let nan = missing();
binCounts[binCountsOffset + index] = u32(count);
let upperEdge = f32(index + 1u) / f32(BIN_COUNT);
let confidence = upperEdge - sums[sumsOffset + BIN_COUNT + index] / max(count, 1.0);
meanConfidence[meanConfidenceOffset + index] = select(nan, confidence, count > 0.0);
accuracy[accuracyOffset + index] = select(nan, sums[sumsOffset + 2u * BIN_COUNT + index] / max(count, 1.0), count > 0.0);
if (index != 0u) { return; }
var support = 0.0;
var gapSum = 0.0;
var maximumGap = 0.0;
var brierSum = 0.0;
for (var bin = 0u; bin < BIN_COUNT; bin++) {
  let binSupport = sums[sumsOffset + bin];
  if (binSupport > 0.0) {
    let gap = abs(sums[sumsOffset + 3u * BIN_COUNT + bin]);
    support += binSupport;
    gapSum += gap;
    maximumGap = max(maximumGap, gap / binSupport);
    brierSum += sums[sumsOffset + 4u * BIN_COUNT + bin];
  }
}
validCount[validCountOffset] = u32(support);
expectedCalibrationError[expectedCalibrationErrorOffset] = select(nan, gapSum / max(support, 1.0), support > 0.0);
maximumCalibrationError[maximumCalibrationErrorOffset] = select(nan, maximumGap, support > 0.0);
brierScore[brierScoreOffset] = select(nan, brierSum / max(support, 1.0), support > 0.0);`
    })
  ];
}
