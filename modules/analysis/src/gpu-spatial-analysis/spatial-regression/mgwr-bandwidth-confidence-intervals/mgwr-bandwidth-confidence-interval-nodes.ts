// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLDispatchGate
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  DEFAULT_MGWR_BANDWIDTH_CONFIDENCE_LEVEL,
  type GPUMGWRBandwidthConfidenceInterval
} from './mgwr-bandwidth-confidence-interval-parameters';

const OPERATION = 'GPUMultiscaleGeographicallyWeightedRegression';
const EVALUATION_FIELD_COUNT = 2;
const BACKFIT_ITERATION_LIMIT = 3;
const BACKFIT_CONVERGED = 0;

/** @internal Float32 element count for packed (bandwidth, AICc) pairs. */
export function getMGWRBandwidthEvaluationLength(columnCount: number, tableRowCount: number) {
  return columnCount * tableRowCount * EVALUATION_FIELD_COUNT;
}

/** @internal Keep the most recent table per column before selection reuses its workspace. */
export function createMGWRBandwidthEvaluationCaptureNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    column: number;
    table: GraphDataView<'float32'>;
    tableRowCount: number;
    tableStride: number;
    gate: WGSLDispatchGate<Parameters>;
    evaluations: GraphDataView<'float32'>;
  }
) {
  const {id, column, table, tableRowCount, tableStride, gate, evaluations} = props;
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    variant: 'capture-bandwidth-evaluations',
    invocationCount: tableRowCount,
    ...gate.getGate(0),
    bindings: [
      {name: 'table', view: table, type: 'f32', access: 'read'},
      {name: 'evaluations', view: evaluations, type: 'f32', access: 'read_write'}
    ],
    body: `let source = tableOffset + index * ${tableStride}u;
let destination = evaluationsOffset + ${getMGWRBandwidthEvaluationLength(column, tableRowCount)}u + index * ${EVALUATION_FIELD_COUNT}u;
evaluations[destination] = table[source];
evaluations[destination + 1u] = table[source + 1u];`
  });
}

/** @internal Compute the AICc-ranked confidence set for each column and publish its hull. */
export function createMGWRBandwidthConfidenceIntervalNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    columnCount: number;
    tableRowCount: number;
    state: GraphDataView<'uint32'>;
    workingParameters: GraphDataView<'float32'>;
    evaluations: GraphDataView<'float32'>;
    interval: GPUMGWRBandwidthConfidenceInterval;
  }
) {
  const {id, columnCount, tableRowCount, state, workingParameters, evaluations, interval} = props;
  return createWGSLKernelNode(graph, {
    id: `${id}-bandwidth-confidence-interval`,
    operation: OPERATION,
    variant: 'bandwidth-confidence-interval',
    invocationCount: columnCount,
    bindings: [
      {name: 'state', view: state, type: 'u32', access: 'read'},
      {name: 'workingParameters', view: workingParameters, type: 'f32', access: 'read'},
      {name: 'evaluations', view: evaluations, type: 'f32', access: 'read'},
      ...(interval.parameters
        ? [
            {
              name: 'level',
              view: interval.parameters,
              type: 'f32' as const,
              access: 'read' as const
            }
          ]
        : []),
      {name: 'bounds', view: interval.output.bounds, type: 'f32', access: 'read_write'},
      {name: 'validity', view: interval.output.validity, type: 'u32', access: 'read_write'}
    ],
    declarations: `${GET_NAN_WGSL}
${IS_FINITE_BITS_WGSL}
// Halving each score before subtracting keeps even opposite finite float32 extremes in range.
fn akaikeWeight(score: f32, minimumScore: f32) -> f32 {
  return exp(0.5 * minimumScore - 0.5 * score);
}`,
    // One lane per column with at most 32 grid candidates or 64 golden rounds plus two
    // initial extra evaluations, bounded by the existing MGWR construction checks.
    body: `let result = boundsOffset + 2u * index;
bounds[result] = getNaN();
bounds[result + 1u] = getNaN();
validity[validityOffset + index] = 0u;
let code = state[stateOffset];
let confidenceLevel: f32 = ${interval.parameters ? 'level[levelOffset]' : DEFAULT_MGWR_BANDWIDTH_CONFIDENCE_LEVEL};
let levelBits = bitcast<u32>(confidenceLevel);
// Positive float32 bit patterns through 1.0 also admit positive subnormal levels.
if ((code != ${BACKFIT_CONVERGED}u && code != ${BACKFIT_ITERATION_LIMIT}u) ||
    state[stateOffset + 1u] == 0u || levelBits == 0u || levelBits > 0x3f800000u) {
  return;
}
let columnStart = evaluationsOffset + index * ${getMGWRBandwidthEvaluationLength(1, tableRowCount)}u;
// The working parameter view holds the backfit tolerance before the selected bandwidths.
let selectedBandwidth = workingParameters[workingParametersOffset + 1u + index];
var ranked: array<vec2<f32>, ${tableRowCount}>;
var count = 0u;
for (var row = 0u; row < ${tableRowCount}u; row++) {
  let entry = columnStart + row * ${EVALUATION_FIELD_COUNT}u;
  let bandwidth = evaluations[entry];
  let score = evaluations[entry + 1u];
  if (!isFiniteBits(bandwidth) || !(bandwidth > 0.0) || !isFiniteBits(score)) { continue; }
  // Identical represented bandwidths are the same model. Keep the first finite score.
  var duplicate = false;
  for (var rank = 0u; rank < count; rank++) {
    if (ranked[rank].x == bandwidth) { duplicate = true; break; }
  }
  if (duplicate) { continue; }
  var rank = count;
  while (rank > 0u) {
    let preceding = ranked[rank - 1u];
    let precedesOnTie = preceding.x == selectedBandwidth ||
      (bandwidth != selectedBandwidth && preceding.x < bandwidth);
    if (preceding.y < score || (preceding.y == score && precedesOnTie)) { break; }
    ranked[rank] = preceding;
    rank -= 1u;
  }
  ranked[rank] = vec2<f32>(bandwidth, score);
  count += 1u;
}
if (count == 0u) { return; }

let minimumScore = ranked[0].y;
var weights: array<f32, ${tableRowCount}>;
var totalWeight = 0.0;
var rank = count;
// Sum the weakest candidates first so individually small weights survive as a group.
while (rank > 0u) {
  rank -= 1u;
  let weight = akaikeWeight(ranked[rank].y, minimumScore);
  weights[rank] = weight;
  totalWeight += weight;
}
var prefixCount = count;
// The prefix reaches the requested level iff the discarded suffix fits in this tail.
// Sum the suffix directly to avoid subtracting a nearly full prefix from totalWeight.
// At full coverage keep every finite candidate, including weights that underflow.
if (confidenceLevel < 1.0) {
  let allowedTailWeight = (1.0 - confidenceLevel) * totalWeight;
  var tailWeight = 0.0;
  while (prefixCount > 1u) {
    let nextTailWeight = tailWeight + weights[prefixCount - 1u];
    if (nextTailWeight > allowedTailWeight) { break; }
    tailWeight = nextTailWeight;
    prefixCount -= 1u;
  }
}
var lower = ranked[0].x;
var upper = lower;
for (var member = 1u; member < prefixCount; member++) {
  lower = min(lower, ranked[member].x);
  upper = max(upper, ranked[member].x);
}
bounds[result] = lower;
bounds[result + 1u] = upper;
validity[validityOffset + index] = 1u;`
  });
}
