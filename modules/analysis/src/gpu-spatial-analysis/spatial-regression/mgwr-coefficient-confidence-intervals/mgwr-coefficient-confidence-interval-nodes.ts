// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  DEFAULT_MGWR_COEFFICIENT_CONFIDENCE_LEVEL,
  type GPUMGWRCoefficientConfidenceInterval
} from './mgwr-coefficient-confidence-interval-parameters';

const OPERATION = 'GPUMultiscaleGeographicallyWeightedRegression';

/** @internal Draw-major coefficients and one budget flag per refit, fully overwritten on replay. */
export type MGWRCoefficientResampleWorkspace = {
  coefficients: GraphDataView<'float32'>;
  iterationLimits: GraphDataView<'uint32'>;
};

/** @internal Match a draw to the original sample and mark any missing included response. */
export function createMGWRCoefficientResampleInputNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    originalRowStatus: GraphDataView<'uint32'>;
    response: GraphDataView<'float32'>;
    matchedResponse: GraphDataView<'float32'>;
    missingResponse: GraphDataView<'uint32'>;
    excludedCode: number;
  }
) {
  const {id, originalRowStatus, response, matchedResponse, missingResponse, excludedCode} = props;
  return [
    createFillNode(graph, {
      id: `${id}-reset-missing-response`,
      operation: OPERATION,
      view: missingResponse,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-match-original-sample`,
      operation: OPERATION,
      variant: 'match-original-sample',
      invocationCount: response.length,
      bindings: [
        {name: 'originalRowStatus', view: originalRowStatus, type: 'u32', access: 'read'},
        {name: 'response', view: response, type: 'f32', access: 'read'},
        {name: 'matchedResponse', view: matchedResponse, type: 'f32', access: 'read_write'},
        {name: 'missingResponse', view: missingResponse, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: `${GET_NAN_WGSL}\n${IS_FINITE_BITS_WGSL}`,
      body: `let included = originalRowStatus[originalRowStatusOffset + index] != ${excludedCode}u;
let value = response[responseOffset + index];
matchedResponse[matchedResponseOffset + index] = select(getNaN(), value, included);
if (included && !isFiniteBits(value)) {
  atomicOr(&missingResponse[missingResponseOffset], 1u);
}`
    })
  ];
}

/** @internal Capture one converged coupled refit without reading its results back. */
export function createMGWRCoefficientResampleCaptureNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    resampleIndex: number;
    coefficientCount: number;
    columnCount: number;
    initialSurface: GraphDataView<'float32'>;
    alternateSurface: GraphDataView<'float32'>;
    rowStatus: GraphDataView<'uint32'>;
    state: GraphDataView<'uint32'>;
    searchLimits: GraphDataView<'uint32'>;
    workspace: MGWRCoefficientResampleWorkspace;
    convergedCode: number;
    iterationLimitCode: number;
  }
) {
  const {id, resampleIndex, coefficientCount, columnCount, workspace} = props;
  return createWGSLKernelNode(graph, {
    id: `${id}-capture`,
    operation: OPERATION,
    variant: 'capture-coefficient-resample',
    invocationCount: coefficientCount,
    bindings: [
      {name: 'initialSurface', view: props.initialSurface, type: 'f32', access: 'read'},
      {name: 'alternateSurface', view: props.alternateSurface, type: 'f32', access: 'read'},
      {name: 'rowStatus', view: props.rowStatus, type: 'u32', access: 'read'},
      {name: 'state', view: props.state, type: 'u32', access: 'read'},
      {name: 'searchLimits', view: props.searchLimits, type: 'u32', access: 'read'},
      {name: 'drawCoefficients', view: workspace.coefficients, type: 'f32', access: 'read_write'},
      {name: 'iterationLimits', view: workspace.iterationLimits, type: 'u32', access: 'read_write'}
    ],
    declarations: `${GET_NAN_WGSL}
override RESAMPLE_INDEX: u32;`,
    constants: {RESAMPLE_INDEX: resampleIndex},
    // The MGWR predictor limit bounds the search flag scan to 25 design columns.
    body: `var searchLimit = 0u;
for (var column = 0u; column < ${columnCount}u; column++) {
  searchLimit |= searchLimits[searchLimitsOffset + column];
}
let rowCode = rowStatus[rowStatusOffset + index / ${columnCount}u];
let usable = rowCode == ${props.convergedCode}u && searchLimit == 0u;
let destination = drawCoefficientsOffset + RESAMPLE_INDEX * ${coefficientCount}u + index;
var coefficient = getNaN();
if (usable) {
  // Only completed sweeps swapped the actual surfaces, once per component.
  let componentUpdates = state[stateOffset + 1u] * ${columnCount}u;
  coefficient = select(initialSurface[initialSurfaceOffset + index],
    alternateSurface[alternateSurfaceOffset + index], (componentUpdates & 1u) != 0u);
}
drawCoefficients[destination] = coefficient;
if (index == 0u) {
  iterationLimits[iterationLimitsOffset + RESAMPLE_INDEX] =
    select(0u, 1u, searchLimit != 0u || state[stateOffset] == ${props.iterationLimitCode}u);
}`
  });
}

/** @internal Sort each coefficient's bounded draws and publish the equal-tailed type-7 interval. */
export function createMGWRCoefficientConfidenceIntervalNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  coefficientCount: number,
  interval: GPUMGWRCoefficientConfidenceInterval,
  workspace: MGWRCoefficientResampleWorkspace
) {
  const {parameters, output} = interval;
  const resampleCount = interval.responses.length;
  return createWGSLKernelNode(graph, {
    id: `${id}-coefficient-confidence-interval`,
    operation: OPERATION,
    variant: 'coefficient-confidence-interval',
    invocationCount: coefficientCount,
    bindings: [
      {name: 'drawCoefficients', view: workspace.coefficients, type: 'f32', access: 'read'},
      {name: 'iterationLimits', view: workspace.iterationLimits, type: 'u32', access: 'read'},
      ...(parameters
        ? [{name: 'level', view: parameters, type: 'f32' as const, access: 'read' as const}]
        : []),
      {name: 'bounds', view: output.bounds, type: 'f32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
      {name: 'validCount', view: output.validCount, type: 'u32', access: 'read_write'},
      {
        name: 'iterationLimitReached',
        view: output.status.iterationLimitReached,
        type: 'u32',
        access: 'read_write'
      }
    ],
    declarations: `${GET_NAN_WGSL}
${IS_FINITE_BITS_WGSL}
fn interpolateOrderStatistics(endpoint: f32, inward: f32, fraction: f32) -> f32 {
  if ((endpoint < 0.0 && inward > 0.0) || (endpoint > 0.0 && inward < 0.0)) {
    return (1.0 - fraction) * endpoint + fraction * inward;
  }
  return clamp(endpoint + (inward - endpoint) * fraction, min(endpoint, inward), max(endpoint, inward));
}`,
    // A private insertion sort spans at most MGWR_MAXIMUM_RESAMPLE_COUNT = 32 draws.
    body: `if (index == 0u) {
  var hitLimit = 0u;
  for (var draw = 0u; draw < ${resampleCount}u; draw++) {
    hitLimit |= iterationLimits[iterationLimitsOffset + draw];
  }
  iterationLimitReached[iterationLimitReachedOffset] = hitLimit;
}
var sorted: array<f32, ${resampleCount}>;
var count = 0u;
for (var draw = 0u; draw < ${resampleCount}u; draw++) {
  let coefficient = drawCoefficients[drawCoefficientsOffset + draw * ${coefficientCount}u + index];
  if (!isFiniteBits(coefficient)) { continue; }
  var rank = count;
  while (rank > 0u) {
    let preceding = sorted[rank - 1u];
    if (preceding <= coefficient) { break; }
    sorted[rank] = preceding;
    rank -= 1u;
  }
  sorted[rank] = coefficient;
  count += 1u;
}
let result = boundsOffset + 2u * index;
validCount[validCountOffset + index] = count;
bounds[result] = getNaN();
bounds[result + 1u] = getNaN();
validity[validityOffset + index] = 0u;
let confidenceLevel: f32 = ${parameters ? 'level[levelOffset]' : DEFAULT_MGWR_COEFFICIENT_CONFIDENCE_LEVEL};
let levelBits = bitcast<u32>(confidenceLevel);
if (count != ${resampleCount}u || levelBits == 0u || levelBits > 0x3f800000u) { return; }
let lastRank = count - 1u;
// Measure both ranks inward from their respective ends. Subtracting the tail
// from lastRank in float32 can erase a small but nonzero interpolation weight.
let tailPosition = (0.5 - 0.5 * confidenceLevel) * f32(lastRank);
let tailRank = u32(tailPosition);
let nextRank = tailRank + 1u;
let fraction = tailPosition - f32(tailRank);
bounds[result] = interpolateOrderStatistics(sorted[tailRank], sorted[nextRank], fraction);
bounds[result + 1u] = interpolateOrderStatistics(sorted[lastRank - tailRank], sorted[lastRank - nextRank], fraction);
validity[validityOffset + index] = 1u;`
  });
}
