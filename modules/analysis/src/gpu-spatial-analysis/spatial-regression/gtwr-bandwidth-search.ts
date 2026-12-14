// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLDispatchGate
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateGPUStatusPort,
  type GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getLocalKernelWeightWGSL} from './local-weighted-least-squares-wgsl';
import {LOCAL_REGRESSION_PAIRS_WGSL} from './local-regression-pairs-wgsl';
import {
  createGoldenSectionIntervalNodes,
  getGoldenSectionIntervalNodeCount
} from './gwr-golden-section-nodes';

/** Bounded private neighbour list, including the focal observation and zero-distance ties. */
export const GPU_GTWR_MAXIMUM_NEIGHBOR_COUNT = 128;
/** Inflation that keeps the kth distance inside mgtwr's bisquare support. @internal */
export const GTWR_ADAPTIVE_BANDWIDTH_FACTOR = 1.0000001;
/** Nested searches unroll quadratically into command nodes; the shared node budget also applies. */
export const GPU_GTWR_MAXIMUM_SEARCH_ITERATIONS = 32;
/** Search bounds and stopping tolerances occupy six float32 words. */
export const GPU_GTWR_SEARCH_PARAMETER_LENGTH = 6;

/** Two operands up to this magnitude can be subtracted or added without overflowing. @internal */
export const GPU_GTWR_SAFE_COORDINATE_MAGNITUDE = 2 ** 126;

/** Scale before an extreme coordinate subtraction, with headroom for a bin reciprocal. @internal */
export const GTWR_EXTREME_COORDINATE_WGSL = /* wgsl */ `
// The maximum scaled span is below 2^125, so its reciprocal stays normal.
const GTWR_EXTREME_COORDINATE_SHIFT: i32 = 4i;

fn scaleGTWRExtremeCoordinate(value: f32) -> f32 {
  // Adjust the exponent in integer space so relaxed math cannot move scaling after subtraction.
  let bits = bitcast<u32>(value);
  let shift = u32(GTWR_EXTREME_COORDINATE_SHIFT) << 23u;
  // A value that would become subnormal is negligible compared with the extreme axis magnitude.
  if ((bits & 0x7f800000u) <= shift) { return 0.0; }
  return bitcast<f32>(bits - shift);
}
`;

/** Shared metric and kernel for dense, indexed, and multiscale GTWR. @internal */
export function getGTWRWeightWGSL(gaussianCutoff: number | null = null): string {
  return /* wgsl */ `
${getLocalKernelWeightWGSL(gaussianCutoff)}
${GTWR_EXTREME_COORDINATE_WGSL}
// Distances at or above 2^126 use units of 2^67, so even the largest possible weighted
// time difference (less than 2^193) fits. Other normal distances retain their original units.
const GTWR_SAFE_COORDINATE_MAGNITUDE: f32 = ${GPU_GTWR_SAFE_COORDINATE_MAGNITUDE};
const GTWR_EXTENDED_DISTANCE_EXPONENT: i32 = 67;
// Subnormal distances use units of 2^-128 so weighted time deltas stay normal.
const GTWR_TINY_DISTANCE_EXPONENT: i32 = -128;
// Smaller than any nonzero component exponent, even after applying sqrt(timeScale).
const GTWR_ZERO_DELTA_EXPONENT: i32 = -512;
struct GTWRDistance {
  value: f32,
  exponent: i32,
}

fn scaleGTWRTinyCoordinate(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude >= 0x00800000u) {
    return bitcast<f32>(bits + (64u << 23u));
  }
  let scaled = f32(magnitude) * 2.5849394142282115e-26; // 2^(64 - 149)
  return select(scaled, -scaled, (bits & 0x80000000u) != 0u);
}

fn getGTWRDelta(first: f32, second: f32) -> GTWRDistance {
  var shift = 0i;
  var delta: f32;
  if ((first < 0.0) != (second < 0.0) && max(abs(first), abs(second)) > GTWR_SAFE_COORDINATE_MAGNITUDE) {
    delta = scaleGTWRExtremeCoordinate(first) - scaleGTWRExtremeCoordinate(second);
    shift = GTWR_EXTREME_COORDINATE_SHIFT;
  } else if (max(bitcast<u32>(first) & 0x7fffffffu,
    bitcast<u32>(second) & 0x7fffffffu) < 0x0c800000u) {
    // Same-sign operands below 2^-102 can differ by a subnormal.
    delta = scaleGTWRTinyCoordinate(first) - scaleGTWRTinyCoordinate(second);
    shift = -64i;
  } else {
    delta = first - second;
  }
  if (delta == 0.0) { return GTWRDistance(0.0, GTWR_ZERO_DELTA_EXPONENT); }
  let parts = frexp(abs(delta));
  return GTWRDistance(parts.fract, parts.exp + shift);
}

fn getGTWRDistance(first: vec3f, second: vec3f, timeScale: f32) -> GTWRDistance {
  // Keep the original operation order when the sum of squares has headroom.
  let coordinateMagnitude = max(max(max(abs(first.x), abs(second.x)),
    max(abs(first.y), abs(second.y))), max(abs(first.z), abs(second.z)));
  let timeScaleBits = bitcast<u32>(timeScale) & 0x7fffffffu;
  if (coordinateMagnitude <= GTWR_SAFE_COORDINATE_MAGNITUDE &&
    (timeScaleBits == 0u || timeScaleBits >= 0x00800000u)) {
    let delta = first - second;
    let timeMagnitude = bitcast<u32>(delta.z) & 0x7fffffffu;
    let spatialMagnitude = max(bitcast<u32>(delta.x) & 0x7fffffffu, bitcast<u32>(delta.y) & 0x7fffffffu);
    if (spatialMagnitude <= 0x5e800000u &&
        ((timeMagnitude <= 0x5e800000u && timeScaleBits <= 0x3f800000u)
          || (timeMagnitude <= 0x53800000u && timeScaleBits <= 0x53800000u))) {
      let square = delta.x * delta.x + delta.y * delta.y + timeScale * delta.z * delta.z;
      // The upper guards (2^62, 2^40) protect squaring. Exponent bits also detect
      // a subnormal or flushed square from a distance whose length can still be normal.
      if (bitcast<u32>(square) >= 0x00800000u) {
        return GTWRDistance(sqrt(square), 0i);
      }
      if (bitcast<u32>(first.x) == bitcast<u32>(second.x) &&
          bitcast<u32>(first.y) == bitcast<u32>(second.y) &&
          (timeScaleBits == 0u || bitcast<u32>(first.z) == bitcast<u32>(second.z))) {
        return GTWRDistance(0.0, 0i);
      }
    }
  }
  let spatialX = getGTWRDelta(first.x, second.x);
  let spatialY = getGTWRDelta(first.y, second.y);
  var temporal = GTWRDistance(0.0, GTWR_ZERO_DELTA_EXPONENT);
  if (timeScaleBits != 0u) {
    temporal = getGTWRDelta(first.z, second.z);
    var scaleOperand = timeScale;
    var rootShift = 0i;
    if (timeScaleBits < 0x00800000u) {
      scaleOperand = scaleGTWRTinyCoordinate(timeScale);
      rootShift = -32i;
    }
    let scale = frexp(sqrt(scaleOperand));
    temporal.value *= scale.fract;
    temporal.exponent += scale.exp + rootShift;
  }
  if (max(max(spatialX.value, spatialY.value), temporal.value) == 0.0) {
    return GTWRDistance(0.0, 0i);
  }
  // Bring each weighted component into the largest component's units before squaring.
  let commonExponent = max(max(spatialX.exponent, spatialY.exponent), temporal.exponent);
  let scaledX = ldexp(spatialX.value, spatialX.exponent - commonExponent);
  let scaledY = ldexp(spatialY.value, spatialY.exponent - commonExponent);
  let scaledTime = ldexp(temporal.value, temporal.exponent - commonExponent);
  let lengthParts = frexp(sqrt(scaledX * scaledX + scaledY * scaledY + scaledTime * scaledTime));
  let distanceExponent = commonExponent + lengthParts.exp;
  if (distanceExponent < -125i) {
    return GTWRDistance(ldexp(lengthParts.fract, distanceExponent - GTWR_TINY_DISTANCE_EXPONENT), GTWR_TINY_DISTANCE_EXPONENT);
  }
  if (distanceExponent <= 126i) {
    return GTWRDistance(ldexp(lengthParts.fract, distanceExponent), 0i);
  }
  return GTWRDistance(ldexp(lengthParts.fract, distanceExponent - GTWR_EXTENDED_DISTANCE_EXPONENT), GTWR_EXTENDED_DISTANCE_EXPONENT);
}

fn gtwrDistanceLess(first: GTWRDistance, second: GTWRDistance) -> bool {
  if (first.value == 0.0 || second.value == 0.0) { return first.value < second.value; }
  return first.exponent < second.exponent || (first.exponent == second.exponent && first.value < second.value);
}

fn isValidGTWRBandwidth(bandwidth: GTWRDistance) -> bool {
  return bandwidth.value > 0.0 && isFiniteBits(bandwidth.value);
}

fn getGTWRFixedBandwidth(value: f32) -> GTWRDistance {
  let bits = bitcast<u32>(value);
  if (bits > 0u && bits < 0x00800000u) {
    // Convert the subnormal's integer units of 2^-149 to units of 2^-128.
    return GTWRDistance(f32(bits) * 4.76837158203125e-7, GTWR_TINY_DISTANCE_EXPONENT);
  }
  if (isFiniteBits(value) && value >= GTWR_SAFE_COORDINATE_MAGNITUDE) {
    return GTWRDistance(ldexp(value, -GTWR_EXTENDED_DISTANCE_EXPONENT), GTWR_EXTENDED_DISTANCE_EXPONENT);
  }
  return GTWRDistance(value, 0i);
}

fn getGTWRKernelWeight(distance: GTWRDistance, bandwidth: GTWRDistance, isBisquare: bool) -> f32 {
  if (distance.exponent == 0i && bandwidth.exponent == 0i${gaussianCutoff === null ? '' : ' && (isBisquare || bandwidth.value <= GTWR_SAFE_COORDINATE_MAGNITUDE / max(1.0, GAUSSIAN_CUTOFF))'}) {
    return getLocalKernelWeight(distance.value, bandwidth.value, isBisquare);
  }
  if (distance.value == 0.0) { return 1.0; }
  let distanceParts = frexp(distance.value);
  let bandwidthParts = frexp(bandwidth.value);
  let power = distanceParts.exp - bandwidthParts.exp + distance.exponent - bandwidth.exponent;
  // At this exponent either kernel has zero weight in float32. Avoid overflowing the ratio.
  if (power > 8i) { return 0.0; }
  let ratio = ldexp(distanceParts.fract / bandwidthParts.fract, power);
  return getLocalKernelWeight(ratio, 1.0, isBisquare);
}
`;
}

/** Compile-time search budget with per-frame bounds and tolerances. */
export type GPUGTWRBandwidthSearch = {
  parameters: GraphDataView<'float32'>;
  /** Maximum comparisons per scalar search, default 8, at most 32. */
  maximumIterations?: number;
};

/** @internal */
export function validateGTWRBandwidthSearch(
  id: string,
  search?: GPUGTWRBandwidthSearch,
  status?: GPUIterationStatusPort
): number {
  validateRequirement(id, !status || Boolean(search), 'output.status requires bandwidthSearch');
  if (!search) {
    return 0;
  }
  validateSinglePackedView(search.parameters, ['float32'], `${id} bandwidthSearch.parameters`);
  validateRequirement(
    id,
    search.parameters.length >= GPU_GTWR_SEARCH_PARAMETER_LENGTH,
    `bandwidthSearch.parameters must have at least ${GPU_GTWR_SEARCH_PARAMETER_LENGTH} values`
  );
  const iterations = search.maximumIterations ?? 8;
  validateCapacity(
    id,
    'bandwidthSearch.maximumIterations',
    iterations,
    1,
    GPU_GTWR_MAXIMUM_SEARCH_ITERATIONS
  );
  if (status) {
    validateGPUStatusPort(id, status);
  }
  return iterations;
}

/** Node count of a profile search; scalar objective conversion and publication included. @internal */
export function getGTWRBandwidthSearchNodeCount(iterations: number, fitNodes: number): number {
  return (
    getGoldenSectionIntervalNodeCount(
      iterations,
      getGoldenSectionIntervalNodeCount(iterations, fitNodes + 2) + 1
    ) + 1
  );
}

/** Initialize the shared private distance list after validating `count`. @internal */
export const GTWR_INITIALIZE_ADAPTIVE_DISTANCES_WGSL = /* wgsl */ `
  var distances: array<GTWRDistance, ${GPU_GTWR_MAXIMUM_NEIGHBOR_COUNT}>;
  for (var neighbor = 0u; neighbor < count; neighbor++) {
    distances[neighbor] = GTWRDistance(3.402823466e+38, GTWR_EXTENDED_DISTANCE_EXPONENT);
  }
`;

/** Insert a locally loaded `distance` into the sorted prefix of `count` candidates. @internal */
export const GTWR_INSERT_ADAPTIVE_DISTANCE_WGSL = /* wgsl */ `
    if (gtwrDistanceLess(distance, distances[count - 1u])) {
      var position = count - 1u;
      loop {
        if (position == 0u) { break; }
        if (!gtwrDistanceLess(distance, distances[position - 1u])) { break; }
        distances[position] = GTWRDistance(distances[position - 1u].value,
          distances[position - 1u].exponent);
        position--;
      }
      distances[position] = distance;
    }
`;

/** Return the inflated kth bandwidth after accounting for candidate availability. @internal */
export const GTWR_FINISH_ADAPTIVE_BANDWIDTH_WGSL = /* wgsl */ `
  // The inflation includes the kth distance in bisquare support. A zero kth distance
  // still gives zero bandwidth and a singular local fit.
  let kth = distances[count - 1u];
  return GTWRDistance(kth.value * ${GTWR_ADAPTIVE_BANDWIDTH_FACTOR}, kth.exponent);
`;

/** Adaptive bandwidth selection on usable space-time points, including the focal row. @internal */
export function getGTWRAdaptiveBandwidthWGSL(rows: number): string {
  return `
fn getAdaptiveBandwidth(focal: u32, requested: f32, timeScale: f32) -> GTWRDistance {
  if (!isFiniteBits(requested) || requested < 1.0 || requested != round(requested)
      || requested > ${GPU_GTWR_MAXIMUM_NEIGHBOR_COUNT}.0 || !isFiniteBits(timeScale) || timeScale < 0.0) { return GTWRDistance(getNaN(), 0i); }
  let count = u32(requested);
  ${GTWR_INITIALIZE_ADAPTIVE_DISTANCES_WGSL}
  let origin = pointsOffset + focal * 3u;
  if (!isFiniteBits(points[origin])) { return GTWRDistance(getNaN(), 0i); }
  var included = 0u;
  for (var row = 0u; row < ${rows}u; row++) {
    let base = pointsOffset + row * 3u;
    if (!isFiniteBits(points[base])) { continue; }
    included++;
    let distance = getGTWRDistance(
      vec3f(points[base], points[base + 1u], points[base + 2u]),
      vec3f(points[origin], points[origin + 1u], points[origin + 2u]), timeScale);
    ${GTWR_INSERT_ADAPTIVE_DISTANCE_WGSL}
  }
  if (included < count) { return GTWRDistance(getNaN(), 0i); }
  ${GTWR_FINISH_ADAPTIVE_BANDWIDTH_WGSL}
}`;
}

/**
 * Nested scalar golden-section searches, outer time scale and inner bandwidth. The evaluator
 * returns the usual GTWR summary; a candidate with singular rows cannot win by dropping data.
 * Invalid per-frame bounds publish NaN settings and do not run fits. @internal
 */
export function createGTWRBandwidthSearchNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    rows: number;
    adaptive: boolean;
    search: GPUGTWRBandwidthSearch;
    parameters: GraphDataView<'float32'>;
    parameterOffset?: number;
    status?: GPUIterationStatusPort;
    accumulateStatus?: boolean;
    evaluate: (
      parameters: GraphDataView<'float32'>,
      gate: WGSLDispatchGate<Parameters>,
      id: string
    ) => {
      nodes: readonly GPUCommandNode<Parameters>[];
      summary: GraphDataView<'float32'>;
    };
  }
): GPUCommandNode<Parameters>[] {
  const iterations = props.search.maximumIterations ?? 8;
  const interval = (
    axis: 0 | 1,
    id: string,
    parent: GraphDataView<'float32'> | undefined,
    evaluate: (
      value: GraphDataView<'float32'>,
      score: GraphDataView<'float32'>,
      enabled: GraphDataView<'float32'>,
      id: string
    ) => readonly GPUCommandNode<Parameters>[]
  ) =>
    createGoldenSectionIntervalNodes(graph, {
      id,
      bounds: props.search.parameters,
      axis,
      integer: axis === 0 && props.adaptive,
      maximumValue: axis === 0 && props.adaptive ? GPU_GTWR_MAXIMUM_NEIGHBOR_COUNT : undefined,
      maximumIterations: iterations,
      parent,
      evaluate
    });
  const outer = interval(
    1,
    `${props.id}-time-scale`,
    undefined,
    (timeScale, profileScore, outerState, outerId) => {
      const inner = interval(
        0,
        `${outerId}-bandwidth`,
        outerState,
        (bandwidth, score, enabled, innerId) => {
          const parameters = createTransientView(graph, `${innerId}-parameters`, 'float32', 4);
          const gate = createWGSLDispatchGate<Parameters>(graph, {
            id: `${innerId}-gate`,
            operation: 'GTWRBandwidthSearch',
            shapes: [[props.rows], [1]]
          });
          const evaluation = props.evaluate(parameters, gate, innerId);
          return [
            createWGSLKernelNode<Parameters>(graph, {
              id: `${innerId}-parameters`,
              operation: 'GTWRBandwidthSearch',
              invocationCount: 1,
              bindings: [
                {name: 'bandwidth', view: bandwidth, type: 'f32', access: 'read'},
                {name: 'timeScale', view: timeScale, type: 'f32', access: 'read'},
                {name: 'enabled', view: enabled, type: 'f32', access: 'read'},
                {name: 'parameters', view: parameters, type: 'f32', access: 'read_write'},
                gate.binding
              ],
              body: `parameters[parametersOffset] = bandwidth[bandwidthOffset];
  parameters[parametersOffset + 1u] = timeScale[timeScaleOffset];
  parameters[parametersOffset + 2u] = 0.0;
  parameters[parametersOffset + 3u] = 0.0;
  if (enabled[enabledOffset + 5u] > 0.5) { ${gate.armWGSL} }
  else { ${gate.disarmWGSL} }`
            }),
            ...evaluation.nodes,
            createWGSLKernelNode<Parameters>(graph, {
              id: `${innerId}-objective`,
              operation: 'GTWRBandwidthSearch',
              invocationCount: 1,
              ...gate.getGate(1),
              bindings: [
                {name: 'summary', view: evaluation.summary, type: 'f32', access: 'read'},
                {name: 'score', view: score, type: 'f32', access: 'read_write'}
              ],
              declarations: GET_NAN_WGSL,
              body: `score[scoreOffset] = select(getNaN(), summary[summaryOffset + 2u],
    summary[summaryOffset + 6u] == 0.0 && summary[summaryOffset + 4u] > 0.0);
  score[scoreOffset + 1u] = 0.0;
  score[scoreOffset + 2u] = 1.0;
  score[scoreOffset + 3u] = 0.0;`
            })
          ];
        }
      );
      return [
        ...inner.nodes,
        createWGSLKernelNode<Parameters>(graph, {
          id: `${outerId}-profile`,
          operation: 'GTWRBandwidthSearch',
          invocationCount: 1,
          bindings: [
            {name: 'result', view: inner.result, type: 'f32', access: 'read'},
            {name: 'score', view: profileScore, type: 'f32', access: 'read_write'}
          ],
          body: `score[scoreOffset] = result[resultOffset + 1u];
  score[scoreOffset + 1u] = result[resultOffset];
  score[scoreOffset + 2u] = result[resultOffset + 3u];
  score[scoreOffset + 3u] = result[resultOffset + 6u];`
        })
      ];
    }
  );
  const statusEntries = Object.entries(props.status ?? {}).filter(
    (entry): entry is [string, GraphDataView<'uint32'>] => Boolean(entry[1])
  );
  return [
    ...outer.nodes,
    createWGSLKernelNode<Parameters>(graph, {
      id: `${props.id}-selected-parameters`,
      operation: 'GTWRBandwidthSearch',
      invocationCount: 1,
      bindings: [
        {name: 'result', view: outer.result, type: 'f32', access: 'read'},
        {name: 'parameters', view: props.parameters, type: 'f32', access: 'read_write'},
        ...statusEntries.map(([name, view]) => ({
          name,
          view,
          type: 'u32' as const,
          access: 'read_write' as const
        }))
      ],
      body: `parameters[parametersOffset + ${props.parameterOffset ?? 0}u] = result[resultOffset + 2u];
  parameters[parametersOffset + ${(props.parameterOffset ?? 0) + 1}u] = result[resultOffset];
  ${statusEntries
    .map(([name]) => {
      const value =
        name === 'iterationCount'
          ? 'u32(result[resultOffset + 4u])'
          : name === 'converged'
            ? 'u32(result[resultOffset + 3u])'
            : 'u32(result[resultOffset + 6u])';
      return `${name}[${name}Offset] = ${props.accumulateStatus ? (name === 'iterationCount' ? `${name}[${name}Offset] + ${value}` : `${name === 'converged' ? 'min' : 'max'}(${name}[${name}Offset], ${value})`) : value};`;
    })
    .join('\n  ')}`
    })
  ];
}

/** Single-covariate, no-intercept local regression used to score an MGTWR partial residual. @internal */
export function createMGTWRComponentEvaluationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    rows: number;
    predictorCount: number;
    component: number;
    points: GraphDataView<'float32'>;
    predictors: GraphDataView<'float32'>;
    partial: GraphDataView<'float32'>;
    partialCorrections?: GraphDataView<'float32'>;
    parameters: GraphDataView<'float32'>;
    adaptive: boolean;
    bisquare: boolean;
    gate: WGSLDispatchGate<Parameters>;
  }
): {nodes: GPUCommandNode<Parameters>[]; summary: GraphDataView<'float32'>} {
  const {id, rows, gate} = props;
  const scratch = createTransientView(graph, `${id}-fit`, 'float32', rows * 4);
  const scoreScratch = createTransientView(graph, `${id}-score-fit`, 'float32', rows * 3);
  const residuals = createTransientView(graph, `${id}-residuals`, 'float32', rows);
  const summary = createTransientView(graph, `${id}-summary`, 'float32', 12);
  const design = (row: string) =>
    props.component === 0
      ? '1.0'
      : `predictors[predictorsOffset + ${row} * ${props.predictorCount}u + ${props.component - 1}u]`;
  return {
    summary,
    nodes: [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-fit`,
        operation: 'MGTWRComponentBandwidthSearch',
        invocationCount: rows,
        ...gate.getGate(0),
        bindings: [
          {name: 'points', view: props.points, type: 'f32', access: 'read'},
          {name: 'predictors', view: props.predictors, type: 'f32', access: 'read'},
          {name: 'partial', view: props.partial, type: 'f32', access: 'read'},
          ...(props.partialCorrections
            ? [
                {
                  name: 'partialCorrections',
                  view: props.partialCorrections,
                  type: 'f32',
                  access: 'read'
                } as const
              ]
            : []),
          {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
          {name: 'scratch', view: scratch, type: 'f32', access: 'read_write'}
        ],
        declarations: `${GET_NAN_WGSL}\n${IS_FINITE_BITS_WGSL}\n${getGTWRWeightWGSL()}\n${LOCAL_REGRESSION_PAIRS_WGSL}\n${props.adaptive ? getGTWRAdaptiveBandwidthWGSL(rows) : ''}
fn readPartialValue(row: u32) -> vec2f {
  return vec2f(partial[partialOffset + row], ${props.partialCorrections ? 'partialCorrections[partialCorrectionsOffset + row]' : '0.0'});
}`,
        body: `let base = scratchOffset + index * 4u;
  scratch[base] = getNaN();
  scratch[base + 1u] = getNaN();
  scratch[base + 2u] = select(0.0, 1.0, isFiniteBits(points[pointsOffset + index * 3u]));
  scratch[base + 3u] = getNaN();
  if (scratch[base + 2u] == 0.0) { return; }
  let timeScale = parameters[parametersOffset + 1u];
  let bandwidth = ${props.adaptive ? 'getAdaptiveBandwidth(index, parameters[parametersOffset], timeScale)' : 'getGTWRFixedBandwidth(parameters[parametersOffset])'};
  if (!(isValidGTWRBandwidth(bandwidth) && timeScale >= 0.0 && isFiniteBits(timeScale))) { return; }
  var numeratorPair = vec2f(0.0);
  var denominatorPair = vec2f(0.0);
  ${
    props.component === 0
      ? `var minimum = 3.402823466e+38;
  var maximum = -3.402823466e+38;
  for (var row = 0u; row < ${rows}u; row++) {
    if (!isFiniteBits(points[pointsOffset + row * 3u])) { continue; }
    let origin = pointsOffset + index * 3u;
    let distance = getGTWRDistance(
      vec3f(points[pointsOffset + row * 3u], points[pointsOffset + row * 3u + 1u], points[pointsOffset + row * 3u + 2u]),
      vec3f(points[origin], points[origin + 1u], points[origin + 2u]), timeScale);
    if (!(getGTWRKernelWeight(distance, bandwidth, ${props.bisquare ? 'true' : 'false'}) > 0.0)) { continue; }
    minimum = min(minimum, partial[partialOffset + row]);
    maximum = max(maximum, partial[partialOffset + row]);
  }
  let partialAnchor = getRegressionResponseOrigin(minimum, maximum);`
      : 'let partialAnchor = 0.0;'
  }
  for (var row = 0u; row < ${rows}u; row++) {
    let point = pointsOffset + row * 3u;
    let origin = pointsOffset + index * 3u;
    if (!isFiniteBits(points[point])) { continue; }
    let distance = getGTWRDistance(
      vec3f(points[point], points[point + 1u], points[point + 2u]),
      vec3f(points[origin], points[origin + 1u], points[origin + 2u]), timeScale);
    let weight = getGTWRKernelWeight(distance, bandwidth, ${props.bisquare ? 'true' : 'false'});
    let design = ${design('row')};
    if (!(weight > 0.0)) { continue; }
    let centered = addRegressionPairs(readPartialValue(row), vec2f(-partialAnchor, 0.0));
    numeratorPair = addRegressionPairs(numeratorPair, multiplyRegressionPair(multiplyRegressionPair(centered, design), weight));
    denominatorPair = addRegressionPairs(denominatorPair, multiplyRegressionPair(multiplyRegressionPair(vec2f(design, 0.0), design), weight));
  }
  let ownDesign = ${design('index')};
  let numerator = numeratorPair.x + numeratorPair.y;
  let denominator = denominatorPair.x + denominatorPair.y;
  if (denominator > 0.0 && isFiniteBits(numerator) && isFiniteBits(denominator)) {
    // Divide before multiplying by the focal design, as in the final component smoother.
    // ownDesign * numerator can overflow even when the coefficient and fitted value are finite.
    let coefficient = addRegressionPairs(vec2f(partialAnchor, 0.0), divideRegressionPair(numeratorPair, denominatorPair));
    let fitted = multiplyRegressionPair(coefficient, ownDesign);
    let residual = addRegressionPairs(readPartialValue(index), -fitted);
    scratch[base] = fitted.x + fitted.y;
    scratch[base + 3u] = residual.x + residual.y;
    scratch[base + 1u] = ownDesign * ownDesign / denominator;
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-retain-residuals`,
        operation: 'MGTWRComponentBandwidthSearch',
        invocationCount: rows,
        ...gate.getGate(0),
        bindings: [
          {name: 'fit', view: scratch, type: 'f32', access: 'read'},
          {name: 'scratch', view: scoreScratch, type: 'f32', access: 'read_write'},
          {name: 'residuals', view: residuals, type: 'f32', access: 'read_write'}
        ],
        declarations: IS_FINITE_BITS_WGSL,
        body: `let source = fitOffset + index * 4u;
  let destination = scratchOffset + index * 3u;
  scratch[destination] = select(fit[source], 0.0, isFiniteBits(fit[source]));
  scratch[destination + 1u] = fit[source + 1u];
  scratch[destination + 2u] = fit[source + 2u];
  residuals[residualsOffset + index] = fit[source + 3u];`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-summary`,
        operation: 'MGTWRComponentBandwidthSearch',
        invocationCount: 1,
        ...gate.getGate(1),
        bindings: [
          {name: 'scratch', view: scoreScratch, type: 'f32', access: 'read'},
          {name: 'partial', view: residuals, type: 'f32', access: 'read'},
          {name: 'summary', view: summary, type: 'f32', access: 'read_write'}
        ],
        declarations: `${GET_NAN_WGSL}\n${IS_FINITE_BITS_WGSL}`,
        body: `var count = 0.0;
  var singular = 0.0;
  var residualSquares = 0.0;
  var trace = 0.0;
  for (var row = 0u; row < ${rows}u; row++) {
    let base = scratchOffset + row * 3u;
    if (scratch[base + 2u] == 0.0) { continue; }
    if (!isFiniteBits(scratch[base]) || !isFiniteBits(scratch[base + 1u])) { singular += 1.0; continue; }
    count += 1.0;
    let residual = partial[partialOffset + row] - scratch[base];
    residualSquares += residual * residual;
    trace += scratch[base + 1u];
  }
  let denominator = count - trace - 2.0;
  // Work in log space: 2 pi * RSS can overflow even when RSS and 2 pi * RSS / n are finite.
  let logVariance = log(residualSquares) - log(count);
  let logLikelihood = -0.5 * count * (logVariance + 1.8378770664093453 + 1.0);
  for (var field = 0u; field < 12u; field++) { summary[summaryOffset + field] = getNaN(); }
  summary[summaryOffset + 2u] = select(getNaN(), -2.0 * logLikelihood + 2.0 * count * (trace + 1.0) / denominator, count > 0.0 && denominator > 0.0);
  summary[summaryOffset + 4u] = count;
  summary[summaryOffset + 6u] = singular;`
      })
    ]
  };
}
