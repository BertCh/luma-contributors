// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import type {GPUSpatialLag} from '../spatial-weights/gpu-spatial-lag';
import type {GPUSpatialDifferenceInDifferencesProps} from './gpu-spatial-synthetic-control';
import {SPATIAL_CAUSAL_NUMERICS_WGSL} from './synthetic-control-kernels';

const OPERATION = 'GPUSpatialSyntheticControl';
const EVIDENCE_FIELDS = [
  'overflow',
  'candidateOverflow',
  'invalidCount',
  'inputIncomplete',
  'complete'
] as const;

const STATUS_DECLARATIONS = `
const INPUT_INCOMPLETE = 0u;
const INVALID_COUNT = 1u;
const FIT_VALIDITY = 2u;
const CLUSTER_COUNT = 3u;
const MODEL_COMPLETE = 4u;`;

/** Raw W*D uses the established load-balanced spatial lag. The bounded fit works on unit changes. */
export function getDifferenceInDifferencesNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUSpatialDifferenceInDifferencesProps,
  lag: GPUSpatialLag
): GPUCommandNode<Parameters>[] {
  const {unitCount, periodCount, preTreatmentPeriodCount, output, spatialWeights} = props;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'DiD status',
    20,
    'A five-word storage binding is required'
  );
  const fitStatus = createTransientView(graph, `${id}-fit-status`, 'uint32', 5);
  const statusRead = getWGSLKernelBinding('fitStatus', fitStatus);
  const statusWrite = getWGSLKernelBinding('fitStatus', fitStatus, 'read_write');
  const evidence = EVIDENCE_FIELDS.flatMap(field => {
    const view = spatialWeights.status?.[field];
    return view ? [{name: `source_${field}`, view, complete: field === 'complete'}] : [];
  });
  return [
    ...lag.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-check-weights`,
      operation: OPERATION,
      invocationCount: 1,
      workgroupSize: 32,
      bindings: [statusWrite, ...evidence.map(({name, view}) => getWGSLKernelBinding(name, view))],
      declarations: STATUS_DECLARATIONS,
      body: `
let incomplete = ${
        evidence
          .map(({name, complete}) => `${name}[${name}Offset] ${complete ? '==' : '!='} 0u`)
          .join(' || ') || 'false'
      };
fitStatus[fitStatusOffset + INPUT_INCOMPLETE] = select(0u, 1u, incomplete);`
    }),
    ...(evidence.length
      ? [
          createWGSLKernelNode(graph, {
            id: `${id}-suppress-exposure`,
            operation: OPERATION,
            invocationCount: unitCount,
            workgroupSize: 32,
            bindings: [statusRead, getWGSLKernelBinding('exposure', output.exposure, 'read_write')],
            declarations: STATUS_DECLARATIONS + SPATIAL_CAUSAL_NUMERICS_WGSL,
            body: `if (fitStatus[fitStatusOffset + INPUT_INCOMPLETE] != 0u) {
  exposure[exposureOffset + index] = getNaN();
}`
          })
        ]
      : []),
    createWGSLKernelNode(graph, {
      id: `${id}-fit`,
      operation: OPERATION,
      // contract-allow: single-invocation reference-tier fit visits SPATIAL_DID_MAXIMUM_UNIT_COUNT = 256 rows with SPATIAL_CAUSAL_MAXIMUM_PERIOD_COUNT = 128 periods per row.
      invocationCount: 1,
      workgroupSize: 32,
      bindings: [
        getWGSLKernelBinding('outcomes', props.outcomes),
        getWGSLKernelBinding('parameters', props.parameters),
        getWGSLKernelBinding('treatment', props.treatment),
        getWGSLKernelBinding('clusterIds', props.clusterIds),
        getWGSLKernelBinding('exposure', output.exposure),
        getWGSLKernelBinding('coefficients', output.coefficients, 'read_write'),
        getWGSLKernelBinding('standardErrors', output.standardErrors, 'read_write'),
        statusWrite
      ],
      declarations:
        STATUS_DECLARATIONS +
        SPATIAL_CAUSAL_NUMERICS_WGSL +
        ADDITION_ROUNDING_ERROR_WGSL +
        MULTIPLICATION_ROUNDING_ERROR_WGSL +
        `
const UNIT_COUNT = ${unitCount}u;
const PERIOD_COUNT = ${periodCount}u;
const PRE_PERIOD_COUNT = ${preTreatmentPeriodCount}u;
const POST_PERIOD_COUNT = PERIOD_COUNT - PRE_PERIOD_COUNT;

fn unitChange(unit: u32) -> f32 {
  let begin = outcomesOffset + unit * PERIOD_COUNT;
  var scale = 0.0;
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let value = outcomes[begin + period];
    if (!isFiniteValue(value)) { return getNaN(); }
    scale = max(scale, abs(value));
  }
  if (scale == 0.0) { return 0.0; }
  // Use power-of-two scaling and preserve the low parts through the signed sum.
  let shift = clamp(-frexp(scale).exp, -126i, 126i);
  var total = 0.0;
  var remainder = 0.0;
  if (PRE_PERIOD_COUNT == POST_PERIOD_COUNT) {
    for (var period = 0u; period < PRE_PERIOD_COUNT; period++) {
      let postValue = ldexp(outcomes[begin + PRE_PERIOD_COUNT + period], shift);
      let negativePre = -ldexp(outcomes[begin + period], shift);
      let term = postValue + negativePre;
      let next = total + term;
      remainder += getAdditionRoundingError(postValue, negativePre, term) +
        getAdditionRoundingError(total, term, next);
      total = next;
    }
    return ldexp((total + remainder) / f32(PRE_PERIOD_COUNT), -shift);
  }
  // Common denominator avoids independently rounding two large window means.
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let value = ldexp(outcomes[begin + period], shift);
    let weight = select(f32(PRE_PERIOD_COUNT), -f32(POST_PERIOD_COUNT), period < PRE_PERIOD_COUNT);
    let term = value * weight;
    let next = total + term;
    remainder += getMultiplicationRoundingError(value, weight, term) +
      getAdditionRoundingError(total, term, next);
    total = next;
  }
  return ldexp((total + remainder) / f32(PRE_PERIOD_COUNT * POST_PERIOD_COUNT), -shift);
}

fn restoreSlope(value: f32, responseScale: f32, exposureScale: f32) -> f32 {
  if (value == 0.0) { return 0.0; }
  let coefficient = frexp(value);
  let response = frexp(responseScale);
  let predictor = frexp(exposureScale);
  let fraction = frexp(coefficient.fract * response.fract / predictor.fract);
  let exponent = coefficient.exp + response.exp - predictor.exp + fraction.exp;
  if (exponent > 128i) { return getNaN(); }
  if (exponent < -148i) { return 0.0; }
  return ldexp(fraction.fract, exponent);
}
`,
      body: `
let missing = getNaN();
for (var component = 0u; component < 3u; component++) {
  coefficients[coefficientsOffset + component] = missing;
  standardErrors[standardErrorsOffset + component] = missing;
}
fitStatus[fitStatusOffset + INVALID_COUNT] = 0u;
fitStatus[fitStatusOffset + FIT_VALIDITY] = 0u;
fitStatus[fitStatusOffset + CLUSTER_COUNT] = 0u;
fitStatus[fitStatusOffset + MODEL_COMPLETE] = 0u;
if (fitStatus[fitStatusOffset + INPUT_INCOMPLETE] != 0u) { return; }
let tolerance = parameters[parametersOffset];
if (!usableTolerance(tolerance)) { return; }

var rows: array<vec2f, ${unitCount}>;
var invalid = 0u;
var responseScale = 0.0;
var exposureScale = 0.0;
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  let change = unitChange(unit);
  let spatialExposure = exposure[exposureOffset + unit];
  if (!isFiniteValue(change) || !isFiniteValue(spatialExposure) || spatialExposure < 0.0
      || treatment[treatmentOffset + unit] > 1u || clusterIds[clusterIdsOffset + unit] >= UNIT_COUNT) {
    invalid++;
  } else {
    rows[unit] = vec2f(change, spatialExposure);
    responseScale = max(responseScale, abs(change));
    exposureScale = max(exposureScale, spatialExposure);
  }
}
fitStatus[fitStatusOffset + INVALID_COUNT] = invalid;
if (invalid != 0u) { return; }
if (responseScale == 0.0) { responseScale = 1.0; }
if (exposureScale == 0.0) { exposureScale = 1.0; }

var sums: array<vec2f, 2>;
var origins: array<vec2f, 2>;
var counts = vec2f(0.0);
var clusterScores: array<vec4f, ${unitCount}>;
var occupied = 0u;
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  let label = clusterIds[clusterIdsOffset + unit];
  if (clusterScores[label].w == 0.0) {
    clusterScores[label].w = 1.0;
    occupied++;
  }
  let treatmentGroup = treatment[treatmentOffset + unit];
  let value = rows[unit];
  if (counts[treatmentGroup] == 0.0) { origins[treatmentGroup] = value; }
  let origin = origins[treatmentGroup];
  rows[unit] = vec2f(scaledDifference(value.x, origin.x, responseScale),
    scaledDifference(value.y, origin.y, exposureScale));
  sums[treatmentGroup] += rows[unit];
  counts[treatmentGroup] += 1.0;
}
fitStatus[fitStatusOffset + CLUSTER_COUNT] = occupied;
if (counts.x == 0.0 || counts.y == 0.0) { return; }
let controlDeviation = sums[0] / counts.x;
let treatedDeviation = sums[1] / counts.y;

// Partial out the two group indicators before fitting the common exposure slope.
var exposureSquare = 0.0;
var crossProduct = 0.0;
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  let treated = treatment[treatmentOffset + unit] == 1u;
  rows[unit] -= select(controlDeviation, treatedDeviation, treated);
  exposureSquare += rows[unit].y * rows[unit].y;
  crossProduct += rows[unit].x * rows[unit].y;
}
if (exposureSquare <= f32(UNIT_COUNT) * tolerance * tolerance) { return; }
let slope = crossProduct / exposureSquare;
let meanControl = origins[0] / vec2f(responseScale, exposureScale) + controlDeviation;
let meanDifference = vec2f(scaledDifference(origins[1].x, origins[0].x, responseScale),
  scaledDifference(origins[1].y, origins[0].y, exposureScale)) + (treatedDeviation - controlDeviation);
let coefficientsValue = vec3f(
  (meanControl.x - slope * meanControl.y) * responseScale,
  (meanDifference.x - slope * meanDifference.y) * responseScale,
  restoreSlope(slope, responseScale, exposureScale));
if (!isFiniteValue(coefficientsValue.x) || !isFiniteValue(coefficientsValue.y)
    || !isFiniteValue(coefficientsValue.z)) { return; }

for (var component = 0u; component < 3u; component++) {
  coefficients[coefficientsOffset + component] = coefficientsValue[component];
}
fitStatus[fitStatusOffset + FIT_VALIDITY] = 1u;
if (occupied < 2u) { return; }

// (X'X)^-1 X_g' u_g in the orthogonal basis of the two group indicators and
// the group-centered exposure column, followed by the original coefficient transform.
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  let label = clusterIds[clusterIdsOffset + unit];
  let treated = treatment[treatmentOffset + unit] == 1u;
  let residual = rows[unit].x - slope * rows[unit].y;
  let score = vec3f(
    select(residual / counts.x, 0.0, treated),
    select(0.0, residual / counts.y, treated),
    residual * rows[unit].y / exposureSquare);
  clusterScores[label] += vec4f(score, 0.0);
}
var square = vec3f(0.0);
for (var label = 0u; label < UNIT_COUNT; label++) {
  let score = clusterScores[label];
  let transformed = vec3f(
    score.x - meanControl.y * score.z,
    score.y - score.x - meanDifference.y * score.z,
    score.z);
  square += transformed * transformed;
}
let correction = f32(occupied) / f32(occupied - 1u) * f32(UNIT_COUNT - 1u) / f32(UNIT_COUNT - 3u);
let error = sqrt(square * correction);
let restored = vec3f(error.xy * responseScale, restoreSlope(error.z, responseScale, exposureScale));
if (!isFiniteValue(restored.x) || !isFiniteValue(restored.y) || !isFiniteValue(restored.z)) { return; }
for (var component = 0u; component < 3u; component++) {
  standardErrors[standardErrorsOffset + component] = restored[component];
}
fitStatus[fitStatusOffset + MODEL_COMPLETE] = 1u;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      workgroupSize: 32,
      bindings: [
        statusRead,
        getWGSLKernelBinding('validity', output.validity, 'read_write'),
        getWGSLKernelBinding('clusterCount', output.clusterCount, 'read_write'),
        ...Object.entries(output.status).map(([name, view]) =>
          getWGSLKernelBinding(name, view, 'read_write')
        )
      ],
      declarations: STATUS_DECLARATIONS,
      body: `
inputIncomplete[inputIncompleteOffset] = fitStatus[fitStatusOffset + INPUT_INCOMPLETE];
invalidCount[invalidCountOffset] = fitStatus[fitStatusOffset + INVALID_COUNT];
validity[validityOffset] = fitStatus[fitStatusOffset + FIT_VALIDITY];
clusterCount[clusterCountOffset] = fitStatus[fitStatusOffset + CLUSTER_COUNT];
complete[completeOffset] = fitStatus[fitStatusOffset + MODEL_COMPLETE];`
    })
  ];
}
