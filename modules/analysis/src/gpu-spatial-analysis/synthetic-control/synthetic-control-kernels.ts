// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUSpatialSyntheticControlFitProps} from './gpu-spatial-synthetic-control';
import {MINIMUM_CAUSAL_TOLERANCE, MAXIMUM_CAUSAL_TOLERANCE} from './spatial-causal-parameters';

export const SPATIAL_CAUSAL_NUMERICS_WGSL = `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
fn usableTolerance(value: f32) -> bool {
  return isFiniteValue(value) && value >= ${getWGSLFloatLiteral(MINIMUM_CAUSAL_TOLERANCE)}
    && value <= ${getWGSLFloatLiteral(MAXIMUM_CAUSAL_TOLERANCE)};
}
fn scaledDifference(first: f32, second: f32, scale: f32) -> f32 {
  let difference = first - second;
  if (isFiniteValue(difference)) { return difference / scale; }
  return first / scale - second / scale;
}`;

const SYNTHETIC_CONTROL_OPERATION = 'GPUSpatialSyntheticControl';
const WORKGROUP_SIZE = 32;

/** Inclusive RMSPE rank, using exact significand cross-products for finite positive ratios. */
export const SPATIAL_PLACEBO_RANK_WGSL = `
${UINT64_WGSL}
struct PlaceboErrorParts {
  significand: u32,
  exponent: i32,
}
fn positivePlaceboErrorParts(bits: u32) -> PlaceboErrorParts {
  let exponent = i32(bits >> 23u);
  let fraction = bits & 0x7fffffu;
  if (exponent != 0i) { return PlaceboErrorParts(fraction | 0x800000u, exponent); }
  let shift = countLeadingZeros(fraction) - 8u;
  return PlaceboErrorParts(fraction << shift, 1i - i32(shift));
}
fn atLeastAsExtreme(first: vec2f, second: vec2f) -> bool {
  let firstBits = bitcast<vec2u>(first) & vec2u(0x7fffffffu);
  let secondBits = bitcast<vec2u>(second) & vec2u(0x7fffffffu);
  if (secondBits.y == 0u) { return true; }
  if (firstBits.y == 0u) { return false; }
  if (firstBits.x == 0u) { return true; }
  if (secondBits.x == 0u) { return false; }
  let firstPost = positivePlaceboErrorParts(firstBits.y);
  let firstPre = positivePlaceboErrorParts(firstBits.x);
  let secondPost = positivePlaceboErrorParts(secondBits.y);
  let secondPre = positivePlaceboErrorParts(secondBits.x);
  let difference = firstPost.exponent + secondPre.exponent - secondPost.exponent - firstPre.exponent;
  // Each product is in [2^46, 2^48). Only a one-bit alignment can be necessary.
  if (difference > 1i) { return true; }
  if (difference < -1i) { return false; }
  var left = multiplyUint32Wide(firstPost.significand, secondPre.significand);
  var right = multiplyUint32Wide(secondPost.significand, firstPre.significand);
  if (difference == 1i) { left = shiftLeftUint64(left, 1u); }
  if (difference == -1i) { right = shiftLeftUint64(right, 1u); }
  return compareUint64(left, right) >= 0i;
}`;

/** Each assignment owns a disjoint Gram matrix, coefficient vector and fit metadata. */
export function getSyntheticControlNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUSpatialSyntheticControlFitProps,
  maximumIterations: number
): GPUCommandNode<Parameters>[] {
  const {unitCount, periodCount, preTreatmentPeriodCount, treatedUnitRow, output} = props;
  const donorCount = unitCount - 1;
  const stateStride = donorCount ** 2 + donorCount + 4;
  const stateLength = unitCount * stateStride;
  const designStride = donorCount * preTreatmentPeriodCount;
  const designLength = unitCount * designStride;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'assignment state',
    stateLength * 4,
    'Reduce unitCount'
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'assignment design',
    designLength * 4,
    'Reduce unitCount or preTreatmentPeriodCount'
  );
  const design = createTransientView(graph, `${id}-assignment-design`, 'float32', designLength);
  const state = createTransientView(graph, `${id}-assignments`, 'float32', stateLength);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: SYNTHETIC_CONTROL_OPERATION,
    shapes: [[unitCount, WORKGROUP_SIZE]]
  });
  const outcomes = getWGSLKernelBinding('outcomes', props.outcomes);
  const parameters = getWGSLKernelBinding('parameters', props.parameters);
  const assignmentRead = getWGSLKernelBinding('assignments', state);
  const assignmentWrite = getWGSLKernelBinding('assignments', state, 'read_write');
  const fitErrorsRead = getWGSLKernelBinding('fitErrors', output.fitErrors);
  const constants = `
const UNIT_COUNT = ${unitCount}u;
const DONOR_COUNT = ${donorCount}u;
const PERIOD_COUNT = ${periodCount}u;
const PRE_PERIOD_COUNT = ${preTreatmentPeriodCount}u;
const TREATED_UNIT_ROW = ${treatedUnitRow}u;
const STATE_STRIDE = ${stateStride}u;
const WEIGHTS_START = ${donorCount ** 2}u;
const LIPSCHITZ = WEIGHTS_START + DONOR_COUNT;
const FIT_CODE = LIPSCHITZ + 1u;
const ITERATION_COUNT = FIT_CODE + 1u;
const INITIAL_GAP = ITERATION_COUNT + 1u;
const INVALID_FIT = 0.0;
const PENDING_FIT = 1.0;
const CONVERGED_FIT = 2.0;
fn donorRow(slot: u32, assignment: u32) -> u32 {
  return slot + select(0u, 1u, slot >= assignment);
}
fn assignmentStart(assignment: u32) -> u32 {
  return assignmentsOffset + assignment * STATE_STRIDE;
}
${SPATIAL_CAUSAL_NUMERICS_WGSL}`;
  const convergence = `
fn gradientAt(start: u32, row: u32) -> f32 {
  var gradient = 0.0;
  for (var column = 0u; column < DONOR_COUNT; column++) {
    gradient += assignments[start + row * DONOR_COUNT + column] *
      assignments[start + WEIGHTS_START + column];
  }
  return gradient;
}
fn simplexGap(start: u32) -> f32 {
  var gradients: array<f32, ${donorCount}>;
  var minimum = gradientAt(start, 0u);
  for (var row = 0u; row < DONOR_COUNT; row++) {
    gradients[row] = gradientAt(start, row);
    minimum = min(minimum, gradients[row]);
  }
  // max_v <gradient, weights - v> on the simplex puts v on a minimum-gradient donor.
  var gap = 0.0;
  for (var row = 0u; row < DONOR_COUNT; row++) {
    gap += assignments[start + WEIGHTS_START + row] * (gradients[row] - minimum);
  }
  return gap;
}`;
  const panel = `
fn outcome(unit: u32, period: u32) -> f32 {
  return outcomes[outcomesOffset + unit * PERIOD_COUNT + period];
}
fn windowScale(begin: u32, end: u32) -> f32 {
  var scale = 0.0;
  for (var unit = 0u; unit < UNIT_COUNT; unit++) {
    for (var period = begin; period < end; period++) {
      scale = max(scale, abs(outcome(unit, period)));
    }
  }
  return select(scale, 1.0, scale == 0.0);
}`;
  const createNode = (
    suffix: string,
    bindings: WGSLKernelBinding[],
    declarations: string,
    body: string
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${suffix}`,
      operation: SYNTHETIC_CONTROL_OPERATION,
      invocationCount: unitCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings,
      declarations,
      body
    });
  const gateNode = (suffix: string) =>
    createWGSLKernelNode(graph, {
      id: `${id}-gate-${suffix}`,
      operation: SYNTHETIC_CONTROL_OPERATION,
      // contract-allow: single-invocation reference-tier gate scans SYNTHETIC_CONTROL_MAXIMUM_UNIT_COUNT = 24 assignments.
      invocationCount: 1,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [assignmentRead, gate.binding],
      declarations: constants,
      body: `
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  if (assignments[assignmentStart(unit) + FIT_CODE] == PENDING_FIT) {
    ${gate.armWGSL}
    return;
  }
}
${gate.disarmWGSL}`
    });
  const nodes: GPUCommandNode<Parameters>[] = [
    createNode(
      'initialize',
      [outcomes, parameters, assignmentWrite, getWGSLKernelBinding('design', design, 'read_write')],
      constants + panel + convergence,
      `
let start = assignmentStart(index);
assignments[start + FIT_CODE] = INVALID_FIT;
assignments[start + ITERATION_COUNT] = 0.0;
if (!usableTolerance(parameters[parametersOffset])) { return; }
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    if (!isFiniteValue(outcome(unit, period))) { return; }
  }
}
let scale = windowScale(0u, PRE_PERIOD_COUNT);
let designStart = designOffset + index * ${designStride}u;
for (var donor = 0u; donor < DONOR_COUNT; donor++) {
  for (var period = 0u; period < PRE_PERIOD_COUNT; period++) {
    let donorOutcome = outcome(donorRow(donor, index), period);
    let assignedOutcome = outcome(index, period);
    let contrast = scaledDifference(donorOutcome, assignedOutcome, scale);
    // Refuse contrasts whose squares can flush to zero, even when the panel is finite.
    let donorBits = bitcast<u32>(donorOutcome);
    let assignedBits = bitcast<u32>(assignedOutcome);
    let distinct = donorBits != assignedBits && ((donorBits | assignedBits) & 0x7fffffffu) != 0u;
    if (distinct && abs(contrast) < ${getWGSLFloatLiteral(2 ** -63)}) { return; }
    design[designStart + donor * PRE_PERIOD_COUNT + period] = contrast;
  }
  assignments[start + WEIGHTS_START + donor] = 1.0 / f32(DONOR_COUNT);
}
// On the simplex, subtracting the assigned unit from each donor preserves the objective.
// The maximum absolute row sum of the symmetric Gram bounds its spectral norm.
var lipschitz = 0.0;
for (var row = 0u; row < DONOR_COUNT; row++) {
  var rowSum = 0.0;
  for (var column = 0u; column < DONOR_COUNT; column++) {
    var product = 0.0;
    for (var period = 0u; period < PRE_PERIOD_COUNT; period++) {
      product += design[designStart + row * PRE_PERIOD_COUNT + period] *
        design[designStart + column * PRE_PERIOD_COUNT + period];
    }
    assignments[start + row * DONOR_COUNT + column] = product;
    rowSum += abs(product);
  }
  lipschitz = max(lipschitz, rowSum);
}
assignments[start + LIPSCHITZ] = lipschitz;
let initialGap = simplexGap(start);
assignments[start + INITIAL_GAP] = initialGap;
assignments[start + FIT_CODE] = select(PENDING_FIT, CONVERGED_FIT, initialGap == 0.0);`
    ),
    gateNode('initial')
  ];
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-project-${iteration}`,
        operation: SYNTHETIC_CONTROL_OPERATION,
        invocationCount: unitCount,
        workgroupSize: WORKGROUP_SIZE,
        ...gate.getGate(0),
        bindings: [parameters, assignmentWrite],
        declarations: constants + convergence,
        body: `
let start = assignmentStart(index);
if (assignments[start + FIT_CODE] != PENDING_FIT) { return; }
var candidates: array<f32, ${donorCount}>;
var ordered: array<f32, ${donorCount}>;
for (var row = 0u; row < DONOR_COUNT; row++) {
  let candidate = assignments[start + WEIGHTS_START + row] -
    gradientAt(start, row) / assignments[start + LIPSCHITZ];
  candidates[row] = candidate;
  ordered[row] = candidate;
}
// Euclidean simplex projection: solve sum(max(candidate - threshold, 0)) = 1.
for (var row = 1u; row < DONOR_COUNT; row++) {
  let value = ordered[row];
  var position = row;
  while (position > 0u) {
    if (ordered[position - 1u] >= value) { break; }
    ordered[position] = ordered[position - 1u];
    position--;
  }
  ordered[position] = value;
}
var prefix = 0.0;
var threshold = 0.0;
for (var row = 0u; row < DONOR_COUNT; row++) {
  prefix += ordered[row];
  let trial = (prefix - 1.0) / f32(row + 1u);
  if (ordered[row] > trial) { threshold = trial; }
}
var mass = 0.0;
for (var row = 0u; row < DONOR_COUNT; row++) {
  candidates[row] = max(0.0, candidates[row] - threshold);
  mass += candidates[row];
}
assignments[start + ITERATION_COUNT] += 1.0;
if (!isFiniteValue(mass) || mass <= 0.0) {
  assignments[start + FIT_CODE] = INVALID_FIT;
  return;
}
for (var row = 0u; row < DONOR_COUNT; row++) {
  assignments[start + WEIGHTS_START + row] = candidates[row] / mass;
}
if (simplexGap(start) <= parameters[parametersOffset] * assignments[start + INITIAL_GAP]) {
  assignments[start + FIT_CODE] = CONVERGED_FIT;
}`
      })
    );
    nodes.push(gateNode(String(iteration)));
  }
  nodes.push(
    createNode(
      'publish-fits',
      [
        outcomes,
        assignmentWrite,
        getWGSLKernelBinding('weights', output.weights, 'read_write'),
        getWGSLKernelBinding('counterfactual', output.counterfactual, 'read_write'),
        getWGSLKernelBinding('effects', output.effects, 'read_write'),
        getWGSLKernelBinding('fitErrors', output.fitErrors, 'read_write'),
        getWGSLKernelBinding('placeboStatistics', output.placeboStatistics, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      constants +
        panel +
        `
fn predictPeriod(assignment: u32, period: u32, scale: f32) -> vec2f {
  let start = assignmentStart(assignment);
  let observed = outcome(assignment, period);
  var prediction = 0.0;
  var difference = 0.0;
  for (var donor = 0u; donor < DONOR_COUNT; donor++) {
    let value = outcome(donorRow(donor, assignment), period);
    let weight = assignments[start + WEIGHTS_START + donor];
    prediction += weight * (value / scale);
    difference += weight * scaledDifference(observed, value, scale);
  }
  return vec2f(clamp(prediction, -1.0, 1.0), difference);
}`,
      `
let start = assignmentStart(index);
var valid = assignments[start + FIT_CODE] != INVALID_FIT;
var preError = getNaN();
var postError = getNaN();
var gaps: array<f32, ${periodCount}>;
var predictions: array<f32, ${periodCount}>;
if (valid) {
  let preScale = windowScale(0u, PRE_PERIOD_COUNT);
  let postScale = windowScale(PRE_PERIOD_COUNT, PERIOD_COUNT);
  var preMagnitude = 0.0;
  var postMagnitude = 0.0;
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let before = period < PRE_PERIOD_COUNT;
    let scale = select(postScale, preScale, before);
    let prediction = predictPeriod(index, period, scale);
    gaps[period] = prediction.y;
    predictions[period] = prediction.x * scale;
    if (index == TREATED_UNIT_ROW) { valid = valid && isFiniteValue(prediction.y * scale); }
    if (before) { preMagnitude = max(preMagnitude, abs(prediction.y)); }
    else { postMagnitude = max(postMagnitude, abs(prediction.y)); }
  }
  // Rescale each window's residuals before squaring. The panel's outcome scale alone
  // does not bound the smallest useful gap when two large outcomes nearly agree.
  let preDivisor = select(preMagnitude, 1.0, preMagnitude == 0.0);
  let postDivisor = select(postMagnitude, 1.0, postMagnitude == 0.0);
  var preSquare = 0.0;
  var postSquare = 0.0;
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let before = period < PRE_PERIOD_COUNT;
    let normalizedGap = gaps[period] / select(postDivisor, preDivisor, before);
    if (before) { preSquare += normalizedGap * normalizedGap; }
    else { postSquare += normalizedGap * normalizedGap; }
    if (index == TREATED_UNIT_ROW) { gaps[period] *= select(postScale, preScale, before); }
  }
  preError = preScale * (preMagnitude * sqrt(preSquare / f32(PRE_PERIOD_COUNT)));
  postError = postScale * (postMagnitude * sqrt(postSquare / f32(PERIOD_COUNT - PRE_PERIOD_COUNT)));
  valid = valid && isFiniteValue(preError) && isFiniteValue(postError);
}
if (!valid) { assignments[start + FIT_CODE] = INVALID_FIT; }
let missing = getNaN();
validity[validityOffset + index] = select(0u, 1u, valid);
fitErrors[fitErrorsOffset + index * 2u] = select(missing, preError, valid);
fitErrors[fitErrorsOffset + index * 2u + 1u] = select(missing, postError, valid);
var score = 0.0;
if (valid && postError > 0.0) {
  let scale = max(preError, postError);
  let normalizedPost = postError / scale;
  score = normalizedPost / (normalizedPost + preError / scale);
}
placeboStatistics[placeboStatisticsOffset + index] = select(missing, score, valid);
if (index == TREATED_UNIT_ROW) {
  for (var donor = 0u; donor < DONOR_COUNT; donor++) {
    weights[weightsOffset + donorRow(donor, index)] =
      select(missing, assignments[start + WEIGHTS_START + donor], valid);
  }
  weights[weightsOffset + index] = select(missing, 0.0, valid);
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    counterfactual[counterfactualOffset + period] = select(missing, predictions[period], valid);
    effects[effectsOffset + period] = select(missing, gaps[period], valid);
  }
}`
    ),
    createWGSLKernelNode(graph, {
      id: `${id}-rank`,
      operation: SYNTHETIC_CONTROL_OPERATION,
      // contract-allow: single-invocation reference-tier rank scans SYNTHETIC_CONTROL_MAXIMUM_UNIT_COUNT = 24 assignments.
      invocationCount: 1,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        assignmentRead,
        fitErrorsRead,
        getWGSLKernelBinding('pValue', output.pValue, 'read_write'),
        ...Object.entries(output.status).map(([name, view]) =>
          getWGSLKernelBinding(name, view, 'read_write')
        )
      ],
      declarations: constants + SPATIAL_PLACEBO_RANK_WGSL,
      body: `
let observedStart = assignmentStart(TREATED_UNIT_ROW);
let observedCode = assignments[observedStart + FIT_CODE];
let observed = vec2f(fitErrors[fitErrorsOffset + TREATED_UNIT_ROW * 2u],
  fitErrors[fitErrorsOffset + TREATED_UNIT_ROW * 2u + 1u]);
var unresolved = 0u;
var exceedances = 0u;
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  if (assignments[assignmentStart(unit) + FIT_CODE] != CONVERGED_FIT) {
    unresolved++;
  } else if (observedCode == CONVERGED_FIT) {
    let errors = vec2f(fitErrors[fitErrorsOffset + unit * 2u], fitErrors[fitErrorsOffset + unit * 2u + 1u]);
    exceedances += select(0u, 1u, atLeastAsExtreme(errors, observed));
  }
}
complete[completeOffset] = select(0u, 1u, unresolved == 0u);
unresolvedCount[unresolvedCountOffset] = unresolved;
iterationCount[iterationCountOffset] = u32(assignments[observedStart + ITERATION_COUNT]);
converged[convergedOffset] = select(0u, 1u, observedCode == CONVERGED_FIT);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, observedCode == PENDING_FIT);
pValue[pValueOffset] = select(getNaN(), f32(exceedances) / f32(UNIT_COUNT), unresolved == 0u);`
    })
  );
  return nodes;
}
