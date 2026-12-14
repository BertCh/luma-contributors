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
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import type {GPURasterPredictionConfidenceTemperatureOutput} from './gpu-raster-prediction-confidence';
import {
  MAXIMUM_TEMPERATURE,
  MAXIMUM_TEMPERATURE_TOLERANCE,
  MINIMUM_TEMPERATURE,
  MINIMUM_TEMPERATURE_TOLERANCE,
  PREDICTION_CONFIDENCE_ID
} from './prediction-confidence-parameters';
import {getConfidenceModelWGSL} from './prediction-confidence-wgsl';

/** Power-of-two tile with 4 KiB of workgroup storage for three losses and their joint support. */
export const TEMPERATURE_WORKGROUP_SIZE = 256;
const TEMPERATURE_PARTIAL_WORD_COUNT = 4;
const TEMPERATURE_STATE_LENGTH = 8;
const GOLDEN_SECTION = (Math.sqrt(5) - 1) / 2;

export function getTemperatureLevelCounts(cellCount: number): number[] {
  const counts = [cellCount];
  while (counts[counts.length - 1] > TEMPERATURE_WORKGROUP_SIZE) {
    counts.push(Math.ceil(counts[counts.length - 1] / TEMPERATURE_WORKGROUP_SIZE));
  }
  return counts;
}

export function getTemperatureScratchByteLengths(cellCount: number): Record<string, number> {
  const counts = getTemperatureLevelCounts(cellCount);
  return {
    'temperature objective partials':
      Math.ceil(cellCount / TEMPERATURE_WORKGROUP_SIZE) * TEMPERATURE_PARTIAL_WORD_COUNT * 4,
    'temperature search state': TEMPERATURE_STATE_LENGTH * 4,
    'temperature indirect dispatches': counts.length * 3 * 4
  };
}

const STATE_LAYOUT_WGSL = `
const LOWER = 0u;
const UPPER = 1u;
const TOLERANCE = 2u;
const ITERATION_COUNT = 3u;
const SEARCH_ACTIVE = 4u;
const PARAMETERS_VALID = 5u;
const BEST_TEMPERATURE = 6u;
const BEST_LOSS = 7u;`;

const LOSS_TREE_DECLARATIONS = `
var<workgroup> losses: array<vec4f, ${TEMPERATURE_WORKGROUP_SIZE}>;`;

const GOLDEN_PROBES_WGSL = `
fn goldenProbes(lower: f32, upper: f32) -> vec2f {
  let offset = ${GOLDEN_SECTION} * (upper - lower);
  return vec2f(upper - offset, lower + offset);
}`;

const MIXTURE_LOSS_WGSL = `
alias MemberLosses = array<f32, MEMBER_COUNT>;
fn mixtureLoss(memberLosses: MemberLosses) -> f32 {
  if (MEMBER_COUNT == 1u) { return memberLosses[0]; }
  var smallest = memberLosses[0];
  for (var member = 1u; member < MEMBER_COUNT; member++) {
    smallest = min(smallest, memberLosses[member]);
  }
  var mass = 0.0;
  var deficit = 0.0;
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let shifted = smallest - memberLosses[member];
    let weight = exponentiateLogWeight(shifted);
    mass += weight;
    deficit += exponentialDeficit(shifted, weight);
  }
  // Use the deficit when the mean shifted weight is close to one, and the
  // direct mass when it is small. Results are in units of 1/64 nat.
  if (deficit < 0.25 * f32(MEMBER_COUNT)) {
    return smallest - logOnePlus(-deficit / f32(MEMBER_COUNT)) * (1.0 / 64.0);
  }
  return smallest + log(f32(MEMBER_COUNT) / mass) * (1.0 / 64.0);
}
fn evaluateLoss(cell: u32, label: u32, temperature: f32) -> vec3f {
  var memberLosses: MemberLosses;
  var positiveLoss = false;
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let prediction = loadMember(cell, member, temperature);
    if (!prediction.valid) { return vec3f(0.0); }
    let logNormalizer = logOnePlus(prediction.exponentialTail);
    let labelLogWeight = prediction.values[label];
    positiveLoss = positiveLoss || logNormalizer > 0.0 || labelLogWeight < 0.0;
    memberLosses[member] = logNormalizer * (1.0 / 64.0) - labelLogWeight;
  }
  // Normalize before summing so an objective near half the largest float32 stays finite.
  return vec3f(mixtureLoss(memberLosses) / f32(CELL_COUNT), 1.0, f32(positiveLoss));
}`;

const STORE_BEST_CANDIDATE_WGSL = `
fn considerTemperature(temperature: f32, lossValue: f32) {
  if (lossValue < state[stateOffset + BEST_LOSS]) {
    state[stateOffset + BEST_TEMPERATURE] = temperature;
    state[stateOffset + BEST_LOSS] = lossValue;
  }
}`;

function getLossTreeWGSL(rowCount: number): string {
  return `
losses[localInvocationIndex] = rowLoss;
workgroupBarrier();
for (var stride = ${TEMPERATURE_WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    losses[localInvocationIndex] += losses[localInvocationIndex + stride];
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u && workgroupIndex < ${rowCount}u) {
  let destination = partialsOffset + workgroupIndex * ${TEMPERATURE_PARTIAL_WORD_COUNT}u;
  partials[destination] = losses[0].x;
  partials[destination + 1u] = losses[0].y;
  partials[destination + 2u] = losses[0].z;
  partials[destination + 3u] = losses[0].w;
}`;
}

export function getConfidenceTemperatureNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    predictions: GraphDataView<'float32'>;
    labels: GraphDataView<'float32'>;
    parameters: GraphDataView<'float32'>;
    output: GPURasterPredictionConfidenceTemperatureOutput;
    cellCount: number;
    classCount: number;
    memberCount: number;
    maximumIterations: number;
  }
): GPUCommandNode<Parameters>[] {
  const {id, predictions, labels, parameters, output, cellCount, classCount, memberCount} = options;
  const operation = PREDICTION_CONFIDENCE_ID;
  const counts = getTemperatureLevelCounts(cellCount);
  const partials = counts.map((count, level) =>
    createTransientView(
      graph,
      `${id}-temperature-partials-${level}`,
      'float32',
      Math.ceil(count / TEMPERATURE_WORKGROUP_SIZE) * TEMPERATURE_PARTIAL_WORD_COUNT
    )
  );
  const total = partials[partials.length - 1];
  const state = createTransientView(
    graph,
    `${id}-temperature-state`,
    'float32',
    TEMPERATURE_STATE_LENGTH
  );
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-temperature-gate`,
    operation,
    shapes: counts.map(count => [count, TEMPERATURE_WORKGROUP_SIZE])
  });
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-temperature-initialize`,
      operation,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('state', state, 'read_write'),
        gate.binding
      ],
      declarations: RASTER_FINITE_WGSL + STATE_LAYOUT_WGSL,
      body: `
let lower = parameters[parametersOffset];
let upper = parameters[parametersOffset + 1u];
let tolerance = parameters[parametersOffset + 2u];
let valid = finite(lower) && finite(upper) && finite(tolerance)
  && lower >= ${MINIMUM_TEMPERATURE} && lower <= upper && upper <= ${MAXIMUM_TEMPERATURE}.0
  && tolerance >= ${MINIMUM_TEMPERATURE_TOLERANCE} && tolerance <= ${MAXIMUM_TEMPERATURE_TOLERANCE}.0;
let running = valid && upper - lower > tolerance && ${options.maximumIterations}u > 0u;
state[stateOffset + LOWER] = lower;
state[stateOffset + UPPER] = upper;
state[stateOffset + TOLERANCE] = tolerance;
state[stateOffset + ITERATION_COUNT] = 0.0;
state[stateOffset + SEARCH_ACTIVE] = f32(running);
state[stateOffset + PARAMETERS_VALID] = f32(valid);
state[stateOffset + BEST_TEMPERATURE] = 1.0;
state[stateOffset + BEST_LOSS] = 0.0;
${gate.armWGSL}
if (!running) { ${gate.disarmWGSL} }`
    })
  ];

  function appendObjectiveNodes(evaluation: number | 'seed' | 'final'): void {
    const gated = typeof evaluation === 'number';
    const temperatures = gated
      ? `let probes = goldenProbes(lower, upper);
    let first = probes.x;
    let second = probes.y;
    let third = first;`
      : evaluation === 'seed'
        ? `let first = clamp(1.0, lower, upper);
    let second = lower;
    let third = upper;`
        : 'let first = lower + 0.5 * (upper - lower);';
    const rowLoss =
      evaluation === 'final'
        ? `// Reuse the two spare lanes to report a detected positive loss that reduced to zero.
      let best = state[stateOffset + BEST_TEMPERATURE];
      var bestPositiveLoss = firstResult.z;
      if (state[stateOffset + BEST_LOSS] == 0.0 && best != first) {
        bestPositiveLoss = evaluateLoss(index, u32(label), best).z;
      }
      rowLoss = vec4f(firstResult.x, firstResult.z, bestPositiveLoss, firstResult.y);`
        : `var secondLoss = firstResult.x;
      var thirdLoss = firstResult.x;
      if (second != first) { secondLoss = evaluateLoss(index, u32(label), second).x; }
      if (third == second) { thirdLoss = secondLoss; }
      else if (third != first) { thirdLoss = evaluateLoss(index, u32(label), third).x; }
      rowLoss = vec4f(firstResult.x, secondLoss, thirdLoss, firstResult.y);`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-temperature-objective-${evaluation}`,
        operation,
        invocationCount: cellCount,
        workgroupSize: TEMPERATURE_WORKGROUP_SIZE,
        guardIndex: false,
        ...(gated ? gate.getGate(0) : {}),
        bindings: [
          getWGSLKernelBinding('predictions', predictions),
          getWGSLKernelBinding('labels', labels),
          getWGSLKernelBinding('state', state),
          getWGSLKernelBinding('partials', partials[0], 'read_write')
        ],
        declarations: `${getConfidenceModelWGSL(cellCount, classCount, memberCount, true)}
${STATE_LAYOUT_WGSL}
${LOSS_TREE_DECLARATIONS}
${gated ? GOLDEN_PROBES_WGSL : ''}
${MIXTURE_LOSS_WGSL}`,
        body: `
var rowLoss = vec4f(0.0);
if (index < INVOCATION_COUNT && state[stateOffset + PARAMETERS_VALID] != 0.0) {
  let label = labels[labelsOffset + index];
  if (finite(label) && label >= 0.0 && label < f32(CLASS_COUNT)) {
    let lower = state[stateOffset + LOWER];
    let upper = state[stateOffset + UPPER];
    ${temperatures}
    let firstResult = evaluateLoss(index, u32(label), first);
    if (firstResult.y != 0.0) {
      // The reference and all raw logits are shared across candidates, so their support agrees.
      ${rowLoss}
    }
  }
}
${getLossTreeWGSL(Math.ceil(cellCount / TEMPERATURE_WORKGROUP_SIZE))}`
      })
    );
    for (let level = 1; level < counts.length; level++) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-temperature-reduce-${evaluation}-${level}`,
          operation,
          invocationCount: counts[level],
          workgroupSize: TEMPERATURE_WORKGROUP_SIZE,
          guardIndex: false,
          ...(gated ? gate.getGate(level) : {}),
          bindings: [
            getWGSLKernelBinding('previous', partials[level - 1]),
            getWGSLKernelBinding('partials', partials[level], 'read_write')
          ],
          declarations: LOSS_TREE_DECLARATIONS,
          body: `
var rowLoss = vec4f(0.0);
if (index < INVOCATION_COUNT) {
  let source = previousOffset + index * ${TEMPERATURE_PARTIAL_WORD_COUNT}u;
  rowLoss = vec4f(previous[source], previous[source + 1u], previous[source + 2u], previous[source + 3u]);
}
${getLossTreeWGSL(Math.ceil(counts[level] / TEMPERATURE_WORKGROUP_SIZE))}`
        })
      );
    }
  }

  appendObjectiveNodes('seed');
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-temperature-seed`,
      operation,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('state', state, 'read_write'),
        getWGSLKernelBinding('total', total),
        gate.binding
      ],
      declarations: STATE_LAYOUT_WGSL + STORE_BEST_CANDIDATE_WGSL,
      body: `
if (total[totalOffset + 3u] == 0.0) {
  state[stateOffset + SEARCH_ACTIVE] = 0.0;
  ${gate.disarmWGSL}
  return;
}
let lower = state[stateOffset + LOWER];
let upper = state[stateOffset + UPPER];
// Start from an evaluated, in-range temperature regardless of what its loss rounds to.
state[stateOffset + BEST_TEMPERATURE] = clamp(1.0, lower, upper);
state[stateOffset + BEST_LOSS] = total[totalOffset];
considerTemperature(lower, total[totalOffset + 1u]);
considerTemperature(upper, total[totalOffset + 2u]);`
    })
  );
  for (let iteration = 0; iteration < options.maximumIterations; iteration++) {
    appendObjectiveNodes(iteration);
    // A gate writer cannot itself be indirect on the same buffer.
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-temperature-narrow-${iteration}`,
        operation,
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('state', state, 'read_write'),
          getWGSLKernelBinding('total', total),
          gate.binding
        ],
        declarations: STATE_LAYOUT_WGSL + GOLDEN_PROBES_WGSL + STORE_BEST_CANDIDATE_WGSL,
        body: `
if (state[stateOffset + SEARCH_ACTIVE] == 0.0) { return; }
var lower = state[stateOffset + LOWER];
var upper = state[stateOffset + UPPER];
let probes = goldenProbes(lower, upper);
let leftLoss = total[totalOffset];
let rightLoss = total[totalOffset + 1u];
considerTemperature(probes.x, leftLoss);
considerTemperature(probes.y, rightLoss);
if (leftLoss <= rightLoss) {
  upper = probes.y;
} else {
  lower = probes.x;
}
state[stateOffset + LOWER] = lower;
state[stateOffset + UPPER] = upper;
state[stateOffset + ITERATION_COUNT] += 1.0;
if (upper - lower <= state[stateOffset + TOLERANCE]) {
  state[stateOffset + SEARCH_ACTIVE] = 0.0;
  ${gate.disarmWGSL}
}`
      })
    );
  }
  appendObjectiveNodes('final');
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-temperature-publish`,
      operation,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('state', state),
        getWGSLKernelBinding('total', total),
        getWGSLKernelBinding('temperatureValues', output.temperature, 'read_write'),
        getWGSLKernelBinding('loss', output.negativeLogLikelihood, 'read_write'),
        getWGSLKernelBinding('validity', output.status.validity, 'read_write'),
        getWGSLKernelBinding('iterationCount', output.status.iterationCount, 'read_write'),
        getWGSLKernelBinding('converged', output.status.converged, 'read_write'),
        getWGSLKernelBinding(
          'iterationLimitReached',
          output.status.iterationLimitReached,
          'read_write'
        )
      ],
      declarations: RASTER_FINITE_WGSL + STATE_LAYOUT_WGSL,
      body: `
let support = total[totalOffset + 3u];
let valid = support > 0.0;
var temperature = missing();
var lossValue = missing();
var didConverge = false;
if (valid) {
  let lower = state[stateOffset + LOWER];
  let width = state[stateOffset + UPPER] - lower;
  let midpointWins = total[totalOffset] < state[stateOffset + BEST_LOSS];
  temperature = select(state[stateOffset + BEST_TEMPERATURE], lower + 0.5 * width, midpointWins);
  let bestLoss = select(state[stateOffset + BEST_LOSS], total[totalOffset], midpointWins);
  let positiveLoss = select(total[totalOffset + 2u], total[totalOffset + 1u], midpointWins) > 0.0;
  let scaledLoss = bestLoss * (f32(${cellCount}u) / support);
  // A valid temperature can still have an NLL too large for its float32 destination.
  var lossBits = 0x7f800000u;
  if (scaledLoss <= 3.402823466e38 * (1.0 / 64.0)) { lossBits = bitcast<u32>(64.0 * scaledLoss); }
  if (bestLoss != 0.0 || !positiveLoss) { lossValue = bitcast<f32>(lossBits); }
  didConverge = width <= state[stateOffset + TOLERANCE];
}
temperatureValues[temperatureValuesOffset] = temperature;
loss[lossOffset] = lossValue;
validity[validityOffset] = u32(valid);
iterationCount[iterationCountOffset] = u32(state[stateOffset + ITERATION_COUNT]);
converged[convergedOffset] = u32(didConverge);
iterationLimitReached[iterationLimitReachedOffset] = u32(valid && !didConverge);`
    })
  );
  return nodes;
}
