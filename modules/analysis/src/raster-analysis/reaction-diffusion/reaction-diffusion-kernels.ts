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
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import type {GPUReactionDiffusionProps} from './gpu-reaction-diffusion';
import {
  type getReactionDiffusionPlan,
  GPU_REACTION_DIFFUSION_MAXIMUM_CONCENTRATION,
  REACTION_DIFFUSION_MAXIMUM_RATE,
  REACTION_DIFFUSION_PARAMETER_SLOTS
} from './reaction-diffusion-parameters';

const OPERATION = 'GPUReactionDiffusion';
const STEP_WORKGROUP_SIZE = 64;
export const REACTION_DIFFUSION_COEFFICIENT_COUNT = 9;

const VALIDITY_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn isUsableConcentration(word: u32) -> bool {
  const maximumConcentration = 0x1p${Math.log2(GPU_REACTION_DIFFUSION_MAXIMUM_CONCENTRATION)}f;
  // Float comparisons may flush subnormals. Only the negative-zero word may have its sign set.
  return word <= bitcast<u32>(maximumConcentration) || word == 0x80000000u;
}
fn isUsableState(words: vec2<u32>) -> bool {
  return isUsableConcentration(words.x) && isUsableConcentration(words.y);
}
fn isUsableRate(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 && value <= ${REACTION_DIFFUSION_MAXIMUM_RATE}.0;
}
`;

// Evaluate products in range before scaling. An oversized transfer exceeds every possible
// source concentration plus feed, so the finite upper sentinel forces rejection of that trial.
const SCALED_REACTION_WGSL = /* wgsl */ `
struct ReactionDiffusionFactor {
  fraction: f32,
  exponent: i32,
}

fn splitReactionDiffusionFactor(value: f32, bits: u32) -> ReactionDiffusionFactor {
  if (bits < 0x00800000u) {
    // frexp is defined for normal values only. Convert the nonzero subnormal significand
    // as a small integer and account for its 2^-149 unit in the exponent.
    let parts = frexp(f32(bits));
    return ReactionDiffusionFactor(parts.fract, parts.exp - 149);
  }
  let parts = frexp(value);
  return ReactionDiffusionFactor(parts.fract, parts.exp);
}

fn getReactionDiffusionProduct(factors: vec4<f32>) -> f32 {
  let bits = bitcast<vec4<u32>>(factors) & vec4<u32>(0x7fffffffu);
  if (any(bits == vec4<u32>(0u))) { return 0.0; }
  // Every intermediate and final product is normal in this common range, in any order.
  if (all(factors >= vec4<f32>(0x1p-24f)) && all(factors <= vec4<f32>(0x1p24f))) {
    return (factors.x * factors.y) * (factors.z * factors.w);
  }
  let first = splitReactionDiffusionFactor(factors.x, bits.x);
  let second = splitReactionDiffusionFactor(factors.y, bits.y);
  let third = splitReactionDiffusionFactor(factors.z, bits.z);
  let fourth = splitReactionDiffusionFactor(factors.w, bits.w);
  let product = frexp((first.fraction * second.fraction) * (third.fraction * fourth.fraction));
  let exponent = first.exponent + second.exponent + third.exponent + fourth.exponent + product.exp;
  if (exponent > 124) { return 0x1p124f; }
  if (exponent < -125) { return 0.0; }
  return ldexp(product.fract, exponent);
}
`;

const STEP_WGSL = /* wgsl */ `
override WIDTH: i32;
override HEIGHT: i32;
override PERIODIC: bool;
${VALIDITY_WGSL}
${SCALED_REACTION_WGSL}
var<workgroup> workgroupFailed: atomic<u32>;

fn getNeighbor(column: i32, row: i32, center: vec2<f32>) -> vec2<f32> {
  var neighborColumn = column;
  var neighborRow = row;
  if (PERIODIC) {
    neighborColumn = (column + WIDTH) % WIDTH;
    neighborRow = (row + HEIGHT) % HEIGHT;
  } else if (column < 0 || row < 0 || column >= WIDTH || row >= HEIGHT) {
    return center;
  }
  let cell = u32(neighborRow * WIDTH + neighborColumn);
  if (!cellIncluded(cell)) { return center; }
  let word = currentOffset + 2u * cell;
  return bitcast<vec2<f32>>(vec2<u32>(current[word], current[word + 1u]));
}

fn getWeightedNeighbor(
  weight: vec2<f32>, neighbor: vec2<f32>, timeStep: f32, diffusivity: vec2<f32>, metric: f32
) -> vec2<f32> {
  var weighted = weight * neighbor;
  // A nonzero coefficient can underflow even though its product with the neighbor is normal.
  // In that case, combine all four factors before scaling back to a concentration.
  if (weight.x == 0.0 && (bitcast<u32>(diffusivity.x) & 0x7fffffffu) != 0u) {
    weighted.x = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusivity.x, metric, neighbor.x));
  }
  if (weight.y == 0.0 && (bitcast<u32>(diffusivity.y) & 0x7fffffffu) != 0u) {
    weighted.y = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusivity.y, metric, neighbor.y));
  }
  return weighted;
}

fn getRetainedCenter(center: f32, diffusionWeight: f32, timeStep: f32, lossRate: f32) -> f32 {
  if (diffusionWeight == 0.0) {
    // At the diffusion limit a tiny loss coefficient can still remove a normal concentration.
    return -getReactionDiffusionProduct(vec4<f32>(timeStep, lossRate, center, 1.0));
  }
  let retainedWeight = fma(-timeStep, lossRate, diffusionWeight);
  return sign(retainedWeight) *
    getReactionDiffusionProduct(vec4<f32>(abs(retainedWeight), center, 1.0, 1.0));
}

fn advanceCell(cell: u32) -> bool {
  let currentWord = currentOffset + 2u * cell;
  let nextWord = nextStateOffset + 2u * cell;
  let raw = vec2<u32>(current[currentWord], current[currentWord + 1u]);
  if (!cellIncluded(cell)) {
    nextState[nextWord] = raw.x;
    nextState[nextWord + 1u] = raw.y;
    return false;
  }

  let center = bitcast<vec2<f32>>(raw);
  let column = i32(cell) % WIDTH;
  let row = i32(cell) / WIDTH;
  let left = getNeighbor(column - 1, row, center);
  let right = getNeighbor(column + 1, row, center);
  let above = getNeighbor(column, row - 1, center);
  let below = getNeighbor(column, row + 1, center);
  let timeStep = coefficients[coefficientsOffset];
  let columnWeight = vec2<f32>(coefficients[coefficientsOffset + 1u], coefficients[coefficientsOffset + 2u]);
  let rowWeight = vec2<f32>(coefficients[coefficientsOffset + 3u], coefficients[coefficientsOffset + 4u]);
  let diffusivity = vec2<f32>(coefficients[coefficientsOffset + 5u], coefficients[coefficientsOffset + 6u]);
  let columnMetric = coefficients[coefficientsOffset + 7u];
  let rowMetric = coefficients[coefficientsOffset + 8u];
  // A face with the same concentration has exactly zero flux. Keep its weight in
  // the center coefficient, including reflected faces at edges and masks.
  let zero = vec2<f32>(0.0);
  let leftDiffers = left != center;
  let rightDiffers = right != center;
  let aboveDiffers = above != center;
  let belowDiffers = below != center;
  let columnOutflow = select(zero, columnWeight, leftDiffers) + select(zero, columnWeight, rightDiffers);
  let rowOutflow = select(zero, rowWeight, aboveDiffers) + select(zero, rowWeight, belowDiffers);
  // Subtract the greater axis outflow first to preserve the residual near the CFL limit.
  let centerWeight = max(zero,
    (vec2<f32>(1.0) - max(columnOutflow, rowOutflow)) - min(columnOutflow, rowOutflow));
  let incoming =
    getWeightedNeighbor(columnWeight, select(zero, left, leftDiffers), timeStep, diffusivity, columnMetric)
    + getWeightedNeighbor(columnWeight, select(zero, right, rightDiffers), timeStep, diffusivity, columnMetric)
    + getWeightedNeighbor(rowWeight, select(zero, above, aboveDiffers), timeStep, diffusivity, rowMetric)
    + getWeightedNeighbor(rowWeight, select(zero, below, belowDiffers), timeStep, diffusivity, rowMetric);
  let rateWord = ratesOffset + 2u * cell;
  let feed = rates[rateWord];
  let kill = rates[rateWord + 1u];
  let transfer = getReactionDiffusionProduct(vec4<f32>(timeStep, center.x, center.y, center.y));
  let feedSource = getReactionDiffusionProduct(vec4<f32>(timeStep, feed, 1.0, 1.0));
  // Combine loss with the coefficient before multiplying by the old concentration.
  // Source terms then never share a sum with the large terms that cancel in the coefficient.
  let retainedU = getRetainedCenter(center.x, centerWeight.x, timeStep, feed);
  let retainedV = getRetainedCenter(center.y, centerWeight.y, timeStep, feed + kill);
  let candidate = vec2<f32>(
    retainedU + incoming.x + (feedSource - transfer),
    retainedV + incoming.y + transfer
  );
  let packed = bitcast<vec2<u32>>(candidate);
  if (!isUsableState(packed)) { return true; }
  nextState[nextWord] = packed.x;
  nextState[nextWord + 1u] = packed.y;
  return false;
}
`;

function getStateBinding(
  name: string,
  view: GraphDataView<'float32x2'>,
  access: 'read' | 'read_write'
): WGSLKernelBinding {
  // Binding the raw words preserves masked cells exactly, including float32 NaN payloads.
  return {name, view, type: 'u32', access};
}

export function createReactionDiffusionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUReactionDiffusionProps>,
  plan: ReturnType<typeof getReactionDiffusionPlan>
): GPUCommandNode<Parameters>[] {
  const {grid, state, output, mask, rateRaster, stepCount} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const {alternate, status} = output;
  const feedBand =
    rateRaster && getRasterBufferBandNodes(graph, `${id}-feed`, rateRaster.feed, grid, true);
  const killBand =
    rateRaster && getRasterBufferBandNodes(graph, `${id}-kill`, rateRaster.kill, grid, true);
  const rates = createTransientView(graph, `${id}-cell-rates`, 'float32x2', cellCount);
  const invalid = createTransientView(graph, `${id}-invalid-cells`, 'uint32', cellCount);
  // [completed steps, trial step failure flag, run enabled].
  const control = createTransientView(graph, `${id}-run-state`, 'uint32', 3);
  // [time step, column weights (U,V), row weights (U,V), diffusivities (U,V), axis metrics].
  const coefficients = createTransientView(
    graph,
    `${id}-step-coefficients`,
    'float32',
    REACTION_DIFFUSION_COEFFICIENT_COUNT
  );
  const dispatch = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    shapes: [[cellCount, STEP_WORKGROUP_SIZE]]
  });
  const parameters = getWGSLKernelBinding('parameters', props.parameters);
  const controlRead = getWGSLKernelBinding('control', control);
  const controlWrite = getWGSLKernelBinding('control', control, 'read_write');
  const maskBindings = mask ? [getWGSLKernelBinding('mask', mask)] : [];
  const maskWGSL = `fn cellIncluded(cell: u32) -> bool {
    return ${mask ? 'mask[maskOffset + cell] != 0u' : 'true'};
  }`;
  const hasRasterRates = Boolean(feedBand && killBand);
  const rasterBindings =
    feedBand && killBand
      ? [
          getWGSLKernelBinding('feedValues', feedBand.band.storage.values),
          getWGSLKernelBinding('killValues', killBand.band.storage.values),
          getWGSLKernelBinding('feedValidity', feedBand.band.validity!),
          getWGSLKernelBinding('killValidity', killBand.band.validity!)
        ]
      : [parameters];

  const nodes = [
    ...(feedBand?.nodes ?? []),
    ...(killBand?.nodes ?? []),
    createWGSLKernelNode(graph, {
      id: `${id}-validate-cells`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getStateBinding('state', state, 'read'),
        ...maskBindings,
        ...rasterBindings,
        getWGSLKernelBinding('rates', rates, 'read_write'),
        getWGSLKernelBinding('invalid', invalid, 'read_write')
      ],
      declarations: `${VALIDITY_WGSL}\n${maskWGSL}`,
      body: /* wgsl */ `
  let rateWord = ratesOffset + 2u * index;
  invalid[invalidOffset + index] = 0u;
  rates[rateWord] = 0.0;
  rates[rateWord + 1u] = 0.0;
  if (!cellIncluded(index)) { return; }
  let stateWord = stateOffset + 2u * index;
  let concentration = vec2<u32>(state[stateWord], state[stateWord + 1u]);
  ${
    hasRasterRates
      ? `let feed = feedValues[feedValuesOffset + index];
  let kill = killValues[killValuesOffset + index];
  let ratesPresent = feedValidity[feedValidityOffset + index] != 0u
    && killValidity[killValidityOffset + index] != 0u;`
      : `let feed = parameters[parametersOffset + ${REACTION_DIFFUSION_PARAMETER_SLOTS.feed}u];
  let kill = parameters[parametersOffset + ${REACTION_DIFFUSION_PARAMETER_SLOTS.kill}u];
  let ratesPresent = true;`
  }
  rates[rateWord] = feed;
  rates[rateWord + 1u] = kill;
  let cellsUsable = isUsableState(concentration)${
    hasRasterRates ? ' && ratesPresent && isUsableRate(feed) && isUsableRate(kill)' : ''
  };
  invalid[invalidOffset + index] = u32(!cellsUsable);`
    }),
    ...new GPUReduction({
      id: `${id}-invalid-count`,
      input: invalid,
      output: status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        parameters,
        controlWrite,
        dispatch.binding,
        getWGSLKernelBinding('coefficients', coefficients, 'read_write'),
        getWGSLKernelBinding('invalidCount', status.invalidCount)
      ],
      declarations: /* wgsl */ `
  override MAXIMUM_TIME_STEP: f32;
  override MAXIMUM_DIFFUSIVITY: f32;
  override MAXIMUM_INVERSE_COLUMN_SPACING_SQUARED: f32;
  override MAXIMUM_INVERSE_ROW_SPACING_SQUARED: f32;
  ${VALIDITY_WGSL}
  ${SCALED_REACTION_WGSL}`,
      constants: {
        MAXIMUM_TIME_STEP: plan.timeStep,
        MAXIMUM_DIFFUSIVITY: plan.diffusivity,
        MAXIMUM_INVERSE_COLUMN_SPACING_SQUARED: plan.maximumInverseColumnSpacingSquared,
        MAXIMUM_INVERSE_ROW_SPACING_SQUARED: plan.maximumInverseRowSpacingSquared
      },
      body: /* wgsl */ `
  let timeStep = parameters[parametersOffset + ${REACTION_DIFFUSION_PARAMETER_SLOTS.timeStep}u];
  let diffusionU = parameters[parametersOffset + ${REACTION_DIFFUSION_PARAMETER_SLOTS.diffusionU}u];
  let diffusionV = parameters[parametersOffset + ${REACTION_DIFFUSION_PARAMETER_SLOTS.diffusionV}u];
  let columnMetric = parameters[parametersOffset + ${REACTION_DIFFUSION_PARAMETER_SLOTS.inverseColumnSpacingSquared}u];
  let rowMetric = parameters[parametersOffset + ${REACTION_DIFFUSION_PARAMETER_SLOTS.inverseRowSpacingSquared}u];
  var validSettings = isFiniteValue(timeStep) && timeStep >= 0x1p-126f && timeStep <= MAXIMUM_TIME_STEP
    && isFiniteValue(diffusionU) && diffusionU >= 0.0 && diffusionU <= MAXIMUM_DIFFUSIVITY
    && isFiniteValue(diffusionV) && diffusionV >= 0.0 && diffusionV <= MAXIMUM_DIFFUSIVITY
    && isFiniteValue(columnMetric) && columnMetric >= 0x1p-126f
    && columnMetric <= MAXIMUM_INVERSE_COLUMN_SPACING_SQUARED
    && isFiniteValue(rowMetric) && rowMetric >= 0x1p-126f
    && rowMetric <= MAXIMUM_INVERSE_ROW_SPACING_SQUARED${
      hasRasterRates
        ? ''
        : `
    && isUsableRate(parameters[parametersOffset + ${REACTION_DIFFUSION_PARAMETER_SLOTS.feed}u])
    && isUsableRate(parameters[parametersOffset + ${REACTION_DIFFUSION_PARAMETER_SLOTS.kill}u])`
    };
  if (validSettings) {
    let columnU = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusionU, columnMetric, 1.0));
    let columnV = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusionV, columnMetric, 1.0));
    let rowU = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusionU, rowMetric, 1.0));
    let rowV = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusionV, rowMetric, 1.0));
    validSettings = columnU + rowU <= 0.5 && columnV + rowV <= 0.5;
    coefficients[coefficientsOffset] = timeStep;
    coefficients[coefficientsOffset + 1u] = columnU;
    coefficients[coefficientsOffset + 2u] = columnV;
    coefficients[coefficientsOffset + 3u] = rowU;
    coefficients[coefficientsOffset + 4u] = rowV;
    coefficients[coefficientsOffset + 5u] = diffusionU;
    coefficients[coefficientsOffset + 6u] = diffusionV;
    coefficients[coefficientsOffset + 7u] = columnMetric;
    coefficients[coefficientsOffset + 8u] = rowMetric;
  }
  let runEnabled = validSettings && invalidCount[invalidCountOffset] == 0u;
  control[controlOffset] = 0u;
  control[controlOffset + 1u] = 0u;
  control[controlOffset + 2u] = u32(runEnabled);
  if (runEnabled) { ${dispatch.armWGSL} } else { ${dispatch.disarmWGSL} }`
    })
  ];

  for (let step = 0; step < stepCount; step++) {
    const [current, nextState] = step % 2 === 0 ? [state, alternate] : [alternate, state];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-step-${step}`,
        operation: OPERATION,
        variant: 'euler-step',
        invocationCount: cellCount,
        workgroupSize: STEP_WORKGROUP_SIZE,
        guardIndex: false,
        ...dispatch.getGate(0),
        bindings: [
          getStateBinding('current', current, 'read'),
          getStateBinding('nextState', nextState, 'read_write'),
          getWGSLKernelBinding('rates', rates),
          getWGSLKernelBinding('coefficients', coefficients),
          getWGSLKernelBinding('control', control, 'atomic'),
          ...maskBindings
        ],
        declarations: `${maskWGSL}\n${STEP_WGSL}`,
        constants: {
          WIDTH: width,
          HEIGHT: height,
          PERIODIC: Number(props.boundary === 'periodic')
        },
        body: /* wgsl */ `
  if (index < INVOCATION_COUNT && advanceCell(index)) {
    atomicOr(&workgroupFailed, 1u);
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&workgroupFailed) != 0u) {
    atomicOr(&control[controlOffset + 1u], 1u);
  }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-commit-${step}`,
        operation: OPERATION,
        variant: 'commit-step',
        invocationCount: 1,
        bindings: [controlWrite, dispatch.binding],
        body: /* wgsl */ `
  if (control[controlOffset + 2u] == 0u) { return; }
  if (control[controlOffset + 1u] == 0u) {
    control[controlOffset] += 1u;
  } else {
    control[controlOffset + 2u] = 0u;
    ${dispatch.disarmWGSL}
  }`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        controlRead,
        dispatch.binding,
        getWGSLKernelBinding('iterationCount', status.iterationCount, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      declarations: 'override STEP_COUNT: u32;',
      constants: {STEP_COUNT: stepCount},
      body: /* wgsl */ `
  let completed = control[controlOffset];
  iterationCount[iterationCountOffset] = completed;
  complete[completeOffset] = u32(control[controlOffset + 2u] != 0u && completed == STEP_COUNT);
  if ((completed & 1u) != 0u) { ${dispatch.armWGSL} } else { ${dispatch.disarmWGSL} }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-state`,
      operation: OPERATION,
      invocationCount: cellCount,
      workgroupSize: STEP_WORKGROUP_SIZE,
      ...dispatch.getGate(0),
      bindings: [
        getStateBinding('latest', alternate, 'read'),
        getStateBinding('state', state, 'read_write')
      ],
      body: /* wgsl */ `
  let component = 2u * index;
  state[stateOffset + component] = latest[latestOffset + component];
  state[stateOffset + component + 1u] = latest[latestOffset + component + 1u];`
    })
  );
  return nodes;
}
