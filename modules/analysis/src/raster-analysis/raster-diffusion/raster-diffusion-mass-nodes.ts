// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  FIXED_POINT_WGSL,
  getFixedPointAtomicAddWGSL
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as bind
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterDiffusionOutput} from './gpu-raster-diffusion';
import {DIFFUSION_PRODUCT_WGSL, DIFFUSION_SCALE_WGSL} from './raster-diffusion-arithmetic-wgsl';
import {DIFFUSION_CONTROL_WGSL, DIFFUSION_SETTINGS_WGSL} from './raster-diffusion-kernels';

const OPERATION = 'GPURasterDiffusion';
/** Extra graph nodes for a mass request, including the initial state snapshot. @internal */
export const DIFFUSION_MASS_NODE_COUNT = 6;
/** Spreads integer updates across independent sums, bounding the contended merge. */
const MAXIMUM_MASS_SHARDS = 1024;
const MASS_WORDS_PER_SHARD = 16;

const DIFFUSION_MASS_LAYOUT_WGSL = /* wgsl */ `
const MASS_VALUE_COUNT: u32 = 4u;
const BEFORE_MASS: u32 = 0u;
const AFTER_MASS: u32 = 1u;
const FORCING_MASS: u32 = 2u;
const CHANGE_MASS: u32 = 3u;
`;

/** Takes a GPU snapshot before the first state update and builds a deterministic mass diagnostic. @internal */
export function getRasterDiffusionMassNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: {
    state: GraphDataView<'float32'>;
    domain: GraphDataView<'uint32'>;
    forcing: GraphDataView<'float32'>;
    settings: GraphDataView<'float32'>;
    control: GraphDataView<'uint32'>;
    output: GPURasterDiffusionOutput;
    stepCount: number;
  }
) {
  const {state, domain, forcing, settings, control, output, stepCount} = props;
  const cellCount = state.length;
  const shardCount = Math.min(cellCount, MAXIMUM_MASS_SHARDS);
  // At most two signed state operands and stepCount forcing operands per cell in the balance.
  const headroom = Math.ceil(Math.log2(cellCount * (stepCount + 2)));
  const initial = createTransientView(graph, `${id}-mass-initial`, 'float32', cellCount);
  const scale = createTransientView(graph, `${id}-mass-scale`, 'uint32', 1);
  const shards = createTransientView(
    graph,
    `${id}-mass-shards`,
    'uint32',
    shardCount * MASS_WORDS_PER_SHARD
  );
  const totals = createTransientView(graph, `${id}-mass-totals`, 'uint32', MASS_WORDS_PER_SHARD);
  const stateRead = bind('state', state);
  const initialRead = bind('initial', initial);
  const controlRead = bind('control', control);
  const scaleRead = bind('massScale', scale);
  const samples = [
    controlRead,
    bind('domain', domain),
    stateRead,
    initialRead,
    bind('forcing', forcing)
  ];
  const scanDeclarations = `${DIFFUSION_CONTROL_WGSL}\n${FIXED_POINT_WGSL}`;
  const scanGuard =
    'if (control[controlOffset + INVALID_COUNT] != 0u || domain[domainOffset + index] == 0u) { return; }';
  const snapshot = createWGSLKernelNode(graph, {
    id: `${id}-mass-snapshot`,
    operation: OPERATION,
    invocationCount: cellCount,
    bindings: [stateRead, bind('initial', initial, 'read_write')],
    body: 'initial[initialOffset + index] = state[stateOffset + index];'
  });
  const massNodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-mass-clear`,
      operation: OPERATION,
      invocationCount: shards.length,
      bindings: [
        bind('massScale', scale, 'read_write'),
        bind('shards', shards, 'read_write'),
        bind('totals', totals, 'read_write')
      ],
      body: `
  shards[shardsOffset + index] = 0u;
  if (index < ${MASS_WORDS_PER_SHARD}u) { totals[totalsOffset + index] = 0u; }
  if (index == 0u) { massScale[massScaleOffset] = 0u; }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-mass-scale`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [...samples, bind('massScale', scale, 'atomic')],
      declarations: scanDeclarations,
      body: /* wgsl */ `
  ${scanGuard}
  let before = getFixedPointExponentBits(initial[initialOffset + index]);
  let after = getFixedPointExponentBits(state[stateOffset + index]);
  let source = getFixedPointExponentBits(forcing[forcingOffset + index]);
  atomicMax(&massScale[massScaleOffset], max(max(before, after), source));`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-mass-accumulate`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [...samples, scaleRead, bind('shards', shards, 'atomic')],
      constants: {MASS_SHARD_COUNT: shardCount, MASS_HEADROOM: headroom},
      declarations: /* wgsl */ `${scanDeclarations}
${DIFFUSION_MASS_LAYOUT_WGSL}
${getFixedPointAtomicAddWGSL('shards')}
override MASS_SHARD_COUNT: u32;
override MASS_HEADROOM: u32;

fn losesMassUnit(value: f32, unit: i32) -> u32 {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  if (magnitude == 0u) { return 0u; }
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = unit - (i32(max(1u, exponent)) - 150);
  if (shift <= 0) { return 0u; }
  if (shift >= 24) { return 1u; }
  return u32((significand & ((1u << u32(shift)) - 1u)) != 0u);
}

fn accumulateDiffusionMass(slot: u32, value: vec3u, inexactCount: u32) {
  addFixedPointToShards(slot, value);
  if (inexactCount != 0u) {
    let countBase = shardsOffset + 3u * MASS_SHARD_COUNT * MASS_VALUE_COUNT;
    atomicAdd(&shards[countBase + slot], inexactCount);
  }
}`,
      body: /* wgsl */ `
  ${scanGuard}
  let unit = getFixedPointUnitExponent(massScale[massScaleOffset], MASS_HEADROOM);
  let slot = (index % MASS_SHARD_COUNT) * MASS_VALUE_COUNT;
  let before = initial[initialOffset + index];
  let after = state[stateOffset + index];
  let source = forcing[forcingOffset + index];
  let beforeUnits = quantizeFixedPoint(before, unit);
  let afterUnits = quantizeFixedPoint(after, unit);
  let beforeLoss = losesMassUnit(before, unit);
  let afterLoss = losesMassUnit(after, unit);
  accumulateDiffusionMass(slot + BEFORE_MASS, beforeUnits, beforeLoss);
  accumulateDiffusionMass(slot + AFTER_MASS, afterUnits, afterLoss);
  accumulateDiffusionMass(slot + FORCING_MASS, quantizeFixedPoint(source, unit), losesMassUnit(source, unit));
  if (bitcast<u32>(before) != bitcast<u32>(after)) {
    let change = addFixedPoint(afterUnits, negateFixedPoint(beforeUnits));
    accumulateDiffusionMass(slot + CHANGE_MASS, change, beforeLoss + afterLoss);
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-mass-merge`,
      operation: OPERATION,
      invocationCount: shardCount * 4,
      bindings: [bind('shards', shards), bind('totals', totals, 'atomic')],
      constants: {MASS_SHARD_COUNT: shardCount},
      declarations: /* wgsl */ `${DIFFUSION_MASS_LAYOUT_WGSL}
override MASS_SHARD_COUNT: u32;
${getFixedPointAtomicAddWGSL('totals')}`,
      body: /* wgsl */ `
  let kind = index % MASS_VALUE_COUNT;
  let word = shardsOffset + 3u * index;
  addFixedPointToTotals(kind, vec3u(shards[word], shards[word + 1u], shards[word + 2u]));
  let count = shards[shardsOffset + 3u * MASS_SHARD_COUNT * MASS_VALUE_COUNT + index];
  if (count != 0u) { atomicAdd(&totals[totalsOffset + 3u * MASS_VALUE_COUNT + kind], count); }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-mass-balance`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        controlRead,
        bind('settings', settings),
        scaleRead,
        bind('totals', totals),
        ...(output.massBalance ? [bind('massBalance', output.massBalance, 'read_write')] : []),
        ...(output.status.massConserved
          ? [bind('massConserved', output.status.massConserved, 'read_write')]
          : [])
      ],
      constants: {MASS_HEADROOM: headroom},
      declarations: /* wgsl */ `${DIFFUSION_MASS_LAYOUT_WGSL}
${DIFFUSION_CONTROL_WGSL}
${DIFFUSION_SETTINGS_WGSL}
${FIXED_POINT_WGSL}
${GET_NAN_WGSL}
${DIFFUSION_SCALE_WGSL}
${DIFFUSION_PRODUCT_WGSL}
override MASS_HEADROOM: u32;

fn loadDiffusionMass(kind: u32) -> vec3u {
  let word = totalsOffset + 3u * kind;
  return vec3u(totals[word], totals[word + 1u], totals[word + 2u]);
}

fn getDiffusionMassLoss(kind: u32) -> f32 {
  return f32(totals[totalsOffset + 3u * MASS_VALUE_COUNT + kind]);
}

fn multiplyDiffusionMass(value: vec3u, steps: u32) -> vec3u {
  // Multiply the signed total modulo 2^96. Construction leaves room for every time step.
  let low = multiplyUint32Wide(value.x, steps);
  let middle = multiplyUint32Wide(value.y, steps);
  let middleWord = middle.y + low.x;
  let carry = u32(middleWord < middle.y);
  return vec3u(low.y, middleWord, value.z * steps + middle.x + carry);
}`,
      body: /* wgsl */ `
  let steps = control[controlOffset + COMPLETED_STEPS];
  let rateUnits = loadDiffusionMass(FORCING_MASS);
  let forcingUnits = multiplyDiffusionMass(rateUnits, steps);
  let changeUnits = loadDiffusionMass(CHANGE_MASS);
  let negativeForcingUnits = negateFixedPoint(forcingUnits);
  let balanceUnits = addFixedPoint(changeUnits, negativeForcingUnits);
  // Normalize all totals in the same units. Their floats stay in range even for very large sums.
  let exponent = getFixedPointUnitExponent(massScale[massScaleOffset], MASS_HEADROOM) + 95;
  let before = getFixedPointFloat(loadDiffusionMass(BEFORE_MASS), -95);
  let after = getFixedPointFloat(loadDiffusionMass(AFTER_MASS), -95);
  let added = getFixedPointFloat(forcingUnits, -95);
  let error = getFixedPointFloat(balanceUnits, -95);
  let area = settings[settingsOffset + CELL_AREA];
  let physicalBefore = multiplyDiffusionFloats(before, area, exponent);
  let physicalAfter = multiplyDiffusionFloats(after, area, exponent);
  let physicalAdded = multiplyDiffusionFloats(added, area, exponent);
  let physicalError = multiplyDiffusionFloats(error, area, exponent);
  let valid = control[controlOffset + INVALID_COUNT] == 0u && physicalBefore.valid != 0u &&
    physicalAfter.valid != 0u && physicalAdded.valid != 0u && physicalError.valid != 0u;
  ${
    output.massBalance
      ? `
  let missing = getNaN();
  massBalance[massBalanceOffset] = select(missing, physicalBefore.value, valid);
  massBalance[massBalanceOffset + 1u] = select(missing, physicalAfter.value, valid);
  massBalance[massBalanceOffset + 2u] = select(missing, physicalAdded.value, valid);
  massBalance[massBalanceOffset + 3u] = select(missing, physicalError.value, valid);`
      : ''
  }
  ${
    output.status.massConserved
      ? `
  massConserved[massConservedOffset] = 0u;
  if (!valid) { return; }
  // Each inexact operand loses at most one unit. Expand the upper bound and shrink the lower
  // bounds by 16 f32 unit roundoffs to cover decoding, count conversion, and threshold arithmetic.
  let unit = 0x1p-95;
  let upperMargin = 1.0 + 0x1p-20;
  let lowerMargin = 1.0 - 0x1p-20;
  let sourceLoss = getDiffusionMassLoss(FORCING_MASS) * f32(steps);
  let errorBound = (abs(error) + unit * (getDiffusionMassLoss(CHANGE_MASS) + sourceLoss)) * upperMargin;
  let beforeLower = abs(before) * lowerMargin - unit * getDiffusionMassLoss(BEFORE_MASS) * upperMargin;
  let afterLower = abs(after) * lowerMargin - unit * getDiffusionMassLoss(AFTER_MASS) * upperMargin;
  let sourceLower = abs(added) * lowerMargin - unit * sourceLoss * upperMargin;
  let referenceLower = max(0.0, max(max(beforeLower, afterLower), sourceLower)) * lowerMargin;
  let tolerance = settings[settingsOffset + MASS_TOLERANCE];
  let relativeLimit = tolerance * referenceLower * lowerMargin;
  let toleranceParts = splitDiffusionFloat(tolerance);
  let areaParts = splitDiffusionFloat(area);
  let unitFloor = scaleDiffusionFloat((toleranceParts.fraction / areaParts.fraction) * lowerMargin,
    toleranceParts.exponent - areaParts.exponent - exponent);
  let errorMagnitude = bitcast<u32>(errorBound) & 0x7fffffffu;
  let relativeMagnitude = bitcast<u32>(relativeLimit) & 0x7fffffffu;
  let floorMagnitude = bitcast<u32>(unitFloor.value) & 0x7fffffffu;
  massConserved[massConservedOffset] = u32(errorMagnitude <= relativeMagnitude ||
    unitFloor.valid == 0u || errorMagnitude <= floorMagnitude);`
      : ''
  }`
    })
  ];
  return {snapshot, massNodes};
}
