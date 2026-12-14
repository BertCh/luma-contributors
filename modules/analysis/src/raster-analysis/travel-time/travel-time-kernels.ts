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
  validateGraphChunkBindingRanges,
  validateMaximumCount,
  validateRequirement,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {getRasterGroundCellSizeWGSL} from '../../analysis-core/contracts/raster-grid';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {GET_QUIET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {validateRasterFractionalBindingByteLength} from '../fractional-coverage/raster-fractional-tile-kernel';
import type {GPURasterTravelTimeProps} from './gpu-raster-travel-time';
import {
  RASTER_TRAVEL_TIME_GRID_SLOTS,
  RASTER_TRAVEL_TIME_MODE_CODES,
  RASTER_TRAVEL_TIME_MODE_SLOT,
  RASTER_TRAVEL_TIME_TOLERANCE_SLOT
} from './travel-time-parameters';

const OPERATION = 'GPURasterTravelTime';
// Both upstream medium converters use 8 × 8 workgroups.
const MEDIUM_CONVERSION_WORKGROUP_SIZE = 8;
const SWEEP_WORKGROUP_SIZE = 256;
// Published GPUReduction uses 256-way levels and a scalar finalize for uint32 max.
const REDUCTION_WORKGROUP_SIZE = 256;

type GridSize = {width: number; height: number};

function getColorInvocationCount({width, height}: GridSize): number {
  return Math.ceil(width / 2) * height;
}

/** Input length for each published reduction level, also used to size its dispatch gate. */
export function getRasterTravelTimeReductionInputLengths(grid: GridSize): number[] {
  let length = Math.ceil(getColorInvocationCount(grid) / SWEEP_WORKGROUP_SIZE);
  const lengths = [length];
  while (length > REDUCTION_WORKGROUP_SIZE) {
    length = Math.ceil(length / REDUCTION_WORKGROUP_SIZE);
    lengths.push(length);
  }
  return lengths;
}

// All times are nonnegative, so unsigned f32 bits preserve ordering. The sentinel is only
// compared as an integer, outside the range of every representable arrival.
const TIME_SENTINEL_WGSL = 'const UNREACHED_TIME: u32 = 0x7f800000u;';

const TRAVEL_TIME_RATIO_WGSL = /* wgsl */ `
${SCALED_QUOTIENT_WGSL}
// Outside this denominator range WGSL does not guarantee division accuracy. In particular,
// a backend that uses a reciprocal can flush the reciprocal of a large denominator to zero.
fn getTravelTimeRatio(value: f32, step: f32) -> f32 {
  if (step < 0x1p-126 || step > 0x1p126) {
    return getScaledQuotient(value, step, 1.0, 0);
  }
  return value / step;
}
`;

const POINT_SOURCE_WGSL = /* wgsl */ `
fn hasMatchingMedium(cell: u32, sampleBits: u32) -> bool {
  return mediumValidity[mediumValidityOffset + cell] != 0u &&
    bitcast<u32>(medium[mediumOffset + cell]) == sampleBits;
}

// With uniform spacing, matching valid medium values imply identical usable axial steps.
// Require both cells beside the diagonal as well as the seed so it cannot cut a corner.
fn hasHomogeneousDiagonalSeed(cell: u32, sampleBits: u32) -> bool {
  let column = i32(cell % WIDTH);
  let row = i32(cell / WIDTH);
  for (var rowOffset = -1; rowOffset <= 1; rowOffset += 2) {
    let seedRow = row + rowOffset;
    if (seedRow < 0 || seedRow >= i32(HEIGHT)) { continue; }
    for (var columnOffset = -1; columnOffset <= 1; columnOffset += 2) {
      let seedColumn = column + columnOffset;
      if (seedColumn < 0 || seedColumn >= i32(WIDTH)) { continue; }
      let vertical = u32(seedRow) * WIDTH + u32(column);
      let horizontal = u32(row) * WIDTH + u32(seedColumn);
      let seed = u32(seedRow) * WIDTH + u32(seedColumn);
      if (seedMask[seedMaskOffset + seed] != 0u &&
          hasMatchingMedium(seed, sampleBits) &&
          hasMatchingMedium(vertical, sampleBits) &&
          hasMatchingMedium(horizontal, sampleBits)) {
        return true;
      }
    }
  }
  return false;
}

fn getDiagonalTravelTime(steps: vec2<f32>) -> u32 {
  // Scale the hypotenuse calculation before squaring. Check the float32 limit before ldexp.
  let larger = max(steps.x, steps.y);
  let ratio = getTravelTimeRatio(min(steps.x, steps.y), larger);
  let scale = frexp(larger);
  let mantissa = scale.fract * sqrt(1.0 + ratio * ratio);
  if (scale.exp == 128 && mantissa >= 1.0) { return UNREACHED_TIME; }
  let bits = bitcast<u32>(ldexp(mantissa, scale.exp));
  return select(UNREACHED_TIME, bits, bits > 0u && bits < UNREACHED_TIME);
}
`;

const GODUNOV_WGSL = /* wgsl */ `
${TIME_SENTINEL_WGSL}
${IS_FINITE_VALUE_WGSL}
${TRAVEL_TIME_RATIO_WGSL}
var<workgroup> groupChanged: atomic<u32>;

fn getCellTime(cell: u32) -> u32 {
  return times[timesOffset + cell];
}

// Subtract the larger operand from float32 max. This difference is exact when the
// larger operand is at least half of max, the only case in which overflow is possible.
// Keep the unreached sentinel in integer space so shader arithmetic never consumes it.
fn addTravelTime(arrival: f32, increment: f32) -> u32 {
  let greater = max(arrival, increment);
  let lesser = min(arrival, increment);
  let headroom = bitcast<f32>(0x7f7fffffu) - greater;
  if (lesser > headroom) { return UNREACHED_TIME; }
  return bitcast<u32>(greater + lesser);
}

// Use the lower of the two neighbors on each axis. Measure the two-axis root from the larger
// neighbor and scale it by the smaller step to avoid squaring large times or reciprocal steps.
fn godunovTime(horizontal: u32, vertical: u32, horizontalStep: f32, verticalStep: f32) -> u32 {
  let horizontalFirst = horizontal <= vertical;
  let lower = bitcast<f32>(min(horizontal, vertical));
  let lowerStep = select(verticalStep, horizontalStep, horizontalFirst);
  let upperStep = select(horizontalStep, verticalStep, horizontalFirst);
  let upperBits = max(horizontal, vertical);
  if (upperBits == UNREACHED_TIME) { return addTravelTime(lower, lowerStep); }
  let upper = bitcast<f32>(upperBits);
  let gap = upper - lower;
  if (gap >= lowerStep) { return addTravelTime(lower, lowerStep); }
  let difference = getTravelTimeRatio(gap, lowerStep);
  if (difference >= 1.0) { return addTravelTime(lower, lowerStep); }

  let stepScale = min(lowerStep, upperStep);
  let lowerWeight = getTravelTimeRatio(stepScale, lowerStep);
  let upperWeight = getTravelTimeRatio(stepScale, upperStep);
  let quadratic = lowerWeight * lowerWeight + upperWeight * upperWeight;
  let linear = difference * lowerWeight;
  let constantTerm = (1.0 - difference) * (1.0 + difference);
  let root = constantTerm / (sqrt(linear * linear + quadratic * constantTerm) + linear);
  return min(addTravelTime(lower, lowerStep), addTravelTime(upper, stepScale * min(root, 1.0)));
}

fn relaxCell(column: u32, row: u32) -> bool {
  let cell = row * WIDTH + column;
  let oldTime = getCellTime(cell);
  let horizontalStep = stepX[stepXOffset + cell];
  if (oldTime == 0u || horizontalStep == 0.0) { return false; }

  var horizontal = UNREACHED_TIME;
  var vertical = UNREACHED_TIME;
  if (column > 0u) { horizontal = getCellTime(cell - 1u); }
  if (column + 1u < WIDTH) { horizontal = min(horizontal, getCellTime(cell + 1u)); }
  if (row > 0u) { vertical = getCellTime(cell - WIDTH); }
  if (row + 1u < HEIGHT) { vertical = min(vertical, getCellTime(cell + WIDTH)); }
  if (min(horizontal, vertical) == UNREACHED_TIME) { return false; }

  let candidateBits = godunovTime(horizontal, vertical, horizontalStep, stepY[stepYOffset + cell]);
  if (candidateBits >= oldTime) { return false; }
  times[timesOffset + cell] = candidateBits;
  if (oldTime == UNREACHED_TIME) { return true; }

  let suppliedTolerance = parameters[parametersOffset + ${RASTER_TRAVEL_TIME_TOLERANCE_SLOT}u];
  let tolerance = select(0.0, suppliedTolerance, isFiniteValue(suppliedTolerance) && suppliedTolerance >= 0.0);
  return bitcast<f32>(oldTime) - bitcast<f32>(candidateBits) > tolerance;
}`;

const SWEEP_BODY = /* wgsl */ `if (index < INVOCATION_COUNT) {
    let row = index / PAIR_WIDTH;
    let column = 2u * (index % PAIR_WIDTH) + ((row & 1u) ^ COLOR);
    if (column < WIDTH && relaxCell(column, row)) {
      atomicOr(&groupChanged, 1u);
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && workgroupIndex < GROUP_COUNT) {
    let changed = atomicLoad(&groupChanged);
    let flag = flagsOffset + workgroupIndex;
    if (COLOR == 0u) {
      flags[flag] = changed;
    } else {
      flags[flag] = max(flags[flag], changed);
    }
  }`;

export function createRasterTravelTimeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Readonly<GPURasterTravelTimeProps>,
  id: string,
  maximumIterations: number,
  callerViews: Readonly<Record<string, GraphDataView | undefined>>
): GPUCommandNode<Parameters>[] {
  const {grid, medium, output, seedMask, parameters} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const cellSizeMode = props.cellSizeMode ?? 'uniform';
  const initializeDiagonals =
    cellSizeMode === 'uniform' && maximumIterations > 0 && width > 1 && height > 1;
  const usesSlowness = props.mediumKind === 'slowness';
  validateRasterFractionalBindingByteLength(
    graph.device,
    id,
    'grid cell scratch',
    cellCount * 4,
    'reduce grid.width or grid.height'
  );
  if (maximumIterations > 0) {
    const {maxComputeWorkgroupSizeX, maxComputeInvocationsPerWorkgroup} = graph.device.limits;
    validateMaximumCount(
      id,
      'sweep workgroup size',
      SWEEP_WORKGROUP_SIZE,
      maxComputeWorkgroupSizeX,
      'maxComputeWorkgroupSizeX'
    );
    validateMaximumCount(
      id,
      'sweep workgroup size',
      SWEEP_WORKGROUP_SIZE,
      maxComputeInvocationsPerWorkgroup,
      'maxComputeInvocationsPerWorkgroup'
    );
  }

  validateGraphChunkBindingRanges(graph, id, callerViews);
  const convertMedium =
    medium.storage.kind !== 'buffer' ||
    medium.format !== 'float32' ||
    !medium.validity ||
    medium.scale !== undefined ||
    medium.offset !== undefined ||
    medium.noDataValue !== undefined;
  if (convertMedium) {
    const limits = graph.device.limits;
    const workgroupSize = MEDIUM_CONVERSION_WORKGROUP_SIZE;
    validateMaximumCount(
      id,
      'medium conversion grid width and height for the device dispatch limit',
      Math.max(width, height),
      workgroupSize * limits.maxComputeWorkgroupsPerDimension,
      'maxComputeWorkgroupsPerDimension'
    );
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= workgroupSize &&
        limits.maxComputeWorkgroupSizeY >= workgroupSize &&
        limits.maxComputeInvocationsPerWorkgroup >= workgroupSize * workgroupSize,
      `medium conversion requires device workgroups of at least ${workgroupSize} by ${workgroupSize} and ${workgroupSize * workgroupSize} invocations`
    );
  }
  const canonical = getRasterBufferBandNodes(graph, `${id}-medium`, medium, grid, convertMedium);
  const {band} = canonical;
  const times = createTransientView(graph, `${id}-times`, 'uint32', cellCount);
  const stepX = createTransientView(graph, `${id}-step-x`, 'float32', cellCount);
  const stepY = createTransientView(graph, `${id}-step-y`, 'float32', cellCount);
  // [iterationCount, converged]. Reset before every encoding so replay has no stale state.
  const iteration = createTransientView(graph, `${id}-iteration`, 'uint32', 2);
  const invocationCount = getColorInvocationCount(grid);
  const reductionInputLengths = getRasterTravelTimeReductionInputLengths(grid);
  const [groupCount] = reductionInputLengths;
  const gate =
    maximumIterations > 0
      ? createWGSLDispatchGate(graph, {
          id: `${id}-dispatch`,
          operation: OPERATION,
          shapes: [
            [invocationCount, SWEEP_WORKGROUP_SIZE],
            ...reductionInputLengths.map(length => [length, REDUCTION_WORKGROUP_SIZE] as const),
            [1, REDUCTION_WORKGROUP_SIZE]
          ]
        })
      : undefined;
  const parameterBinding = {
    name: 'parameters',
    view: parameters,
    type: 'f32',
    access: 'read'
  } as const;
  const initialize = createWGSLKernelNode(graph, {
    id: `${id}-initialize`,
    operation: OPERATION,
    invocationCount: cellCount,
    bindings: [
      {name: 'medium', view: band.storage.values, type: 'f32', access: 'read'},
      {name: 'mediumValidity', view: band.validity!, type: 'u32', access: 'read'},
      {name: 'seedMask', view: seedMask, type: 'u32', access: 'read'},
      parameterBinding,
      {name: 'times', view: times, type: 'u32', access: 'read_write'},
      {name: 'stepX', view: stepX, type: 'f32', access: 'read_write'},
      {name: 'stepY', view: stepY, type: 'f32', access: 'read_write'}
    ],
    declarations: `
override WIDTH: u32;
override CELL_SIZE_MODE: u32;
${cellSizeMode !== 'uniform' || initializeDiagonals ? 'override HEIGHT: u32;' : ''}
${TIME_SENTINEL_WGSL}
${IS_FINITE_VALUE_WGSL}
${getRasterGroundCellSizeWGSL(cellSizeMode, {...RASTER_TRAVEL_TIME_GRID_SLOTS, settingsName: 'parameters'})}
${!usesSlowness || initializeDiagonals ? TRAVEL_TIME_RATIO_WGSL : ''}
${initializeDiagonals ? POINT_SOURCE_WGSL : ''}`,
    constants: {
      WIDTH: width,
      CELL_SIZE_MODE: RASTER_TRAVEL_TIME_MODE_CODES[cellSizeMode],
      ...(cellSizeMode !== 'uniform' || initializeDiagonals ? {HEIGHT: height} : {})
    },
    body: `let sample = medium[mediumOffset + index];
  var steps = vec2<f32>(0.0);
  let packedMode = parameters[parametersOffset + ${RASTER_TRAVEL_TIME_MODE_SLOT}u];
  let modeMatches = bitcast<u32>(packedMode) == bitcast<u32>(f32(CELL_SIZE_MODE));
  if (modeMatches && mediumValidity[mediumValidityOffset + index] != 0u && isFiniteValue(sample) && sample > 0.0) {
    let spacing = getGroundCellSize(index / WIDTH);
    steps = ${usesSlowness ? 'spacing * sample' : 'vec2<f32>(getTravelTimeRatio(spacing.x, sample), getTravelTimeRatio(spacing.y, sample))'};
  }
  let passable = isFiniteValue(steps.x) && isFiniteValue(steps.y) && all(steps > vec2<f32>(0.0));
  stepX[stepXOffset + index] = select(0.0, steps.x, passable);
  stepY[stepYOffset + index] = select(0.0, steps.y, passable);
  let seeded = passable && seedMask[seedMaskOffset + index] != 0u;
  var initialTime = select(UNREACHED_TIME, 0u, seeded);
  ${
    initializeDiagonals
      ? `if (passable && !seeded && hasHomogeneousDiagonalSeed(index, bitcast<u32>(sample))) {
    initialTime = getDiagonalTravelTime(steps);
  }`
      : ''
  }
  times[timesOffset + index] = initialTime;`
  });
  const iterationWrite = {
    name: 'iteration',
    view: iteration,
    type: 'u32',
    access: 'read_write'
  } as const;
  const nodes = [
    ...canonical.nodes,
    initialize,
    createWGSLKernelNode(graph, {
      id: `${id}-reset`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: gate ? [iterationWrite, gate.binding] : [iterationWrite],
      body: `iteration[iterationOffset] = 0u;
  iteration[iterationOffset + 1u] = 0u;
  ${gate?.armWGSL ?? ''}`
    })
  ];

  if (gate) {
    const flags = createTransientView(graph, `${id}-change-flags`, 'uint32', groupCount);
    const changed = createTransientView(graph, `${id}-any-change`, 'uint32', 1);
    const reduction = new GPUReduction({
      id: `${id}-changes`,
      input: flags,
      output: changed,
      operation: 'max'
    }).getCommandNodes(graph);
    validateRequirement(
      id,
      reduction.length === reductionInputLengths.length + 1 &&
        reduction.every(node => node.type === 'compute'),
      'convergence reduction must provide one compute dispatch per level and a scalar finalize'
    );
    const sweepBindings: WGSLKernelBinding[] = [
      {name: 'times', view: times, type: 'u32', access: 'read_write'},
      {name: 'stepX', view: stepX, type: 'f32', access: 'read'},
      {name: 'stepY', view: stepY, type: 'f32', access: 'read'},
      {name: 'flags', view: flags, type: 'u32', access: 'read_write'},
      parameterBinding
    ];

    for (let sweep = 0; sweep < maximumIterations; sweep++) {
      for (const color of [0, 1]) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-sweep-${sweep}-color-${color}`,
            operation: OPERATION,
            variant: 'red-black-sweep',
            invocationCount,
            workgroupSize: SWEEP_WORKGROUP_SIZE,
            guardIndex: false,
            ...gate.getGate(0),
            bindings: sweepBindings,
            declarations: `override WIDTH: u32;
override HEIGHT: u32;
override PAIR_WIDTH: u32;
override GROUP_COUNT: u32;
override COLOR: u32;
${GODUNOV_WGSL}`,
            constants: {
              WIDTH: width,
              HEIGHT: height,
              PAIR_WIDTH: Math.ceil(width / 2),
              GROUP_COUNT: groupCount,
              COLOR: color
            },
            body: SWEEP_BODY
          })
        );
      }
      for (const [level, node] of reduction.entries()) {
        if (node.type !== 'compute') continue; // The convergence plan was checked above.
        const {condition, extraResources} = gate.getGate(level + 1);
        nodes.push({
          ...node,
          id: `${node.id}-sweep-${sweep}`,
          condition,
          resources: [...(node.resources ?? []), ...extraResources]
        });
      }
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-sweep-${sweep}-gate`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: [
            iterationWrite,
            {name: 'changed', view: changed, type: 'u32', access: 'read'},
            gate.binding
          ],
          body: `if (iteration[iterationOffset + 1u] != 0u) { return; }
  iteration[iterationOffset] += 1u;
  if (changed[changedOffset] == 0u) {
    iteration[iterationOffset + 1u] = 1u;
    ${gate.disarmWGSL}
  }`
        })
      );
    }
  }

  const statusBindings: WGSLKernelBinding[] = [
    {name: 'iteration', view: iteration, type: 'u32', access: 'read'},
    {name: 'converged', view: output.status.converged, type: 'u32', access: 'read_write'},
    {
      name: 'iterationLimitReached',
      view: output.status.iterationLimitReached,
      type: 'u32',
      access: 'read_write'
    }
  ];
  if (output.status.iterationCount) {
    statusBindings.push({
      name: 'iterationCount',
      view: output.status.iterationCount,
      type: 'u32',
      access: 'read_write'
    });
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-times`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        {name: 'times', view: times, type: 'u32', access: 'read'},
        {name: 'travelTimes', view: output.travelTimes, type: 'f32', access: 'read_write'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
      ],
      declarations: `${TIME_SENTINEL_WGSL}
${GET_QUIET_NAN_WGSL}`,
      body: `let bits = times[timesOffset + index];
  let reached = bits < UNREACHED_TIME;
  travelTimes[travelTimesOffset + index] = select(getQuietNaN(), bitcast<f32>(bits), reached);
  validity[validityOffset + index] = u32(reached);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: statusBindings,
      body: `let settled = iteration[iterationOffset + 1u];
  converged[convergedOffset] = settled;
  iterationLimitReached[iterationLimitReachedOffset] = 1u - settled;
  ${output.status.iterationCount ? 'iterationCount[iterationCountOffset] = iteration[iterationOffset];' : ''}`
    })
  );
  return nodes;
}
