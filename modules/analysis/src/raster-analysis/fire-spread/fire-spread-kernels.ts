// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterGridWGSL} from '../cost-distance/raster-grid-utils';
import {
  createIterationFinalizeNode,
  createIterationGateNode,
  createIterationResetNode,
  createIterationState,
  getIterationCondition,
  ITERATION_GATE_WORKGROUP_SIZE
} from '../../analysis-core/kernels/iteration-gate/index';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {
  GPU_RASTER_FIRE_SPREAD_MAXIMUM_ANGLE,
  GPU_RASTER_FIRE_SPREAD_MAXIMUM_LENGTH_TO_BREADTH
} from './fire-spread-parameters';
import {getFireFrontierNodes} from './fire-spread-frontier';
import type {GPURasterFireSpreadOutput, GPURasterFireSpreadProps} from './gpu-raster-fire-spread';

const FIRE_STEP_WGSL = /* wgsl */ `
const KNIGHT_STEPS = array<vec2i, 8>(
  vec2i(2, 1), vec2i(1, 2), vec2i(-1, 2), vec2i(-2, 1),
  vec2i(-2, -1), vec2i(-1, -2), vec2i(1, -2), vec2i(2, -1)
);

fn getStepOffset(direction: u32) -> vec2i {
  if (direction < 8u) {
    return vec2i(getD8ColumnOffset(direction), getD8RowOffset(direction));
  }
  return KNIGHT_STEPS[direction - 8u];
}

fn getCellIndex(coordinate: vec2i) -> u32 {
  return u32(coordinate.y) * GRID_WIDTH + u32(coordinate.x);
}

// Unit direction, scaled length, then ground scale at the midpoint row.
fn getGroundStep(step: vec2i, row: i32) -> vec4f {
  let midpointRow = f32(row) + 0.5 - 0.5 * f32(step.y);
  let ground = getGroundCellSizeAtRowCoordinate(midpointRow);
  if (!isFiniteValue(ground.x) || !isFiniteValue(ground.y) || any(ground <= vec2f(0.0))) {
    return vec4f(0.0);
  }
  let scale = max(select(0.0, ground.x, step.x != 0), select(0.0, ground.y, step.y != 0));
  let scaleParts = frexp(scale);
  let groundParts = frexp(min(ground, vec2f(scale)));
  let scaledGround = ldexp(groundParts.fract / scaleParts.fract, groundParts.exp - vec2i(scaleParts.exp));
  let scaledDisplacement = vec2f(step) * scaledGround;
  let scaledLength = length(scaledDisplacement);
  return vec4f(scaledDisplacement / scaledLength, scaledLength, scale);
}
`;

const FIRE_COST_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}

fn getFireTimeRoundingError(first: f32, second: f32, rounded: f32) -> f32 {
  let smallerMagnitude = min(abs(first), abs(second));
  if (smallerMagnitude >= 0x1p-103f || smallerMagnitude < 0x1p-126f) {
    return getAdditionRoundingError(first, second, rounded);
  }
  if (!isFiniteValue(rounded)) { return 0.0; }
  // If either operand survived unchanged, the whole other operand is the residual.
  let roundedBits = bitcast<u32>(rounded);
  if (roundedBits == bitcast<u32>(first)) { return second; }
  if (roundedBits == bitcast<u32>(second)) { return first; }
  // Both operands are small here: an operand of magnitude at least 1 would swallow the other.
  // Scale by 2^23 to bring the smaller normal operand into the shared helper's range.
  let correction = getAdditionRoundingError(first * 0x1p23f, second * 0x1p23f, rounded * 0x1p23f);
  return correction * 0x1p-23f;
}

fn addFireTravelTime(accumulator: vec2f, value: f32) -> vec2f {
  let rounded = accumulator.x + value;
  return vec2f(rounded, accumulator.y + getFireTimeRoundingError(accumulator.x, value, rounded));
}

fn isPassable(cell: u32) -> bool {
  return physics[physicsOffset + 4u * cell] > 0.0;
}

// Rear-focus ellipse: R(theta) = headRate * (1 - eccentricity) / (1 - eccentricity*cos(theta)).
// Use 1 + angularFactor * (1 - cos(theta)) for the reciprocal shape term, including at the head.
fn getTravelTime(cell: u32, groundStep: vec4f, fraction: f32) -> f32 {
  let word = physicsOffset + 4u * cell;
  let head = vec2f(physics[word + 2u], physics[word + 3u]);
  let alignment = clamp(dot(groundStep.xy, head), -1.0, 1.0);
  let shape = 1.0 + physics[word + 1u] * (1.0 - alignment);
  // Cancel the distance and rate exponents before reconstructing a time. Neither the full
  // distance nor its reciprocal needs to fit in f32, including on a large diagonal.
  let distanceScale = frexp(groundStep.w);
  let rate = frexp(physics[word]);
  let scaledTime = frexp((distanceScale.fract / rate.fract) * groundStep.z * fraction * shape);
  let exponent = distanceScale.exp - rate.exp + scaledTime.exp;
  // 128 is the largest f32 exponent in frexp form.
  if (exponent > 128) { return getInfinity(); }
  return ldexp(scaledTime.fract, exponent);
}

fn getEdgeTime(start: vec2i, end: vec2i, step: vec2i, groundStep: vec4f) -> vec2f {
  if (groundStep.w <= 0.0) { return vec2f(getInfinity(), 0.0); }
  let startCell = getCellIndex(start);
  let endCell = getCellIndex(end);
  if (step.x != 0 && step.y != 0) {
    // Diagonals touch two side cells at the corner. Knights cross two cells between endpoints.
    let unitStep = sign(step);
    let firstAxis = select(vec2i(0, unitStep.y), vec2i(unitStep.x, 0), abs(step.x) >= abs(step.y));
    let firstSide = getCellIndex(start + firstAxis);
    let secondSide = getCellIndex(end - firstAxis);
    if (!isPassable(firstSide) || !isPassable(secondSide)) { return vec2f(getInfinity(), 0.0); }
    if (abs(step.x) != abs(step.y)) {
      // The knight's segment spends a quarter of its length in each of four cells.
      var time = vec2f(getTravelTime(startCell, groundStep, 0.25), 0.0);
      time = addFireTravelTime(time, getTravelTime(firstSide, groundStep, 0.25));
      time = addFireTravelTime(time, getTravelTime(secondSide, groundStep, 0.25));
      return addFireTravelTime(time, getTravelTime(endCell, groundStep, 0.25));
    }
  }

  let first = vec2f(getTravelTime(startCell, groundStep, 0.5), 0.0);
  return addFireTravelTime(first, getTravelTime(endCell, groundStep, 0.5));
}

fn addEdgeTime(arrival: vec2f, edgeTime: vec2f) -> vec2f {
  let partial = addFireTravelTime(arrival, edgeTime.x);
  let remainder = partial.y + edgeTime.y;
  let rounded = partial.x + remainder;
  // Re-normalize the residual so comparisons can use the rounded word, then its remainder.
  return vec2f(rounded, getFireTimeRoundingError(partial.x, remainder, rounded));
}

fn isEarlier(first: vec2f, second: vec2f) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}
`;

const FIRE_RELAX_LABEL_WGSL = /* wgsl */ `
  let previousWord = previousOffset + 3u * cell;
  let previousTime = vec2f(previous[previousWord], previous[previousWord + 1u]);
  var bestTime = previousTime;
  var bestMove = previous[previousWord + 2u];
  if (isPassable(cell) && previousTime.x != 0.0) {
    let destination = vec2i(i32(cell % GRID_WIDTH), i32(cell / GRID_WIDTH));
    for (var direction = 0u; direction < STENCIL_SIZE; direction++) {
      let step = getStepOffset(direction);
      let origin = destination - step;
      if (any(origin < vec2i(0)) || any(origin >= vec2i(i32(GRID_WIDTH), i32(GRID_HEIGHT)))) { continue; }
      let originWord = previousOffset + 3u * getCellIndex(origin);
      let originTime = vec2f(previous[originWord], previous[originWord + 1u]);
      if (!isFiniteValue(originTime.x) || !isEarlier(originTime, bestTime)) { continue; }
      let groundStep = getGroundStep(step, destination.y);
      let edgeTime = getEdgeTime(origin, destination, step, groundStep);
      if (!isFiniteValue(edgeTime.x) || edgeTime.x <= 0.0) { continue; }
      let candidate = addEdgeTime(originTime, edgeTime);
      if (isFiniteValue(candidate.x) && isEarlier(candidate, bestTime)) {
        bestTime = candidate;
        bestMove = f32(direction + 1u);
      }
    }
  }`;

function getIntegerHeadRateWGSL(band: GPURasterBand<'uint32' | 'sint32'>): string {
  const scale = Math.fround(band.scale ?? 1);
  const offset = Math.fround(band.offset ?? 0);
  if (scale === 0) return `let headRate = ${getWGSLFloatLiteral(offset)};`;
  const signed = band.format === 'sint32';
  const minimum = signed ? -(2 ** 31) : 0;
  const maximum = signed ? 2 ** 31 - 1 : 2 ** 32 - 1;
  const origin = Math.max(minimum, Math.min(maximum, Math.round(-offset / scale)));
  const originWord = origin - minimum;
  // Split the origin so each product with the float32 scale is exact in float64.
  const high = Math.trunc(origin / 65536) * 65536;
  const originRate = high * scale + offset + (origin - high) * scale;
  if (!Number.isFinite(Math.fround(originRate))) {
    // The integer closest to the calibration zero already gives an unrepresentable rate.
    return 'let headRate = getInfinity();';
  }
  return /* wgsl */ `
  // Bias signed samples into unsigned order so either magnitude of the difference fits in u32.
  let wordInOrder = bitcast<u32>(rawRate)${signed ? ' ^ 0x80000000u' : ''};
  let difference = wordInOrder - ${originWord}u;
  let signedDifference = select(-f32(0u - difference), f32(difference), wordInOrder >= ${originWord}u);
  let headRate = fma(signedDifference, ${getWGSLFloatLiteral(scale)}, ${getWGSLFloatLiteral(originRate)});`;
}

export function getRasterFireSpreadNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  props: Readonly<GPURasterFireSpreadProps>,
  maximumIterations: number,
  needsConversion: boolean,
  frontierCapacity: number | undefined
): readonly GPUCommandNode<Parameters>[] {
  const {grid, output} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const gridWGSL = getRasterGridWGSL({
    width,
    height,
    cellSizeMode: props.cellSizeMode ?? 'uniform'
  });
  const {band, nodes}: {band: GPURasterBand; nodes: GPUCommandNode<Parameters>[]} = needsConversion
    ? getRasterBufferBandNodes(graph, id, props.headRate, grid, true)
    : {band: props.headRate, nodes: []};
  const physics = createTransientView(graph, `${id}-physics`, 'float32x4', cellCount);
  // Each label stores the rounded arrival, its residual, and the one-based incoming step.
  const first = createTransientView(graph, `${id}-first-state`, 'float32x3', cellCount);
  const settingsBinding = getWGSLKernelBinding('settings', props.parameters);
  const optionalPhysicsBindings = [
    ['barrierMask', props.barrierMask],
    ['lengthToBreadth', props.lengthToBreadth],
    ['headDirectionRadians', props.headDirectionRadians]
  ] as const;
  const cellSizeMode = props.cellSizeMode ?? 'uniform';
  const edgeValidation =
    cellSizeMode === 'uniform'
      ? ''
      : `&& isFiniteValue(settings[settingsOffset + 2u]) && isFiniteValue(settings[settingsOffset + 3u])
         ${cellSizeMode === 'geographic' ? '&& abs(settings[settingsOffset + 2u]) <= 90.0 && abs(settings[settingsOffset + 3u]) <= 90.0' : ''}`;
  const rateSample =
    band.storage.kind === 'buffer'
      ? 'rate[rateOffset + index]'
      : `textureLoad(rateTexture, vec2i(i32(index % GRID_WIDTH), i32(index / GRID_WIDTH)), 0)[${band.storage.channel ?? 0}]`;
  const rejectIntegerNoData =
    band.format !== 'float32' && band.noDataValue !== undefined
      ? `if (bitcast<u32>(rawRate) == ${band.noDataValue >>> 0}u) { return 0.0; }`
      : '';
  const readHeadRateWGSL = /* wgsl */ `
fn readHeadRate(index: u32) -> f32 {
  let rawRate = ${rateSample};
  ${rejectIntegerNoData}
  ${band.format === 'float32' ? 'let headRate = rawRate;' : getIntegerHeadRateWGSL(band)}
  return headRate;
}
`;

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-physics`,
      operation,
      variant: 'prepare-physics',
      invocationCount: cellCount,
      bindings: [
        settingsBinding,
        ...(band.storage.kind === 'buffer'
          ? [getWGSLKernelBinding('rate', band.storage.values)]
          : []),
        ...(band.validity ? [getWGSLKernelBinding('validity', band.validity)] : []),
        ...optionalPhysicsBindings.flatMap(([name, view]) =>
          view ? [getWGSLKernelBinding(name, view)] : []
        ),
        getWGSLKernelBinding('physics', physics, 'read_write')
      ],
      textures:
        band.storage.kind === 'texture'
          ? [
              {
                name: 'rateTexture',
                texture: band.storage.view,
                sampleType:
                  band.format === 'uint32'
                    ? 'uint'
                    : band.format === 'sint32'
                      ? 'sint'
                      : 'unfilterable-float'
              }
            ]
          : undefined,
      declarations: `${gridWGSL}\n${readHeadRateWGSL}`,
      body: /* wgsl */ `
  let word = physicsOffset + 4u * index;
  let headRate = readHeadRate(index);
  let ratio = ${props.lengthToBreadth ? 'lengthToBreadth[lengthToBreadthOffset + index]' : 'settings[settingsOffset + 4u]'};
  let angle = ${props.headDirectionRadians ? 'headDirectionRadians[headDirectionRadiansOffset + index]' : 'settings[settingsOffset + 5u]'};
  let gridSize = vec2f(settings[settingsOffset], settings[settingsOffset + 1u]);
  let valid = isFiniteValue(headRate) && headRate > 0.0 &&
    isFiniteValue(ratio) && ratio >= 1.0 && ratio <= ${getWGSLFloatLiteral(GPU_RASTER_FIRE_SPREAD_MAXIMUM_LENGTH_TO_BREADTH)} &&
    isFiniteValue(angle) && abs(angle) <= ${getWGSLFloatLiteral(GPU_RASTER_FIRE_SPREAD_MAXIMUM_ANGLE)} &&
    isFiniteValue(gridSize.x) && isFiniteValue(gridSize.y) && all(gridSize > vec2f(0.0))
    ${edgeValidation}
    ${band.validity ? '&& validity[validityOffset + index] != 0u' : ''}
    ${props.barrierMask ? '&& barrierMask[barrierMaskOffset + index] == 0u' : ''};
  if (!valid) {
    physics[word] = 0.0;
    return;
  }
  let squaredRatio = ratio * ratio;
  let eccentricity = sqrt(1.0 - 1.0 / squaredRatio);
  physics[word] = headRate;
  physics[word + 1u] = eccentricity * (1.0 + eccentricity) * squaredRatio;
  physics[word + 2u] = cos(angle);
  physics[word + 3u] = sin(angle);`
    })
  );

  const relaxDeclarations = /* wgsl */ `
${gridWGSL}
${FIRE_STEP_WGSL}
${FIRE_COST_WGSL}
const STENCIL_SIZE: u32 = ${props.stencil ?? 16}u;`;
  const seedTime = /* wgsl */ `
  let burning = ignitionMask[ignitionMaskOffset + index] != 0u && physics[physicsOffset + 4u * index] > 0.0;
  let initialTime = select(getInfinity(), 0.0, burning);
  first[firstOffset + 3u * index] = initialTime;
  first[firstOffset + 3u * index + 1u] = 0.0;
  first[firstOffset + 3u * index + 2u] = 0.0;`;
  const approximation = output.status.approximation;
  if (approximation) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-approximation`,
        operation,
        view: approximation,
        type: 'u32',
        value: '1u'
      })
    );
  }
  if (frontierCapacity !== undefined) {
    nodes.push(
      ...getFireFrontierNodes(graph, {
        id,
        operation,
        cellCount,
        maximumIterations,
        frontierCapacity,
        first,
        physics,
        ignitionMask: props.ignitionMask,
        status: output.status,
        settingsBinding,
        gridWGSL,
        stepDeclarations: `${gridWGSL}\n${FIRE_STEP_WGSL}\nconst STENCIL_SIZE: u32 = ${props.stencil ?? 16}u;`,
        relaxDeclarations,
        relaxLabel: FIRE_RELAX_LABEL_WGSL,
        seedTime
      }),
      createFireSpreadPublishNode(graph, {
        id,
        operation,
        cellCount,
        settingsBinding,
        gridWGSL,
        output,
        labelBindings: [getWGSLKernelBinding('first', first)],
        readLabel: `
  let time = first[firstOffset + 3u * index];
  let incomingStep = first[firstOffset + 3u * index + 2u];`
      })
    );
    return nodes;
  }

  const second = createTransientView(graph, `${id}-second-state`, 'float32x3', cellCount);
  const iteration = createIterationState(graph, `${id}-iteration`, operation, cellCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-seed`,
      operation,
      variant: 'seed',
      invocationCount: cellCount,
      bindings: [
        settingsBinding,
        getWGSLKernelBinding('ignitionMask', props.ignitionMask),
        getWGSLKernelBinding('physics', physics),
        getWGSLKernelBinding('first', first, 'read_write'),
        getWGSLKernelBinding('second', second, 'read_write')
      ],
      declarations: gridWGSL,
      body: /* wgsl */ `
  ${seedTime}
  second[secondOffset + 3u * index] = initialTime;
  second[secondOffset + 3u * index + 1u] = 0.0;
  second[secondOffset + 3u * index + 2u] = 0.0;`
    }),
    createIterationResetNode(graph, {id: `${id}-reset`, operation, state: iteration})
  );

  for (let round = 0; round < maximumIterations; round++) {
    const [previous, next] = round % 2 === 0 ? [first, second] : [second, first];
    const roundId = `${id}-relax-${round}`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: roundId,
        operation,
        variant: 'relax',
        invocationCount: cellCount,
        workgroupSize: ITERATION_GATE_WORKGROUP_SIZE,
        ...getIterationCondition(iteration, roundId),
        bindings: [
          settingsBinding,
          getWGSLKernelBinding('physics', physics),
          getWGSLKernelBinding('previous', previous),
          getWGSLKernelBinding('next', next, 'read_write'),
          getWGSLKernelBinding('status', iteration.status, 'atomic')
        ],
        declarations: relaxDeclarations,
        body: /* wgsl */ `
  let cell = index;
  ${FIRE_RELAX_LABEL_WGSL}
  next[nextOffset + 3u * index] = bestTime.x;
  next[nextOffset + 3u * index + 1u] = bestTime.y;
  next[nextOffset + 3u * index + 2u] = bestMove;
  if (isEarlier(bestTime, previousTime)) { atomicOr(&status[statusOffset], 1u); }`
      }),
      createIterationGateNode(graph, {
        id: `${id}-gate-${round}`,
        operation,
        state: iteration,
        maximumIterations
      })
    );
  }

  nodes.push(
    createFireSpreadPublishNode(graph, {
      id,
      operation,
      cellCount,
      settingsBinding,
      gridWGSL,
      output,
      labelBindings: [
        getWGSLKernelBinding('first', first),
        getWGSLKernelBinding('second', second),
        getWGSLKernelBinding('status', iteration.status)
      ],
      readLabel: /* wgsl */ `
  let odd = (status[statusOffset + 2u] & 1u) != 0u;
  let time = select(first[firstOffset + 3u * index], second[secondOffset + 3u * index], odd);
  let incomingStep = select(first[firstOffset + 3u * index + 2u], second[secondOffset + 3u * index + 2u], odd);`
    }),
    createIterationFinalizeNode(graph, {
      id: `${id}-finalize`,
      operation,
      state: iteration,
      ...output.status
    })
  );
  if (output.status.candidateOverflow) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-candidate-overflow`,
        operation,
        view: output.status.candidateOverflow,
        type: 'u32',
        value: '0u'
      })
    );
  }
  return nodes;
}

function createFireSpreadPublishNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    operation,
    cellCount,
    settingsBinding,
    gridWGSL,
    output,
    labelBindings,
    readLabel
  }: {
    id: string;
    operation: string;
    cellCount: number;
    settingsBinding: WGSLKernelBinding;
    gridWGSL: string;
    output: GPURasterFireSpreadOutput;
    labelBindings: readonly WGSLKernelBinding[];
    readLabel: string;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation,
    variant: 'publish',
    invocationCount: cellCount,
    bindings: [
      settingsBinding,
      ...labelBindings,
      getWGSLKernelBinding('arrivalTime', output.arrivalTime, 'read_write'),
      getWGSLKernelBinding('spreadDirection', output.spreadDirection, 'read_write')
    ],
    declarations: `${gridWGSL}\n${FIRE_STEP_WGSL}`,
    body: /* wgsl */ `
  ${readLabel}
  var direction = vec2f(0.0);
  if (incomingStep > 0.0) {
    direction = getGroundStep(getStepOffset(u32(incomingStep) - 1u), i32(index / GRID_WIDTH)).xy;
  }
  arrivalTime[arrivalTimeOffset + index] = time;
  spreadDirection[spreadDirectionOffset + 2u * index] = direction.x;
  spreadDirection[spreadDirectionOffset + 2u * index + 1u] = direction.y;`
  });
}
