// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {
  GET_QUIET_NAN_SEEDED_WGSL,
  IS_FINITE_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_PHYSARUM_NETWORK_DEPOSIT_SCALE,
  GPU_PHYSARUM_NETWORK_MAXIMUM_DEPOSIT_AMOUNT,
  PHYSARUM_MAXIMUM_ATTRACTOR_WEIGHT,
  PHYSARUM_MAXIMUM_CONCENTRATION,
  PHYSARUM_MAXIMUM_SENSOR_DISTANCE,
  PHYSARUM_MAXIMUM_STEP_DISTANCE,
  PHYSARUM_STEERING_PURPOSE
} from './physarum-network-parameters';

export const PHYSARUM_CONTROL_WORD_COUNT = 6;
export const PHYSARUM_CONTROL_WGSL = /* wgsl */ `
const STEP_TARGET: u32 = 0u;
const ITERATION: u32 = 1u;
const STARTING_STEP: u32 = 2u;
const SEED: u32 = 3u;
const INVALID_COUNT: u32 = 4u;
const LIMIT_REACHED: u32 = 5u;
`;

const GRID_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;

fn isInside(cell: vec2<i32>) -> bool {
  return all(cell >= vec2<i32>(0)) && all(cell < vec2<i32>(i32(WIDTH), i32(HEIGHT)));
}

fn getCellIndex(cell: vec2<i32>) -> u32 {
  return u32(cell.y) * WIDTH + u32(cell.x);
}
`;

const CONCENTRATION_WGSL = /* wgsl */ `
${IS_FINITE_BITS_WGSL}

fn getConcentration(value: f32) -> f32 {
  if (!isFiniteBits(value)) { return 0.0; }
  return clamp(value, 0.0, ${PHYSARUM_MAXIMUM_CONCENTRATION});
}
`;

const SETTINGS_WGSL = /* wgsl */ `
fn getSetting(setting: u32, maximum: f32) -> f32 {
  let value = parameters[parametersOffset + setting];
  if (!isFiniteBits(value)) { return 0.0; }
  return clamp(value, 0.0, maximum);
}
`;

export function getPhysarumDomainWGSL(
  hasMask: boolean,
  hasTrailValidity: boolean,
  hasOutputValidity: boolean
) {
  return {
    declarations: /* wgsl */ `
${GRID_WGSL}

fn isAllowed(cell: vec2<i32>) -> bool {
  if (!isInside(cell)) { return false; }
  let cellIndex = getCellIndex(cell);
  ${hasMask ? 'if (mask[maskOffset + cellIndex] == 0u) { return false; }' : ''}
  ${hasTrailValidity ? 'if (trailValidity[trailValidityOffset + cellIndex] == 0u) { return false; }' : ''}
  return true;
}
`,
    body: /* wgsl */ `
  let cell = vec2<i32>(i32(index % WIDTH), i32(index / WIDTH));
  var encodedDomain = 0u;
  if (isAllowed(cell)) {
    encodedDomain = 1u;
    // Eight bounded neighbors. Send each unavailable share back to the source.
    for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
      for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
        if (!isAllowed(cell + vec2<i32>(columnOffset, rowOffset))) {
          encodedDomain += 1u;
        }
      }
    }
  }
  domain[domainOffset + index] = encodedDomain;
  atomicStore(&deposits[depositsOffset + index], 0u);
  ${hasOutputValidity ? 'validity[validityOffset + index] = select(0u, 1u, encodedDomain != 0u);' : ''}
`
  };
}

export function getPhysarumAgentsWGSL(hasAttractor: boolean) {
  return {
    declarations: /* wgsl */ `
${GRID_WGSL}
${CONCENTRATION_WGSL}
${SETTINGS_WGSL}
${PHYSARUM_CONTROL_WGSL}
${PHILOX_WGSL}
const PI: f32 = 3.14159274;
const FULL_TURN: f32 = 6.28318548;
// The largest f32 below mathematical pi keeps even rounded endpoints in the accuracy range.
const TRIGONOMETRY_LIMIT: f32 = 3.1415925;

fn isAllowed(cell: vec2<i32>) -> bool {
  if (!isInside(cell)) { return false; }
  return domain[domainOffset + getCellIndex(cell)] != 0u;
}

fn direction(heading: f32) -> vec2<f32> {
  let reduced = heading - FULL_TURN * round(heading / FULL_TURN);
  let bounded = clamp(reduced, -TRIGONOMETRY_LIMIT, TRIGONOMETRY_LIMIT);
  return vec2<f32>(cos(bounded), sin(bounded));
}

fn wrapHeading(heading: f32) -> f32 {
  return heading - FULL_TURN * floor(heading / FULL_TURN);
}

struct SensorReading {
  trailValue: f32,
  attractorValue: f32,
}

fn sense(position: vec2<f32>, heading: f32, distance: f32) -> SensorReading {
  let cell = vec2<i32>(floor(position + direction(heading) * distance));
  if (!isAllowed(cell)) { return SensorReading(-1.0, 0.0); }
  let cellIndex = getCellIndex(cell);
  let concentration = getConcentration(trail[trailOffset + cellIndex]);
  return SensorReading(concentration, ${hasAttractor ? 'getConcentration(attractor[attractorOffset + cellIndex])' : '0.0'});
}

fn getScoreDifference(first: SensorReading, second: SensorReading, attractorWeight: f32) -> f32 {
  let trailDifference = first.trailValue - second.trailValue;
  // Blocked sensors rank below every valid sample. In valid pairs, subtract the common
  // attractor contribution before weighting so it cannot round away a trail difference.
  if (first.trailValue < 0.0 || second.trailValue < 0.0) { return trailDifference; }
  return trailDifference + attractorWeight * (first.attractorValue - second.attractorValue);
}

fn canMove(startCell: vec2<i32>, nextCell: vec2<i32>) -> bool {
  if (any(abs(nextCell - startCell) > vec2<i32>(1)) || !isAllowed(nextCell)) { return false; }
  if (startCell.x != nextCell.x && startCell.y != nextCell.y) {
    return isAllowed(vec2<i32>(startCell.x, nextCell.y)) &&
      isAllowed(vec2<i32>(nextCell.x, startCell.y));
  }
  return true;
}
`,
    body: /* wgsl */ `
  let positionIndex = positionsOffset + 2u * index;
  let headingIndex = headingsOffset + index;
  let position = vec2<f32>(positions[positionIndex], positions[positionIndex + 1u]);
  var heading = headings[headingIndex];
  let iteration = atomicLoad(&control[controlOffset + ITERATION]);
  let isFiniteAgent = isFiniteBits(position.x) && isFiniteBits(position.y) &&
    isFiniteBits(heading);
  if (!isFiniteAgent || abs(heading) > FULL_TURN ||
      any(position < vec2<f32>(0.0)) ||
      position.x >= f32(WIDTH) || position.y >= f32(HEIGHT)) {
    if (iteration == 0u) { atomicAdd(&control[controlOffset + INVALID_COUNT], 1u); }
    return;
  }
  let startCell = vec2<i32>(floor(position));
  if (!isAllowed(startCell)) {
    if (iteration == 0u) { atomicAdd(&control[controlOffset + INVALID_COUNT], 1u); }
    return;
  }

  let absoluteStep = atomicLoad(&control[controlOffset + STARTING_STEP]) + iteration;
  let seed = atomicLoad(&control[controlOffset + SEED]);
  let sensorDistance = getSetting(0u, ${PHYSARUM_MAXIMUM_SENSOR_DISTANCE}.0);
  let sensorAngle = getSetting(1u, PI);
  let rotationAngle = getSetting(2u, PI);
  let forward = sense(position, heading, sensorDistance);
  let positive = sense(position, heading + sensorAngle, sensorDistance);
  let negative = sense(position, heading - sensorAngle, sensorDistance);
  let attractorWeight = ${hasAttractor ? `getSetting(6u, ${PHYSARUM_MAXIMUM_ATTRACTOR_WEIGHT}.0)` : '0.0'};
  let forwardMinusPositive = getScoreDifference(forward, positive, attractorWeight);
  let forwardMinusNegative = getScoreDifference(forward, negative, attractorWeight);
  var hasRandom = false;
  var random = vec4<u32>(0u);
  let randomCounter = vec4<u32>(index, absoluteStep, 0u, 0u);
  let randomKey = vec2<u32>(seed, ${PHYSARUM_STEERING_PURPOSE}u);
  // Figure 3 keeps a strictly strongest forward heading. Otherwise compare the sides,
  // with a random turn when both beat forward.
  if (forwardMinusPositive < 0.0 && forwardMinusNegative < 0.0) {
    random = philox4x32(randomCounter, randomKey);
    hasRandom = true;
    heading += select(-rotationAngle, rotationAngle, (random.x & 1u) != 0u);
  } else if (forwardMinusPositive <= 0.0 || forwardMinusNegative <= 0.0) {
    let sideDifference = getScoreDifference(positive, negative, attractorWeight);
    if (sideDifference > 0.0) {
      heading += rotationAngle;
    } else if (sideDifference < 0.0) {
      heading -= rotationAngle;
    }
  }
  heading = wrapHeading(heading);
  let nextPosition = position + direction(heading) * getSetting(3u, ${PHYSARUM_MAXIMUM_STEP_DISTANCE}.0);
  let nextCell = vec2<i32>(floor(nextPosition));
  var destination = startCell;
  if (canMove(startCell, nextCell)) {
    positions[positionIndex] = nextPosition.x;
    positions[positionIndex + 1u] = nextPosition.y;
    destination = nextCell;
  } else {
    if (!hasRandom) { random = philox4x32(randomCounter, randomKey); }
    heading = FULL_TURN * philoxUnitFloat(random.y);
  }
  headings[headingIndex] = heading;
  let depositUnits = u32(getSetting(4u, ${GPU_PHYSARUM_NETWORK_DEPOSIT_SCALE * GPU_PHYSARUM_NETWORK_MAXIMUM_DEPOSIT_AMOUNT}.0));
  if (depositUnits != 0u) {
    atomicAdd(&deposits[depositsOffset + getCellIndex(destination)], depositUnits);
  }
`
  };
}

export const PHYSARUM_DEPOSIT_KERNEL = {
  declarations: CONCENTRATION_WGSL,
  body: /* wgsl */ `
  let deposited = atomicExchange(&deposits[depositsOffset + index], 0u);
  var concentration = 0.0;
  if (domain[domainOffset + index] != 0u) {
    concentration = getConcentration(trail[trailOffset + index]) +
      f32(deposited) / ${GPU_PHYSARUM_NETWORK_DEPOSIT_SCALE}.0;
  }
  combined[combinedOffset + index] = concentration;
`
};

export const PHYSARUM_DECAY_KERNEL = {
  declarations: /* wgsl */ `
${IS_FINITE_BITS_WGSL}
${SETTINGS_WGSL}
${GET_QUIET_NAN_SEEDED_WGSL}
`,
  body: /* wgsl */ `
  let encodedDomain = domain[domainOffset + index];
  if (encodedDomain == 0u) {
    trail[trailOffset + index] = getQuietNaN(index);
    return;
  }
  let reflected = (f32(encodedDomain - 1u) / 9.0) * combined[combinedOffset + index];
  trail[trailOffset + index] =
    (diffused[diffusedOffset + index] + reflected) * (1.0 - getSetting(5u, 1.0));
`
};
