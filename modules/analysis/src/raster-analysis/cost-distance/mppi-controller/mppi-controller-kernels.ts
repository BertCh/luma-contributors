// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COUNTER_RANDOM_STREAM_WGSL} from '../../../analysis-core/counter-random-stream/index';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL,
  GET_QUIET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {MAXIMUM_MPPI_VELOCITY, MINIMUM_MPPI_POSITIVE_PARAMETER} from './mppi-controller-parameters';
import {MPPI_SWEEP_DECLARATIONS} from './mppi-controller-sweep';

/** First three contribution segments are weight, weight squared, and admissibility. */
export const MPPI_SUM_PREFIX_LENGTH = 3;

export const MPPI_ROLLOUT_COUNT_DECLARATION = 'override ROLLOUT_COUNT: u32;';
const MPPI_SUM_PREFIX_DECLARATION = `const SUM_PREFIX_LENGTH = ${MPPI_SUM_PREFIX_LENGTH}u;`;

const MPPI_PARAMETER_DECLARATIONS = /* wgsl */ `
fn getSetting(word: u32) -> f32 {
  return bitcast<f32>(settings[settingsOffset + word]);
}
`;

export function getMPPIRolloutDeclarations(options: {
  distanceField: boolean;
  hasValidity: boolean;
  hasNoData: boolean;
}): string {
  return /* wgsl */ `
${MPPI_ROLLOUT_COUNT_DECLARATION}
override STEP_COUNT: u32;
${MPPI_PARAMETER_DECLARATIONS}
${COUNTER_RANDOM_STREAM_WGSL}
${GET_QUIET_NAN_WGSL}
${GET_ORDERED_KEY_WGSL}
${MPPI_SWEEP_DECLARATIONS}

const MINIMUM_POSITIVE = ${MINIMUM_MPPI_POSITIVE_PARAMETER};
const MAXIMUM_VELOCITY = ${MAXIMUM_MPPI_VELOCITY}.0;
// Application-specific draw tags in the registered counterRandomStream purpose.
const VELOCITY_X_DRAW = 0x4d505000u;
const VELOCITY_Y_DRAW = 0x4d505001u;

fn readCellValue(cell: vec2<u32>) -> f32 {
  let rowIndex = cell.y * GRID_WIDTH + cell.x;
  ${options.hasValidity ? 'if (fieldValidity[fieldValidityOffset + rowIndex] == 0u) { return -1.0; }' : ''}
  let rawValue = fieldValues[fieldValuesOffset + rowIndex];
  if (!isFiniteValue(rawValue)${options.hasNoData ? ' || rawValue == model[modelOffset + 8u]' : ''}) {
    return -1.0;
  }
  let value = rawValue * model[modelOffset + 6u] + model[modelOffset + 7u];
  return select(-1.0, value, isFiniteValue(value) && value >= 0.0);
}

fn isPassable(value: f32, clearance: f32) -> bool {
  ${options.distanceField ? 'return value > clearance;' : 'return value >= 0.0;'}
}

fn getFieldCost(value: f32, preferredClearance: f32) -> f32 {
  ${options.distanceField ? 'let shortfall = max(0.0, preferredClearance - value); return shortfall * shortfall;' : 'return value;'}
}
`;
}

export function getMPPIRolloutBody(writeTrajectories: boolean): string {
  return /* wgsl */ `
  // Keep the running, terminal and likelihood terms separate until the common costs are removed.
  let initialPosition = vec2<f32>(getSetting(0u), getSetting(1u));
  let goalPosition = vec2<f32>(getSetting(2u), getSetting(3u));
  let timeStep = getSetting(4u);
  let maximumVelocity = getSetting(5u);
  let noiseScale = getSetting(6u);
  let temperature = getSetting(7u);
  let fieldWeight = getSetting(8u);
  let goalWeight = getSetting(9u);
  let minimumClearance = getSetting(10u);
  let preferredClearance = getSetting(11u);
  let seed = settings[settingsOffset + 12u];
  let scenario = settings[settingsOffset + 13u];
  let origin = vec2<f32>(model[modelOffset + 4u], model[modelOffset + 5u]);
  let bound = vec2<f32>(maximumVelocity);
  let missing = getQuietNaN();
  let worldFromOrigin = initialPosition - origin;
  let originError = vec2<f32>(model[modelOffset + 9u], model[modelOffset + 10u]);
  let originSubtractionError = select(
    getWorldRounding(worldFromOrigin), vec2<f32>(MINIMUM_ROUNDING), origin == vec2<f32>(0.0));
  var pixel = getPixelOffset(worldFromOrigin, originError + originSubtractionError);
  var anchor = vec2<i32>(0);
  var admissible = isFinitePosition(worldFromOrigin) && isFinitePosition(goalPosition) &&
    isBoundedPixelOffset(pixel) && all(pixel.position >= vec2<f32>(0.0)) &&
    all(pixel.position < vec2<f32>(f32(GRID_WIDTH), f32(GRID_HEIGHT))) &&
    isFiniteValue(timeStep) && timeStep >= MINIMUM_POSITIVE &&
    isFiniteValue(maximumVelocity) && maximumVelocity >= MINIMUM_POSITIVE && maximumVelocity <= MAXIMUM_VELOCITY &&
    isFiniteValue(noiseScale) &&
    (noiseScale == 0.0 || (noiseScale >= MINIMUM_POSITIVE && noiseScale <= MAXIMUM_VELOCITY)) &&
    isFiniteValue(temperature) && temperature >= MINIMUM_POSITIVE &&
    isFiniteValue(fieldWeight) && fieldWeight >= 0.0 &&
    isFiniteValue(goalWeight) && goalWeight >= 0.0 &&
    isFiniteValue(minimumClearance) && minimumClearance >= 0.0 &&
    isFiniteValue(preferredClearance) && preferredClearance >= minimumClearance;
  if (admissible) {
    anchor = vec2<i32>(floor(pixel.position));
    pixel.position -= vec2<f32>(anchor);
    admissible = isSweepPassable(anchor, pixel, pixel, minimumClearance);
  }
  ${
    writeTrajectories
      ? `
  let trajectoryBase = trajectoriesOffset + 2u * index * (STEP_COUNT + 1u);
  trajectories[trajectoryBase] = select(missing, initialPosition.x, admissible);
  trajectories[trajectoryBase + 1u] = select(missing, initialPosition.y, admissible);
  `
      : ''
  }
  var displacement = vec2<f32>(0.0);
  var runningEnergy = 0.0;
  var likelihood = 0.0;
  var referenceCellCost = 0.0;
  if (admissible && fieldWeight > 0.0) {
    referenceCellCost = getFieldCost(readCellValue(vec2<u32>(anchor)), preferredClearance);
  }
  let runningScale = timeStep * fieldWeight;
  var step = 0u;
  for (; step < STEP_COUNT && admissible; step += 1u) {
    let controlRow = controlsOffset + 2u * step;
    let inputControl = vec2<f32>(controls[controlRow], controls[controlRow + 1u]);
    if (!isFinitePosition(inputControl)) { admissible = false; break; }
    let nominal = clamp(inputControl, -bound, bound);
    var proposed = nominal;
    var correction = 0.0;
    if (noiseScale > 0.0) {
      let standardNoise = vec2<f32>(
        counterRandomNormal(CounterRandomKey(seed, scenario, index, step, VELOCITY_X_DRAW)),
        counterRandomNormal(CounterRandomKey(seed, scenario, index, step, VELOCITY_Y_DRAW))
      );
      proposed += noiseScale * standardNoise;
      // log(q/p) for Gaussian means nominal and zero, omitting the common
      // |nominal|^2 / (2 * noiseScale^2) since it cancels in normalized weights.
      correction = dot(nominal, standardNoise) / noiseScale;
    }
    let velocity = clamp(proposed, -bound, bound);
    let worldStep = timeStep * velocity;
    let pixelStep = getPixelOffset(worldStep, getWorldRounding(worldStep));
    let nextPixel = PixelOffset(pixel.position + pixelStep.position,
      (pixel.error + pixelStep.error + vec2<f32>(RELATIVE_ROUNDING)) * (1.0 + RELATIVE_ROUNDING));
    let nextDisplacement = displacement + worldStep;
    let worldPosition = initialPosition + nextDisplacement;
    if (!isFinitePosition(worldPosition) || any(abs(pixelStep.position) > vec2<f32>(MAXIMUM_STEP_PIXELS)) ||
        !isSweepPassable(anchor, pixel, nextPixel, minimumClearance)) {
      admissible = false;
      break;
    }
    let anchorStep = vec2<i32>(floor(nextPixel.position));
    let nextAnchor = anchor + anchorStep;
    likelihood += correction;
    if (fieldWeight > 0.0) {
      let cellCost = getFieldCost(readCellValue(vec2<u32>(nextAnchor)), preferredClearance);
      // Unscaled weighted products must be finite in float32 even when division would rescue them.
      if (!isFiniteValue(runningScale) || !isFiniteValue(runningScale * cellCost)) {
        admissible = false;
        break;
      }
      runningEnergy += (runningScale * (cellCost - referenceCellCost)) / temperature;
    }
    if (!isFiniteValue(runningEnergy) || !isFiniteValue(likelihood)) { admissible = false; break; }
    let controlIndex = proposalsOffset + 2u * (step * ROLLOUT_COUNT + index);
    proposals[controlIndex] = proposed.x;
    proposals[controlIndex + 1u] = proposed.y;
    displacement = nextDisplacement;
    anchor = nextAnchor;
    pixel = PixelOffset(nextPixel.position - vec2<f32>(anchorStep), nextPixel.error);
    ${
      writeTrajectories
        ? `
    let positionIndex = trajectoryBase + 2u * (step + 1u);
    trajectories[positionIndex] = worldPosition.x;
    trajectories[positionIndex + 1u] = worldPosition.y;
    `
        : ''
    }
  }
  ${
    writeTrajectories
      ? `
  for (var unwrittenStep = step; unwrittenStep < STEP_COUNT; unwrittenStep += 1u) {
    let positionIndex = trajectoryBase + 2u * (unwrittenStep + 1u);
    trajectories[positionIndex] = missing;
    trajectories[positionIndex + 1u] = missing;
  }
  `
      : ''
  }
  var terminalEnergy = 0.0;
  if (admissible && goalWeight > 0.0) {
    let difference = (initialPosition - goalPosition) + displacement;
    let weightedTerminal = goalWeight * dot(difference, difference);
    admissible = isFiniteValue(weightedTerminal);
    terminalEnergy = weightedTerminal / temperature;
  }
  admissible = admissible && isFiniteValue(terminalEnergy);
  scoreParts[scorePartsOffset + index] = select(0xffffffffu, getOrderedKey(runningEnergy), admissible);
  scoreParts[scorePartsOffset + ROLLOUT_COUNT + index] = select(0xffffffffu, getOrderedKey(terminalEnergy), admissible);
  scoreParts[scorePartsOffset + 2u * ROLLOUT_COUNT + index] = bitcast<u32>(likelihood);
`;
}

export const MPPI_CENTER_SCORE_DECLARATIONS = /* wgsl */ `
${MPPI_ROLLOUT_COUNT_DECLARATION}
${DECODE_ORDERED_KEY_WGSL}
${GET_ORDERED_KEY_WGSL}
${IS_FINITE_VALUE_WGSL}
`;

export const MPPI_CENTER_SCORE_BODY = /* wgsl */ `
  let runningKey = scoreParts[scorePartsOffset + index];
  var scoreKey = 0xffffffffu;
  if (runningKey != 0xffffffffu) {
    let terminalKey = scoreParts[scorePartsOffset + ROLLOUT_COUNT + index];
    let likelihood = bitcast<f32>(scoreParts[scorePartsOffset + 2u * ROLLOUT_COUNT + index]);
    let running = decodeOrderedKey(runningKey) - decodeOrderedKey(costMinima[costMinimaOffset]);
    let terminal = decodeOrderedKey(terminalKey) - decodeOrderedKey(costMinima[costMinimaOffset + 1u]);
    let energy = (running + terminal) + likelihood;
    if (isFiniteValue(energy)) { scoreKey = getOrderedKey(energy); }
  }
  scores[scoresOffset + index] = scoreKey;
`;

export const MPPI_CONTRIBUTION_DECLARATIONS = /* wgsl */ `
${MPPI_ROLLOUT_COUNT_DECLARATION}
${MPPI_SUM_PREFIX_DECLARATION}
${DECODE_ORDERED_KEY_WGSL}
${IS_FINITE_VALUE_WGSL}
`;

export const MPPI_CONTRIBUTION_BODY = /* wgsl */ `
  let rollout = index % ROLLOUT_COUNT;
  let groupIndex = index / ROLLOUT_COUNT;
  let scoreKey = scores[scoresOffset + rollout];
  let admissible = scoreKey != 0xffffffffu;
  var weight = 0.0;
  if (admissible) {
    let exponent = decodeOrderedKey(minimumScore[minimumScoreOffset]) - decodeOrderedKey(scoreKey);
    if (isFiniteValue(exponent)) {
      weight = exp(min(0.0, exponent));
    }
  }
  if (groupIndex == 0u) {
    contributions[contributionsOffset + rollout] = weight;
    contributions[contributionsOffset + ROLLOUT_COUNT + rollout] = weight * weight;
    contributions[contributionsOffset + 2u * ROLLOUT_COUNT + rollout] = select(0.0, 1.0, admissible);
    return;
  }
  let controlComponent = proposalsOffset + 2u * ((groupIndex - 1u) * ROLLOUT_COUNT + rollout);
  let contributionIndex = contributionsOffset + (SUM_PREFIX_LENGTH + 2u * (groupIndex - 1u)) * ROLLOUT_COUNT + rollout;
  var weightedControl = vec2<f32>(0.0);
  if (weight > 0.0) {
    weightedControl = weight * vec2<f32>(proposals[controlComponent], proposals[controlComponent + 1u]);
  }
  contributions[contributionIndex] = weightedControl.x;
  contributions[contributionIndex + ROLLOUT_COUNT] = weightedControl.y;
`;

export const MPPI_PUBLISH_WEIGHTS_BODY = /* wgsl */ `
  let mass = sums[sumsOffset];
  let complete = mass > 0.0;
  var normalizedWeight = 0.0;
  if (complete) {
    normalizedWeight = contributions[contributionsOffset + index] / mass;
  }
  weights[weightsOffset + index] = normalizedWeight;
  if (index == 0u) {
    let admissibleCount = u32(sums[sumsOffset + 2u]);
    var support = 0.0;
    if (complete) {
      support = clamp(mass * mass / sums[sumsOffset + 1u], 1.0, f32(admissibleCount));
    }
    effectiveSupport[effectiveSupportOffset] = support;
    resultComplete[resultCompleteOffset] = select(0u, 1u, complete);
    invalidCount[invalidCountOffset] = ROLLOUT_COUNT - admissibleCount;
    approximation[approximationOffset] = select(0u, 1u, complete);
  }
`;

export const MPPI_PUBLISH_CONTROLS_DECLARATIONS = /* wgsl */ `
${MPPI_SUM_PREFIX_DECLARATION}
${MPPI_PARAMETER_DECLARATIONS}
${GET_QUIET_NAN_WGSL}
`;

export const MPPI_PUBLISH_CONTROLS_BODY = /* wgsl */ `
  let mass = sums[sumsOffset];
  var control = vec2<f32>(getQuietNaN());
  if (mass > 0.0) {
    let bound = vec2<f32>(getSetting(5u));
    let sumIndex = sumsOffset + SUM_PREFIX_LENGTH + 2u * index;
    control = clamp(vec2<f32>(sums[sumIndex], sums[sumIndex + 1u]) / mass, -bound, bound);
  }
  updatedControls[updatedControlsOffset + 2u * index] = control.x;
  updatedControls[updatedControlsOffset + 2u * index + 1u] = control.y;
`;
