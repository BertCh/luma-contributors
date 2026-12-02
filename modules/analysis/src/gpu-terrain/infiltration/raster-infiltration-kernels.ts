// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS,
  INFILTRATION_MAXIMUM_EVENT_DEPTH,
  INFILTRATION_MAXIMUM_RATE,
  INFILTRATION_MAXIMUM_TIME_STEP,
  INFILTRATION_MINIMUM_TIME_STEP,
  INFILTRATION_PARAMETER_WORDS
} from './raster-infiltration-parameters';

export const INFILTRATION_RANGE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn inInfiltrationRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
`;

const INFILTRATION_ITERATION_LIMIT_FLAG = 128;
const INFILTRATION_ITERATION_COUNT_MASK = INFILTRATION_ITERATION_LIMIT_FLAG - 1;

export const INFILTRATION_STEP_WGSL = /* wgsl */ `
${INFILTRATION_RANGE_WGSL}
${GET_NAN_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}

struct InfiltrationStep {
  infiltrated: f32,
  excess: f32,
  iterationStatus: u32,
}

fn validEventDepth(words: vec2<f32>) -> bool {
  // The high word is nonnegative. Use a conservative relative bound on the signed low
  // word so any normalized rounding residual of half an ulp or less is accepted.
  return inInfiltrationRange(words.x, 0.0, ${getWGSLFloatLiteral(INFILTRATION_MAXIMUM_EVENT_DEPTH)}) &&
    isFiniteValue(words.y) && abs(words.y) <= words.x * 5.96046448e-8;
}

fn advanceEventDepth(previous: vec2<f32>, increment: f32) -> vec2<f32> {
  if (increment == 0.0) { return previous; }
  // Event depths and increments are bounded; scaling by 2^24 cannot overflow. It puts
  // every normal operand above the rounding-error helper's 2^-103 cutoff, including
  // the signed remainder used to renormalize the two words.
  const depthScale = 16777216.0;
  let previousHigh = previous.x * depthScale;
  let previousLow = previous.y * depthScale;
  let scaledIncrement = increment * depthScale;
  let rounded = previousHigh + scaledIncrement;
  let remainder = previousLow + getAdditionRoundingError(previousHigh, scaledIncrement, rounded);
  let high = rounded + remainder;
  let low = getAdditionRoundingError(rounded, remainder, high);
  return vec2<f32>(high / depthScale, low / depthScale);
}

fn eventDepthAbove(previous: vec2<f32>, threshold: f32) -> f32 {
  // If the high word equals the threshold, the remainder alone determines the side.
  if (previous.x == threshold) { return previous.y; }
  return (previous.x - threshold) + previous.y;
}
`;

export const INFILTRATION_GREEN_AMPT_WGSL = /* wgsl */ `
override MAXIMUM_ITERATIONS: u32;

// 1 - log(1 + thickness / base) / (thickness / base), without cancellation at zero.
fn pondedCurvature(thickness: f32, base: f32) -> f32 {
  if (thickness > base) {
    let inverseRatio = base / thickness;
    if (inverseRatio == 0.0) { return 1.0; }
    return 1.0 - (log(1.0 + inverseRatio) - log(inverseRatio)) * inverseRatio;
  }
  let ratio = thickness / base;
  if (ratio <= 0.125) {
    // The series through ratio^8 stays well conditioned at zero.
    return ratio * (0.5 + ratio * (-1.0 / 3.0 + ratio * (0.25 + ratio *
      (-0.2 + ratio * (1.0 / 6.0 + ratio * (-1.0 / 7.0 + ratio *
      (0.125 - ratio / 9.0)))))));
  }
  return 1.0 - log(1.0 + ratio) / ratio;
}

// Evaluate conductivity * head / rateGap without flushing a representable quotient
// through a subnormal product or ratio. All three arguments are positive.
fn getPondingDepth(conductivity: f32, head: f32, rateGap: f32) -> f32 {
  let conductivityParts = frexp(conductivity);
  let headParts = frexp(head);
  let gapParts = frexp(rateGap);
  return ldexp(conductivityParts.fract * headParts.fract / gapParts.fract,
    conductivityParts.exp + headParts.exp - gapParts.exp);
}

fn greenAmptStep(
  previous: vec2<f32>, rainRate: f32, rainDepth: f32, timeStep: f32, conductivity: f32, head: f32
) -> InfiltrationStep {
  if (rainDepth == 0.0 || rainRate <= conductivity) {
    return InfiltrationStep(rainDepth, 0.0, 0u);
  }
  if (conductivity == 0.0) { return InfiltrationStep(0.0, rainDepth, 0u); }
  let rateGap = rainRate - conductivity;
  if (head == 0.0) {
    return InfiltrationStep(conductivity * timeStep, rateGap * timeStep, 0u);
  }

  // Before ponding, infiltration equals rainfall. After ponding, capacity is K(1 + head / F).
  let pondingDepth = getPondingDepth(conductivity, head, rateGap);
  let initialPondedGap = eventDepthAbove(previous, pondingDepth);
  let rainBeforePonding = min(rainDepth, max(-initialPondedGap, 0.0));
  let pondedRain = rainDepth - rainBeforePonding;
  if (pondedRain == 0.0) { return InfiltrationStep(rainDepth, 0.0, 0u); }
  let pondingStart = max(previous.x + previous.y, pondingDepth);
  let base = pondingStart + head;
  let pondedTime = select(pondedRain / rainRate, timeStep, rainBeforePonding == 0.0);
  // K * elapsed time can be subnormal even when capillary suction gives a normal depth.
  // Keep its factors normalized until the integrated time is relative to the bracket.
  let conductivityParts = frexp(conductivity);
  let timeParts = frexp(pondedTime);
  let timeSignificand = conductivityParts.fract * timeParts.fract;
  let timeExponent = conductivityParts.exp + timeParts.exp;

  // Bound by rainfall, the initial capacity, and the solution bound for dry soil.
  // Even from F = 0 the integrated time in conductivity units is at least
  // thickness^2 / (2 * (thickness + head)). In its inverse bound, use
  // sqrt(Kt + 2H) <= sqrt(Kt) + sqrt(2H). Take the square root in the normalized
  // range, then apply half the exponent. Fast math can fold sqrt(K)*sqrt(t)
  // into sqrt(K*t), where the subnormal product would flush before the square root.
  let oddTimeExponent = timeExponent & 1;
  let halfTimeExponent = (timeExponent - oddTimeExponent) / 2;
  let rootConductivityTime = ldexp(sqrt(ldexp(timeSignificand, oddTimeExponent)), halfTimeExponent);
  let dryUpper = rootConductivityTime * (2.0 * rootConductivityTime + sqrt(2.0 * head));
  let startingSlope = pondingStart / base;
  let capillaryFraction = head / base;
  var bracketScale = min(pondedRain, dryUpper);
  if (bracketScale == 0.0) { return InfiltrationStep(rainBeforePonding, pondedRain, 0u); }
  let bracketParts = frexp(bracketScale);
  var normalizedTime = min(1.0, ldexp(timeSignificand / bracketParts.fract,
    timeExponent - bracketParts.exp));
  if (normalizedTime < startingSlope) {
    let slopeParts = frexp(startingSlope);
    bracketScale = ldexp(timeSignificand / slopeParts.fract, timeExponent - slopeParts.exp);
    normalizedTime = startingSlope;
  }
  var lowerFraction = normalizedTime;
  var upperFraction = 1.0;

  var iterationCount: u32;
  let budget = min(MAXIMUM_ITERATIONS, ${GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS}u);
  // contract-allow: each cell bisects only its own bracket, bounded by GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS = 64.
  for (iterationCount = 0u; iterationCount < budget && upperFraction - lowerFraction > upperFraction * 1e-6; iterationCount++) {
    let middleFraction = lowerFraction + 0.5 * (upperFraction - lowerFraction);
    let trialDepth = middleFraction * bracketScale;
    // K * elapsed time divided by bracketScale, keeping the residual comparison at unit scale.
    let integrated = middleFraction * (startingSlope + capillaryFraction * pondedCurvature(trialDepth, base));
    if (integrated < normalizedTime) {
      lowerFraction = middleFraction;
    } else {
      upperFraction = middleFraction;
    }
  }
  let limited = upperFraction - lowerFraction > upperFraction * 1e-6;
  let midpoint = (lowerFraction + 0.5 * (upperFraction - lowerFraction)) * bracketScale;
  let pondedInfiltration = min(pondedRain, midpoint);
  if (!limited && pondedInfiltration >= 0.5 * pondedRain) {
    // At the solved increment x, x * (startingSlope + curvature) = pondedRain * K/r.
    // Evaluate the excess fraction without subtracting either two depths or two close slopes.
    // startingSlope - K/r = (r-K)/r * (Fstart - Fponding)/(Fstart + head).
    let curvature = capillaryFraction * pondedCurvature(pondedInfiltration, base);
    let slopeGap = (rateGap / rainRate) * (max(initialPondedGap, 0.0) / base);
    let excess = pondedRain * clamp((slopeGap + curvature) / (startingSlope + curvature), 0.0, 1.0);
    return InfiltrationStep(rainDepth - excess, excess, iterationCount);
  }
  let infiltrated = min(rainDepth, rainBeforePonding + pondedInfiltration);
  return InfiltrationStep(infiltrated, pondedRain - pondedInfiltration,
    iterationCount | select(0u, ${INFILTRATION_ITERATION_LIMIT_FLAG}u, limited));
}
`;

export const INFILTRATION_SCS_WGSL = /* wgsl */ `
fn curveNumberStep(
  previous: vec2<f32>, rainDepth: f32, curveNumber: f32, abstractionRatio: f32
) -> InfiltrationStep {
  if (curveNumber == 100.0) { return InfiltrationStep(0.0, rainDepth, 0u); }

  // S = (1000 / CN - 10) inches, expressed in meters.
  let retention = 0.254 * ((100.0 - curveNumber) / curveNumber);
  let signedEffectiveDepth = eventDepthAbove(previous, abstractionRatio * retention);
  let initiallyAbstracted = min(rainDepth, max(-signedEffectiveDepth, 0.0));
  let effectiveRain = rainDepth - initiallyAbstracted;
  let effectiveBefore = max(signedEffectiveDepth, 0.0);
  let effectiveAfter = effectiveBefore + effectiveRain;

  // Difference of Q(x) = x^2 / (x + S) in factored form, so a small step survives
  // even when the rounded before and after event depths coincide.
  let startTotal = effectiveBefore + retention;
  let endTotal = effectiveAfter + retention;
  let retentionAtStart = retention / startTotal;
  let excess = effectiveRain *
    (effectiveBefore / startTotal + retentionAtStart * (effectiveAfter / endTotal));
  let infiltrated = initiallyAbstracted + effectiveRain * retentionAtStart * (retention / endTotal);
  return InfiltrationStep(min(rainDepth, infiltrated), min(rainDepth, excess), 0u);
}
`;

export function getInfiltrationStepBody(hasMask: boolean, greenAmpt: boolean): string {
  return /* wgsl */ `
  let soilRow = soilOffset + 4u * index;
  let stateRow = eventDepthsOffset + 4u * index;
  let resultRow = resultOffset + 4u * index;
  let rainfallRate = rain[rainOffset + index];
  let timeStep = settings[settingsOffset + ${INFILTRATION_PARAMETER_WORDS.timeStep}u];
  let previousRain = vec2<f32>(eventDepths[stateRow], eventDepths[stateRow + 1u]);
  let previousInfiltration = vec2<f32>(eventDepths[stateRow + 2u], eventDepths[stateRow + 3u]);
  let validInput =
    ${hasMask ? 'rainValidity[rainValidityOffset + index] != 0u &&' : ''}
    soil[soilRow + 3u] != 0.0 &&
    inInfiltrationRange(rainfallRate, 0.0, ${getWGSLFloatLiteral(INFILTRATION_MAXIMUM_RATE)}) &&
    inInfiltrationRange(timeStep, ${getWGSLFloatLiteral(INFILTRATION_MINIMUM_TIME_STEP)},
      ${getWGSLFloatLiteral(INFILTRATION_MAXIMUM_TIME_STEP)}) &&
    validEventDepth(previousRain) && validEventDepth(previousInfiltration);
  result[resultRow] = getNaN();
  result[resultRow + 1u] = getNaN();
  result[resultRow + 2u] = getNaN();
  result[resultRow + 3u] = 0.0;
  cellIterations[cellIterationsOffset + index] = 0u;
  if (!validInput) { return; }

  let rainDepth = rainfallRate * timeStep;
  let step = ${greenAmpt ? 'greenAmptStep(previousInfiltration, rainfallRate, rainDepth, timeStep, soil[soilRow], soil[soilRow + 1u])' : 'curveNumberStep(previousRain, rainDepth, soil[soilRow], soil[soilRow + 1u])'};
  let nextRain = advanceEventDepth(previousRain, rainDepth);
  let nextInfiltration = advanceEventDepth(previousInfiltration, step.infiltrated);
  if (!validEventDepth(nextRain) || !validEventDepth(nextInfiltration)) { return; }

  eventDepths[stateRow] = nextRain.x;
  eventDepths[stateRow + 1u] = nextRain.y;
  eventDepths[stateRow + 2u] = nextInfiltration.x;
  eventDepths[stateRow + 3u] = nextInfiltration.y;
  result[resultRow] = step.infiltrated / timeStep;
  result[resultRow + 1u] = nextInfiltration.x;
  result[resultRow + 2u] = step.excess / timeStep;
  result[resultRow + 3u] = 1.0;
  cellIterations[cellIterationsOffset + index] = step.iterationStatus;`;
}

export const INFILTRATION_PUBLISH_RASTERS_WGSL = /* wgsl */ `
  let row = resultOffset + 4u * index;
  infiltrationRate[infiltrationRateOffset + index] = result[row];
  cumulativeInfiltration[cumulativeInfiltrationOffset + index] = result[row + 1u];
  rainfallExcessRate[rainfallExcessRateOffset + index] = result[row + 2u];
  validity[validityOffset + index] = u32(result[row + 3u]);`;

export const INFILTRATION_PUBLISH_STATUS_WGSL = /* wgsl */ `
  // Every limited cell reached the common cap, so a numeric maximum preserves both fields.
  let status = maximumStatus[maximumStatusOffset];
  let limited = status >= ${INFILTRATION_ITERATION_LIMIT_FLAG}u;
  iterationCount[iterationCountOffset] = status & ${INFILTRATION_ITERATION_COUNT_MASK}u;
  iterationLimitReached[iterationLimitReachedOffset] = u32(limited);
  converged[convergedOffset] = u32(!limited);`;
