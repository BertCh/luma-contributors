// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type InfiltrationReferenceModel =
  | {
      method: 'green-ampt';
      hydraulicConductivity: number;
      wettingFrontSuctionHead: number;
      moistureDeficit: number;
    }
  | {method: 'scs-curve-number'; curveNumber: number; initialAbstractionRatio?: number};

export type InfiltrationReferenceState = {rainfall: number; infiltration: number};

export const DRY_EVENT: InfiltrationReferenceState = {rainfall: 0, infiltration: 0};
export const GREEN_AMPT_SOIL = {
  method: 'green-ampt',
  hydraulicConductivity: 2e-6,
  wettingFrontSuctionHead: 0.12,
  moistureDeficit: 0.25
} as const;

export const METERS_PER_INCH = 0.0254;
// USDA SCS TR-55 (1986), table 2-1. Listed runoff depths are rounded to 0.01 in.
// https://www.hydrocad.net/pdf/TR-55%20Manual.pdf#page=13
export const CURVE_NUMBER_TABLE = [
  {rainfallInches: 1, curveNumber: 50, excessInches: 0},
  {rainfallInches: 1, curveNumber: 75, excessInches: 0.03},
  {rainfallInches: 2, curveNumber: 75, excessInches: 0.38},
  {rainfallInches: 2, curveNumber: 80, excessInches: 0.56},
  {rainfallInches: 3, curveNumber: 90, excessInches: 1.98}
] as const;

export function computeCurveNumberEventExcess(
  rainfall: number,
  curveNumber: number,
  initialAbstractionRatio = 0.2
): number {
  if (curveNumber === 100) return rainfall;
  const retention = (1000 / curveNumber - 10) * METERS_PER_INCH;
  const effectiveDepth = Math.max(0, rainfall - initialAbstractionRatio * retention);
  return effectiveDepth ** 2 / (effectiveDepth + retention);
}

// Independent 90-digit Decimal bisection of the integrated ponded law, using ln directly.
export const NEAR_PONDING_EXCESS_RATE = 8.881783314675373e-16;
export const DRY_LOW_CONDUCTIVITY_INFILTRATION = 4.018455266626038e-14;
// Independent 110-digit Decimal roots for the underflow and near-ponding regressions.
export const SUBNORMAL_CONDUCTIVITY_TIME_INFILTRATED_FRACTION = 0.4841229182759271;
export const IMMEDIATE_PONDING_EXCESS_RATE = 2.465190328815662e-32;

// For small positive ratios evaluate ratio - log(1 + ratio) by its alternating series.
function computeLogCurvature(ratio: number): number {
  if (ratio >= 0.25) return ratio - Math.log1p(ratio);
  let power = ratio * ratio;
  let difference = 0;
  for (let order = 2; order <= 32; order++) {
    difference += power / order;
    power *= -ratio;
  }
  return difference;
}

/** Float64 implicit Green-Ampt root from a ponded initial condition, by safeguarded Newton. */
function advancePondedReference(
  previous: number,
  capillaryHead: number,
  conductivityTime: number,
  availableRain: number
): number {
  let lower = 0;
  let upper = availableRain;
  let increment = upper;
  const base = previous + capillaryHead;
  for (let iteration = 0; iteration < 128; iteration++) {
    const residual =
      (increment * previous) / base +
      capillaryHead * computeLogCurvature(increment / base) -
      conductivityTime;
    if (residual > 0) upper = increment;
    else lower = increment;
    const midpoint = lower + (upper - lower) / 2;
    if (upper - lower <= 2e-15 * upper || midpoint === lower || midpoint === upper) {
      return midpoint;
    }
    const currentDepth = previous + increment;
    const derivative = currentDepth / (currentDepth + capillaryHead);
    const candidate = increment - residual / derivative;
    increment = candidate > lower && candidate < upper ? candidate : midpoint;
  }
  throw new Error('Green-Ampt Newton oracle did not converge');
}

function computeGreenAmptInterval(
  previous: number,
  rainRate: number,
  timeStep: number,
  soil: Extract<InfiltrationReferenceModel, {method: 'green-ampt'}>
) {
  const conductivity = soil.hydraulicConductivity;
  const head = soil.wettingFrontSuctionHead * soil.moistureDeficit;
  const rateGap = rainRate - conductivity;
  if (rateGap <= 0) return {infiltrated: rainRate * timeStep, excess: 0};
  if (conductivity === 0 || head === 0) {
    return {infiltrated: conductivity * timeStep, excess: rateGap * timeStep};
  }
  const depthAtPonding = (conductivity * head) / rateGap;
  const timeUntilPonding = Math.max(0, (depthAtPonding - previous) / rainRate);
  if (timeStep <= timeUntilPonding) return {infiltrated: rainRate * timeStep, excess: 0};
  const pondedTime = timeStep - timeUntilPonding;
  const pondedRain = rainRate * pondedTime;
  const pondingStart = Math.max(depthAtPonding, previous);
  const increment = advancePondedReference(
    pondingStart,
    head,
    conductivity * pondedTime,
    pondedRain
  );
  const base = pondingStart + head;
  // The implicit law is increment * startingSlope + curvature = conductivity * pondedTime.
  // Express the supply minus infiltration by moving curvature to the other side, then
  // factor rainRate * startingSlope - conductivity around the ponding threshold.
  const curvature = head * computeLogCurvature(increment / base);
  const slopeGap = (rateGap / rainRate) * (Math.max(previous - depthAtPonding, 0) / base);
  const excess = Math.min(pondedRain, (pondedRain * slopeGap + curvature) / (pondingStart / base));
  return {infiltrated: rainRate * timeUntilPonding + increment, excess};
}

function computeCurveNumberInterval(
  priorRain: number,
  rain: number,
  curveNumber: number,
  initialAbstractionRatio = 0.2
) {
  if (curveNumber === 100) return {infiltrated: 0, excess: rain};
  const retention = (1000 / curveNumber - 10) * METERS_PER_INCH;
  const abstraction = initialAbstractionRatio * retention;
  const abstracted = Math.min(rain, Math.max(0, abstraction - priorRain));
  const afterAbstraction = rain - abstracted;
  const effectivePrior = Math.max(0, priorRain - abstraction);
  const startTotal = effectivePrior + retention;
  const endTotal = startTotal + afterAbstraction;
  const denominator = startTotal * endTotal;
  // Expand Q(after) - Q(before) over a common denominator before evaluating it.
  const excess =
    (afterAbstraction *
      (effectivePrior * (effectivePrior + 2 * retention) + afterAbstraction * startTotal)) /
    denominator;
  const infiltrated = abstracted + (afterAbstraction * (retention * retention)) / denominator;
  return {infiltrated, excess};
}

export function stepInfiltrationOnCPU(
  previous: InfiltrationReferenceState,
  model: InfiltrationReferenceModel,
  rainRate: number,
  timeStep: number
) {
  const rain = rainRate * timeStep;
  const rainfall = previous.rainfall + rain;
  let infiltrated: number;
  let excess: number;
  if (model.method === 'green-ampt') {
    ({infiltrated, excess} = computeGreenAmptInterval(
      previous.infiltration,
      rainRate,
      timeStep,
      model
    ));
  } else {
    ({infiltrated, excess} = computeCurveNumberInterval(
      previous.rainfall,
      rain,
      model.curveNumber,
      model.initialAbstractionRatio
    ));
  }
  return {
    rainfall,
    infiltration: previous.infiltration + infiltrated,
    infiltrationRate: infiltrated / timeStep,
    rainfallExcessRate: excess / timeStep
  };
}
