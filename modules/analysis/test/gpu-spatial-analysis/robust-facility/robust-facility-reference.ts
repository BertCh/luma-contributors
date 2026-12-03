// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const DISTINCT_WINNERS_COSTS = [
  [-8, 2, 14, 10],
  [-2, -2, 11, 7],
  [-1, 1, 10, 6]
];
export const FRACTIONAL_TAIL_ALPHA = 0.625;
export const BOUNDARY_ALPHA = 0.3333333134651184;
export const BOUNDARY_COSTS = [
  [0, 0, -16777216],
  [-0.25, -0.25, -0.25]
];
export const CANCELLATION_COSTS = [
  [67108864, 1, 0, -67108864],
  [0.125, 0.125, 0.125, 0.125]
];
export const ROUNDED_TIE_COSTS = [
  [1, 1 + 2 ** -23],
  [1, 1]
];
export const WORST_SCENARIO_COSTS = [
  [-(2 ** 60), 1],
  [-0.25, -0.25]
];

const FLOAT_UNIT = 2 ** -149;
const UNITS_PER_ONE = 1n << 149n;
const FLOAT_WORD = new DataView(new ArrayBuffer(4));

function getFloatBits(value: number): number {
  FLOAT_WORD.setFloat32(0, value);
  return FLOAT_WORD.getUint32(0);
}

/** Reads the exact integer multiple of 2^-149 represented by finite binary32 bits. */
function getFloatUnits(bits: number): bigint {
  const exponent = (bits >>> 23) & 0xff;
  const significand = (bits & 0x7fffff) | (exponent === 0 ? 0 : 0x800000);
  const magnitude = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
  return bits >>> 31 === 0 ? magnitude : -magnitude;
}

/** Picks the nearest encoded float by exact distances to the float64 estimate and its neighbors. */
function roundReferenceScore(numerator: bigint, denominator: bigint): number {
  const sign = numerator < 0n ? -1 : 1;
  const magnitude = numerator < 0n ? -numerator : numerator;
  const estimate = getFloatBits((Number(magnitude) / Number(denominator)) * FLOAT_UNIT);
  let closest = estimate;
  let closestDistance: bigint | undefined;
  for (let bits = Math.max(0, estimate - 1); bits <= estimate + 1; bits++) {
    const difference = getFloatUnits(bits) * denominator - magnitude;
    const distance = difference < 0n ? -difference : difference;
    if (
      closestDistance === undefined ||
      distance < closestDistance ||
      (distance === closestDistance && (bits & 1) === 0)
    ) {
      closestDistance = distance;
      closest = bits;
    }
  }
  if (closest < 0x00800000) return 0;
  FLOAT_WORD.setUint32(0, closest);
  return sign * FLOAT_WORD.getFloat32(0);
}

/** Exhaustive dyadic oracle. Evaluates the RU objective at every observed loss threshold. */
export function computeRobustFacilityChoiceReference(
  costs: readonly (readonly number[])[],
  alpha: number,
  costsComplete = 1
) {
  const packedCosts = costs.map(row =>
    row.map(cost => {
      const packed = Math.fround(cost);
      return packed === 0 ? 0 : packed;
    })
  );
  const scenarioCount = packedCosts[0].length;
  const invalidCount = packedCosts.flat().filter(cost => {
    const magnitude = Math.abs(cost);
    return (
      !Number.isFinite(cost) || magnitude > 2 ** 118 || (magnitude !== 0 && magnitude < 2 ** -126)
    );
  }).length;
  alpha = Math.fround(alpha);
  if (invalidCount > 0 || !(alpha >= 0 && alpha < 1) || costsComplete !== 1) {
    return {
      scenarioMinimum: Array<number>(scenarioCount).fill(NaN),
      regrets: Array<number>(costs.length * scenarioCount).fill(NaN),
      maximumRegret: Array<number>(costs.length).fill(NaN),
      conditionalValueAtRisk: Array<number>(costs.length).fill(NaN),
      expectedCost: Array<number>(costs.length).fill(NaN),
      selectedDecisions: [0xffffffff, 0xffffffff, 0xffffffff],
      complete: 0,
      invalidCount
    };
  }

  const scenarioMinimum = packedCosts[0].map((_, scenario) =>
    Math.min(...packedCosts.map(row => row[scenario]))
  );
  const minimumUnits = scenarioMinimum.map(value => getFloatUnits(getFloatBits(value)));
  const costUnits = packedCosts.map(row => row.map(value => getFloatUnits(getFloatBits(value))));
  const regretRows = costUnits.map(row =>
    row.map((value, scenario) => roundReferenceScore(value - minimumUnits[scenario], 1n))
  );
  const maximumRegret = regretRows.map(row => Math.max(...row));
  const expectedCost = costUnits.map(row =>
    roundReferenceScore(
      row.reduce((sum, cost) => sum + cost, 0n),
      BigInt(scenarioCount)
    )
  );
  const mass = BigInt(scenarioCount) * (UNITS_PER_ONE - getFloatUnits(getFloatBits(alpha)));
  const conditionalValueAtRisk = costUnits.map((row, decision) => {
    if (mass <= UNITS_PER_ONE) return Math.max(...packedCosts[decision]);
    let minimum: bigint | undefined;
    for (const threshold of row) {
      const excess = row.reduce(
        (sum, cost) => sum + (cost > threshold ? cost - threshold : 0n),
        0n
      );
      const numerator = threshold * mass + excess * UNITS_PER_ONE;
      if (minimum === undefined || numerator < minimum) minimum = numerator;
    }
    return roundReferenceScore(minimum ?? 0n, mass);
  });
  const selectedDecisions = [maximumRegret, conditionalValueAtRisk, expectedCost].map(scores =>
    scores.indexOf(Math.min(...scores))
  );
  return {
    scenarioMinimum,
    regrets: regretRows.flat(),
    maximumRegret,
    conditionalValueAtRisk,
    expectedCost,
    selectedDecisions,
    complete: 1,
    invalidCount
  };
}
