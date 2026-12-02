// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32} from '../../../src/analysis-core/kernels/philox-random';
import {
  ENSEMBLE_RELIABILITY_VERDICT,
  MAXIMUM_ENSEMBLE_RELIABILITY_MAGNITUDE,
  MINIMUM_ENSEMBLE_RELIABILITY_SIGNIFICANCE,
  MINIMUM_ENSEMBLE_RELIABILITY_SPREAD_BIN_WIDTH
} from '../../../src/dataframe-analysis/ensemble-reliability/ensemble-reliability-parameters';
import {getChiSquareSurvival} from '../../../src/gpu-spatial-analysis/spatial-regression/ordinary-least-squares-statistics';

// The oracle purpose is pinned separately from the production registry lookup.
const RANK_TIE_PURPOSE = 0x45524c54;
const FLOAT32_GRID_UNIT = 2 ** -149;

export type EnsembleReliabilityFixture = {
  ensemble: Float32Array;
  observations: Float32Array;
  mask?: Uint32Array;
  memberCount: number;
  spreadBinCount: number;
  probabilityBinCount: number;
};

/** Float64 CPU reference. It sorts each cell and integrates the empirical CDF over intervals. */
export function computeEnsembleReliabilityOracle(
  fixture: EnsembleReliabilityFixture,
  settings: Uint32Array
) {
  const {ensemble, observations, mask, memberCount, spreadBinCount, probabilityBinCount} = fixture;
  const cellCount = observations.length;
  if (
    ensemble.length !== memberCount * cellCount ||
    (mask && mask.length !== cellCount) ||
    settings.length !== 4
  ) {
    throw new Error('ensemble, mask and parameter array lengths must match the fixture layout');
  }
  const [threshold, width, significance] = new Float32Array(
    settings.buffer,
    settings.byteOffset,
    3
  );
  const validSettings =
    Number.isFinite(threshold) &&
    width >= MINIMUM_ENSEMBLE_RELIABILITY_SPREAD_BIN_WIDTH &&
    width <= MAXIMUM_ENSEMBLE_RELIABILITY_MAGNITUDE &&
    significance >= MINIMUM_ENSEMBLE_RELIABILITY_SIGNIFICANCE &&
    significance < 1;
  const rankCount = memberCount + 1;
  const rankHistogram = new Array<number>(rankCount).fill(0);
  const validity = new Array<number>(cellCount).fill(0);
  const mean = new Array<number>(cellCount).fill(NaN);
  const standardDeviation = new Array<number>(cellCount).fill(NaN);
  const empiricalCRPS = new Array<number>(cellCount).fill(NaN);
  const gaussianCRPS = new Array<number>(cellCount).fill(NaN);
  const spreadCounts = new Array<number>(spreadBinCount).fill(0);
  const squaredSpreads = new Array<number>(spreadBinCount).fill(0);
  const squaredErrors = new Array<number>(spreadBinCount).fill(0);
  const probabilityCounts = new Array<number>(probabilityBinCount).fill(0);
  const forecastSums = new Array<number>(probabilityBinCount).fill(0);
  const eventSums = new Array<number>(probabilityBinCount).fill(0);
  let validCount = 0;
  let invalidCount = 0;

  if (validSettings) {
    for (let cell = 0; cell < cellCount; cell++) {
      if (mask?.[cell] === 0) continue;
      const observed = observations[cell];
      const members = Array.from(
        {length: memberCount},
        (_, member) => ensemble[member * cellCount + cell]
      );
      if (!isUsableValue(observed) || members.some(value => !isUsableValue(value))) {
        invalidCount++;
        continue;
      }
      const below = members.filter(member => member < observed).length;
      const tied = members.filter(member => member === observed).length;
      let rank = below;
      if (tied > 0) {
        const choices = tied + 1;
        const words = getPhilox4x32([cell, 0, 0, 0], [settings[3], RANK_TIE_PURPOSE]);
        const accepted = words.find(word => word >= 2 ** 32 % choices);
        if (accepted === undefined) {
          invalidCount++;
          continue;
        }
        rank += accepted % choices;
      }
      rankHistogram[rank]++;
      validity[cell] = 1;
      validCount++;

      const total = members.reduce((sum, value) => sum + BigInt(value / FLOAT32_GRID_UNIT), 0n);
      const center = (Number(total) * FLOAT32_GRID_UNIT) / memberCount;
      const spread = Math.sqrt(
        members.reduce((total, value) => total + (value - center) ** 2, 0) / memberCount
      );
      const residual = total - BigInt(observed / FLOAT32_GRID_UNIT) * BigInt(memberCount);
      const error = Math.abs((Number(residual) * FLOAT32_GRID_UNIT) / memberCount);
      mean[cell] = center;
      standardDeviation[cell] = spread;
      empiricalCRPS[cell] = integrateEmpiricalCRPS(members, observed);
      gaussianCRPS[cell] = computeGaussianCRPS(error, spread);
      const roundedSpread = Math.fround(spread);
      let spreadBin = 0;
      while (
        spreadBin + 1 < spreadBinCount &&
        roundedSpread >= Math.fround((spreadBin + 1) * width)
      ) {
        spreadBin++;
      }
      spreadCounts[spreadBin]++;
      squaredSpreads[spreadBin] += spread ** 2;
      squaredErrors[spreadBin] += error ** 2;

      const exceedances = members.filter(member => member > threshold).length;
      const forecast = exceedances / memberCount;
      const probabilityBin = Math.min(
        Math.floor((exceedances * probabilityBinCount) / memberCount),
        probabilityBinCount - 1
      );
      probabilityCounts[probabilityBin]++;
      forecastSums[probabilityBin] += forecast;
      eventSums[probabilityBin] += Number(observed > threshold);
    }
  }

  const expected = validCount / rankCount;
  const chiSquareStatistic = expected
    ? rankHistogram.reduce((sum, frequency) => sum + (frequency - expected) ** 2 / expected, 0)
    : NaN;
  let pValue = NaN;
  let verdict: number = ENSEMBLE_RELIABILITY_VERDICT.insufficientData;
  if (!validSettings) {
    verdict = ENSEMBLE_RELIABILITY_VERDICT.invalidParameters;
  } else if (expected >= 5) {
    pValue = getChiSquareSurvival(chiSquareStatistic, memberCount);
    verdict = ENSEMBLE_RELIABILITY_VERDICT.calibrated;
    if (pValue < significance) {
      const squaredRanks = rankHistogram.map((_, rank) => (rank - memberCount / 2) ** 2);
      const center = squaredRanks.reduce((sum, value) => sum + value, 0) / rankCount;
      const contrast = squaredRanks.reduce(
        (sum, value, rank) => sum + (value - center) * rankHistogram[rank],
        0
      );
      const variance =
        expected * squaredRanks.reduce((sum, value) => sum + (value - center) ** 2, 0);
      const contrastPValue = getChiSquareSurvival(contrast ** 2 / variance, 1);
      const linearContrast = rankHistogram.reduce(
        (sum, value, rank) => sum + (rank - memberCount / 2) * value,
        0
      );
      const linearPValue = getChiSquareSurvival(
        linearContrast ** 2 / (expected * center * rankCount),
        1
      );
      verdict =
        contrastPValue >= significance || linearPValue < significance
          ? ENSEMBLE_RELIABILITY_VERDICT.otherMiscalibration
          : contrast > 0
            ? ENSEMBLE_RELIABILITY_VERDICT.underDispersed
            : ENSEMBLE_RELIABILITY_VERDICT.overDispersed;
    }
  }

  return {
    validity,
    mean,
    standardDeviation,
    empiricalCRPS,
    gaussianCRPS,
    rankHistogram,
    spreadSkill: {
      cellCount: spreadCounts,
      rootMeanSquareSpread: squaredSpreads.map((sum, bin) => Math.sqrt(sum / spreadCounts[bin])),
      rootMeanSquaredError: squaredErrors.map((sum, bin) => Math.sqrt(sum / spreadCounts[bin]))
    },
    reliability: {
      cellCount: probabilityCounts,
      meanProbability: forecastSums.map((sum, bin) => sum / probabilityCounts[bin]),
      observedFrequency: eventSums.map((sum, bin) => sum / probabilityCounts[bin])
    },
    chiSquareStatistic: [chiSquareStatistic],
    pValue: [pValue],
    status: {
      validCount,
      invalidCount,
      approximation: 1,
      complete: Number(validSettings && !invalidCount),
      verdict
    }
  };
}

function isUsableValue(value: number): boolean {
  return Math.abs(value) <= MAXIMUM_ENSEMBLE_RELIABILITY_MAGNITUDE;
}

function integrateEmpiricalCRPS(members: number[], observed: number): number {
  const knots = [...members, observed].sort((first, second) => first - second);
  return knots.slice(0, -1).reduce((integral, left, interval) => {
    const right = knots[interval + 1];
    const distribution = members.filter(member => member <= left).length / members.length;
    return integral + (right - left) * (distribution - Number(observed <= left)) ** 2;
  }, 0);
}

function computeGaussianCRPS(error: number, spread: number): number {
  if (spread === 0) return error;
  const standardized = error / spread;
  // Simpson quadrature of the standard normal density, independent of the shader erfc fit.
  const panels = 128;
  const width = Math.min(standardized, 10) / panels;
  let integral = 1 + Math.exp(-0.5 * (width * panels) ** 2);
  for (let panel = 1; panel < panels; panel++) {
    integral += (panel % 2 ? 4 : 2) * Math.exp(-0.5 * (width * panel) ** 2);
  }
  const normalizer = Math.sqrt(2 * Math.PI);
  const twoCdfMinusOne = (2 * integral * width) / (3 * normalizer);
  return (
    error * twoCdfMinusOne +
    spread * ((2 * Math.exp(-0.5 * standardized ** 2)) / normalizer - 1 / Math.sqrt(Math.PI))
  );
}

export function getSmallEnsembleReliabilityFixture(): EnsembleReliabilityFixture {
  return {
    ensemble: Float32Array.from([
      ...[0, 2, 1, -4, -3, 1, 99, 1, 1, 2 ** 51],
      ...[2, 2, 3, 0, -1, 1, NaN, 2, Infinity, 2]
    ]),
    observations: Float32Array.of(1, 1, 3, 0, -5, 1, 0, NaN, 2, 2),
    mask: Uint32Array.of(1, 1, 1, 1, 1, 1, 0, 1, 1, 1),
    memberCount: 2,
    spreadBinCount: 4,
    probabilityBinCount: 4
  };
}

export function getTiedEnsembleReliabilityFixture(): EnsembleReliabilityFixture {
  const cellCount = 1024;
  return {
    ensemble: new Float32Array(cellCount * 2).fill(-0),
    observations: new Float32Array(cellCount),
    memberCount: 2,
    spreadBinCount: 1,
    probabilityBinCount: 1
  };
}

/** Independently generate normal observations and members; scale only the members. */
export function getSyntheticEnsembleReliabilityFixture(scale: number): EnsembleReliabilityFixture {
  const cellCount = 1024;
  const memberCount = 8;
  let state = 0x936581af;
  const uniform = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state + 0.5) / 2 ** 32;
  };
  const normal = () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
  const observations = Float32Array.from({length: cellCount}, normal);
  const ensemble = Float32Array.from({length: cellCount * memberCount}, () => scale * normal());
  return {ensemble, observations, memberCount, spreadBinCount: 6, probabilityBinCount: 8};
}

/** Fixed forecasts [-1, 1]. Rank frequencies [35,25,15] have exactly zero quadratic contrast. */
export function getSlopedEnsembleReliabilityFixture(): EnsembleReliabilityFixture {
  const observations = Float32Array.of(
    ...Array<number>(35).fill(-2),
    ...Array<number>(25).fill(0),
    ...Array<number>(15).fill(2)
  );
  const ensemble = new Float32Array(observations.length * 2);
  ensemble.fill(-1, 0, observations.length);
  ensemble.fill(1, observations.length);
  return {ensemble, observations, memberCount: 2, spreadBinCount: 1, probabilityBinCount: 1};
}

/** Each member has the same empirical variance as the observations, shifted upward by two. */
export function getLocationShiftEnsembleReliabilityFixture(): EnsembleReliabilityFixture {
  const cellCount = 75;
  const observations = Float32Array.from({length: cellCount}, (_, cell) => (cell + 0.5) / 128);
  const ensemble = Float32Array.from({length: 2 * cellCount}, (_, index) => {
    const memberShift = index < cellCount ? 23 : 49;
    return observations[(index + memberShift) % cellCount] + 2;
  });
  return {ensemble, observations, memberCount: 2, spreadBinCount: 1, probabilityBinCount: 1};
}

/** Fixed member-major fixtures with independently computed assertions in both test projects. */
export function getReliabilityCellFixture(
  members: readonly (readonly number[])[],
  observations: readonly number[],
  spreadBinCount = 1
): EnsembleReliabilityFixture {
  return {
    ensemble: Float32Array.from(members.flat()),
    observations: Float32Array.from(observations),
    memberCount: members.length,
    spreadBinCount,
    probabilityBinCount: 1
  };
}

export function getSpreadEdgeEnsembleReliabilityFixture(): EnsembleReliabilityFixture {
  const edge = Math.fround(3 * Math.fround(1.1));
  const previous = edge - 2 ** -22;
  const next = edge + 2 ** -22;
  return getReliabilityCellFixture(
    [
      [-previous, -edge, -next],
      [previous, edge, next]
    ],
    [0, 0, 0],
    4
  );
}

export const RELIABILITY_CANCELLATION_CASES = [
  {
    name: 'a small member between large opposite members',
    members: [[2 ** 30], [1], [-(2 ** 30)]],
    observation: 0,
    mean: 1 / 3,
    error: 1 / 3
  },
  {
    name: 'a small observation beside large opposite members',
    members: [[2 ** 30], [-(2 ** 30)]],
    observation: 1,
    mean: 0,
    error: 1
  },
  {
    name: 'nested cancellation across the input exponent range',
    members: [[2 ** 50], [2 ** 25], [2 ** -80], [-(2 ** 25)], [-(2 ** 50)]],
    observation: 0,
    mean: 2 ** -80 / 5,
    error: 2 ** -80 / 5
  }
] as const;
