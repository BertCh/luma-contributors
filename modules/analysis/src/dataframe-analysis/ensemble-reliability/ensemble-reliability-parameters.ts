// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const ENSEMBLE_RELIABILITY_ID = 'ensemble-reliability';

/** The empirical CRPS compares members to determine each member's rank within its cell. */
export const MAXIMUM_ENSEMBLE_RELIABILITY_MEMBER_COUNT = 128;
/** Bounds packed scratch and preserves exact float32 conversion of histogram counts. */
export const MAXIMUM_ENSEMBLE_RELIABILITY_CELL_COUNT = 2 ** 20;
/** Keeps the diagrams small and bounds the significant bits processed by the bin-key sorts. */
export const MAXIMUM_ENSEMBLE_RELIABILITY_BIN_COUNT = 64;
/** Bounds the signed significand accumulator and keeps member differences within float32. */
export const MAXIMUM_ENSEMBLE_RELIABILITY_MAGNITUDE = 2 ** 50;
export const MINIMUM_ENSEMBLE_RELIABILITY_SPREAD_BIN_WIDTH = 2 ** -64;
/** Lower tail cutoff for the float32 chi-square survival function. */
export const MINIMUM_ENSEMBLE_RELIABILITY_SIGNIFICANCE = 2 ** -20;
export const MINIMUM_ENSEMBLE_RELIABILITY_EXPECTED_COUNT = 5;

export const ENSEMBLE_RELIABILITY_PARAMETER_WORD_COUNT = 4;

/** Codes written to the one-row uint32 verdict view. */
export const ENSEMBLE_RELIABILITY_VERDICT = Object.freeze({
  insufficientData: 0,
  calibrated: 1,
  underDispersed: 2,
  overDispersed: 3,
  otherMiscalibration: 4,
  invalidParameters: 5
} as const);

/** Same-shape settings packed into a uint32 parameter view. */
export type GPUEnsembleReliabilitySettings = {
  /** Strict exceedance: both members and the observation must be greater than this threshold. */
  readonly threshold: number;
  /** Positive width of each finite spread bin, in the units of ensemble values. */
  readonly spreadBinWidth: number;
  /** Significance of the uniformity test and the conditional rank contrasts. Default 0.05. */
  readonly significance?: number;
  /** Unsigned 32-bit seed of the cell-indexed tie-breaking stream. Default 0. */
  readonly seed?: number;
};

/** Packs [float32 threshold bits, float32 spreadBinWidth bits, float32 significance bits, seed]. */
export function getGPUEnsembleReliabilityParameterValues(
  settings: GPUEnsembleReliabilitySettings
): Uint32Array {
  const id = ENSEMBLE_RELIABILITY_ID;
  const {threshold, spreadBinWidth, significance = 0.05, seed = 0} = settings;
  validateFiniteNumber(id, 'threshold (float32)', threshold);
  validateFiniteNumber(
    id,
    'spreadBinWidth (float32)',
    spreadBinWidth,
    MINIMUM_ENSEMBLE_RELIABILITY_SPREAD_BIN_WIDTH,
    MAXIMUM_ENSEMBLE_RELIABILITY_MAGNITUDE
  );
  const roundedSignificance = typeof significance === 'number' ? Math.fround(significance) : NaN;
  validateRequirement(
    id,
    roundedSignificance >= MINIMUM_ENSEMBLE_RELIABILITY_SIGNIFICANCE && roundedSignificance < 1,
    `significance (float32) must be in [${MINIMUM_ENSEMBLE_RELIABILITY_SIGNIFICANCE}, 1)`
  );
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  const words = new Uint32Array(ENSEMBLE_RELIABILITY_PARAMETER_WORD_COUNT);
  new Float32Array(words.buffer).set([threshold, spreadBinWidth, roundedSignificance]);
  words[3] = seed;
  return words;
}

/** Named equal-width probability bins in output order. The last bin includes probability 1. */
export function getGPUEnsembleReliabilityProbabilityBins(probabilityBinCount: number): readonly {
  readonly name: string;
  readonly minimum: number;
  readonly maximum: number;
  readonly maximumInclusive: boolean;
}[] {
  validateCapacity(
    ENSEMBLE_RELIABILITY_ID,
    'probabilityBinCount',
    probabilityBinCount,
    1,
    MAXIMUM_ENSEMBLE_RELIABILITY_BIN_COUNT
  );
  return Array.from({length: probabilityBinCount}, (_, index) => {
    const maximumInclusive = index === probabilityBinCount - 1;
    return {
      name: `[${index}/${probabilityBinCount}, ${index + 1}/${probabilityBinCount}${maximumInclusive ? ']' : ')'}`,
      minimum: index / probabilityBinCount,
      maximum: (index + 1) / probabilityBinCount,
      maximumInclusive
    };
  });
}
