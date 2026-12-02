// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const ENSEMBLE_FOLD_OPERATION = 'GPUEnsembleFold';
/** Keeps the signed moment sum in i32, the variance numerator in u64, and counts exact in f32. */
const MAXIMUM_SCENARIO_COUNT = 65535;
/** Absolute integer sample bound for the running signed sum and squared sum. */
export const MAXIMUM_QUANTIZED_VALUE = 32767;
/** Bounds histogram work and storage per cell. */
const MAXIMUM_BIN_COUNT = 64;
/** Bounds threshold work and storage per cell. */
const MAXIMUM_THRESHOLD_COUNT = 16;
/** Bounds the query map count and the status kernel's parameter check. */
export const MAXIMUM_PERCENTILE_COUNT = 16;
/** Linear WGSL addressing and dispatch indices are uint32. */
export const MAXIMUM_PACKED_WORD_COUNT = 0xfffffffe;
/** The unit's square is normal and maxQuantizedValue² * unit² fits float32. */
const MINIMUM_MOMENT_UNIT_EXPONENT = -62;
const MAXIMUM_MOMENT_UNIT_EXPONENT = 48;
/** Float32 headroom for representing histogram edges and interpolating percentile values. */
const MINIMUM_BIN_WIDTH_FRACTION = 2 ** -18;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
export const ENSEMBLE_FOLD_MOMENT_WORD_COUNT = 7;
export const ENSEMBLE_FOLD_CONTROL_WORD_COUNT = 3;
/** A percentile fraction is stored as a uint32 numerator over 2^24, including both endpoints. */
export const ENSEMBLE_FOLD_PERCENTILE_DENOMINATOR = 2 ** 24;

/** Packed settings header, followed by binCount ordered bin starts and thresholdCount ordered keys. */
export const ENSEMBLE_PARAMETER_WORD = {
  histogramMaximumKey: 0,
  normalizedMinimum: 1,
  normalizedBinWidth: 2,
  histogramScaleExponent: 3,
  momentMinimumKey: 4,
  momentMaximumKey: 5,
  momentOrigin: 6,
  momentUnit: 7,
  histogramEdges: 8
} as const;

/** A strict exceedance predicate. Its name identifies the map at the same array position. */
export type GPUEnsembleFoldThreshold = {
  readonly name: string;
  /** Exceedance is sample > value, comparing the original float32 sample to this number. */
  readonly value: number;
};

/** Compile-time schema. Use the same configuration in each phase that shares a state. */
export type GPUEnsembleFoldConfiguration = {
  readonly cellCount: number;
  /** Scenario capacity. Zero allows reset and finalize but no folds. */
  readonly maximumIterations: number;
  readonly binCount: number;
  readonly thresholdCount: number;
};

/** Numeric ensemble settings packed for reset. Labels identify outputs by threshold position. */
export type GPUEnsembleFoldSettings = {
  /** Inclusive histogram range, with endpoints rounded to float32. */
  readonly histogramRange: readonly [minimum: number, maximum: number];
  /** Moment quantization unit is 2^momentUnitExponent. */
  readonly momentUnitExponent: number;
  /** Float32 center of the moment coverage, default zero. Independent of the histogram. */
  readonly momentOrigin?: number;
  /** Exactly configuration.thresholdCount named predicates, in output order. */
  readonly thresholds?: readonly GPUEnsembleFoldThreshold[];
};

/** The exact packed uint32 row counts needed for a caller-owned state. */
export type GPUEnsembleFoldStateLengths = {
  readonly moments: number;
  readonly histogram: number;
  readonly exceedanceCounts: number;
  readonly control: number;
  /** Also the length of the reset parameter input. */
  readonly parameters: number;
};

/** Validates a state schema and returns the required word counts. Omit zero-length threshold state. */
export function getGPUEnsembleFoldStateLengths(
  configuration: GPUEnsembleFoldConfiguration
): GPUEnsembleFoldStateLengths {
  return resolveEnsembleFoldConfiguration('ensemble-fold', configuration).lengths;
}

/** Packs numeric settings for the reset phase's uint32 GPUParameterBuffer. */
export function getGPUEnsembleFoldParameterValues(
  configuration: GPUEnsembleFoldConfiguration,
  settings: GPUEnsembleFoldSettings
): Uint32Array {
  const id = 'ensemble-fold';
  const {binCount, thresholdCount, lengths} = resolveEnsembleFoldConfiguration(id, configuration);
  validateRequirement(
    id,
    Boolean(settings),
    'settings must supply the numeric ensemble parameters'
  );
  const {
    histogramRange,
    momentUnitExponent,
    momentOrigin = 0,
    thresholds
  } = captureConstructionFields(settings, [
    'histogramRange',
    'momentUnitExponent',
    'momentOrigin',
    'thresholds'
  ]);
  validateCapacity(
    id,
    'settings.momentUnitExponent',
    momentUnitExponent,
    MINIMUM_MOMENT_UNIT_EXPONENT,
    MAXIMUM_MOMENT_UNIT_EXPONENT
  );
  validateFiniteNumber(id, 'settings.momentOrigin', momentOrigin);
  validateRequirement(
    id,
    Array.isArray(histogramRange) && histogramRange.length === 2,
    'settings.histogramRange must contain two endpoints'
  );
  const minimum = histogramRange[0];
  const maximum = histogramRange[1];
  validateFiniteNumber(id, 'settings.histogramRange[0]', minimum);
  validateFiniteNumber(id, 'settings.histogramRange[1]', maximum);
  const rangeMinimum = Math.fround(minimum) || 0;
  const rangeMaximum = Math.fround(maximum) || 0;
  validateRequirement(
    id,
    rangeMinimum < rangeMaximum,
    'settings.histogramRange must be strictly increasing in float32'
  );
  const binWidth = (rangeMaximum - rangeMinimum) / binCount;
  const peak = Math.max(Math.abs(rangeMinimum), Math.abs(rangeMaximum));
  const minimumBinWidth = Math.max(MINIMUM_NORMAL_FLOAT32, peak * MINIMUM_BIN_WIDTH_FRACTION);
  validateRequirement(
    id,
    binWidth >= minimumBinWidth,
    `settings.histogramRange needs bin width >= ${minimumBinWidth} for float32 percentile precision`
  );
  const histogramScaleExponent = Math.floor(Math.log2(peak));
  const histogramScale = 2 ** histogramScaleExponent;
  const origin = Math.fround(momentOrigin) || 0;
  const unit = 2 ** momentUnitExponent;
  const momentRadius = MAXIMUM_QUANTIZED_VALUE * unit;

  validateRequirement(
    id,
    (thresholds?.length ?? 0) === thresholdCount,
    `settings.thresholds must have ${thresholdCount} entries, matching configuration.thresholdCount`
  );
  // Snapshot bounded indexed entries before visiting any descriptor getter.
  const thresholdEntries = Array.from({length: thresholdCount}, (_, index) => thresholds?.[index]);
  const names = new Set<string>();
  const thresholdKeys = thresholdEntries.map((threshold, index) => {
    const path = `settings.thresholds[${index}]`;
    validateRequirement(
      id,
      Boolean(threshold) && typeof threshold === 'object',
      `${path} must supply a named threshold`
    );
    const {name, value} = captureConstructionFields(threshold, ['name', 'value']);
    validateRequirement(
      id,
      typeof name === 'string' && name.trim().length > 0 && !names.has(name),
      `${path}.name must be nonempty and unique`
    );
    names.add(name);
    validateRequirement(id, Number.isFinite(value), `${path}.value must be a finite number`);
    return getOrderedFloatKey(getFloat32Floor(value));
  });

  const words = new Uint32Array(lengths.parameters);
  words[ENSEMBLE_PARAMETER_WORD.histogramMaximumKey] = getOrderedFloatKey(rangeMaximum);
  words[ENSEMBLE_PARAMETER_WORD.normalizedMinimum] = getFloat32Bits(rangeMinimum / histogramScale);
  words[ENSEMBLE_PARAMETER_WORD.normalizedBinWidth] = getFloat32Bits(binWidth / histogramScale);
  words[ENSEMBLE_PARAMETER_WORD.histogramScaleExponent] = histogramScaleExponent;
  words[ENSEMBLE_PARAMETER_WORD.momentMinimumKey] = getOrderedFloatKey(
    -getFloat32Floor(momentRadius - origin)
  );
  words[ENSEMBLE_PARAMETER_WORD.momentMaximumKey] = getOrderedFloatKey(
    getFloat32Floor(origin + momentRadius)
  );
  words[ENSEMBLE_PARAMETER_WORD.momentOrigin] = getFloat32Bits(origin);
  words[ENSEMBLE_PARAMETER_WORD.momentUnit] = getFloat32Bits(unit);
  for (let bin = 0; bin < binCount; bin++) {
    words[ENSEMBLE_PARAMETER_WORD.histogramEdges + bin] = getOrderedFloatKey(
      rangeMinimum + bin * binWidth
    );
  }
  words.set(thresholdKeys, ENSEMBLE_PARAMETER_WORD.histogramEdges + binCount);
  return words;
}

/** Packs 1–16 percentile fractions in [0, 1] for a uint32 GPUParameterBuffer. */
export function getGPUEnsembleFoldPercentileValues(percentiles: readonly number[]): Uint32Array {
  const id = 'ensemble-fold';
  const percentileCount = percentiles.length;
  validateCapacity(id, 'percentiles.length', percentileCount, 1, MAXIMUM_PERCENTILE_COUNT);
  return Uint32Array.from({length: percentileCount}, (_, index) => {
    const percentile = percentiles[index];
    validateRequirement(
      id,
      Number.isFinite(percentile) && percentile >= 0 && percentile <= 1,
      `percentiles[${index}] must be a finite fraction in [0, 1]`
    );
    return Math.round(percentile * ENSEMBLE_FOLD_PERCENTILE_DENOMINATOR);
  });
}

export function resolveEnsembleFoldConfiguration(
  id: string,
  configuration: GPUEnsembleFoldConfiguration
) {
  validateRequirement(id, Boolean(configuration), 'configuration must supply the ensemble schema');
  const {cellCount, maximumIterations, binCount, thresholdCount} = captureConstructionFields(
    configuration,
    ['cellCount', 'maximumIterations', 'binCount', 'thresholdCount']
  );
  validateCapacity(id, 'configuration.cellCount', cellCount, 1, MAXIMUM_PACKED_WORD_COUNT);
  validateCapacity(
    id,
    'configuration.maximumIterations',
    maximumIterations,
    0,
    MAXIMUM_SCENARIO_COUNT
  );
  validateCapacity(id, 'configuration.binCount', binCount, 1, MAXIMUM_BIN_COUNT);
  validateCapacity(id, 'configuration.thresholdCount', thresholdCount, 0, MAXIMUM_THRESHOLD_COUNT);
  const lengths = {
    moments: cellCount * ENSEMBLE_FOLD_MOMENT_WORD_COUNT,
    histogram: cellCount * binCount,
    exceedanceCounts: cellCount * thresholdCount,
    control: ENSEMBLE_FOLD_CONTROL_WORD_COUNT,
    parameters: ENSEMBLE_PARAMETER_WORD.histogramEdges + binCount + thresholdCount
  };
  validateMaximumCount(id, 'state.moments.length', lengths.moments, MAXIMUM_PACKED_WORD_COUNT);
  validateMaximumCount(id, 'state.histogram.length', lengths.histogram, MAXIMUM_PACKED_WORD_COUNT);
  validateMaximumCount(
    id,
    'state.exceedanceCounts.length',
    lengths.exceedanceCounts,
    MAXIMUM_PACKED_WORD_COUNT
  );
  return {cellCount, maximumIterations, binCount, thresholdCount, lengths};
}

const FLOAT_WORD = new Float32Array(1);
const UINT_WORD = new Uint32Array(FLOAT_WORD.buffer);

function getFloat32Bits(value: number): number {
  FLOAT_WORD[0] = value;
  return UINT_WORD[0];
}

function getOrderedFloatKey(value: number): number {
  const bits = getFloat32Bits(value);
  if ((bits & 0x7fffffff) === 0) return 0x80000000;
  return (bits ^ (bits >>> 31 ? 0xffffffff : 0x80000000)) >>> 0;
}

function getFloat32Floor(value: number): number {
  const rounded = Math.fround(value);
  if (rounded <= value) return rounded;
  const bits = getFloat32Bits(rounded);
  // A negative value can round to negative zero. Moving its bits up reaches the least negative
  // subnormal, whereas moving a positive rounded value down reaches its predecessor.
  UINT_WORD[0] = bits >>> 31 ? bits + 1 : bits - 1;
  return FLOAT_WORD[0];
}
