// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const HAZE_BAND_COUNT = 24;
const BAND_CUTOFF_OFFSET = 10;
export const GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH = BAND_CUTOFF_OFFSET + HAZE_BAND_COUNT - 1;
export const HAZE_CHANNEL_COUNT = 3;
export const HAZE_DARK_RANK_COUNT = HAZE_BAND_COUNT * HAZE_CHANNEL_COUNT * 2;
export const HAZE_RANK_COUNT = HAZE_DARK_RANK_COUNT + HAZE_CHANNEL_COUNT;
export const HAZE_RADIX_DIGIT_COUNT = 256;
// The exact weighted luminance fits in 163 bits, including float32 subnormals.
export const HAZE_SKY_KEY_BYTE_COUNT = 21;
export const HAZE_SEARCH_CANDIDATE_COUNT = 65;
export const HAZE_WORKGROUP_SIZE = 64;
// Stored as floats in the parameter buffer, so every accepted integer must be exact.
const MAXIMUM_EXACT_COUNT = 2 ** 24;
const MINIMUM_POSITIVE_NORMAL = 2 ** -126;
const MAXIMUM_FINITE_FLOAT = (2 - 2 ** -23) * 2 ** 127;
// The inverse is bounded by 1 million for unit-range input and airlight.
const MINIMUM_TRANSMISSION = Math.fround(1e-6);
// The bounded search covers physical per-unit extinction with positive normal endpoints.
const MINIMUM_EXTINCTION = Math.fround(1e-12);
const MAXIMUM_EXTINCTION = 1e3;

export type GPUImageHazeFitParameterOptions = {
  /** Inclusive lower edge of the logarithmic distance bands. Defaults to 200. */
  minimumRange?: number;
  /** Exclusive upper edge of the logarithmic distance bands. Defaults to 150000. */
  maximumRange?: number;
  /** Lower bound on transmission. One copies calibrated samples where recovery is valid. Defaults to 0.05. */
  minimumTransmission?: number;
  /** Lower bound of extinction in inverse range units. Defaults to 1e-7. */
  minimumExtinction?: number;
  /** Upper bound of extinction in inverse range units. Defaults to 1e-3. */
  maximumExtinction?: number;
  /** Minimum sky population before the brighter-sky filter. Defaults to 20. */
  minimumSkyCount?: number;
  /** Absolute minimum band population, in addition to Rigi's 0.2% rule. Defaults to 40. */
  minimumBandCount?: number;
  /** Minimum selected dark-tail population per channel per band. Defaults to 5. */
  minimumTailCount?: number;
  /** Maximum log-range jump across a 4-neighbor edge. Zero disables the test. Defaults to 0.12. */
  maximumLogRangeJump?: number;
  /** Relative extinction and absolute dark-radiance tolerance between rounds. Defaults to 1e-3. */
  fitTolerance?: number;
};

/** Packs the per-frame settings and the derived range-space cutoffs for GPUImageHazeFit. */
export function getGPUImageHazeFitParameterValues(
  options: GPUImageHazeFitParameterOptions = {}
): Float32Array {
  const id = 'image-haze-fit';
  const {
    minimumRange = 200,
    maximumRange = 150000,
    minimumTransmission = 0.05,
    minimumExtinction = 1e-7,
    maximumExtinction = 1e-3,
    minimumSkyCount = 20,
    minimumBandCount = 40,
    minimumTailCount = 5,
    maximumLogRangeJump = 0.12,
    fitTolerance = 1e-3
  } = options;
  validateFiniteNumber(
    id,
    'parameters.minimumRange',
    minimumRange,
    MINIMUM_POSITIVE_NORMAL,
    MAXIMUM_FINITE_FLOAT
  );
  validateFiniteNumber(
    id,
    'parameters.maximumRange',
    maximumRange,
    MINIMUM_POSITIVE_NORMAL,
    MAXIMUM_FINITE_FLOAT
  );
  validateRequirement(
    id,
    Math.fround(Math.log(Math.fround(maximumRange))) >
      Math.fround(Math.log(Math.fround(minimumRange))),
    'parameters.maximumRange must have a greater float32 log than parameters.minimumRange'
  );
  validateFiniteNumber(
    id,
    'parameters.minimumTransmission',
    minimumTransmission,
    MINIMUM_TRANSMISSION,
    1
  );
  validateFiniteNumber(
    id,
    'parameters.minimumExtinction',
    minimumExtinction,
    MINIMUM_EXTINCTION,
    MAXIMUM_EXTINCTION
  );
  validateFiniteNumber(
    id,
    'parameters.maximumExtinction',
    maximumExtinction,
    MINIMUM_EXTINCTION,
    MAXIMUM_EXTINCTION
  );
  validateRequirement(
    id,
    Math.fround(Math.log(Math.fround(maximumExtinction))) >
      Math.fround(Math.log(Math.fround(minimumExtinction))),
    'parameters.maximumExtinction must have a greater float32 log than parameters.minimumExtinction'
  );
  validateCapacity(id, 'parameters.minimumSkyCount', minimumSkyCount, 1, MAXIMUM_EXACT_COUNT);
  validateCapacity(id, 'parameters.minimumBandCount', minimumBandCount, 1, MAXIMUM_EXACT_COUNT);
  validateCapacity(id, 'parameters.minimumTailCount', minimumTailCount, 1, MAXIMUM_EXACT_COUNT);
  validateFiniteNumber(
    id,
    'parameters.maximumLogRangeJump',
    maximumLogRangeJump,
    0,
    MAXIMUM_FINITE_FLOAT
  );
  validateFiniteNumber(id, 'parameters.fitTolerance', fitTolerance, 0, 1);
  const values = new Float32Array(GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH);
  values.set([
    minimumRange,
    maximumRange,
    minimumTransmission,
    minimumExtinction,
    maximumExtinction,
    minimumSkyCount,
    minimumBandCount,
    minimumTailCount,
    maximumLogRangeJump,
    fitTolerance
  ]);
  packDistanceBandCutoffs(values);
  return values;
}

/** Store the first float32 range in each band, including exactly representable boundaries. */
function packDistanceBandCutoffs(values: Float32Array): void {
  const words = new Uint32Array(values.buffer);
  const minimumWord = words[0];
  const maximumWord = words[1];
  const minimumLog = Math.log(values[0]);
  const logSpan = Math.log(values[1]) - minimumLog;
  const minimum = getRangeInteger(minimumWord);
  const maximum = getRangeInteger(maximumWord);
  const candidate = new Float32Array(1);
  const candidateWord = new Uint32Array(candidate.buffer);
  for (let band = 1; band < HAZE_BAND_COUNT; band++) {
    // For positive bounds, range^24 >= minimum^(24-band) * maximum^band iff the
    // sample reaches this edge. Compare the exact dyadics in units of 2^-149.
    const edgePower = minimum ** BigInt(HAZE_BAND_COUNT - band) * maximum ** BigInt(band);
    const reachesEdge = (word: number) =>
      getRangeInteger(word) ** BigInt(HAZE_BAND_COUNT) >= edgePower;
    candidate[0] = Math.exp(minimumLog + (band / HAZE_BAND_COUNT) * logSpan);
    let word = Math.min(maximumWord, Math.max(minimumWord + 1, candidateWord[0]));
    while (!reachesEdge(word)) word++;
    while (word > minimumWord + 1 && reachesEdge(word - 1)) word--;
    words[BAND_CUTOFF_OFFSET + band - 1] = word;
  }
}

function getRangeInteger(word: number): bigint {
  return BigInt((word & 0x7fffff) | 0x800000) << BigInt((word >>> 23) - 1);
}

export const HAZE_PARAMETERS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MINIMUM_RANGE: u32 = 0u;
const MAXIMUM_RANGE: u32 = 1u;
const MINIMUM_TRANSMISSION: u32 = 2u;
const MINIMUM_EXTINCTION: u32 = 3u;
const MAXIMUM_EXTINCTION: u32 = 4u;
const MINIMUM_SKY_COUNT: u32 = 5u;
const MINIMUM_BAND_COUNT: u32 = 6u;
const MINIMUM_TAIL_COUNT: u32 = 7u;
const MAXIMUM_LOG_RANGE_JUMP: u32 = 8u;
const FIT_TOLERANCE: u32 = 9u;
const BAND_CUTOFF_OFFSET: u32 = ${BAND_CUTOFF_OFFSET}u;
fn parameter(word: u32) -> f32 { return parameters[parametersOffset + word]; }
fn validHazeParameters() -> bool {
  for (var word = 0u; word < BAND_CUTOFF_OFFSET; word++) {
    if (!isFiniteValue(parameter(word))) { return false; }
  }
  if (parameter(MINIMUM_RANGE) < ${MINIMUM_POSITIVE_NORMAL} ||
      parameter(MAXIMUM_RANGE) <= parameter(MINIMUM_RANGE) ||
      parameter(MINIMUM_TRANSMISSION) < ${MINIMUM_TRANSMISSION} ||
      parameter(MINIMUM_TRANSMISSION) > 1.0 ||
      parameter(MINIMUM_EXTINCTION) < ${MINIMUM_EXTINCTION} ||
      parameter(MAXIMUM_EXTINCTION) > ${MAXIMUM_EXTINCTION}.0 ||
      parameter(MAXIMUM_EXTINCTION) <= parameter(MINIMUM_EXTINCTION) ||
      parameter(MAXIMUM_LOG_RANGE_JUMP) < 0.0 ||
      parameter(FIT_TOLERANCE) < 0.0 || parameter(FIT_TOLERANCE) > 1.0) { return false; }
  for (var word = MINIMUM_SKY_COUNT; word <= MINIMUM_TAIL_COUNT; word++) {
    let count = parameter(word);
    if (count < 1.0 || count > ${MAXIMUM_EXACT_COUNT}.0 || count != floor(count)) { return false; }
  }
  let minimumRange = parameter(MINIMUM_RANGE);
  let maximumRange = parameter(MAXIMUM_RANGE);
  var previous = minimumRange;
  for (var word = BAND_CUTOFF_OFFSET; word < ${GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH}u; word++) {
    let cutoff = parameter(word);
    if (!(cutoff > minimumRange && cutoff >= previous && cutoff <= maximumRange)) { return false; }
    previous = cutoff;
  }
  return log(maximumRange) > log(minimumRange) &&
    log(parameter(MAXIMUM_EXTINCTION)) > log(parameter(MINIMUM_EXTINCTION));
}
`;
