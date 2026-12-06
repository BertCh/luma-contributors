// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getPhilox4x32,
  getPhiloxUnitFloat,
  PHILOX_PURPOSES
} from '../../analysis-core/kernels/philox-random';
import {
  getWaveDirectionBins,
  getWavePeriodBins,
  GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS,
  type GPUWaveRefractionSettings
} from '../wave-refraction/wave-refraction-parameters';
import {NEARSHORE_WAVE_COMPONENT_STRIDE, NEARSHORE_WAVES_ID} from './nearshore-waves-parameters';

type WaveSpectrumOptions = Pick<
  GPUWaveRefractionSettings,
  | 'spreadingExponent'
  | 'periodBinCount'
  | 'directionBinCount'
  | 'directionWeighting'
  | 'peakEnhancement'
  | 'frequencyRange'
>;

/** Parent train and optional phase-averaged energy sampled on the nest edge. */
export type NearshoreWaveTrain = WaveSpectrumOptions & {
  /** Significant height in metres before applying energyRatio. */
  significantHeight: number;
  /** Peak period in seconds. */
  peakPeriod: number;
  /** Mean direction waves come from in degrees clockwise from grid north. */
  directionFromDegrees: number;
  /** Multiplies each bin's variance. Defaults to 1. */
  energyRatio?: number;
  /** Unsigned 32-bit seed. Use a different seed for an independently phased train. */
  seed?: number;
};

/**
 * Builds period-major [amplitude, period, direction-from, phase] rows from the parent spectrum.
 * The normalized bin weights already include the bin widths. The rows carry total variance
 * (significantHeight / 4)^2 * energyRatio, with successive Philox draws supplying the phases.
 * Coincident float32 modes share one row and the first bin's phase.
 */
export function buildNearshoreWaveComponents(train: NearshoreWaveTrain): Float32Array {
  const id = NEARSHORE_WAVES_ID;
  const {
    significantHeight,
    peakPeriod,
    directionFromDegrees,
    energyRatio = 1,
    seed = 0,
    periodBinCount = 1,
    directionBinCount = 1,
    spreadingExponent
  } = train;
  validateFiniteNumber(id, 'significantHeight', significantHeight, 0);
  validateFiniteNumber(id, 'energyRatio', energyRatio, 0);
  validateFiniteNumber(id, 'directionFromDegrees', directionFromDegrees);
  if (spreadingExponent !== undefined)
    validateFiniteNumber(id, 'spreadingExponent', spreadingExponent, 0);
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  validateCapacity(
    id,
    'directionBinCount',
    directionBinCount,
    1,
    GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS
  );
  const periods = getWavePeriodBins(
    peakPeriod,
    periodBinCount,
    train.peakEnhancement,
    train.frequencyRange
  );
  const directions = getWaveDirectionBins(
    spreadingExponent,
    spreadingExponent === undefined ? 1 : directionBinCount,
    train.directionWeighting
  );
  const components = new Float32Array(
    periods.length * directions.length * NEARSHORE_WAVE_COMPONENT_STRIDE
  );
  const scale = (significantHeight * Math.sqrt(energyRatio * 2)) / 4;
  validateFiniteNumber(id, 'amplitude scale', scale, 0);
  const modes = new Map<string, {offset: number; weight: number}>();
  let bin = 0;
  let count = 0;
  for (const period of periods) {
    const packedPeriod = Math.fround((2 * Math.PI) / period.angularFrequency);
    for (const direction of directions) {
      const bearing =
        ((directionFromDegrees % 360) + 360 + (direction.offset * 180) / Math.PI) % 360;
      const packedBearing = Math.fround(bearing < 0 ? bearing + 360 : bearing);
      const key = `${packedPeriod}/${packedBearing % 360}`;
      const weight = period.weight * direction.weight;
      const mode = modes.get(key);
      if (mode) {
        mode.weight += weight;
        components[mode.offset] = scale * Math.sqrt(mode.weight);
      } else {
        const word = getPhilox4x32(
          [bin, 0, 0, 0],
          [seed, PHILOX_PURPOSES.nearshoreWavePhase.id]
        )[0];
        const offset = count * NEARSHORE_WAVE_COMPONENT_STRIDE;
        components.set(
          [
            scale * Math.sqrt(weight),
            packedPeriod,
            packedBearing,
            2 * Math.PI * getPhiloxUnitFloat(word)
          ],
          offset
        );
        modes.set(key, {offset, weight});
        count++;
      }
      // Later distinct modes keep their original Philox draw even after a merge.
      bin++;
    }
  }
  return count === bin ? components : components.slice(0, count * NEARSHORE_WAVE_COMPONENT_STRIDE);
}
