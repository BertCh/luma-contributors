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
    directionBinCount,
    train.directionWeighting
  );
  const components = new Float32Array(
    periods.length * directions.length * NEARSHORE_WAVE_COMPONENT_STRIDE
  );
  const scale = (significantHeight * Math.sqrt(energyRatio * 2)) / 4;
  validateFiniteNumber(id, 'amplitude scale', scale, 0);
  let index = 0;
  for (const period of periods) {
    for (const direction of directions) {
      const word = getPhilox4x32(
        [index, 0, 0, 0],
        [seed, PHILOX_PURPOSES.nearshoreWavePhase.id]
      )[0];
      const bearing =
        ((directionFromDegrees % 360) + 360 + (direction.offset * 180) / Math.PI) % 360;
      components.set(
        [
          scale * Math.sqrt(period.weight * direction.weight),
          (2 * Math.PI) / period.angularFrequency,
          bearing,
          2 * Math.PI * getPhiloxUnitFloat(word)
        ],
        NEARSHORE_WAVE_COMPONENT_STRIDE * index
      );
      index++;
    }
  }
  return components;
}
