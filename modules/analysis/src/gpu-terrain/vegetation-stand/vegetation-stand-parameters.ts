// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const VEGETATION_STAND_ID = 'vegetation-stand-model';

/** Caps the largest (nine-plane) stand state binding at 36 MiB. */
export const GPU_VEGETATION_STAND_MAXIMUM_CELL_COUNT = 1_048_576;
/** Bounds per-cell species work and the size of the private provisional-cover array. */
export const GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT = 8;
/** Bounds the unrolled schedule to 384 annual commands, plus setup and publication. */
export const GPU_VEGETATION_STAND_MAXIMUM_ITERATIONS = 128;
export const GPU_VEGETATION_STAND_DEFAULT_MAXIMUM_ITERATIONS = 32;

export const GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH = 15;
export const GPU_VEGETATION_STAND_PARAMETER_LENGTH = 3;

// Bound the magnitudes of niche differences and biomass products.
export const VEGETATION_STAND_MAXIMUM_NICHE_MAGNITUDE = Math.fround(1e12);
export const VEGETATION_STAND_MINIMUM_NICHE_INTERVAL = Math.fround(1e-6);
export const VEGETATION_STAND_MINIMUM_BIOMASS = Math.fround(1e-6);
export const VEGETATION_STAND_MAXIMUM_BIOMASS = 1e9;
/** Smallest simulated nonzero cover, far above the float32 subnormal range. */
export const VEGETATION_STAND_MINIMUM_COVER = 2 ** -20;
const DEFAULT_CROWDING_MORTALITY_RATE = 0.25;

export const VEGETATION_STAND_SPECIES_WORDS = {
  elevation: 0,
  insolation: 3,
  moisture: 6,
  recruitmentCover: 9,
  annualGrowthRate: 10,
  annualMortalityRate: 11,
  shadeSensitivity: 12,
  maximumBiomass: 13,
  crowdingMortalityRate: 14
} as const;

/** Suitability is zero at the endpoints and one at the optimum, with linear ramps. */
export type GPUVegetationStandNiche = {
  minimum: number;
  optimum: number;
  maximum: number;
};

export type GPUVegetationStandSpeciesSettings = {
  /** Elevation niche in meters. */
  elevation: GPUVegetationStandNiche;
  /** Energy niche in Wh/m² over the interval represented by the insolation band. */
  insolation: GPUVegetationStandNiche;
  /** Niche in the moisture band's calibrated units, which can be a dimensionless wetness index. */
  moisture: GPUVegetationStandNiche;
  /** Initial cover fraction at full suitability and light, in [0, 1]. */
  recruitmentCover: number;
  /** Intrinsic annual growth fraction, in [0, 1]. */
  annualGrowthRate: number;
  /** Background annual fraction of old cover lost, in [0, 1]. */
  annualMortalityRate: number;
  /** Fraction of growth and recruitment suppressed at full neighbor cover, in [0, 1]. */
  shadeSensitivity: number;
  /** Biomass density at full cover, in the caller's mass per unit area, in [1e-6, 1e9]. */
  maximumBiomass: number;
  /** Fraction of surviving cover lost per year at full local cover, in [0, 1]. Defaults to 0.25. */
  crowdingMortalityRate?: number;
};

export type GPUVegetationStandModelSettings = {
  /** Requested years, before the contributor's maximumIterations cap. */
  yearCount: number;
  /** Full uint32 Philox seed. */
  seed: number;
  /** Full uint32 second key word, for distinct reproducible scenarios. Defaults to zero. */
  scenario?: number;
};

/** Packs the per-frame uint32 simulation controls. */
export function getGPUVegetationStandModelParameterValues({
  yearCount,
  seed,
  scenario = 0
}: GPUVegetationStandModelSettings): Uint32Array<ArrayBuffer> {
  const maximumUint32 = 0xffffffff;
  validateCapacity(VEGETATION_STAND_ID, 'yearCount', yearCount, 0, maximumUint32);
  validateCapacity(VEGETATION_STAND_ID, 'seed', seed, 0, maximumUint32);
  validateCapacity(VEGETATION_STAND_ID, 'scenario', scenario, 0, maximumUint32);
  return Uint32Array.of(yearCount, seed, scenario);
}

/** Packs one contiguous float32 row per species, in caller output order. */
export function getGPUVegetationStandSpeciesParameterValues(
  species: readonly GPUVegetationStandSpeciesSettings[]
): Float32Array<ArrayBuffer> {
  const speciesCount = species.length;
  validateCapacity(
    VEGETATION_STAND_ID,
    'species.length',
    speciesCount,
    1,
    GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT
  );
  const entries = Array.from({length: speciesCount}, (_, speciesIndex) => species[speciesIndex]);
  const values = new Float32Array(speciesCount * GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH);
  const words = VEGETATION_STAND_SPECIES_WORDS;
  for (const [speciesIndex, settings] of entries.entries()) {
    const start = speciesIndex * GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH;
    const path = `species[${speciesIndex}]`;
    validateRequirement(
      VEGETATION_STAND_ID,
      settings != null,
      `${path} must supply species parameters`
    );
    for (const predictor of ['elevation', 'insolation', 'moisture'] as const) {
      const suppliedNiche = settings[predictor];
      validateRequirement(
        VEGETATION_STAND_ID,
        suppliedNiche != null,
        `${path}.${predictor} must supply minimum, optimum and maximum`
      );
      const niche = captureConstructionFields(suppliedNiche, ['minimum', 'optimum', 'maximum']);
      for (const field of ['minimum', 'optimum', 'maximum'] as const) {
        validateFiniteNumber(
          VEGETATION_STAND_ID,
          `${path}.${predictor}.${field}`,
          niche[field],
          -VEGETATION_STAND_MAXIMUM_NICHE_MAGNITUDE,
          VEGETATION_STAND_MAXIMUM_NICHE_MAGNITUDE
        );
      }
      const minimum = Math.fround(niche.minimum);
      const optimum = Math.fround(niche.optimum);
      const maximum = Math.fround(niche.maximum);
      const minimumInterval = VEGETATION_STAND_MINIMUM_NICHE_INTERVAL;
      validateRequirement(
        VEGETATION_STAND_ID,
        Math.fround(optimum - minimum) >= minimumInterval &&
          Math.fround(maximum - optimum) >= minimumInterval,
        `${path}.${predictor} minimum, optimum and maximum must increase by at least ${minimumInterval} in float32`
      );
      values.set([minimum, optimum, maximum], start + words[predictor]);
    }
    for (const field of [
      'recruitmentCover',
      'annualGrowthRate',
      'annualMortalityRate',
      'shadeSensitivity'
    ] as const) {
      const value = settings[field];
      validateFiniteNumber(VEGETATION_STAND_ID, `${path}.${field}`, value, 0, 1);
      values[start + words[field]] = value;
    }
    const maximumBiomass = settings.maximumBiomass;
    validateFiniteNumber(
      VEGETATION_STAND_ID,
      `${path}.maximumBiomass`,
      maximumBiomass,
      VEGETATION_STAND_MINIMUM_BIOMASS,
      VEGETATION_STAND_MAXIMUM_BIOMASS
    );
    values[start + words.maximumBiomass] = maximumBiomass;
    const crowdingMortalityRate = settings.crowdingMortalityRate ?? DEFAULT_CROWDING_MORTALITY_RATE;
    validateFiniteNumber(
      VEGETATION_STAND_ID,
      `${path}.crowdingMortalityRate`,
      crowdingMortalityRate,
      0,
      1
    );
    values[start + words.crowdingMortalityRate] = crowdingMortalityRate;
  }
  return values;
}
