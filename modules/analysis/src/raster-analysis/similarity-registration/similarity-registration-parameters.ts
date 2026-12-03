// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SIMILARITY_REGISTRATION_OPERATION = 'GPURasterSimilarityRegistration';

/** Smaller domains have too few frequency bins for the log-polar annulus. */
export const MINIMUM_SIMILARITY_REGISTRATION_DIMENSION = 32;
/** Keeps a full complex field at or below 2 MiB and bounds the composed FFT plans. */
export const MAXIMUM_SIMILARITY_REGISTRATION_DIMENSION = 512;
/** Below 16 pixels per side the tile peak has too little independent spatial support. */
export const MINIMUM_SIMILARITY_REGISTRATION_TILE_DIMENSION = 16;
/** Each tile adds a separately declared phase-correlation and diagnostic graph. */
export const MAXIMUM_SIMILARITY_REGISTRATION_TILE_COUNT = 16;

/** Angular bins cover a half turn because a real raster has an even Fourier magnitude. */
export const SIMILARITY_ANGULAR_BINS = 256;
export const SIMILARITY_RADIAL_BINS = 128;
export const SIMILARITY_MINIMUM_FREQUENCY_RADIUS = 2;
export const SIMILARITY_MINIMUM_SCALE = 0.5;
export const SIMILARITY_MAXIMUM_SCALE = 2;
export const SIMILARITY_PHASE_UPSAMPLE_FACTOR = 8;
export const SIMILARITY_REGISTRATION_PARAMETER_COUNT = 3;

export type GPURasterSimilarityRegistrationParameters = {
  /** Minimum winning spatial phase peak, in [0, 1]. Defaults to 0.12. */
  minimumGlobalConfidence?: number;
  /** Minimum tile phase peak, in [0, 1]. Defaults to 0.2. */
  minimumTileConfidence?: number;
  /** Minimum paired-valid fraction of full raster or tile area, in (0, 1]. Defaults to 0.5. */
  minimumOverlapFraction?: number;
};

/** Packs three float32 words for a caller-owned GPUParameterBuffer between graph encodings. */
export function getGPURasterSimilarityRegistrationParameterValues({
  minimumGlobalConfidence = 0.12,
  minimumTileConfidence = 0.2,
  minimumOverlapFraction = 0.5
}: GPURasterSimilarityRegistrationParameters = {}): Float32Array {
  const id = SIMILARITY_REGISTRATION_OPERATION;
  validateFiniteNumber(id, 'minimumGlobalConfidence', minimumGlobalConfidence, 0, 1);
  validateFiniteNumber(id, 'minimumTileConfidence', minimumTileConfidence, 0, 1);
  validateFiniteNumber(id, 'minimumOverlapFraction', minimumOverlapFraction, 2 ** -149, 1);
  return new Float32Array([minimumGlobalConfidence, minimumTileConfidence, minimumOverlapFraction]);
}

export function getSimilarityLogRadiusStep(width: number, height: number): number {
  return (
    Math.log((Math.min(width, height) / 2 - 1) / SIMILARITY_MINIMUM_FREQUENCY_RADIUS) /
    SIMILARITY_RADIAL_BINS
  );
}

/** A 512-cell side can halve four times before reaching the 32-cell Fourier seed floor. */
export const MAXIMUM_SIMILARITY_REGISTRATION_PYRAMID_LEVELS = 5;
/** The local Gauss–Newton budget per level, including the coarsest. */
export const SIMILARITY_PYRAMID_REFINEMENT_ROUNDS = 6;
