// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid} from '../raster-band-utils';
import {validateWaveRefractionGrid} from '../wave-refraction/wave-refraction-parameters';
import {WAVE_GRAVITY} from '../wave-refraction/wave-dispersion';

export const NEARSHORE_WAVES_ID = 'nearshore-waves';
/** Bounds the spectral synthesis loop per wave-maker cell. */
export const GPU_NEARSHORE_WAVES_MAXIMUM_COMPONENT_COUNT = 1024;
/** Bounds the cell count, dispatch size and resident storage. */
export const GPU_NEARSHORE_WAVES_MAXIMUM_GRID_SIDE = 1024;
/** Bounds the eigenvalues and conditioning of the dispersive line solves. */
export const GPU_NEARSHORE_WAVES_MAXIMUM_DEPTH_IN_CELLS = 32;
/** Bounds gauge dispatch and caller-owned ring allocation. */
export const GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_COUNT = 1024;
/** Maximum ring history per gauge, about 18 minutes at 60 Hz. */
export const GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_SAMPLES = 65536;
/** Two-dimensional gravity-wave and advective Courant safety bound. */
export const GPU_NEARSHORE_WAVES_MAXIMUM_COURANT = 0.4;
/** Float32 words in the per-encoding parameter block. */
export const GPU_NEARSHORE_WAVES_PARAMETER_LENGTH = 11;
/** Float32 words when the graph opts in to a per-frame Manning coefficient. */
export const GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH = 12;
export const DEFAULT_MANNING = 0.02;
export const MAXIMUM_MANNING = 0.2;
/** Float32 words per incident component. */
export const NEARSHORE_WAVE_COMPONENT_STRIDE = 4;

export const MINIMUM_WET_DEPTH = 0.0001;
export const MINIMUM_MAKER_DEPTH = 0.05;
export const MAXIMUM_EXACT_SAMPLE_COUNT = 2 ** 24;

export const NEARSHORE_WAVE_SIDES = ['west', 'east', 'first-row', 'last-row'] as const;
/** A side in grid axes. First and last refer to row indices. */
export type NearshoreWaveSide = (typeof NEARSHORE_WAVE_SIDES)[number];

/** Shape and numerical bounds shared by the GPU solver and CPU twin. */
export type NearshoreWavesOptions = {
  /** Maximum expected instantaneous water depth in metres, including tide and crest headroom. */
  maximumDepth: number;
  /** Compiled component capacity. Defaults to 64. */
  maximumComponentCount?: number;
  /** Side with a forced relaxation strip. Requires spongeWidth greater than zero. */
  waveMakerSide?: NearshoreWaveSide;
  /** Closed reflective sides. All remaining sides use spongeWidth cells of absorption. */
  solidSides?: readonly NearshoreWaveSide[];
  /** Compiled relaxation strip width in cells. Defaults to zero. */
  spongeWidth?: number;
  /**
   * A second open side, adjacent to waveMakerSide, whose strip also makes the incident waves.
   * For a sea that crosses the nest obliquely, which one maker side leaves in shadow. This strip
   * runs toward the shore, so it forces only where still water is close to the maker depth:
   * fully above 0.9 of it, not at all below 0.6. Elsewhere it absorbs like any open side.
   */
  lateralWaveMakerSide?: NearshoreWaveSide;
  /**
   * Largest Froude number a cell's flow keeps at the end of a stage, at any depth. Momentum
   * above it is removed. Celeris bounds its face velocities at 3. Unset leaves only the
   * thin-film bound.
   */
  maximumFroude?: number;
  /**
   * Apply the Manning drag at every depth, and not only in thin films. The mean currents that
   * breaking waves drive are held by this drag. Celeris applies a friction factor of 0.001 to
   * 0.0025 everywhere, which a Manning roughness of 0.02 gives in 2 to 10 m of water.
   */
  manningAtAllDepths?: boolean;
  /**
   * Eddy viscosity of a breaking front as a multiple of depth times surface rise rate.
   * Defaults to 1.2. Celeris uses 2.
   */
  breakingViscosity?: number;
  /**
   * Threshold of a mature front as a fraction of breakingThreshold. Defaults to 0.25.
   * Kennedy et al. (2000) and Celeris use 0.15 against 0.65 and 0.5: 0.23 and 0.3.
   */
  breakingCessationRatio?: number;
  /** Largest breaking viscosity times the step over the cell area. Defaults to 0.12. */
  breakingDiffusionLimit?: number;
};

export const DEFAULT_BREAKING_VISCOSITY = 1.2;
export const DEFAULT_BREAKING_CESSATION_RATIO = 0.25;
export const DEFAULT_BREAKING_DIFFUSION_LIMIT = 0.12;
/** Explicit diffusion in three SSP stages stays stable below this. */
export const MAXIMUM_BREAKING_DIFFUSION_LIMIT = 0.25;

/** Values the caller may rewrite before encoding the same graph. */
export type GPUNearshoreWavesSettings = {
  /** Still water level in metres in the bed datum. Defaults to zero. */
  waterLevel?: number;
  /** Seconds per step. Omit for a reset-only or statistics-reset encoding. */
  timeStep?: number;
  /** Still-water depth in metres used to compute incident wavenumbers. Defaults to 1. */
  waveMakerDepth?: number;
  /** Active rows in the packed component buffer. Defaults to zero. */
  componentCount?: number;
  /** Seconds for the incident amplitude to ramp up after reset. Defaults to zero. */
  rampDuration?: number;
  /** Positive surface rise rate divided by local shallow-water wave speed at onset.
   * Defaults to 0.35 at 2 m cells and finer, and 0.28 at 4 m and coarser, with linear interpolation.
   */
  breakingThreshold?: number;
  /** Shallow-film Manning roughness in s/m^(1/3), in [0, 0.2]. Defaults to 0.02.
   * Specify this on every write when using a graph with useManningParameter.
   */
  manning?: number;
  /** Reset water state, sticky instability status, solver clock and gauge cursor. */
  reset?: boolean;
  /** Reset statistics before any step in this encoding. */
  resetStatistics?: boolean;
  /** Include the step in the statistics window. Defaults to false. */
  accumulateStatistics?: boolean;
};

/** Sign is the affine row direction; magnitude distinguishes area and point registrations. */
function getNearshoreGridRowWord(grid: GPURasterMetadata): number {
  return Math.sign(grid.affine[4]) * (grid.pixelInterpretation === 'point' ? 2 : 1);
}

/** Returns the packed frame values. The GPU checks compiled bounds and local CFL on use. */
export function getGPUNearshoreWavesParameterValues(
  settings: GPUNearshoreWavesSettings,
  grid: GPURasterMetadata
): Float32Array {
  const {
    waterLevel = 0,
    timeStep = 0,
    waveMakerDepth = 1,
    componentCount = 0,
    rampDuration = 0,
    breakingThreshold,
    manning,
    reset = false,
    resetStatistics = false,
    accumulateStatistics = false
  } = settings;
  const id = NEARSHORE_WAVES_ID;
  const cellSize = validateWaveRefractionGrid(id, grid);
  // Coarse cells spread the rising face of a breaker over more physical distance.
  const coarseFraction = Math.min(1, Math.max(0, (cellSize - 2) / 2));
  const onset = breakingThreshold === undefined ? 0.35 - 0.07 * coarseFraction : breakingThreshold;
  const result = new Float32Array([
    waterLevel,
    timeStep,
    waveMakerDepth,
    componentCount,
    rampDuration,
    onset,
    Number(reset),
    Number(resetStatistics),
    Number(accumulateStatistics),
    cellSize,
    getNearshoreGridRowWord(grid),
    ...(manning === undefined ? [] : [manning])
  ]);
  validateFiniteNumber(id, 'waterLevel', result[0]);
  validateFiniteNumber(id, 'timeStep', result[1], 0);
  validateFiniteNumber(id, 'waveMakerDepth', result[2], Math.fround(MINIMUM_MAKER_DEPTH));
  validateCapacity(
    id,
    'componentCount',
    componentCount,
    0,
    GPU_NEARSHORE_WAVES_MAXIMUM_COMPONENT_COUNT
  );
  validateFiniteNumber(id, 'rampDuration', result[4], 0);
  validateFiniteNumber(id, 'breakingThreshold', result[5], Math.fround(MINIMUM_WET_DEPTH), 1);
  if (manning !== undefined)
    validateFiniteNumber(id, 'manning', manning, 0, Math.fround(MAXIMUM_MANNING));
  return result;
}

export function validateNearshoreGrid(id: string, grid: GPURasterMetadata): number {
  validateRasterGrid(id, grid);
  const cellSize = Math.fround(validateWaveRefractionGrid(id, grid));
  validateCapacity(id, 'grid.width', grid.width, 2, GPU_NEARSHORE_WAVES_MAXIMUM_GRID_SIDE);
  validateCapacity(id, 'grid.height', grid.height, 2, GPU_NEARSHORE_WAVES_MAXIMUM_GRID_SIDE);
  validateFiniteNumber(id, 'grid cell size', cellSize, Math.fround(MINIMUM_WET_DEPTH));
  return cellSize;
}

export function resolveNearshoreWavesOptions(
  id: string,
  grid: GPURasterMetadata,
  options: NearshoreWavesOptions
) {
  const cellSize = validateNearshoreGrid(id, grid);
  validateFiniteNumber(
    id,
    'maximumDepth',
    options.maximumDepth,
    Math.fround(MINIMUM_WET_DEPTH),
    GPU_NEARSHORE_WAVES_MAXIMUM_DEPTH_IN_CELLS * cellSize
  );
  const maximumDepth = Math.fround(options.maximumDepth);
  validateRequirement(
    id,
    options.solidSides === undefined || Array.isArray(options.solidSides),
    'solidSides must be an array of grid sides'
  );
  const maximumComponentCount = options.maximumComponentCount ?? 64;
  validateCapacity(
    id,
    'maximumComponentCount',
    maximumComponentCount,
    1,
    GPU_NEARSHORE_WAVES_MAXIMUM_COMPONENT_COUNT
  );
  const spongeWidth = options.spongeWidth ?? 0;
  const solid = NEARSHORE_WAVE_SIDES.map(side => options.solidSides?.includes(side) ?? false);
  for (const side of options.solidSides ?? []) {
    validateRequirement(
      id,
      NEARSHORE_WAVE_SIDES.includes(side),
      'solidSides must contain grid sides'
    );
  }
  const spongeSpan = Math.min(
    solid[0] && solid[1] ? Infinity : grid.width,
    solid[2] && solid[3] ? Infinity : grid.height
  );
  validateCapacity(
    id,
    'spongeWidth',
    spongeWidth,
    0,
    Math.floor(Math.min(spongeSpan, Math.max(grid.width, grid.height)) / 2)
  );
  const maker =
    options.waveMakerSide === undefined ? -1 : NEARSHORE_WAVE_SIDES.indexOf(options.waveMakerSide);
  validateRequirement(
    id,
    options.waveMakerSide === undefined || (maker >= 0 && !solid[maker] && spongeWidth > 0),
    'waveMakerSide must be an open grid side with positive spongeWidth'
  );
  const lateralMaker =
    options.lateralWaveMakerSide === undefined
      ? -1
      : NEARSHORE_WAVE_SIDES.indexOf(options.lateralWaveMakerSide);
  validateRequirement(
    id,
    options.lateralWaveMakerSide === undefined ||
      (maker >= 0 &&
        lateralMaker >= 0 &&
        !solid[lateralMaker] &&
        // Sides 0 and 1 face each other, as do 2 and 3.
        lateralMaker >> 1 !== maker >> 1),
    'lateralWaveMakerSide must be an open grid side adjacent to waveMakerSide'
  );
  const maximumFroude = options.maximumFroude ?? 0;
  if (options.maximumFroude !== undefined) {
    validateFiniteNumber(id, 'maximumFroude', maximumFroude, 1, 100);
  }
  const breakingViscosity = options.breakingViscosity ?? DEFAULT_BREAKING_VISCOSITY;
  validateFiniteNumber(id, 'breakingViscosity', breakingViscosity, 0, 10);
  const breakingCessationRatio = options.breakingCessationRatio ?? DEFAULT_BREAKING_CESSATION_RATIO;
  validateFiniteNumber(id, 'breakingCessationRatio', breakingCessationRatio, Math.fround(0.01), 1);
  const breakingDiffusionLimit = options.breakingDiffusionLimit ?? DEFAULT_BREAKING_DIFFUSION_LIMIT;
  validateFiniteNumber(
    id,
    'breakingDiffusionLimit',
    breakingDiffusionLimit,
    0,
    MAXIMUM_BREAKING_DIFFUSION_LIMIT
  );
  return {
    width: grid.width,
    height: grid.height,
    cellSize,
    gridRowWord: getNearshoreGridRowWord(grid),
    sampleOffset: grid.pixelInterpretation === 'point' ? 0 : 0.5,
    maximumDepth,
    maximumComponentCount,
    spongeWidth,
    solid,
    maker,
    lateralMaker,
    maximumFroude,
    manningAtAllDepths: options.manningAtAllDepths === true,
    breakingViscosity,
    breakingCessationRatio,
    breakingDiffusionLimit
  };
}

export type NearshoreWavesConfiguration = ReturnType<typeof resolveNearshoreWavesOptions>;

/** Maximum requested time step in seconds under the configured depth and speed bounds. */
export function getNearshoreWavesTimeStep(
  cellSize: number,
  maximumDepth: number,
  maximumSpeed = 0
): number {
  return (
    (GPU_NEARSHORE_WAVES_MAXIMUM_COURANT * cellSize) /
    (Math.sqrt(WAVE_GRAVITY * maximumDepth) + maximumSpeed)
  );
}

/** Shared host-encoded ceiling so the CPU and shader accept the same packed timestep. */
export function getPackedNearshoreWavesTimeStep(cellSize: number, maximumDepth: number): number {
  const bound = getNearshoreWavesTimeStep(cellSize, maximumDepth);
  // One float32 relative ULP covers rounding the caller's cell size and depth before
  // evaluating the bound. The local CFL check still tests the actual advancing state.
  const maximumFloat32 = (2 - 2 ** -23) * 2 ** 127;
  return Math.fround(Math.min(maximumFloat32, bound * (1 + 2 ** -23)));
}
