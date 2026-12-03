// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURigidBodyHeightField} from '@luma.gl/graph/gpu-physics';
import {COUNTER_RANDOM_DOMAIN} from '../../analysis-core/counter-random-stream/counter-random-stream-numerics';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getPhilox4x32, getPhiloxUnitFloat} from '../../analysis-core/kernels/philox-random';
import {validateRasterGrid} from '../../raster-analysis/raster-band-utils';

export const ROCKFALL_ENSEMBLE_ID = 'GPUTerrainRockfallEnsemble';

// The published height field caps the sample count at one million.
export const GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_CELL_COUNT = 1_000_000;
// Each world contributes one sphere and one terrain body to the 65,535-body layout.
export const GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_REALIZATION_COUNT = 32_767;
// Each time step encodes several dozen upstream commands. The actual graph count is checked too.
export const GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_ITERATIONS = 512;
// Keep the exact cell-by-realization bitset within a single portable storage binding.
export const GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_VISITATION_BYTES = 32 * 1024 * 1024;
// Bound the segment walk over half-grid intervals, each split at most once by a terrain diagonal.
export const GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_SEGMENT_INTERVALS = 256;
export const ROCKFALL_DEFAULT_RESIDENT_BYTES = 256 * 1024 * 1024;
// Keep the owned solver, checkpoint and analysis memory budget in a bounded integer range.
export const ROCKFALL_MAXIMUM_RESIDENT_BYTES = 2 ** 30;
// These limits keep local geometry, inverse transforms and launch values well inside f32 range.
const MAXIMUM_LOCAL_EXTENT = 1e6;
const MINIMUM_AXIS_LENGTH = Math.fround(0.01);
const MAXIMUM_AXIS_LENGTH = 1e4;
const MINIMUM_AFFINE_SINE = 1e-3;

type HorizontalVector = readonly [number, number];
type WorldVector = readonly [number, number, number];
type InverseBasis = readonly [number, number, number, number];

export type GPUTerrainRockfallEnsembleReleaseZone = {
  /** Disjoint row-major DEM cells. Each realization draws one uniformly, with replacement. */
  cells: readonly number[];
  realizationCount: number;
};

export type GPUTerrainRockfallEnsembleSettings = {
  /** Radius in meters. Must fit inside the incident triangles of the chosen raster grid. */
  radius: number;
  /** Sphere mass in kilograms. */
  mass: number;
  /** Additional vertical clearance above the lowest nonpenetrating center, in meters. Defaults to 0.02. */
  releaseHeight?: number;
  /** Local planar world X, Y and up velocities in m/s. Defaults to zero. */
  initialVelocity?: WorldVector;
  /** Independent uniform perturbations in ± this speed on X and Y. Defaults to zero. */
  velocityJitter?: number;
  /** Unsigned 32-bit Philox seed. Defaults to zero. */
  seed?: number;
  /** Downward acceleration in m/s². Defaults to 9.81. */
  gravity?: number;
  /** Seconds per fixed step. Defaults to 1/60. */
  timeStep?: number;
  /** Shared sphere/terrain coefficient of restitution in [0, 1]. Defaults to 0.2. */
  restitution?: number;
  /** Shared sphere/terrain coefficient of friction in [0, 1]. Defaults to 0.6. */
  friction?: number;
  /** Linear and angular velocity decay in inverse seconds. Defaults to 0.2. */
  damping?: number;
  /** Time continuously quiet and supported by terrain, in seconds. Zero disables rest detection. Defaults to 0.5. */
  sleepAfter?: number;
  /** Native height-field traversal tests per collider pair. Defaults to 65,536. */
  maximumTerrainTestsPerPair?: number;
};

export type RockfallBasis = {
  columnStep: HorizontalVector;
  rowStep: HorizontalVector;
  inverse: InverseBasis;
  maximumRadius: number;
};

export function getRockfallBasis(id: string, grid: GPURasterMetadata): RockfallBasis {
  validateRasterGrid(id, grid);
  validateCapacity(
    id,
    'grid.width',
    grid.width,
    2,
    GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_CELL_COUNT
  );
  validateCapacity(
    id,
    'grid.height',
    grid.height,
    2,
    GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_CELL_COUNT
  );
  validateCapacity(
    id,
    'grid cell count',
    grid.width * grid.height,
    4,
    GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_CELL_COUNT
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );

  // Rebase XY to the first sample center. The original affine translation cancels, for both
  // center-registered point grids and half-pixel-shifted area grids.
  const [columnX, rowX, , columnY, rowY] = grid.affine.map(Math.fround);
  const columnStep = [columnX, columnY] as const;
  const rowStep = [rowX, rowY] as const;
  const columnLength = Math.hypot(...columnStep);
  const rowLength = Math.hypot(...rowStep);
  const determinant = columnX * rowY - columnY * rowX;
  validateFiniteNumber(
    id,
    'grid.affine column spacing',
    columnLength,
    MINIMUM_AXIS_LENGTH,
    MAXIMUM_AXIS_LENGTH
  );
  validateFiniteNumber(
    id,
    'grid.affine row spacing',
    rowLength,
    MINIMUM_AXIS_LENGTH,
    MAXIMUM_AXIS_LENGTH
  );
  validateFiniteNumber(
    id,
    'grid.affine axis sine',
    Math.abs(determinant) / (columnLength * rowLength),
    MINIMUM_AFFINE_SINE,
    1
  );
  validateFiniteNumber(
    id,
    'grid.affine local extent',
    (grid.width - 1) * columnLength + (grid.height - 1) * rowLength,
    0,
    MAXIMUM_LOCAL_EXTENT
  );

  const inverse = [
    rowY / determinant,
    -rowX / determinant,
    -columnY / determinant,
    columnX / determinant
  ] as const;
  const extentX = Math.abs(columnX) * (grid.width - 1) + Math.abs(rowX) * (grid.height - 1);
  const extentY = Math.abs(columnY) * (grid.width - 1) + Math.abs(rowY) * (grid.height - 1);
  // Leave ample room below the half-pixel threshold after float32 position, inverse and dot
  // rounding, especially when two large world-coordinate products nearly cancel.
  const inverseErrorBound =
    2 ** -20 *
    Math.max(
      Math.abs(inverse[0]) * extentX + Math.abs(inverse[1]) * extentY,
      Math.abs(inverse[2]) * extentX + Math.abs(inverse[3]) * extentY
    );
  validateFiniteNumber(
    id,
    'grid.affine float32 inverse error in pixels',
    inverseErrorBound,
    0,
    0.25
  );
  // Any triangle not incident to a vertex is beyond one of the column, row, or 00–11
  // diagonal lines. |determinant| / line length gives the distance to the nearest such line.
  const maximumRadius =
    (0.95 * Math.abs(determinant)) /
    Math.max(columnLength, rowLength, Math.hypot(columnX + rowX, columnY + rowY));
  return {columnStep, rowStep, inverse, maximumRadius};
}

export function captureRockfallSettings(
  id: string,
  settings: GPUTerrainRockfallEnsembleSettings,
  basis: RockfallBasis
): Required<GPUTerrainRockfallEnsembleSettings> {
  validateRequirement(id, settings != null, 'settings must supply radius and mass');
  const captured = captureConstructionFields(settings, [
    'radius',
    'mass',
    'releaseHeight',
    'initialVelocity',
    'velocityJitter',
    'seed',
    'gravity',
    'timeStep',
    'restitution',
    'friction',
    'damping',
    'sleepAfter',
    'maximumTerrainTestsPerPair'
  ]);
  const initialVelocity = captured.initialVelocity ?? [0, 0, 0];
  validateRequirement(
    id,
    Array.isArray(initialVelocity) && initialVelocity.length === 3,
    'settings.initialVelocity must contain three components'
  );
  validateFiniteNumber(
    id,
    'settings.radius',
    captured.radius,
    Math.fround(0.001),
    basis.maximumRadius
  );
  validateFiniteNumber(id, 'settings.mass', captured.mass, Math.fround(0.001), 1e6);
  const result: Required<GPUTerrainRockfallEnsembleSettings> = {
    radius: Math.fround(captured.radius),
    mass: Math.fround(captured.mass),
    releaseHeight: captured.releaseHeight ?? 0.02,
    initialVelocity: [initialVelocity[0], initialVelocity[1], initialVelocity[2]],
    velocityJitter: captured.velocityJitter ?? 0,
    seed: captured.seed ?? 0,
    gravity: captured.gravity ?? 9.81,
    timeStep: captured.timeStep ?? 1 / 60,
    restitution: captured.restitution ?? 0.2,
    friction: captured.friction ?? 0.6,
    damping: captured.damping ?? 0.2,
    sleepAfter: captured.sleepAfter ?? 0.5,
    maximumTerrainTestsPerPair: captured.maximumTerrainTestsPerPair ?? 65_536
  };
  validateFiniteNumber(id, 'settings.releaseHeight', result.releaseHeight, 0, 1e4);
  for (const [index, velocity] of result.initialVelocity.entries()) {
    validateFiniteNumber(id, `settings.initialVelocity[${index}]`, velocity, -1e3, 1e3);
  }
  validateFiniteNumber(id, 'settings.velocityJitter', result.velocityJitter, 0, 1e3);
  validateCapacity(id, 'settings.seed', result.seed, 0, 0xffffffff);
  validateFiniteNumber(id, 'settings.gravity', result.gravity, 0, 100);
  validateFiniteNumber(id, 'settings.timeStep', result.timeStep, 2 ** -12, 0.25);
  validateFiniteNumber(id, 'settings.restitution', result.restitution, 0, 1);
  validateFiniteNumber(id, 'settings.friction', result.friction, 0, 1);
  validateFiniteNumber(id, 'settings.damping', result.damping, 0, 10);
  validateFiniteNumber(id, 'settings.sleepAfter', result.sleepAfter, 0, 10);
  validateCapacity(
    id,
    'settings.maximumTerrainTestsPerPair',
    result.maximumTerrainTestsPerPair,
    1,
    1_048_576
  );
  return result;
}

export function captureRockfallReleaseZones(
  id: string,
  releaseZones: readonly GPUTerrainRockfallEnsembleReleaseZone[],
  cellCount: number
) {
  validateRequirement(id, Array.isArray(releaseZones), 'releaseZones must be an array');
  validateCapacity(
    id,
    'releaseZones length',
    releaseZones.length,
    1,
    Math.min(cellCount, GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_REALIZATION_COUNT)
  );
  const assigned = new Set<number>();
  let realizationCount = 0;
  const zones = Array.from(releaseZones, (zone, zoneIndex) => {
    const path = `releaseZones[${zoneIndex}]`;
    validateRequirement(id, zone != null, `${path} must supply cells and realizationCount`);
    const captured = captureConstructionFields(zone, ['cells', 'realizationCount']);
    validateCapacity(
      id,
      `${path}.realizationCount`,
      captured.realizationCount,
      1,
      GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_REALIZATION_COUNT
    );
    realizationCount += captured.realizationCount;
    validateCapacity(
      id,
      'releaseZones total realizationCount',
      realizationCount,
      1,
      GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_REALIZATION_COUNT
    );
    validateRequirement(id, Array.isArray(captured.cells), `${path}.cells must be an array`);
    validateCapacity(
      id,
      `${path}.cells length`,
      captured.cells.length,
      1,
      cellCount - assigned.size
    );
    const cells = Array.from(captured.cells, (cell, index) => {
      validateCapacity(id, `${path}.cells[${index}]`, cell, 0, cellCount - 1);
      validateRequirement(
        id,
        !assigned.has(cell),
        `${path}.cells[${index}] must be unique across releaseZones`
      );
      assigned.add(cell);
      return cell;
    });
    return {cells, realizationCount: captured.realizationCount};
  });
  return {zones, realizationCount};
}

export type CookedRockfallDem = GPURigidBodyHeightField & {
  heights: Float32Array;
  validity: Uint8Array;
};

export function cookRockfallDem(
  id: string,
  grid: GPURasterMetadata,
  basis: RockfallBasis,
  heights: Float32Array,
  mask: Uint32Array | undefined,
  noDataValue: number | undefined
): CookedRockfallDem {
  const validity = new Uint8Array(heights.length);
  let referenceHeight: number | undefined;
  const missingValue = noDataValue === undefined ? undefined : Math.fround(noDataValue);
  for (let index = 0; index < heights.length; index++) {
    const height = heights[index];
    if (!Number.isFinite(height) || height === missingValue || (mask && mask[index] === 0)) {
      heights[index] = 0;
      continue;
    }
    referenceHeight ??= height;
    const relativeHeight = height - referenceHeight;
    validateFiniteNumber(
      id,
      'elevation relative height',
      relativeHeight,
      -MAXIMUM_LOCAL_EXTENT,
      MAXIMUM_LOCAL_EXTENT
    );
    heights[index] = relativeHeight;
    validity[index] = 1;
  }
  return {
    width: grid.width,
    height: grid.height,
    origin: [0, 0],
    columnStep: basis.columnStep,
    rowStep: basis.rowStep,
    diagonal: '00-11',
    heights,
    validity
  };
}

function getReleaseCenterHeight(
  id: string,
  dem: CookedRockfallDem,
  basis: RockfallBasis,
  cell: number,
  settings: Required<GPUTerrainRockfallEnsembleSettings>
): number {
  validateRequirement(
    id,
    dem.validity[cell] === 1,
    `releaseZones cell ${cell} must have a valid elevation sample`
  );
  const column = cell % dem.width;
  const row = Math.floor(cell / dem.width);
  const [columnX, columnY] = basis.columnStep;
  const [rowX, rowY] = basis.rowStep;
  let clearance = 0;
  const includeTriangle = (first: number, second: number, third: number) => {
    if (
      (cell !== first && cell !== second && cell !== third) ||
      !dem.validity[first] ||
      !dem.validity[second] ||
      !dem.validity[third]
    )
      return;
    const edge = (vertex: number) => {
      const deltaColumn = (vertex % dem.width) - column;
      const deltaRow = Math.floor(vertex / dem.width) - row;
      return [
        deltaColumn * columnX + deltaRow * rowX,
        deltaColumn * columnY + deltaRow * rowY,
        dem.heights[vertex] - dem.heights[cell]
      ] as const;
    };
    const [firstX, firstY, firstRise] = edge(cell === first ? second : first);
    const [secondX, secondY, secondRise] = edge(cell === third ? second : third);
    const determinant = firstX * secondY - firstY * secondX;
    const gradientX = (firstRise * secondY - firstY * secondRise) / determinant;
    const gradientY = (firstX * secondRise - firstRise * secondX) / determinant;
    // The radius cap excludes the opposite edge. Within the disk the finite triangle
    // is exactly a wedge. Maximize terrain height plus the sphere's lower-cap offset.
    const firstCoefficient = (gradientX * secondY - gradientY * secondX) / determinant;
    const secondCoefficient = (firstX * gradientY - firstY * gradientX) / determinant;
    const slope =
      firstCoefficient >= 0 && secondCoefficient >= 0
        ? Math.hypot(gradientX, gradientY)
        : Math.max(
            0,
            firstRise / Math.hypot(firstX, firstY),
            secondRise / Math.hypot(secondX, secondY)
          );
    clearance = Math.max(clearance, settings.radius * Math.hypot(1, slope));
  };

  for (let quadRow = Math.max(row - 1, 0); quadRow <= Math.min(row, dem.height - 2); quadRow++) {
    for (
      let quadColumn = Math.max(column - 1, 0);
      quadColumn <= Math.min(column, dem.width - 2);
      quadColumn++
    ) {
      const origin = quadRow * dem.width + quadColumn;
      const nextColumn = origin + 1;
      const nextRow = origin + dem.width;
      const diagonal = nextRow + 1;
      includeTriangle(origin, nextColumn, diagonal);
      includeTriangle(origin, diagonal, nextRow);
    }
  }
  validateRequirement(
    id,
    clearance > 0,
    `releaseZones cell ${cell} must belong to at least one valid terrain triangle`
  );
  const center = dem.heights[cell] + clearance + settings.releaseHeight;
  // Small positive f32 padding for the final addition, including at a negative center height.
  return Math.fround(center + Math.abs(center) * 2 ** -22);
}

export function getRockfallLaunchState(
  id: string,
  dem: CookedRockfallDem,
  basis: RockfallBasis,
  zones: readonly GPUTerrainRockfallEnsembleReleaseZone[],
  realizationCount: number,
  settings: Required<GPUTerrainRockfallEnsembleSettings>
) {
  const position = new Float32Array(realizationCount * 8);
  const velocity = new Float32Array(realizationCount * 8);
  const [columnX, columnY] = basis.columnStep;
  const [rowX, rowY] = basis.rowStep;
  let instance = 0;
  for (const zone of zones) {
    const centerHeights = zone.cells.map(cell =>
      getReleaseCenterHeight(id, dem, basis, cell, settings)
    );
    for (let sample = 0; sample < zone.realizationCount; sample++, instance++) {
      // Registered counter-addressed stream: scenario = instance, draw group = 0.
      const [cellWord, velocityXWord, velocityYWord] = getPhilox4x32(
        [0, 0, 0, COUNTER_RANDOM_DOMAIN],
        [settings.seed, instance]
      );
      // Keep all 32 random bits for cell selection. The integer product fits exactly in f64.
      const choice = Math.floor((cellWord * zone.cells.length) / 2 ** 32);
      const cell = zone.cells[choice];
      const column = cell % dem.width;
      const row = Math.floor(cell / dem.width);
      // Published pose/velocity rows have four f32 words per body. Body zero is the sphere;
      // the second row in each world belongs to the static terrain and remains zero.
      const bodyWord = instance * 8;
      position.set(
        [
          column * columnX + row * rowX,
          column * columnY + row * rowY,
          centerHeights[choice],
          settings.radius
        ],
        bodyWord
      );
      velocity.set(
        [
          settings.initialVelocity[0] +
            (2 * getPhiloxUnitFloat(velocityXWord) - 1) * settings.velocityJitter,
          settings.initialVelocity[1] +
            (2 * getPhiloxUnitFloat(velocityYWord) - 1) * settings.velocityJitter,
          settings.initialVelocity[2],
          1 / settings.mass
        ],
        bodyWord
      );
    }
  }
  return {position, velocity};
}

// Inverse basis (4), mass/inertia (2), forward basis (4), radius/time step/quiet time (3).
// Followed by one validity plane and one rebased elevation plane.
export const ROCKFALL_PARAMETER_PREFIX = 13;

export function getRockfallParameterValues(
  basis: RockfallBasis,
  settings: Required<GPUTerrainRockfallEnsembleSettings>,
  dem: Pick<CookedRockfallDem, 'validity' | 'heights'>,
  inertia: number
): Float32Array {
  const values = new Float32Array(ROCKFALL_PARAMETER_PREFIX + 2 * dem.validity.length);
  values.set(basis.inverse);
  values[4] = settings.mass;
  values[5] = inertia;
  values.set(basis.columnStep, 6);
  values.set(basis.rowStep, 8);
  values.set([settings.radius, settings.timeStep, settings.sleepAfter], 10);
  values.set(dem.validity, ROCKFALL_PARAMETER_PREFIX);
  values.set(dem.heights, ROCKFALL_PARAMETER_PREFIX + dem.validity.length);
  return values;
}
