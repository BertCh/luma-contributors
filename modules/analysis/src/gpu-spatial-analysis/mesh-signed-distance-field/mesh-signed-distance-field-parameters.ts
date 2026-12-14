// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURepresentationVolumeGrid} from '../../analysis-core/representation-contract/representation-descriptor';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT
} from '../winding-number/winding-number-parameters';
import {validateParameterTarget} from '../../raster-analysis/raster-band-utils';

export const GPU_MESH_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH = 7;
export const GPU_MESH_SIGNED_DISTANCE_FIELD_DEFAULT_WINDING_TOLERANCE = 0.125;

/** Matches the dense voxelization axis cap and keeps half-cell shifts exact. */
export const GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_AXIS_CELLS = 8192;
/** Caps the dense winding query buffer and all per-cell scratch. */
export const GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT =
  GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT;
/** Caps the number of grid cell / triangle pairs admitted to winding and distance. */
export const GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_PAIR_COUNT = 2 ** 24;
/** Bounds float32 coordinate differences and metric distance intermediates. Rebase larger scenes. */
export const GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE = 2 ** 40;

/** @internal */
export const MESH_FIELD_MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

/** A complete tree with one leaf per permitted triangle has at most this many nodes. @internal */
const MESH_FIELD_MAXIMUM_DISTANCE_ITERATIONS = 2 * GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT - 1;

/** Index the processed triangle prefix for unsigned distance. Winding retains its own tile budget. */
export type GPUMeshSignedDistanceFieldSearchOptions = {
  /** Maximum BVH node visits per cell in [0, 32767]. By default, budget for every node. */
  maximumIterations?: number;
};

/** Snapshots and validates the optional distance budget used by both construction forms. @internal */
export function getMeshFieldDistanceIterationLimit(
  id: string,
  distanceSearch: GPUMeshSignedDistanceFieldSearchOptions | undefined
): number | undefined {
  if (distanceSearch === undefined) return undefined;
  validateRequirement(
    id,
    distanceSearch !== null && typeof distanceSearch === 'object' && !Array.isArray(distanceSearch),
    'distanceSearch must be an options object with optional maximumIterations'
  );
  const {maximumIterations} = captureConstructionFields(distanceSearch, ['maximumIterations']);
  const limit =
    maximumIterations === undefined ? MESH_FIELD_MAXIMUM_DISTANCE_ITERATIONS : maximumIterations;
  validateCapacity(
    id,
    'distanceSearch.maximumIterations',
    limit,
    0,
    MESH_FIELD_MAXIMUM_DISTANCE_ITERATIONS
  );
  return limit;
}

const MESH_FIELD_SAMPLE_LOCATIONS = ['lattice-point', 'cell-center'] as const;

export type GPUMeshSignedDistanceFieldGrid = Pick<
  GPURepresentationVolumeGrid,
  'dimensions' | 'sampleLocation'
> & {
  /** Seven packed float32 rows from getGPUMeshSignedDistanceFieldParameterValues. */
  parameters: GraphDataView<'float32'>;
};

export type GPUMeshSignedDistanceFieldSettings = Pick<
  GPURepresentationVolumeGrid,
  'origin' | 'spacing'
> & {
  /** Inclusive half-width of the uncertain band around signed winding 0.5. Defaults to 0.125. */
  windingTolerance?: number;
};

/**
 * Packs [originX, originY, originZ, spacingX, spacingY, spacingZ, windingTolerance].
 * Origin is the first lattice sample or the minimum cell corner, according to sampleLocation.
 * Use the same local Cartesian units and origin as positions.
 */
export function getGPUMeshSignedDistanceFieldParameterValues(
  settings: GPUMeshSignedDistanceFieldSettings,
  target: Float32Array = new Float32Array(GPU_MESH_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH)
): Float32Array {
  const id = 'mesh-signed-distance-field';
  validateParameterTarget(id, target, GPU_MESH_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH);
  validateRequirement(id, settings != null, 'settings must supply origin and spacing');
  const {
    origin,
    spacing,
    windingTolerance = GPU_MESH_SIGNED_DISTANCE_FIELD_DEFAULT_WINDING_TOLERANCE
  } = settings;
  validateRequirement(id, origin?.length === 3, 'origin must have exactly 3 coordinates');
  validateRequirement(id, spacing?.length === 3, 'spacing must have exactly 3 axes');
  const maximumCoordinate = GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE;
  const packedOrigin = Array.from(origin, packFloat32);
  const packedSpacing = Array.from(spacing, packFloat32);
  const packedTolerance = packFloat32(windingTolerance);
  validateRequirement(
    id,
    packedOrigin.every(
      coordinate =>
        Math.abs(coordinate) <= maximumCoordinate &&
        (coordinate === 0 || Math.abs(coordinate) >= MESH_FIELD_MINIMUM_NORMAL_FLOAT32)
    ),
    `origin must pack to zero or normal float32 coordinates within ±${maximumCoordinate}`
  );
  validateRequirement(
    id,
    packedSpacing.every(
      value => value >= MESH_FIELD_MINIMUM_NORMAL_FLOAT32 && value <= maximumCoordinate
    ),
    `spacing must pack to positive normal float32 values at most ${maximumCoordinate}`
  );
  validateRequirement(
    id,
    windingTolerance === 0 ||
      (packedTolerance >= MESH_FIELD_MINIMUM_NORMAL_FLOAT32 && packedTolerance < 0.5),
    'windingTolerance must be zero or pack to a positive normal float32 below 0.5'
  );
  target.set([...packedOrigin, ...packedSpacing, packedTolerance]);
  return target;
}

function packFloat32(value: number): number {
  return typeof value === 'number' ? Math.fround(value) : NaN;
}

/** Snapshots the compile-time part of the volume grid and validates the dense sample count. @internal */
export function captureMeshFieldGrid(
  id: string,
  grid: Pick<GPUMeshSignedDistanceFieldGrid, 'dimensions' | 'sampleLocation'>
) {
  validateRequirement(id, grid != null, 'grid must supply dimensions and sampleLocation');
  const {dimensions, sampleLocation} = captureConstructionFields(grid, [
    'dimensions',
    'sampleLocation'
  ]);
  validateRequirement(id, dimensions?.length === 3, 'grid.dimensions must have exactly 3 axes');
  const snapshot = Object.freeze([dimensions[0], dimensions[1], dimensions[2]] as const);
  for (const [axis, dimension] of snapshot.entries()) {
    validateCapacity(
      id,
      `grid.dimensions[${axis}]`,
      dimension,
      1,
      GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_AXIS_CELLS
    );
  }
  const cellCount = snapshot[0] * snapshot[1] * snapshot[2];
  validateCapacity(
    id,
    'grid cellCount',
    cellCount,
    1,
    GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT
  );
  validateOption(id, 'grid.sampleLocation', sampleLocation, MESH_FIELD_SAMPLE_LOCATIONS);
  return {dimensions: snapshot, sampleLocation, cellCount};
}
