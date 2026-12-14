// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getTypedArrayName,
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {snapshotRasterGrid} from '../../../raster-analysis/raster-grid/raster-construction-snapshot';
import {validateRasterGrid} from '../../../raster-analysis/raster-band-utils';
import {GPU_RASTER_MAXIMUM_ITERATIONS} from '../../../raster-analysis/cost-distance/raster-relaxation';
import type {TerrainDepressionTile} from '../../paged-depression-fill/terrain-depression-page';
import {getPagedDepressionPerimeterCount} from '../../paged-depression-fill/terrain-depression-spill-graph';

/** 1024 owned cells fit within the resident solver's sweep cap, even with one new cell per sweep. */
export const TERRAIN_BRANCHING_MAXIMUM_TILE_SIZE = Math.floor(
  Math.sqrt(GPU_RASTER_MAXIMUM_ITERATIONS)
);
/** Bounds the host seam arrays independently of the size of the resident GPU page. */
export const TERRAIN_BRANCHING_MAXIMUM_PERIMETER_COUNT = 1_048_576;

export type TerrainBranchingFlowTileInput = {
  /** Eight fractions per cell, from east clockwise. Zero rows are outlets. */
  fractions: Float32Array;
  /** Nonnegative local injections, in the same units as the output values. */
  values: Float32Array;
  /** Zero masks a cell as invalid. Its raw fractions still describe downstream dependencies. */
  validity?: Uint32Array;
};

export type TerrainBranchingFlowTileOutput = {
  /** Row-major accumulated transport. Invalid or unresolved values are NaN. */
  values: Float32Array;
  /** Per-cell code, matching resident flow: 0 invalid, 1 resolved, 2 unresolved. */
  status: Uint32Array;
};

export type TerrainPagedBranchingFlowOutput = {
  /** Acknowledge each owned page by returning or resolving. A rejection aborts the run. */
  writeTile(
    tile: TerrainDepressionTile,
    page: TerrainBranchingFlowTileOutput
  ): void | Promise<void>;
};

export type TerrainPagedBranchingFlowProps = {
  id?: string;
  grid: GPURasterMetadata;
  device: Device;
  /** Square page side. Defaults to 32; right and bottom pages are clipped. */
  tileSize?: number;
  /** Maximum seam sweeps, 1 to 1024, default 128. Each sweep uses the preceding seam snapshot. */
  maximumIterations?: number;
  /** Borrow one tightly packed owned page. Supply the same source snapshot throughout a run. */
  readTile(
    tile: TerrainDepressionTile
  ): TerrainBranchingFlowTileInput | Promise<TerrainBranchingFlowTileInput>;
  output: TerrainPagedBranchingFlowOutput;
};

export type TerrainPagedBranchingFlowStatus = {
  /** All cells resolved and all page writes acknowledged. A write failure rejects the run. */
  complete: 0 | 1;
  /** No valid cell remains unresolved. Invalid cells are counted separately. */
  converged: 0 | 1;
  /** Number of seam sweeps, excluding publication replay. */
  iterationCount: number;
  /** Budget exhausted with new seam donors and valid cells still unresolved. */
  iterationLimitReached: 0 | 1;
  invalidCount: number;
  unresolvedCount: number;
  /** Local injection summed over cells with status 1 or 2. */
  injectedMass: number;
  /** Accumulated value summed over resolved zero-fraction rows. */
  outletMass: number;
  /** Sum of resolved donor value times directional fraction for each seam edge to a resolved receiver. */
  boundaryFlux: number;
  /** Same sum for seam edges from resolved donors to invalid or unresolved receivers. */
  pendingBoundaryFlux: number;
};

export function captureTerrainBranchingPagingProps(input: TerrainPagedBranchingFlowProps) {
  const props = captureConstructionFields(input, [
    'id',
    'grid',
    'device',
    'tileSize',
    'maximumIterations',
    'readTile',
    'output'
  ]);
  const id = props.id ?? 'terrain-paged-branching-flow';
  validateRequirement(id, props.grid != null, 'grid affine must be six finite values');
  const gridFields = captureConstructionFields(props.grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(
    id,
    Array.isArray(gridFields.affine),
    'grid affine must be six finite values'
  );
  const grid = snapshotRasterGrid(gridFields);
  validateRasterGrid(id, grid);
  const tileSize =
    props.tileSize === undefined ? TERRAIN_BRANCHING_MAXIMUM_TILE_SIZE : props.tileSize;
  validateCapacity(id, 'tileSize', tileSize, 1, TERRAIN_BRANCHING_MAXIMUM_TILE_SIZE);
  const maximumIterations = props.maximumIterations === undefined ? 128 : props.maximumIterations;
  validateCapacity(id, 'maximumIterations', maximumIterations, 1, GPU_RASTER_MAXIMUM_ITERATIONS);
  const perimeterCount = getPagedDepressionPerimeterCount(grid, tileSize);
  validateMaximumCount(
    id,
    'sum of tile perimeter cell counts',
    perimeterCount,
    TERRAIN_BRANCHING_MAXIMUM_PERIMETER_COUNT
  );
  validateRequirement(id, props.device?.type === 'webgpu', 'device must be a WebGPU device');
  validateRequirement(id, typeof props.readTile === 'function', 'readTile must be a function');
  const writeTile = props.output?.writeTile;
  validateRequirement(id, typeof writeTile === 'function', 'output.writeTile must be a function');
  return {
    id,
    grid,
    tileSize,
    maximumIterations,
    perimeterCount,
    device: props.device,
    readTile: props.readTile.bind(input),
    writeTile: writeTile.bind(props.output)
  };
}

/** A source callback supplies new arrays at execution; only their page layout is checked here. */
export function validateTerrainBranchingPageInput(
  id: string,
  tile: TerrainDepressionTile,
  input: TerrainBranchingFlowTileInput | null | undefined
): TerrainBranchingFlowTileInput {
  const cellCount = tile.width * tile.height;
  const fractions = input?.fractions;
  const values = input?.values;
  const validity = input?.validity;
  const location = `at (${tile.column}, ${tile.row})`;
  validateRequirement(
    id,
    fractions !== undefined &&
      getTypedArrayName(fractions) === 'Float32Array' &&
      fractions.length === cellCount * 8,
    `readTile fractions must be a Float32Array with ${cellCount * 8} values ${location}`
  );
  validateRequirement(
    id,
    values !== undefined &&
      getTypedArrayName(values) === 'Float32Array' &&
      values.length === cellCount,
    `readTile values must be a Float32Array with ${cellCount} cells ${location}`
  );
  validateRequirement(
    id,
    validity === undefined ||
      (getTypedArrayName(validity) === 'Uint32Array' && validity.length === cellCount),
    `readTile validity must be a Uint32Array with ${cellCount} cells ${location} when supplied`
  );
  return {fractions, values, validity};
}
