// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPURasterBufferBand,
  GPURasterMetadata,
  GPURasterPixelBounds
} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

import {GPU_ROAD_EXTRACTION_MAXIMUM_HYSTERESIS_ITERATIONS} from '../road-extraction-parameters';

const MAXIMUM_UINT32 = 0xffffffff;
/** Bounds the host tile-contact search and the number of graph declarations. */
export const GPU_ROAD_TILE_PREPARATION_MAXIMUM_TILES = 64;
/** Caps all dense windows together. Each 32-bit plane uses at most 1 MiB in aggregate. */
export const GPU_ROAD_TILE_PREPARATION_MAXIMUM_WINDOW_CELLS = 262144;
/** Bounds the propagation rounds per window to the same range as single-raster hysteresis. */
export const GPU_ROAD_TILE_PREPARATION_MAXIMUM_ITERATIONS =
  GPU_ROAD_EXTRACTION_MAXIMUM_HYSTERESIS_ITERATIONS;

export type GPURoadTilePreparationTile = {
  /** Half-open core in the common overview-level pixel lattice. */
  pixelBounds: GPURasterPixelBounds;
  /** Whole-tile grade identifier, default zero. Different grades may overlap. */
  grade?: number;
  /** Packed core probabilities. Each core can have its own calibration and no-data value. */
  input: GPURasterBufferBand<'float32'>;
};

export type RoadPreparationTile = Omit<GPURoadTilePreparationTile, 'grade'> & {
  tileIndex: number;
  grade: number;
  width: number;
  height: number;
};

export type RoadPreparationWindow = {
  pixelBounds: GPURasterPixelBounds;
  width: number;
  height: number;
  tiles: RoadPreparationTile[];
};

export function planRoadTilePreparation(
  id: string,
  grid: Pick<GPURasterMetadata, 'width' | 'height'>,
  tiles: readonly GPURoadTilePreparationTile[],
  closingRadius: number
): RoadPreparationWindow[] {
  validateRequirement(id, grid != null, 'grid must contain positive width and height');
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_UINT32);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_UINT32);
  validateCapacity(id, 'grid cells', width * height, 1, MAXIMUM_UINT32);
  validateRequirement(id, Array.isArray(tiles), 'tiles must be an array of resident cores');
  validateCapacity(id, 'tiles.length', tiles.length, 1, GPU_ROAD_TILE_PREPARATION_MAXIMUM_TILES);

  const tileList: readonly GPURoadTilePreparationTile[] = [...tiles];
  const planned = tileList.map((tile, tileIndex): RoadPreparationTile => {
    const path = `tiles[${tileIndex}]`;
    validateRequirement(id, tile != null, `${path} must describe a road tile core`);
    const captured = captureConstructionFields(tile, ['pixelBounds', 'grade', 'input']);
    const bounds = captured.pixelBounds;
    validateRequirement(
      id,
      Array.isArray(bounds) && bounds.length === 4,
      `${path}.pixelBounds must contain four cell coordinates`
    );
    const [minimumColumn, minimumRow, maximumColumn, maximumRow] = bounds;
    validateCapacity(id, `${path}.pixelBounds[0]`, minimumColumn, 0, width - 1);
    validateCapacity(id, `${path}.pixelBounds[1]`, minimumRow, 0, height - 1);
    validateCapacity(id, `${path}.pixelBounds[2]`, maximumColumn, minimumColumn + 1, width);
    validateCapacity(id, `${path}.pixelBounds[3]`, maximumRow, minimumRow + 1, height);
    const grade = captured.grade ?? 0;
    validateCapacity(id, `${path}.grade`, grade, 0, MAXIMUM_UINT32 - 1);
    const input = captureRoadProbabilityBand(id, path, captured.input);

    return {
      tileIndex,
      grade,
      pixelBounds: [minimumColumn, minimumRow, maximumColumn, maximumRow],
      width: maximumColumn - minimumColumn,
      height: maximumRow - minimumRow,
      input
    };
  });

  const halo = 2 * closingRadius;
  // For disjoint half-open intervals, adjacent cells have a gap of zero between bounds.
  const maximumGap = Math.max(1, halo) - 1;
  const parents = planned.map(tile => tile.tileIndex);
  const findRoot = (tileIndex: number): number => {
    while (parents[tileIndex] !== tileIndex) tileIndex = parents[tileIndex];
    return tileIndex;
  };
  for (const tile of planned) {
    for (let otherIndex = 0; otherIndex < tile.tileIndex; otherIndex++) {
      const other = planned[otherIndex];
      if (tile.grade !== other.grade) continue;
      const inner = tile.pixelBounds;
      const outer = other.pixelBounds;
      const columnGap = Math.max(inner[0] - outer[2], outer[0] - inner[2]);
      const rowGap = Math.max(inner[1] - outer[3], outer[1] - inner[3]);
      validateRequirement(
        id,
        columnGap >= 0 || rowGap >= 0,
        `tiles[${tile.tileIndex}].pixelBounds must not overlap tiles[${otherIndex}].pixelBounds at the same grade`
      );
      if (columnGap <= maximumGap && rowGap <= maximumGap) {
        parents[findRoot(tile.tileIndex)] = findRoot(otherIndex);
      }
    }
  }
  const groups = new Map<number, RoadPreparationTile[]>();
  for (const tile of planned) {
    const root = findRoot(tile.tileIndex);
    const group = groups.get(root) ?? [];
    group.push(tile);
    groups.set(root, group);
  }

  let windowCells = 0;
  return [...groups.values()].map(group => {
    const pixelBounds: GPURasterPixelBounds = [
      Math.max(0, Math.min(...group.map(tile => tile.pixelBounds[0])) - halo),
      Math.max(0, Math.min(...group.map(tile => tile.pixelBounds[1])) - halo),
      Math.min(width, Math.max(...group.map(tile => tile.pixelBounds[2])) + halo),
      Math.min(height, Math.max(...group.map(tile => tile.pixelBounds[3])) + halo)
    ];
    const windowWidth = pixelBounds[2] - pixelBounds[0];
    const windowHeight = pixelBounds[3] - pixelBounds[1];
    windowCells += windowWidth * windowHeight;
    validateCapacity(
      id,
      'tiles padded window cell count',
      windowCells,
      1,
      GPU_ROAD_TILE_PREPARATION_MAXIMUM_WINDOW_CELLS
    );
    return {pixelBounds, width: windowWidth, height: windowHeight, tiles: group};
  });
}

function captureRoadProbabilityBand(
  id: string,
  path: string,
  input: GPURasterBufferBand<'float32'>
): GPURasterBufferBand<'float32'> {
  const inputPath = `${path}.input`;
  validateRequirement(
    id,
    input != null,
    `${inputPath} must be a buffer-backed float32 raster band`
  );
  const band = captureConstructionFields(input, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  const storage = band.storage && captureConstructionFields(band.storage, ['kind', 'values']);
  validateRequirement(
    id,
    band.format === 'float32' && storage?.kind === 'buffer',
    `${inputPath} must be a buffer-backed float32 raster band`
  );
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    `${inputPath}.id must be a nonempty band identifier`
  );
  const scale = band.scale === undefined ? 1 : band.scale;
  const offset = band.offset === undefined ? 0 : band.offset;
  validateFiniteNumber(id, `${inputPath}.scale`, scale);
  validateFiniteNumber(id, `${inputPath}.offset`, offset);
  if (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue)) {
    validateFiniteNumber(id, `${inputPath}.noDataValue`, band.noDataValue);
  }
  return {...band, storage, scale, offset};
}
