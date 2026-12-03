// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  getTypedArrayName,
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid} from '../../../raster-analysis/raster-band-utils';
import {snapshotRasterGrid} from '../../../raster-analysis/raster-grid/raster-construction-snapshot';
import type {TerrainDepressionTile} from '../terrain-depression-page';
import {
  getDepressionTiles,
  getPagedDepressionPerimeterCount,
  getTerrainTilePerimeterCells,
  TERRAIN_DEPRESSION_MAXIMUM_PERIMETER_COUNT
} from '../terrain-depression-spill-graph';
import {
  TERRAIN_DEPRESSION_DEFAULT_TILE_SIZE,
  TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE
} from '../terrain-paged-depression-fill';
import {
  accumulateTerrainD8Page,
  buildTerrainD8Page,
  getTerrainD8GlobalCell,
  publishTerrainD8Page,
  type TerrainD8AccumulationTileInput,
  type TerrainD8AccumulationTileOutput
} from './terrain-d8-accumulation-page';
import {TerrainD8TransferGraph} from './terrain-d8-transfer-graph';

export type TerrainPagedD8AccumulationOutput = {
  /** Takes ownership of the packed page. Arrays use the clipped tile width as row stride. */
  writeTile(
    tile: TerrainDepressionTile,
    output: TerrainD8AccumulationTileOutput
  ): void | Promise<void>;
};

export type TerrainPagedD8AccumulationProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Tile side in cells. Defaults to 256. Right and bottom edges are clipped. */
  tileSize?: number;
  /** Return packed directions for the owned cells from the same snapshot on both passes. */
  readTile(
    tile: TerrainDepressionTile
  ): TerrainD8AccumulationTileInput | Promise<TerrainD8AccumulationTileInput>;
  output: TerrainPagedD8AccumulationOutput;
};

export type TerrainPagedD8AccumulationStatus = {
  /** Certifies exact counts for the entire routed raster and completion of every sink write. */
  complete: 1;
  /** Number of no-data cells, counted once across the owned pages. */
  invalidCount: number;
};

/**
 * Host paging for an acyclic, pre-routed D8 raster with one unit of weight per valid cell.
 * Grid and tile layout and the I/O callbacks are captured at construction. Each run reads two
 * row-major passes from a single caller snapshot. It retains tile-local cell arrays and a coarse
 * graph bounded by the number of tile perimeter cells. Its work is linear in cells and seam edges.
 *
 * The float32 words match GPUTerrainFlow's D8 cell-count Euler-tour path, which requires
 * `8 * grid.width * grid.height <= maxStorageBufferBindingSize` on the resident device.
 * The resident float32 pull fallback can round large counts differently. `cellCount` stays exact.
 *
 * One run may be active at a time. Each sink call completes before the next page is read for
 * publication. A source, routing or sink failure rejects the run. A sink can stage pages and
 * commit them after a successful run when it needs atomic publication.
 */
export class TerrainPagedD8Accumulation {
  readonly id: string;
  readonly grid: GPURasterMetadata;
  readonly tileSize: number;
  private readonly readTile: TerrainPagedD8AccumulationProps['readTile'];
  private readonly writeTile: TerrainPagedD8AccumulationOutput['writeTile'];
  private running = false;

  constructor(inputProps: TerrainPagedD8AccumulationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'tileSize',
      'readTile',
      'output'
    ]);
    this.id = props.id ?? 'terrain-paged-d8-accumulation';
    validateRequirement(
      this.id,
      typeof props.grid === 'object' && props.grid !== null && !Array.isArray(props.grid),
      'grid must be a raster metadata object'
    );
    const grid = captureConstructionFields(props.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      this.id,
      Array.isArray(grid.affine),
      'grid affine must be six finite values'
    );
    const origin = grid.levelZeroOrigin;
    validateRequirement(
      this.id,
      origin === undefined ||
        (Array.isArray(origin) &&
          origin.length === 2 &&
          Number.isFinite(origin[0]) &&
          Number.isFinite(origin[1])),
      'grid.levelZeroOrigin must be two finite values when supplied'
    );
    this.grid = snapshotRasterGrid(grid);
    validateRasterGrid(this.id, this.grid);
    this.tileSize =
      props.tileSize === undefined ? TERRAIN_DEPRESSION_DEFAULT_TILE_SIZE : props.tileSize;
    validateCapacity(this.id, 'tileSize', this.tileSize, 1, TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE);
    validateMaximumCount(
      this.id,
      'sum of tile perimeter cell counts',
      getPagedDepressionPerimeterCount(this.grid, this.tileSize),
      TERRAIN_DEPRESSION_MAXIMUM_PERIMETER_COUNT
    );
    validateRequirement(
      this.id,
      typeof props.readTile === 'function',
      'readTile must be a function'
    );
    const writeTile = props.output?.writeTile;
    validateRequirement(
      this.id,
      typeof writeTile === 'function',
      'output.writeTile must be a function'
    );
    this.readTile = props.readTile.bind(inputProps);
    this.writeTile = writeTile.bind(props.output);
  }

  async run(): Promise<TerrainPagedD8AccumulationStatus> {
    validateRequirement(this.id, !this.running, 'run must have at most one active invocation');
    this.running = true;
    try {
      const {incomingCounts, invalidCount} = await this.summarizeTiles();
      for (const {tile} of getDepressionTiles(this.grid, this.tileSize)) {
        const page = await this.readPage(tile);
        for (const cell of getTerrainTilePerimeterCells(tile)) {
          const contribution = incomingCounts.get(getTerrainD8GlobalCell(this.grid, tile, cell));
          if (contribution === undefined) continue;
          validateRequirement(
            this.id,
            page.cellCount[cell] !== 0,
            'readTile must preserve valid cross-tile receivers on both passes'
          );
          page.cellCount[cell] += contribution;
        }
        // The transfer graph already delivered each seam contribution to the next page entry.
        // Apply these contributions through local edges only, so no seam is counted twice.
        accumulateTerrainD8Page(page);
        await this.writeTile(tile, publishTerrainD8Page(page.cellCount));
      }
      return {complete: 1, invalidCount};
    } finally {
      this.running = false;
    }
  }

  private async summarizeTiles() {
    const graph = new TerrainD8TransferGraph(this.id, this.grid);
    let invalidCount = 0;
    for (const {tile} of getDepressionTiles(this.grid, this.tileSize)) {
      const page = await this.readPage(tile);
      invalidCount += page.cellCount.length - page.order.length;
      graph.addTile(tile, page);
    }
    return {incomingCounts: graph.solve(), invalidCount};
  }

  private async readPage(tile: TerrainDepressionTile) {
    const input = await this.readTile(tile);
    const flowDirections = input?.flowDirections;
    const cellCount = tile.width * tile.height;
    validateRequirement(
      this.id,
      flowDirections != null &&
        getTypedArrayName(flowDirections) === 'Uint32Array' &&
        flowDirections.length === cellCount,
      `readTile flowDirections must be a Uint32Array with ${cellCount} cells at (${tile.column}, ${tile.row})`
    );
    return buildTerrainD8Page(this.id, this.grid, tile, flowDirections);
  }
}
