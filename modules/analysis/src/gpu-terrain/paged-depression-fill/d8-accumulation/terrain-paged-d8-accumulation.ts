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
  TERRAIN_DEPRESSION_MAXIMUM_PERIMETER_COUNT
} from '../terrain-depression-spill-graph';
import {
  TERRAIN_DEPRESSION_DEFAULT_TILE_SIZE,
  TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE
} from '../terrain-paged-depression-fill';
import {
  accumulateTerrainD8PageWithSeams,
  accumulateTerrainD8PullPage,
  buildTerrainD8Page,
  publishTerrainD8Page,
  type TerrainD8AccumulationTileInput,
  type TerrainD8AccumulationTileOutput
} from './terrain-d8-accumulation-page';
import {TerrainD8PullSeams} from './terrain-d8-pull-seams';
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
  /** Euler tour rounds once (default). Pull uses host ties-to-even rounding in resident D8 order. */
  accumulationMode?: 'euler-tour' | 'pull';
  /** Return packed directions for the owned cells from the same snapshot on every read. */
  readTile(
    tile: TerrainDepressionTile
  ): TerrainD8AccumulationTileInput | Promise<TerrainD8AccumulationTileInput>;
  output: TerrainPagedD8AccumulationOutput;
};

export type TerrainPagedD8AccumulationStatus = {
  /** Certifies exact counts, the selected host accumulation and completion of every sink write. */
  complete: 1;
  /** Number of no-data cells, counted once across the owned pages. */
  invalidCount: number;
};

/**
 * Host paging for an acyclic, pre-routed D8 raster with one unit of weight per valid cell.
 * The grid, tile layout, accumulation mode and callbacks are captured at construction. Each run
 * reads two row-major passes from a single caller snapshot. It retains tile-local cell arrays and
 * a coarse graph bounded by the number of tile perimeter cells.
 *
 * The default rounds the exact count once, as in GPUTerrainFlow's D8 cell-count Euler tour.
 * The 'pull' mode follows the resident neighbor order and rounds each donor addition to float32
 * on the host using round-to-nearest, ties-to-even. Word parity with completed unit-weight WebGPU
 * pull is portable through 2^24 contributing cells per result cell. Above that count, WGSL permits
 * different rounding and reassociation, so parity depends on the qualified backend.
 * Pull may reread a tile once per exit carrying more than 2^24 cells, in dependency order before
 * publication. Both modes publish exact uint32 `cellCount`.
 *
 * One run may be active at a time. Each sink call completes before the next page is read for
 * publication. A source, routing or sink failure rejects the run. A sink can stage pages and
 * commit them after a successful run when it needs atomic publication.
 */
export class TerrainPagedD8Accumulation {
  readonly id: string;
  readonly grid: GPURasterMetadata;
  readonly tileSize: number;
  readonly accumulationMode: NonNullable<TerrainPagedD8AccumulationProps['accumulationMode']>;
  private readonly readTile: TerrainPagedD8AccumulationProps['readTile'];
  private readonly writeTile: TerrainPagedD8AccumulationOutput['writeTile'];
  private running = false;

  constructor(inputProps: TerrainPagedD8AccumulationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'tileSize',
      'accumulationMode',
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
    const accumulationMode =
      props.accumulationMode === undefined ? 'euler-tour' : props.accumulationMode;
    validateRequirement(
      this.id,
      accumulationMode === 'euler-tour' || accumulationMode === 'pull',
      'accumulationMode must be euler-tour or pull'
    );
    this.accumulationMode = accumulationMode;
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
      const pullSeams =
        this.accumulationMode === 'pull' ? new TerrainD8PullSeams(this.id, this.grid) : undefined;
      const {incomingCounts, invalidCount} = await this.summarizeTiles(pullSeams);
      if (pullSeams) {
        await pullSeams.resolve(this.tileSize, incomingCounts, tile => this.readPage(tile));
      }
      for (const {tile} of getDepressionTiles(this.grid, this.tileSize)) {
        const page = await this.readPage(tile);
        // The transfer graph already delivered each seam contribution to the next page entry.
        // Apply these contributions through local edges only, so no seam is counted twice.
        accumulateTerrainD8PageWithSeams(this.id, this.grid, tile, page, incomingCounts);
        const accumulation = pullSeams
          ? accumulateTerrainD8PullPage(this.grid, tile, page, pullSeams.getContribution)
          : undefined;
        await this.writeTile(tile, publishTerrainD8Page(page.cellCount, accumulation));
      }
      return {complete: 1, invalidCount};
    } finally {
      this.running = false;
    }
  }

  private async summarizeTiles(pullSeams?: TerrainD8PullSeams) {
    const graph = new TerrainD8TransferGraph(this.id, this.grid);
    let invalidCount = 0;
    for (const {tile} of getDepressionTiles(this.grid, this.tileSize)) {
      const page = await this.readPage(tile);
      invalidCount += page.cellCount.length - page.order.length;
      graph.addTile(tile, page);
    }
    return {incomingCounts: graph.solve(pullSeams?.recordTransfer), invalidCount};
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
