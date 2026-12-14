// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  getTypedArrayName,
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid} from '../../raster-analysis/raster-band-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {
  fillDepressionTile,
  finishDepressionTileOnCPU,
  getDepressionTilePerimeterCount,
  type TerrainDepressionTile,
  type TerrainDepressionTileInput,
  type TerrainDepressionTileOutput
} from './terrain-depression-page';
import {createDepressionPageGPU} from './terrain-depression-page-gpu';
import {
  getDepressionTiles,
  getPagedDepressionPerimeterCount,
  TERRAIN_DEPRESSION_MAXIMUM_PERIMETER_COUNT,
  TerrainDepressionSpillGraph
} from './terrain-depression-spill-graph';

/** Bounds the local queue and cell arrays to 1,048,576 cells, before edge clipping. */
export const TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE = 1024;
export const TERRAIN_DEPRESSION_DEFAULT_TILE_SIZE = 256;

export type TerrainPagedDepressionFillOutput = {
  /** Receives one owned result page at a time. The pager never modifies a delivered page. */
  writeTile(tile: TerrainDepressionTile, output: TerrainDepressionTileOutput): void | Promise<void>;
};

export type TerrainPagedDepressionFillProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Side in cells, clipped at the right and bottom edges. Defaults to 256. */
  tileSize?: number;
  /** When supplied, apply the coarse spill heights with one reusable WebGPU page graph. */
  device?: Device;
  /** Return the same source snapshot for both row-major passes of each run. */
  readTile(
    tile: TerrainDepressionTile
  ): TerrainDepressionTileInput | Promise<TerrainDepressionTileInput>;
  output: TerrainPagedDepressionFillOutput;
};

export type TerrainPagedDepressionFillStatus = {
  /** Certifies a complete zero-epsilon fill after the sink has accepted every page. */
  complete: 1;
  /** Number of invalid input cells, counted once across all owned pages. */
  invalidCount: number;
};

/**
 * Independently fills D8-connected tiles, merges their boundary spill graph, and writes the exact
 * zero-epsilon surface in the input affine's row order. A valid cell touching the raster edge or
 * invalid data is an outlet. The host runs both priority queues and holds one tile's cell arrays,
 * the coarse graph and its levels. A WebGPU device optionally publishes the final page values.
 *
 * The tile layout, device and I/O callbacks are construction-time. Input contents may change
 * between runs. Each run reads the input twice and awaits every sink call. A source, GPU publication
 * or sink failure rejects the run. For atomic publication across pages, callers can stage writes
 * and commit them only after a successful run.
 */
export class TerrainPagedDepressionFill {
  readonly id: string;
  readonly grid: GPURasterMetadata;
  readonly tileSize: number;
  private readonly perimeterCount: number;
  private readonly device?: Device;
  private readonly readTile: TerrainPagedDepressionFillProps['readTile'];
  private readonly writeTile: TerrainPagedDepressionFillOutput['writeTile'];
  private running = false;

  constructor(inputProps: TerrainPagedDepressionFillProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'tileSize',
      'device',
      'readTile',
      'output'
    ]);
    this.id = props.id ?? 'terrain-paged-depression-fill';
    validateRequirement(this.id, props.grid != null, 'grid affine must be six finite values');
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
    this.grid = snapshotRasterGrid(grid);
    validateRasterGrid(this.id, this.grid);
    this.tileSize =
      props.tileSize === undefined ? TERRAIN_DEPRESSION_DEFAULT_TILE_SIZE : props.tileSize;
    validateCapacity(this.id, 'tileSize', this.tileSize, 1, TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE);
    this.perimeterCount = getPagedDepressionPerimeterCount(this.grid, this.tileSize);
    validateMaximumCount(
      this.id,
      'sum of tile perimeter cell counts',
      this.perimeterCount,
      TERRAIN_DEPRESSION_MAXIMUM_PERIMETER_COUNT
    );
    validateRequirement(
      this.id,
      props.device === undefined || props.device?.type === 'webgpu',
      'device must be a WebGPU device when supplied'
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
    this.device = props.device;
    this.readTile = props.readTile.bind(inputProps);
    this.writeTile = writeTile.bind(props.output);
  }

  async run(): Promise<TerrainPagedDepressionFillStatus> {
    validateRequirement(this.id, !this.running, 'run must have at most one active invocation');
    this.running = true;
    try {
      const maximumWidth = Math.min(this.tileSize, this.grid.width);
      const maximumHeight = Math.min(this.tileSize, this.grid.height);
      const gpu =
        this.device &&
        createDepressionPageGPU(
          this.device,
          this.id,
          maximumWidth * maximumHeight,
          getDepressionTilePerimeterCount(maximumWidth, maximumHeight)
        );
      let status: TerrainPagedDepressionFillStatus;
      try {
        const {levels, invalidCount} = await this.summarizeTiles();
        for (const planned of getDepressionTiles(this.grid, this.tileSize)) {
          const local = await this.fillTile(planned.tile);
          const spillLevels = new Uint32Array(planned.perimeterCount + 1);
          spillLevels[0] = levels[0];
          spillLevels.set(
            levels.subarray(planned.labelOffset + 1, planned.labelOffset + spillLevels.length),
            1
          );
          const output = gpu
            ? await gpu.finish(local, spillLevels)
            : finishDepressionTileOnCPU(local, spillLevels);
          await this.writeTile(planned.tile, output);
        }
        status = {complete: 1, invalidCount};
      } catch (error) {
        try {
          gpu?.destroy();
        } catch (cleanupError) {
          throw new AggregateError([error, cleanupError], `${this.id} run and GPU cleanup failed`);
        }
        throw error;
      }
      gpu?.destroy();
      return status;
    } finally {
      this.running = false;
    }
  }

  private async summarizeTiles() {
    const graph = new TerrainDepressionSpillGraph(this.id);
    let invalidCount = 0;
    for (const planned of getDepressionTiles(this.grid, this.tileSize)) {
      const local = await this.fillTile(planned.tile);
      invalidCount += local.invalidCount;
      graph.addTile(planned, local);
      graph.addTileSeams(this.grid, planned, local);
    }
    return {levels: graph.solve(this.grid, this.tileSize, this.perimeterCount), invalidCount};
  }

  private async fillTile(tile: TerrainDepressionTile) {
    const input = await this.readTile(tile);
    const elevation = input?.elevation;
    const validity = input?.validity;
    const count = tile.width * tile.height;
    validateRequirement(
      this.id,
      elevation !== undefined &&
        getTypedArrayName(elevation) === 'Float32Array' &&
        elevation.length === count,
      `readTile elevation must be a Float32Array with ${count} cells at (${tile.column}, ${tile.row})`
    );
    validateRequirement(
      this.id,
      validity === undefined ||
        (getTypedArrayName(validity) === 'Uint32Array' && validity.length === count),
      `readTile validity must be a Uint32Array with ${count} cells at (${tile.column}, ${tile.row}) when supplied`
    );
    return fillDepressionTile(this.grid, tile, {elevation, validity});
  }
}
