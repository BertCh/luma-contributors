// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_RASTER_D8_DIRECTIONS} from '../../../raster-analysis/cost-distance/raster-grid-utils';
import type {TerrainDepressionTile} from '../../paged-depression-fill/terrain-depression-page';
import {getDepressionTiles} from '../../paged-depression-fill/terrain-depression-spill-graph';
import {TERRAIN_BRANCHING_PAGE_STATE} from '../gpu-terrain-branching-flow';

function forEachBoundaryCell(
  tile: TerrainDepressionTile,
  visit: (column: number, row: number) => void
): void {
  for (let row = 0; row < tile.height; row++) {
    const columnStep = row === 0 || row === tile.height - 1 ? 1 : Math.max(1, tile.width - 1);
    for (let column = 0; column < tile.width; column += columnStep) visit(column, row);
  }
}

/** Each perimeter slot stores one donor's routing and its value in two consecutive sweeps. */
export class TerrainBranchingBoundary {
  private readonly fractions: Float32Array;
  private readonly crossesSeam: Uint8Array;
  private readonly fullTileRowPerimeterCount: number;
  private previous: Float32Array;
  private current: Float32Array;

  constructor(
    private readonly grid: GPURasterMetadata,
    private readonly tileSize: number,
    perimeterCount: number
  ) {
    this.fractions = new Float32Array(perimeterCount * 8);
    this.crossesSeam = new Uint8Array(perimeterCount);
    this.previous = new Float32Array(perimeterCount).fill(NaN);
    this.current = new Float32Array(perimeterCount).fill(NaN);
    const interiorWidth =
      Math.floor(grid.width / tileSize) * Math.max(tileSize - 2, 0) +
      Math.max((grid.width % tileSize) - 2, 0);
    this.fullTileRowPerimeterCount =
      grid.width * tileSize - interiorWidth * Math.max(tileSize - 2, 0);
  }

  recordRouting(tile: TerrainDepressionTile, fractions: Float32Array): void {
    forEachBoundaryCell(tile, (column, row) => {
      const slot = this.getSlot(tile.column + column, tile.row + row);
      const offset = (row * tile.width + column) * 8;
      this.fractions.set(fractions.subarray(offset, offset + 8), slot * 8);
      for (const [direction, {columnOffset, rowOffset}] of GPU_RASTER_D8_DIRECTIONS.entries()) {
        if (
          fractions[offset + direction] > 0 &&
          this.getCrossingSlot(tile, column + columnOffset, row + rowOffset) !== undefined
        ) {
          this.crossesSeam[slot] = 1;
        }
      }
    });
  }

  packHalo(
    tile: TerrainDepressionTile,
    paddedWidth: number,
    fractions: Float32Array,
    state: Uint32Array,
    stateValues: Float32Array
  ): void {
    for (let row = -1; row <= tile.height; row++) {
      const columnStep = row === -1 || row === tile.height ? 1 : tile.width + 1;
      for (let column = -1; column <= tile.width; column += columnStep) {
        const globalColumn = tile.column + column;
        const globalRow = tile.row + row;
        if (!this.contains(globalColumn, globalRow)) continue;
        const slot = this.getSlot(globalColumn, globalRow);
        const paddedCell = (row + 1) * paddedWidth + column + 1;
        fractions.set(this.fractions.subarray(slot * 8, slot * 8 + 8), paddedCell * 8);
        const value = this.previous[slot];
        if (Number.isNaN(value)) {
          state[paddedCell] = TERRAIN_BRANCHING_PAGE_STATE.unavailable;
        } else {
          stateValues[paddedCell] = value;
        }
      }
    }
  }

  recordValues(tile: TerrainDepressionTile, values: Float32Array): boolean {
    let changed = false;
    forEachBoundaryCell(tile, (column, row) => {
      const slot = this.getSlot(tile.column + column, tile.row + row);
      const value = values[row * tile.width + column];
      this.current[slot] = value;
      if (this.crossesSeam[slot] && Number.isNaN(this.previous[slot]) && !Number.isNaN(value)) {
        changed = true;
      }
    });
    return changed;
  }

  advance(): void {
    [this.previous, this.current] = [this.current, this.previous];
  }

  measureFlux(): {boundaryFlux: number; pendingBoundaryFlux: number} {
    let boundaryFlux = 0;
    let pendingBoundaryFlux = 0;
    for (const {tile} of getDepressionTiles(this.grid, this.tileSize)) {
      forEachBoundaryCell(tile, (column, row) => {
        const slot = this.getSlot(tile.column + column, tile.row + row);
        const value = this.current[slot];
        if (!this.crossesSeam[slot] || Number.isNaN(value)) return;
        for (const [direction, {columnOffset, rowOffset}] of GPU_RASTER_D8_DIRECTIONS.entries()) {
          const fraction = this.fractions[slot * 8 + direction];
          if (!(fraction > 0)) continue;
          const receiver = this.getCrossingSlot(tile, column + columnOffset, row + rowOffset);
          if (receiver === undefined) continue;
          // Use float64 for the account of the float32 donor and fraction, including tiny edges.
          const flux = value * fraction;
          if (Number.isNaN(this.current[receiver])) pendingBoundaryFlux += flux;
          else boundaryFlux += flux;
        }
      });
    }
    return {boundaryFlux, pendingBoundaryFlux};
  }

  private contains(column: number, row: number): boolean {
    return column >= 0 && column < this.grid.width && row >= 0 && row < this.grid.height;
  }

  private getCrossingSlot(
    tile: TerrainDepressionTile,
    column: number,
    row: number
  ): number | undefined {
    if (column >= 0 && column < tile.width && row >= 0 && row < tile.height) return undefined;
    const globalColumn = tile.column + column;
    const globalRow = tile.row + row;
    return this.contains(globalColumn, globalRow)
      ? this.getSlot(globalColumn, globalRow)
      : undefined;
  }

  /** Count the complete tile rows, complete tiles in this row, then preceding boundary cells. */
  private getSlot(column: number, row: number): number {
    const tileColumn = Math.floor(column / this.tileSize);
    const tileRow = Math.floor(row / this.tileSize);
    const localColumn = column - tileColumn * this.tileSize;
    const localRow = row - tileRow * this.tileSize;
    const width = Math.min(this.tileSize, this.grid.width - tileColumn * this.tileSize);
    const height = Math.min(this.tileSize, this.grid.height - tileRow * this.tileSize);
    const fullTilePerimeterCount =
      this.tileSize * height - Math.max(this.tileSize - 2, 0) * Math.max(height - 2, 0);
    const offset = tileRow * this.fullTileRowPerimeterCount + tileColumn * fullTilePerimeterCount;
    if (width <= 2 || localRow === 0) return offset + localRow * width + localColumn;
    if (localRow === height - 1) return offset + width + (localRow - 1) * 2 + localColumn;
    return offset + width + (localRow - 1) * 2 + Number(localColumn !== 0);
  }
}
