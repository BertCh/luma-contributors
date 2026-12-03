// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_RASTER_D8_DIRECTIONS} from '../../raster-analysis/cost-distance/raster-grid-utils';
import {
  INVALID_SPILL_KEY,
  OUTLET_SPILL_KEY,
  getDepressionTilePerimeterCount,
  type LocalDepressionFill,
  type TerrainDepressionTile
} from './terrain-depression-page';
import {TerrainDepressionQueue} from './terrain-depression-queue';

/** Bound host memory occupied by the sparse seam map and the indexed coarse queue. */
export const TERRAIN_DEPRESSION_MAXIMUM_PERIMETER_COUNT = 1_048_576;
/** Bound the host adjacency maps independently of the number of perimeter positions. */
export const TERRAIN_DEPRESSION_MAXIMUM_SPILL_EDGE_COUNT = 2_097_152;

type PlannedDepressionTile = {
  tile: TerrainDepressionTile;
  labelOffset: number;
  perimeterCount: number;
};

export function getPagedDepressionPerimeterCount(
  grid: GPURasterMetadata,
  tileSize: number
): number {
  const getInteriorExtent = (extent: number) =>
    Math.floor(extent / tileSize) * Math.max(tileSize - 2, 0) +
    Math.max((extent % tileSize) - 2, 0);
  return grid.width * grid.height - getInteriorExtent(grid.width) * getInteriorExtent(grid.height);
}

export function* getDepressionTiles(
  grid: GPURasterMetadata,
  tileSize: number
): IterableIterator<PlannedDepressionTile> {
  let labelOffset = 0;
  for (let row = 0; row < grid.height; row += tileSize) {
    const height = Math.min(tileSize, grid.height - row);
    for (let column = 0; column < grid.width; column += tileSize) {
      const width = Math.min(tileSize, grid.width - column);
      const perimeterCount = getDepressionTilePerimeterCount(width, height);
      yield {tile: Object.freeze({column, row, width, height}), labelOffset, perimeterCount};
      labelOffset += perimeterCount;
    }
  }
}

/** Yields the packed local indices of a tile's perimeter in raster row order. @internal */
export function* getTerrainTilePerimeterCells({
  width,
  height
}: Pick<TerrainDepressionTile, 'width' | 'height'>): IterableIterator<number> {
  for (let row = 0; row < height; row++) {
    const columnStep = row === 0 || row === height - 1 ? 1 : Math.max(1, width - 1);
    for (let column = 0; column < width; column += columnStep) {
      yield row * width + column;
    }
  }
}

function getSpillVertex(labelOffset: number, label: number): number {
  return label === 0 ? 0 : labelOffset + label;
}

type SeamCell = {vertex: number; key: number};
const FORWARD_DIRECTIONS = GPU_RASTER_D8_DIRECTIONS.slice(0, 4);

/**
 * Barnes (2016) spill graph. For an edge joining two cells, max of their local fill keys is a
 * level at which both cells and the paths back to their labels are accessible. Retain the least
 * such saddle for each label pair. Every raster path to an outlet crosses these same edges,
 * and local fill never exceeds the highest elevation on that path, so the coarse solution is
 * exact. The final level is max of the path to the local label and the coarse level at that label.
 *
 * Only perimeter positions can have private labels. True outlets share vertex zero because
 * their original heights are already included in the local paths and edge weights.
 */
export class TerrainDepressionSpillGraph {
  private readonly adjacency = new Map<number, Map<number, number>>();
  private readonly seams = new Map<number, SeamCell>();
  private edgeCount = 0;
  private artificialOutletCount = 0;

  constructor(private readonly id: string) {}

  addTile(planned: PlannedDepressionTile, local: LocalDepressionFill): void {
    const {tile, labelOffset} = planned;
    const {width, height} = tile;
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const cell = row * width + column;
        const label = local.labels[cell];
        if (label === INVALID_SPILL_KEY) continue;
        const vertex = getSpillVertex(labelOffset, label);
        for (const {columnOffset, rowOffset} of FORWARD_DIRECTIONS) {
          const neighborColumn = column + columnOffset;
          const neighborRow = row + rowOffset;
          if (neighborColumn < 0 || neighborColumn >= width || neighborRow >= height) continue;
          const neighbor = neighborRow * width + neighborColumn;
          const neighborLabel = local.labels[neighbor];
          if (neighborLabel === INVALID_SPILL_KEY || neighborLabel === label) continue;
          this.addEdge(
            vertex,
            getSpillVertex(labelOffset, neighborLabel),
            Math.max(local.keys[cell], local.keys[neighbor])
          );
        }
      }
    }
  }

  addTileSeams(
    grid: GPURasterMetadata,
    planned: PlannedDepressionTile,
    local: LocalDepressionFill
  ): void {
    const {tile, labelOffset} = planned;
    for (const cell of getTerrainTilePerimeterCells(tile)) {
      const label = local.labels[cell];
      if (label === INVALID_SPILL_KEY) continue;
      if (label !== 0) this.artificialOutletCount++;
      const row = Math.floor(cell / tile.width);
      const column = cell % tile.width;
      this.seams.set((tile.row + row) * grid.width + tile.column + column, {
        vertex: getSpillVertex(labelOffset, label),
        key: local.keys[cell]
      });
    }
  }

  solve(grid: GPURasterMetadata, tileSize: number, perimeterCount: number): Uint32Array {
    for (const [cell, endpoint] of this.seams) {
      const column = cell % grid.width;
      const row = Math.floor(cell / grid.width);
      const tileColumn = Math.floor(column / tileSize);
      const tileRow = Math.floor(row / tileSize);
      for (const {columnOffset, rowOffset} of GPU_RASTER_D8_DIRECTIONS) {
        const neighborColumn = column + columnOffset;
        const neighborRow = row + rowOffset;
        if (
          neighborColumn < 0 ||
          neighborColumn >= grid.width ||
          neighborRow < 0 ||
          neighborRow >= grid.height ||
          (Math.floor(neighborColumn / tileSize) === tileColumn &&
            Math.floor(neighborRow / tileSize) === tileRow)
        ) {
          continue;
        }
        const neighbor = neighborRow * grid.width + neighborColumn;
        const other = this.seams.get(neighbor);
        // Across a seam both endpoints must lie on their own tile perimeters. A missing
        // endpoint therefore means no-data, including at a diagonal four-tile corner.
        if (!other) {
          this.addEdge(endpoint.vertex, 0, endpoint.key);
        } else if (cell < neighbor) {
          this.addEdge(endpoint.vertex, other.vertex, Math.max(endpoint.key, other.key));
        }
      }
    }

    // A minimax Dijkstra walk replaces path addition with max. Extending a path cannot
    // lower its key, so each reachable vertex is settled once.
    const levels = new Uint32Array(perimeterCount + 1).fill(INVALID_SPILL_KEY);
    const queue = new TerrainDepressionQueue(levels);
    levels[0] = OUTLET_SPILL_KEY;
    queue.pushOrDecrease(0);
    let settledCount = 0;
    while (!queue.empty) {
      const vertex = queue.pop();
      settledCount++;
      const edges = this.adjacency.get(vertex);
      if (!edges) continue;
      for (const [neighbor, weight] of edges) {
        const candidate = Math.max(levels[vertex], weight);
        if (candidate >= levels[neighbor]) continue;
        levels[neighbor] = candidate;
        queue.pushOrDecrease(neighbor);
      }
    }
    validateRequirement(
      this.id,
      settledCount === this.artificialOutletCount + 1,
      'every valid tile perimeter cell must reach an outlet'
    );
    return levels;
  }

  private addEdge(first: number, second: number, weight: number): void {
    if (first === second) return;
    const firstEdges = this.adjacency.get(first) ?? new Map<number, number>();
    const previous = firstEdges.get(second);
    if (previous === undefined) {
      validateMaximumCount(
        this.id,
        'unique spill edge count',
        ++this.edgeCount,
        TERRAIN_DEPRESSION_MAXIMUM_SPILL_EDGE_COUNT
      );
    } else if (previous <= weight) {
      return;
    }
    const secondEdges = this.adjacency.get(second) ?? new Map<number, number>();
    firstEdges.set(second, weight);
    secondEdges.set(first, weight);
    this.adjacency.set(first, firstEdges);
    this.adjacency.set(second, secondEdges);
  }
}
