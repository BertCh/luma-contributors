// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata, GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';

export const MISSING = 0xffffffff;

export type SeamOracleTile = {
  pixelBounds: GPURasterPixelBounds;
  labels: readonly number[];
  classes: readonly number[];
  labelValidity?: readonly number[];
  classValidity?: readonly number[];
  labelNoDataValue?: number;
  classNoDataValue?: number;
};

type Cell = {
  globalIndex: number;
  tileIndex: number;
  localIndex: number;
  region: string;
  category: number;
};

/** Independent flood fill over local region memberships and globally indexed seam neighbors. */
export function reconcileSeamsOnCPU(
  grid: Pick<GPURasterMetadata, 'width' | 'height'>,
  tiles: readonly SeamOracleTile[],
  connectivity: 4 | 8
): {labels: number[]; validity: number[]}[] {
  const results = tiles.map(tile => ({
    labels: new Array<number>(tile.labels.length).fill(MISSING),
    validity: new Array<number>(tile.labels.length).fill(0)
  }));
  const cells = new Map<number, Cell>();
  const localRegions = new Map<string, Cell[]>();
  for (const [tileIndex, tile] of tiles.entries()) {
    const [minimumColumn, minimumRow, maximumColumn] = tile.pixelBounds;
    const width = maximumColumn - minimumColumn;
    for (const [localIndex, label] of tile.labels.entries()) {
      const category = tile.classes[localIndex];
      if (
        label === MISSING ||
        label === tile.labelNoDataValue ||
        category === MISSING ||
        category === tile.classNoDataValue ||
        tile.labelValidity?.[localIndex] === 0 ||
        tile.classValidity?.[localIndex] === 0
      )
        continue;
      const row = minimumRow + Math.floor(localIndex / width);
      const column = minimumColumn + (localIndex % width);
      const globalIndex = row * grid.width + column;
      const region = `${tileIndex}/${label}/${category}`;
      const cell = {globalIndex, tileIndex, localIndex, region, category};
      const members = localRegions.get(region) ?? [];
      members.push(cell);
      localRegions.set(region, members);
      cells.set(globalIndex, cell);
    }
  }

  const visited = new Set<Cell>();
  for (const start of cells.values()) {
    if (visited.has(start)) continue;
    const component = [start];
    const append = (cell: Cell) => {
      if (!visited.has(cell)) {
        visited.add(cell);
        component.push(cell);
      }
    };
    visited.add(start);
    let minimum = start.globalIndex;
    for (let next = 0; next < component.length; next++) {
      const cell = component[next];
      minimum = Math.min(minimum, cell.globalIndex);
      for (const member of localRegions.get(cell.region) ?? []) append(member);
      localRegions.delete(cell.region);
      for (const neighbor of getNeighbors(
        cell.globalIndex,
        grid.width,
        grid.height,
        connectivity
      )) {
        const other = cells.get(neighbor);
        if (other && other.tileIndex !== cell.tileIndex && other.category === cell.category)
          append(other);
      }
    }
    for (const cell of component) {
      results[cell.tileIndex].labels[cell.localIndex] = minimum;
      results[cell.tileIndex].validity[cell.localIndex] = 1;
    }
  }
  return results;
}

/** Monolithic categorical connected components, visiting seeds in increasing cell order. */
export function computeUntiledLabels(
  width: number,
  height: number,
  classes: readonly number[],
  connectivity: 4 | 8
): number[] {
  const labels = new Array<number>(classes.length).fill(MISSING);
  for (const [seed, category] of classes.entries()) {
    if (category === MISSING || labels[seed] !== MISSING) continue;
    const pending = [seed];
    labels[seed] = seed;
    for (let next = 0; next < pending.length; next++) {
      for (const neighbor of getNeighbors(pending[next], width, height, connectivity)) {
        if (labels[neighbor] === MISSING && classes[neighbor] === category) {
          labels[neighbor] = seed;
          pending.push(neighbor);
        }
      }
    }
  }
  return labels;
}

/** Negative row stride and nonzero off-diagonal affine terms exercise lattice row order. */
export function getSeamGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [2, 0.25, 103, -0.5, -3, 51], pixelInterpretation: 'area'};
}

export function sliceSeamTile(
  width: number,
  values: readonly number[],
  bounds: GPURasterPixelBounds
): number[] {
  const [minimumColumn, minimumRow, maximumColumn, maximumRow] = bounds;
  const result: number[] = [];
  for (let row = minimumRow; row < maximumRow; row++) {
    result.push(...values.slice(row * width + minimumColumn, row * width + maximumColumn));
  }
  return result;
}

export function createPartitionedTiles(
  width: number,
  classes: readonly number[],
  bounds: readonly GPURasterPixelBounds[],
  connectivity: 4 | 8
): SeamOracleTile[] {
  return bounds.map(pixelBounds => {
    const localClasses = sliceSeamTile(width, classes, pixelBounds);
    const localLabels = computeUntiledLabels(
      pixelBounds[2] - pixelBounds[0],
      pixelBounds[3] - pixelBounds[1],
      localClasses,
      connectivity
    );
    return {
      pixelBounds,
      classes: localClasses,
      labels: localLabels.map(label => (label === MISSING ? label : 0xf0000000 + label))
    };
  });
}

function getNeighbors(index: number, width: number, height: number, connectivity: 4 | 8): number[] {
  const row = Math.floor(index / width);
  const column = index % width;
  const result: number[] = [];
  for (let rowDelta = -1; rowDelta <= 1; rowDelta++) {
    for (let columnDelta = -1; columnDelta <= 1; columnDelta++) {
      const distance = Math.abs(rowDelta) + Math.abs(columnDelta);
      if (distance === 0 || (distance === 2 && connectivity === 4)) continue;
      const otherRow = row + rowDelta;
      const otherColumn = column + columnDelta;
      if (otherRow >= 0 && otherRow < height && otherColumn >= 0 && otherColumn < width) {
        result.push(otherRow * width + otherColumn);
      }
    }
  }
  return result;
}

export const CORNER_CLASSES = [7, 9, 9, 7];
export const CORNER_TILES = [
  [1, 1, 2, 2],
  [1, 0, 2, 1],
  [0, 1, 1, 2],
  [0, 0, 1, 1]
] as const;

export const RAGGED_CLASSES = [
  5,
  5,
  MISSING,
  9,
  9,
  9,
  MISSING,
  5,
  5,
  5,
  MISSING,
  9,
  5,
  5,
  MISSING,
  5,
  5,
  9,
  MISSING,
  MISSING,
  MISSING,
  5,
  MISSING,
  MISSING,
  8,
  8,
  MISSING,
  5,
  MISSING,
  MISSING
];
export const RAGGED_TILES = [
  [3, 1, 6, 3],
  [0, 3, 4, 5],
  [0, 0, 3, 3],
  [3, 0, 6, 1]
] as const;

export const SHIFTED_CLASSES = [
  MISSING,
  MISSING,
  7,
  MISSING,
  8,
  MISSING,
  MISSING,
  7,
  MISSING,
  MISSING,
  MISSING,
  8,
  MISSING,
  MISSING,
  MISSING,
  6,
  MISSING,
  MISSING,
  MISSING,
  MISSING,
  6,
  MISSING,
  6,
  MISSING,
  MISSING,
  MISSING,
  MISSING,
  MISSING,
  MISSING,
  MISSING
];
export const SHIFTED_TILES = [
  [5, 1, 6, 4],
  [2, 3, 5, 5],
  [0, 1, 2, 4],
  [2, 0, 5, 3]
] as const;
