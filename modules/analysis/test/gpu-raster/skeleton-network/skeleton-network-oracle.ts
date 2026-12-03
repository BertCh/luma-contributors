// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGroundScale,
  type GPURasterCellSizeMode
} from '../../../src/analysis-core/contracts/raster-grid';

export type SkeletonOracleEdge = {start: number; end: number; cells: number[]; length: number};

const DIRECTIONS = [
  [0, -1],
  [1, -1],
  [1, 0],
  [1, 1],
  [0, 1],
  [-1, 1],
  [-1, 0],
  [-1, -1]
] as const;

export function traceSkeletonOnCPU(
  skeleton: readonly number[],
  grid: GPURasterMetadata,
  minimumSpurLength = 0,
  maximumIterations = 8,
  cellSizeMode: GPURasterCellSizeMode = 'uniform'
) {
  const {width, height, affine} = grid;
  const foreground = new Set(skeleton.flatMap((value, cell) => (value ? [cell] : [])));
  const nodeByCell = new Map<number, number>();
  const neighbours = new Map<number, number[]>();
  for (const cell of foreground) {
    const column = cell % width;
    const row = Math.floor(cell / width);
    neighbours.set(
      cell,
      DIRECTIONS.flatMap(([columnStep, rowStep]) => {
        const nextColumn = column + columnStep;
        const nextRow = row + rowStep;
        const nextCell = nextRow * width + nextColumn;
        return nextColumn >= 0 &&
          nextColumn < width &&
          nextRow >= 0 &&
          nextRow < height &&
          foreground.has(nextCell)
          ? [nextCell]
          : [];
      })
    );
  }

  // Flood the junction subgraph, independently of the GPU component implementation.
  for (const [cell, adjacent] of neighbours) {
    if (adjacent.length <= 1) {
      nodeByCell.set(cell, cell);
    } else if (adjacent.length >= 3 && !nodeByCell.has(cell)) {
      const pending = [cell];
      nodeByCell.set(cell, cell);
      for (const junction of pending) {
        for (const nextCell of neighbours.get(junction)!) {
          if (neighbours.get(nextCell)!.length < 3 || nodeByCell.has(nextCell)) continue;
          nodeByCell.set(nextCell, cell);
          pending.push(nextCell);
        }
      }
    }
  }
  // Flood the full skeleton to find components with no node, independently of chain labels.
  const visitedCells = new Set<number>();
  for (const cell of foreground) {
    if (visitedCells.has(cell)) continue;
    const pending = [cell];
    visitedCells.add(cell);
    for (const current of pending) {
      for (const nextCell of neighbours.get(current)!) {
        if (visitedCells.has(nextCell)) continue;
        visitedCells.add(nextCell);
        pending.push(nextCell);
      }
    }
    if (!pending.some(current => nodeByCell.has(current))) nodeByCell.set(cell, cell);
  }

  const getArc = (from: number, to: number) => {
    const column = (to % width) - (from % width);
    const row = Math.floor(to / width) - Math.floor(from / width);
    return (
      from * 8 +
      DIRECTIONS.findIndex(([deltaColumn, deltaRow]) => deltaColumn === column && deltaRow === row)
    );
  };
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  const pixelShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  function centre(cell: number): [number, number] {
    const column = (cell % width) + pixelShift;
    const row = Math.floor(cell / width) + pixelShift;
    return [columnX * column + rowX * row + originX, columnY * column + rowY * row + originY];
  }
  let edges: SkeletonOracleEdge[] = [];
  const visitedLinks = new Set<string>();
  for (const [cell, start] of nodeByCell) {
    for (const nextCell of neighbours.get(cell)!) {
      if (nodeByCell.get(nextCell) === start) continue;
      const firstLink = `${Math.min(cell, nextCell)}/${Math.max(cell, nextCell)}`;
      if (visitedLinks.has(firstLink)) continue;
      let previous = cell;
      let current = nextCell;
      const cells = [cell, nextCell];
      visitedLinks.add(firstLink);
      while (!nodeByCell.has(current)) {
        const onward = neighbours.get(current)!.find(candidate => candidate !== previous)!;
        visitedLinks.add(`${Math.min(current, onward)}/${Math.max(current, onward)}`);
        cells.push(onward);
        previous = current;
        current = onward;
      }
      if (getArc(cell, nextCell) > getArc(current, previous)) cells.reverse();
      let length = 0;
      for (let vertex = 1; vertex < cells.length; vertex++) {
        const [previousX, previousY] = centre(cells[vertex - 1]);
        const [nextX, nextY] = centre(cells[vertex]);
        const [scaleX, scaleY] = getRasterGroundScale(cellSizeMode, (previousY + nextY) / 2);
        length += Math.hypot((nextX - previousX) * scaleX, (nextY - previousY) * scaleY);
      }
      edges.push({
        start: nodeByCell.get(cells[0])!,
        end: nodeByCell.get(cells.at(-1)!)!,
        cells,
        length
      });
    }
  }
  edges.sort(
    (first, second) =>
      getArc(first.cells[0], first.cells[1]) - getArc(second.cells[0], second.cells[1])
  );

  const incidentNodes = new Set(edges.flatMap(edge => [edge.start, edge.end]));
  const isolatedNodes = [...new Set(nodeByCell.values())].filter(node => !incidentNodes.has(node));

  function eligibleEdges() {
    const degrees = new Map<number, number>();
    for (const edge of edges) {
      for (const node of [edge.start, edge.end]) degrees.set(node, (degrees.get(node) ?? 0) + 1);
    }
    return new Set(
      edges.filter(edge => {
        const startDegree = degrees.get(edge.start)!;
        const endDegree = degrees.get(edge.end)!;
        return (
          edge.length < minimumSpurLength &&
          ((startDegree === 1 && endDegree > 1) || (endDegree === 1 && startDegree > 1))
        );
      })
    );
  }
  let iterationCount = 0;
  while (minimumSpurLength > 0 && iterationCount < maximumIterations) {
    const removed = eligibleEdges();
    iterationCount++;
    if (removed.size === 0) break;
    edges = edges.filter(edge => !removed.has(edge));
  }
  const nodes = [
    ...new Set([...isolatedNodes, ...edges.flatMap(edge => [edge.start, edge.end])])
  ].sort((first, second) => first - second);
  return {nodes, edges, centre, iterationCount, converged: eligibleEdges().size === 0};
}

export function makeSkeletonGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'};
}

export function makeSkeletonMask(
  {width, height}: GPURasterMetadata,
  ...lines: (readonly (readonly [number, number])[])[]
): number[] {
  const mask = new Array<number>(width * height).fill(0);
  for (const line of lines) for (const [column, row] of line) mask[row * width + column] = 1;
  return mask;
}

function columns(row: number, first: number, last: number) {
  return Array.from({length: last - first + 1}, (_, index) => [first + index, row] as const);
}

function rows(column: number, first: number, last: number) {
  return Array.from({length: last - first + 1}, (_, index) => [column, first + index] as const);
}

const diamond = [
  [4, 0],
  [5, 1],
  [6, 2],
  [7, 3],
  [8, 4],
  [7, 5],
  [6, 6],
  [5, 7],
  [4, 8],
  [3, 7],
  [2, 6],
  [1, 5],
  [0, 4],
  [1, 3],
  [2, 2],
  [3, 1]
] as const;
const square = makeSkeletonGrid(9, 9);
const asymmetricGrid = makeSkeletonGrid(10, 9);
const cascadeGrid = makeSkeletonGrid(14, 17);
const diagonalGrid: GPURasterMetadata = {
  ...square,
  affine: [2, 0.5, 10, -0.25, -3, 50],
  pixelInterpretation: 'point'
};

export const skeletonFixtures = {
  plus: {grid: square, mask: makeSkeletonMask(square, columns(4, 0, 8), rows(4, 0, 8))},
  tee: {grid: square, mask: makeSkeletonMask(square, columns(3, 0, 8), rows(4, 4, 8))},
  ring: {grid: square, mask: makeSkeletonMask(square, diamond)},
  parallelBranches: {
    grid: square,
    mask: makeSkeletonMask(square, diamond, rows(4, 1, 7)),
    // The vertical branch gives each diamond tip three consecutive neighbours.
    // Both tips meet the first Zhang–Suen deletion test, and the remaining mask is stable.
    expectedSkeleton: makeSkeletonMask(
      square,
      diamond.filter(([, row]) => row > 0 && row < 8),
      rows(4, 1, 7)
    )
  },
  parallel: {grid: square, mask: makeSkeletonMask(square, columns(1, 1, 7), columns(4, 1, 7))},
  spurs: {
    grid: asymmetricGrid,
    mask: makeSkeletonMask(asymmetricGrid, columns(3, 1, 9), rows(4, 4, 5))
  },
  cascade: {
    grid: cascadeGrid,
    mask: makeSkeletonMask(cascadeGrid, columns(8, 3, 10), rows(3, 6, 10), rows(10, 0, 16))
  },
  diagonal: {
    grid: diagonalGrid,
    mask: makeSkeletonMask(diagonalGrid, [
      [1, 1],
      [2, 2],
      [3, 3],
      [4, 4]
    ])
  }
};
