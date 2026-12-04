// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata, GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import {extractRoadsOnCPU, roadThresholds} from './road-extraction-oracle';

type Cell = readonly [number, number];
type Layer = {grade: number; cells: readonly Cell[]};
type Terminal = {grade: number; cell: Cell};

export const stitchingGrid: GPURasterMetadata = {
  width: 12,
  height: 11,
  affine: [2, 0.5, 10, -0.25, -3, 50],
  pixelInterpretation: 'area'
};
export const unitStitchingGrid: GPURasterMetadata = {
  ...stitchingGrid,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'point'
};
export const fullBounds: GPURasterPixelBounds = [0, 0, 12, 11];
export const leftBounds: GPURasterPixelBounds = [0, 0, 6, 11];
export const rightBounds: GPURasterPixelBounds = [6, 0, 12, 11];
export const topBounds: GPURasterPixelBounds = [0, 0, 12, 5];
export const bottomBounds: GPURasterPixelBounds = [0, 5, 12, 11];
export const stitchingBudgets = {
  closingRadius: 0,
  maximumHysteresisIterations: 2,
  maximumThinningIterations: 3,
  maximumIterations: 1
};
export const stitchingTileCapacity = {nodeCapacity: 6, edgeCapacity: 6, vertexCapacity: 32};

const horizontalStep = Math.hypot(2, -0.25);
const verticalStep = Math.hypot(0.5, -3);
const risingStep = Math.hypot(1.5, 2.75);
const fallingStep = Math.hypot(2.5, -3.25);

export const roadSeamScenes = [
  'crossing',
  'junction',
  'interior-t-junction',
  'elbow',
  'overpass',
  'coincident-grades'
] as const;

export function makeRoadSeamScene(kind: (typeof roadSeamScenes)[number]) {
  const horizontal = {
    grade: 0,
    cells: Array.from({length: 10}, (_, index): Cell => [index + 1, 5])
  };
  const vertical = {grade: 7, cells: Array.from({length: 9}, (_, index): Cell => [6, index + 1])};
  const junction: Layer = {
    grade: 0,
    cells: [
      [1, 5],
      [2, 5],
      [3, 5],
      [4, 5],
      [5, 5],
      [6, 4],
      [7, 3],
      [8, 2],
      [6, 6],
      [7, 7],
      [8, 8]
    ]
  };
  const horizontalTerminals: Terminal[] = [
    {grade: 0, cell: [1, 5]},
    {grade: 0, cell: [10, 5]}
  ];
  const coincident = [
    {grade: 0, cells: horizontal.cells.slice(0, 9)},
    {grade: 7, cells: horizontal.cells.slice(1)}
  ];
  const tee: Layer = {
    grade: 0,
    cells: [
      ...Array.from({length: 9}, (_, index): Cell => [5, index + 1]),
      ...Array.from({length: 5}, (_, index): Cell => [index + 6, 5])
    ]
  };
  const elbow: Layer = {
    grade: 0,
    cells: [
      ...Array.from({length: 5}, (_, index): Cell => [index + 1, 4]),
      ...Array.from({length: 5}, (_, index): Cell => [6, index + 4])
    ]
  };
  const sceneLayers = {
    crossing: [horizontal],
    junction: [junction],
    'interior-t-junction': [tee],
    elbow: [elbow],
    overpass: [horizontal, vertical],
    'coincident-grades': coincident
  };
  const layers = sceneLayers[kind];
  const tileBounds =
    kind === 'overpass'
      ? [
          [leftBounds, rightBounds],
          [topBounds, bottomBounds]
        ]
      : layers.map(() => [leftBounds, rightBounds]);
  const tiles = layers.flatMap((layer, index) =>
    tileBounds[index].map(bounds => ({layer, bounds}))
  );
  switch (kind) {
    case 'junction': {
      const west = 4 * horizontalStep;
      const north = 3 * risingStep;
      const south = 3 * fallingStep;
      return {
        grid: stitchingGrid,
        layers,
        tiles,
        terminals: [
          {grade: 0, cell: [1, 5]},
          {grade: 0, cell: [5, 5]},
          {grade: 0, cell: [8, 2]},
          {grade: 0, cell: [8, 8]}
        ] satisfies Terminal[],
        distances: [
          [0, west, west + north, west + south],
          [west, 0, north, south],
          [west + north, north, 0, north + south],
          [west + south, south, north + south, 0]
        ],
        directedCount: 6
      };
    }
    case 'interior-t-junction':
      return {
        grid: unitStitchingGrid,
        layers,
        tiles,
        terminals: [
          {grade: 0, cell: [5, 1]},
          {grade: 0, cell: [5, 9]},
          {grade: 0, cell: [10, 5]}
        ] satisfies Terminal[],
        distances: [
          [0, 6, 7],
          [6, 0, 7],
          [7, 7, 0]
        ],
        directedCount: 6
      };
    case 'elbow':
      return {
        grid: unitStitchingGrid,
        layers,
        tiles,
        terminals: [
          {grade: 0, cell: [1, 4]},
          {grade: 0, cell: [6, 8]}
        ] satisfies Terminal[],
        distances: [
          [0, 7],
          [7, 0]
        ],
        // Two branches and the self-edge through the outside degree-two corner cell.
        directedCount: 5
      };
    case 'overpass':
      return {
        grid: stitchingGrid,
        layers,
        tiles,
        terminals: [
          ...horizontalTerminals,
          {grade: 7, cell: [6, 1]},
          {grade: 7, cell: [6, 9]}
        ] satisfies Terminal[],
        distances: [
          [0, 9 * horizontalStep, Infinity, Infinity],
          [9 * horizontalStep, 0, Infinity, Infinity],
          [Infinity, Infinity, 0, 8 * verticalStep],
          [Infinity, Infinity, 8 * verticalStep, 0]
        ],
        directedCount: 4
      };
    case 'coincident-grades':
      return {
        grid: unitStitchingGrid,
        layers,
        tiles,
        terminals: [
          {grade: 0, cell: [1, 5]},
          {grade: 0, cell: [9, 5]},
          {grade: 7, cell: [2, 5]},
          {grade: 7, cell: [10, 5]}
        ] satisfies Terminal[],
        distances: [
          [0, 8, Infinity, Infinity],
          [8, 0, Infinity, Infinity],
          [Infinity, Infinity, 0, 8],
          [Infinity, Infinity, 8, 0]
        ],
        directedCount: 4
      };
    default:
      return {
        grid: stitchingGrid,
        layers,
        tiles,
        terminals: horizontalTerminals,
        distances: [
          [0, 9 * horizontalStep],
          [9 * horizontalStep, 0]
        ],
        directedCount: 2
      };
  }
}

export function getRoadSeamCellCentre([column, row]: Cell, grid = stitchingGrid): Cell {
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  return [
    originX + columnX * (column + shift) + rowX * (row + shift),
    originY + columnY * (column + shift) + rowY * (row + shift)
  ];
}

export function makeRoadSeamMask(
  [minimumColumn, minimumRow, maximumColumn, maximumRow]: GPURasterPixelBounds,
  cells: readonly Cell[],
  globalGrid = stitchingGrid
) {
  const [columnX, rowX, originX, columnY, rowY, originY] = globalGrid.affine;
  const grid: GPURasterMetadata = {
    ...globalGrid,
    width: maximumColumn - minimumColumn,
    height: maximumRow - minimumRow,
    affine: [
      columnX,
      rowX,
      originX + columnX * minimumColumn + rowX * minimumRow,
      columnY,
      rowY,
      originY + columnY * minimumColumn + rowY * minimumRow
    ]
  };
  const probabilities = new Float32Array(grid.width * grid.height);
  for (const [column, row] of cells) {
    if (
      column >= minimumColumn &&
      column < maximumColumn &&
      row >= minimumRow &&
      row < maximumRow
    ) {
      probabilities[(row - minimumRow) * grid.width + column - minimumColumn] = 1;
    }
  }
  return {grid, probabilities};
}

export type RoadSeamCSR = {
  offsets: readonly number[];
  neighbors: readonly number[];
  weights: readonly number[];
  nodes: readonly number[];
  nodeCount: number;
};

export function findRoadSeamNode(network: RoadSeamCSR, cell: Cell, grid = stitchingGrid): number {
  const [x, y] = getRoadSeamCellCentre(cell, grid);
  for (let node = 0; node < network.nodeCount; node++) {
    if (network.nodes[2 * node] === x && network.nodes[2 * node + 1] === y) return node;
  }
  throw new Error(`Missing road node at [${cell.join(', ')}]`);
}

/** Floyd–Warshall over directed edges, independent of seam enumeration and GPU CSR generation. */
export function getDirectedRoadDistances({offsets, neighbors, weights, nodeCount}: RoadSeamCSR) {
  const costs = Array.from({length: nodeCount}, (_, row) =>
    Array.from({length: nodeCount}, (_, column) => (row === column ? 0 : Infinity))
  );
  for (let row = 0; row < nodeCount; row++) {
    for (let index = offsets[row]; index < offsets[row + 1]; index++) {
      const column = neighbors[index];
      costs[row][column] = Math.min(costs[row][column], weights[index]);
    }
  }
  for (let middle = 0; middle < nodeCount; middle++) {
    for (let row = 0; row < nodeCount; row++) {
      for (let column = 0; column < nodeCount; column++) {
        costs[row][column] = Math.min(
          costs[row][column],
          costs[row][middle] + costs[middle][column]
        );
      }
    }
  }
  return costs;
}

/** A separate monolithic mask for each physical grade preserves both roads at a shared cell. */
export function traceMonolithicRoadsOnCPU(
  layers: readonly Layer[],
  terminals: readonly Terminal[],
  globalGrid = stitchingGrid
) {
  const networks = layers.map(({grade, cells}) => {
    const {grid, probabilities} = makeRoadSeamMask(fullBounds, cells, globalGrid);
    const network = extractRoadsOnCPU({
      grid,
      probabilities,
      validity: new Uint32Array(probabilities.length).fill(1),
      ...roadThresholds,
      ...stitchingBudgets,
      nodeCapacity: 16,
      edgeCapacity: 16,
      vertexCapacity: 64,
      minimumSpurLength: 0
    });
    if (!network.complete) throw new Error('Incomplete monolithic CPU road extraction');
    return {grade, network, costs: getDirectedRoadDistances(network)};
  });
  const endpoints = terminals.map(({grade, cell}) => {
    const layer = networks.find(network => network.grade === grade);
    if (!layer) throw new Error(`Missing monolithic grade ${grade}`);
    return {layer, node: findRoadSeamNode(layer.network, cell, globalGrid)};
  });
  return endpoints.map(first =>
    endpoints.map(second =>
      first.layer === second.layer ? first.layer.costs[first.node][second.node] : Infinity
    )
  );
}
