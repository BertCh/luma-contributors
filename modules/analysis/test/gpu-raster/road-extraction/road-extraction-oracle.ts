// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {traceSkeletonOnCPU} from '../skeleton-network/skeleton-network-oracle';

export const roadGrid: GPURasterMetadata = {
  width: 15,
  height: 13,
  affine: [2, 0.5, 10, -0.25, -3, 50],
  pixelInterpretation: 'area'
};

export const ROAD_TEST_NODATA = 0.875;
export const MISSING_NODE = 0xffffffff;
export const roadThresholds = {lowThreshold: 0.5, highThreshold: 0.75};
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

export function roadCell(column: number, row: number) {
  return row * roadGrid.width + column;
}

export function makeRoadScene(
  kind: 'gap' | 'masked-gap' | 'junction' | 'loop' | 'corridor' | 'solid' | 'diagonal'
) {
  const grid = kind === 'diagonal' ? {...roadGrid, width: 2, height: 2} : roadGrid;
  const probabilities = new Float32Array(grid.width * grid.height);
  const validity = new Uint32Array(probabilities.length).fill(1);
  if (kind === 'gap' || kind === 'masked-gap') {
    for (let column = 2; column <= 11; column++) probabilities[roadCell(column, 5)] = 0.5;
    probabilities[roadCell(7, 5)] = 0;
    probabilities[roadCell(2, 5)] = 0.75;
    probabilities[roadCell(11, 5)] = 0.75;
    probabilities[roadCell(2, 10)] = 0.5;
    probabilities[roadCell(3, 10)] = ROAD_TEST_NODATA;
    probabilities[roadCell(4, 10)] = 1.25;
    probabilities[roadCell(5, 10)] = 0.75;
    validity[roadCell(5, 10)] = 0;
    probabilities[roadCell(6, 10)] = NaN;
    if (kind === 'masked-gap') validity[roadCell(7, 5)] = 0;
  } else if (kind === 'junction') {
    for (let column = 2; column <= 12; column++) probabilities[roadCell(column, 6)] = 1;
    probabilities[roadCell(7, 7)] = 1;
    probabilities[roadCell(7, 8)] = 1;
  } else if (kind === 'loop') {
    for (const [column, row] of [
      [7, 3],
      [8, 4],
      [9, 5],
      [8, 6],
      [7, 7],
      [6, 6],
      [5, 5],
      [6, 4]
    ]) {
      probabilities[roadCell(column, row)] = 1;
    }
  } else if (kind === 'solid') {
    for (let row = 2; row <= 10; row++) {
      for (let column = 3; column <= 11; column++) probabilities[roadCell(column, row)] = 1;
    }
  } else if (kind === 'diagonal') {
    probabilities[0] = 0.75;
    probabilities[3] = 0.5;
  } else {
    probabilities[roadCell(2, 5)] = 1;
    for (let column = 3; column <= 10; column++) probabilities[roadCell(column, 5)] = 0.5;
  }
  return {grid, probabilities, validity};
}

type RoadOracleOptions = {
  grid: GPURasterMetadata;
  probabilities: Float32Array;
  validity: Uint32Array;
  lowThreshold: number;
  highThreshold: number;
  closingRadius: number;
  maximumHysteresisIterations: number;
  maximumThinningIterations: number;
  maximumIterations: number;
  minimumSpurLength: number;
  nodeCapacity: number;
  edgeCapacity: number;
  vertexCapacity: number;
};

/** CPU breadth-first hysteresis, direct morphology and graph walks on fixed test scenes. */
export function extractRoadsOnCPU({
  grid,
  probabilities,
  validity,
  lowThreshold,
  highThreshold,
  closingRadius,
  maximumHysteresisIterations,
  maximumThinningIterations,
  maximumIterations,
  minimumSpurLength,
  nodeCapacity,
  edgeCapacity,
  vertexCapacity
}: RoadOracleOptions) {
  const {width, height} = grid;
  const thresholdComplete =
    0 <= lowThreshold && lowThreshold <= highThreshold && highThreshold <= 1;
  const cellIsValid = Array.from(
    probabilities,
    (value, index) =>
      validity[index] !== 0 && value !== ROAD_TEST_NODATA && 0 <= value && value <= 1
  );
  const queue: number[] = [];
  const distance = new Map<number, number>();
  function push(cell: number, depth: number) {
    distance.set(cell, depth);
    queue.push(cell);
  }
  if (thresholdComplete) {
    for (let cell = 0; cell < probabilities.length; cell++) {
      if (cellIsValid[cell] && probabilities[cell] >= highThreshold) push(cell, 0);
    }
  }
  for (const cell of queue) {
    const column = cell % width;
    const row = Math.floor(cell / width);
    for (const [columnStep, rowStep] of DIRECTIONS) {
      const nextColumn = column + columnStep;
      const nextRow = row + rowStep;
      if (nextColumn < 0 || nextColumn >= width || nextRow < 0 || nextRow >= height) continue;
      const nextCell = nextRow * width + nextColumn;
      if (
        cellIsValid[nextCell] &&
        probabilities[nextCell] >= lowThreshold &&
        !distance.has(nextCell)
      ) {
        push(nextCell, distance.get(cell)! + 1);
      }
    }
  }
  const hysteresis = Array.from(probabilities, (_, cell) =>
    Number((distance.get(cell) ?? Infinity) <= maximumHysteresisIterations)
  );
  const footprint = Array.from(
    {length: 2 * closingRadius + 1},
    (_, offset) => offset - closingRadius
  );
  function neighbours(cell: number) {
    const column = cell % width;
    const row = Math.floor(cell / width);
    return footprint
      .flatMap(rowOffset =>
        footprint.map(columnOffset => {
          const nextColumn = Math.min(width - 1, Math.max(0, column + columnOffset));
          const nextRow = Math.min(height - 1, Math.max(0, row + rowOffset));
          return nextRow * width + nextColumn;
        })
      )
      .filter(next => cellIsValid[next]);
  }
  const dilated = hysteresis.map(
    (_, cell) => cellIsValid[cell] && neighbours(cell).some(next => hysteresis[next] === 1)
  );
  const closed = hysteresis.map((_, cell) =>
    Number(cellIsValid[cell] && neighbours(cell).every(next => dilated[next]))
  );
  const thinning = thinRoadMask(closed, width, height, maximumThinningIterations);
  const skeleton = traceSkeletonOnCPU(thinning.cells, grid, minimumSpurLength, maximumIterations);
  const skeletonConverged = thinning.converged && skeleton.converged;
  const nodes = skeleton.nodes.slice(0, nodeCapacity);
  const rows = Array.from({length: nodeCapacity}, (): {column: number; length: number}[] => []);
  const endpoints: number[] = [];
  const vertices: number[] = [];
  const lineOffsets = [0];
  const nodingVertices: number[] = [];
  const nodingOffsets = [0];
  for (const edge of skeleton.edges) {
    const start = nodes.indexOf(edge.start);
    const end = nodes.indexOf(edge.end);
    if (
      start < 0 ||
      end < 0 ||
      lineOffsets.length > edgeCapacity ||
      vertices.length / 2 + edge.cells.length > vertexCapacity
    )
      break;
    endpoints.push(start, end);
    vertices.push(...edge.cells.flatMap(skeleton.centre));
    lineOffsets.push(vertices.length / 2);
    if (edge.cells[0] !== edge.start) nodingVertices.push(...skeleton.centre(edge.start));
    nodingVertices.push(...edge.cells.flatMap(skeleton.centre));
    if (edge.cells.at(-1) !== edge.end) nodingVertices.push(...skeleton.centre(edge.end));
    nodingOffsets.push(nodingVertices.length / 2);
    rows[start].push({column: end, length: edge.length});
    if (end !== start) rows[end].push({column: start, length: edge.length});
  }
  const edgeCount = endpoints.length / 2;
  const vertexCount = vertices.length / 2;
  const offsets = [0];
  for (const row of rows) offsets.push(offsets.at(-1)! + row.length);
  const count = offsets.at(-1)!;
  const entries = rows.flat();
  const neighbors = entries.map(entry => entry.column);
  const weights = entries.map(entry => entry.length);
  lineOffsets.push(...new Array(edgeCapacity - edgeCount).fill(vertexCount));
  nodingOffsets.push(...new Array(edgeCapacity - edgeCount).fill(nodingVertices.length / 2));
  neighbors.push(...new Array(2 * edgeCapacity - count).fill(MISSING_NODE));
  weights.push(...new Array(2 * edgeCapacity - count).fill(NaN));
  const converged = [...distance.values()].every(depth => depth <= maximumHysteresisIterations);
  const overflow = nodes.length !== skeleton.nodes.length || edgeCount !== skeleton.edges.length;
  return {
    thresholdComplete,
    converged,
    skeletonConverged,
    thinning,
    overflow,
    complete: thresholdComplete && converged && skeletonConverged && !overflow,
    hysteresis,
    closed,
    offsets,
    neighbors,
    weights,
    count,
    nodes: nodes.flatMap(skeleton.centre),
    nodeCount: nodes.length,
    edgeCount,
    requiredEdgeCount: skeleton.edges.length,
    endpoints,
    lineOffsets,
    nodingOffsets,
    nodingVertices,
    vertices,
    vertexCount
  };
}

function thinRoadMask(
  mask: number[],
  width: number,
  height: number,
  maximumThinningIterations: number
) {
  const cells = mask.slice();
  const phases = [
    [
      [0, 2, 4],
      [2, 4, 6]
    ],
    [
      [0, 2, 6],
      [0, 4, 6]
    ]
  ];
  function findDeletions(triplets: number[][]) {
    const deletions: number[] = [];
    for (let cell = 0; cell < cells.length; cell++) {
      if (!cells[cell]) continue;
      const neighbourhood = DIRECTIONS.map(([columnStep, rowStep]) => {
        const column = (cell % width) + columnStep;
        const row = Math.floor(cell / width) + rowStep;
        return column >= 0 && column < width && row >= 0 && row < height
          ? cells[row * width + column]
          : 0;
      });
      const degree = neighbourhood.filter(Boolean).length;
      if (degree < 2 || degree > 6) continue;
      // In cyclic order one run of occupied neighbours has exactly two changes.
      const changes = neighbourhood.filter(
        (value, side) => value !== neighbourhood[(side + 1) % neighbourhood.length]
      ).length;
      if (changes === 2 && triplets.every(group => group.some(side => !neighbourhood[side]))) {
        deletions.push(cell);
      }
    }
    return deletions;
  }
  for (let iteration = 0; iteration < maximumThinningIterations; iteration++) {
    let changed = false;
    for (const triplets of phases) {
      const deletions = findDeletions(triplets);
      for (const cell of deletions) cells[cell] = 0;
      changed ||= deletions.length !== 0;
    }
    if (!changed) return {cells, converged: true};
  }
  // If phase zero has no deletion, phase one would start with this same mask.
  return {cells, converged: phases.every(triplets => findDeletions(triplets).length === 0)};
}
