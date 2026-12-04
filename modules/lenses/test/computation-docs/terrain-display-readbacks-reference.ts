// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TerrainInputs} from '../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/shared/terrain';

export const BREACH_MAXIMUM_STEPS = 3;
export const BREACH_INPUTS: TerrainInputs & {world: {width: number; height: number}} = {
  columns: 9,
  rows: 1,
  world: {width: 9, height: 1},
  grid: {width: 9, height: 1, affine: [1, 0, 0, 0, -1, 1], pixelInterpretation: 'area'},
  cellCount: 9,
  cellSize: 1,
  elevation: new Float32Array(9),
  elevationRange: [0, 4],
  pitCells: Uint32Array.of(2, 6)
};

// Cells 3, 4 and 8 are impassable. Pit 2 first cuts west through 1 to 0, then drains
// directly to 1 on the shortened replay. Pit 6 switches outlets without changing path length.
export const BREACH_REPLAYS = [
  {
    name: 'full',
    elevation: [0, 4, 1, NaN, NaN, NaN, 2, 0, NaN],
    paths: [
      [2, 1, 0],
      [6, 7]
    ]
  },
  {
    name: 'redirected',
    elevation: [0, 4, 1, NaN, NaN, 0, 2, 4, NaN],
    paths: [
      [2, 1, 0],
      [6, 5]
    ]
  },
  {name: 'shortened', elevation: [0, 0, 1, NaN, NaN, NaN, 2, 4, NaN], paths: [[2, 1], []]},
  {name: 'empty', elevation: [4, 4, 1, NaN, NaN, NaN, 2, 4, NaN], paths: [[], []]}
];

export function referenceBreachChannels(paths: readonly (readonly number[])[]) {
  // Unit cells in a single row have world center (cell + 0.5, 0.5).
  const segments = paths.flatMap(path =>
    path.slice(1).flatMap((cell, step) => [path[step] + 0.5, 0.5, cell + 0.5, 0.5])
  );
  return {
    segments: Float32Array.from(segments.length ? segments : [NaN, NaN, NaN, NaN]),
    channelCount: segments.length / 4
  };
}

export const STREAM_CELL_COUNT = 10;
export const STREAM_VERTEX_CAPACITY = 2 * STREAM_CELL_COUNT;
// 0 → 1 → 2 → 3 → 4, with cell 7 flowing north to 2. Ascending source rows 0, 2 and 7
// produce three distinct reach ranges and each includes its own copy of junction cell 2.
export const STREAM_DIRECTIONS = Uint32Array.of(1, 1, 1, 1, 0, 0, 0, 64, 0, 0);
export const STREAM_REPLAYS = [
  {name: 'full', mask: [1, 1, 1, 1, 1, 0, 0, 1, 0, 0], reachVertexCounts: [3, 3, 2]},
  {name: 'shortened', mask: [1, 1, 0, 1, 1, 0, 0, 0, 0, 0], reachVertexCounts: [2, 2]},
  {name: 'empty', mask: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], reachVertexCounts: []}
];

export function referenceStreamDisplay(reachVertexCounts: readonly number[]) {
  const liveReachIds = reachVertexCounts.flatMap((count, reach) =>
    Array<number>(count).fill(reach)
  );
  const edges = liveReachIds
    .slice(1)
    .flatMap((reach, vertex) => (reach === liveReachIds[vertex] ? [vertex, vertex + 1] : []));
  const reachOfVertex = new Uint32Array(STREAM_VERTEX_CAPACITY);
  reachOfVertex.set(liveReachIds);
  return {edges: Uint32Array.from(edges.length ? edges : [0, 0]), reachOfVertex};
}
