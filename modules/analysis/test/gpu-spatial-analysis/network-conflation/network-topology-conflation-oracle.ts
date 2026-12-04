// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPULinearNetworkConflationParameters} from '../../../src/gpu-spatial-analysis/network-conflation/network-conflation-parameters';
import type {Network} from './network-conflation-oracle';

type Edge = readonly [start: number, end: number, permissions: number];
type Corridor = {
  row: number;
  reverse: boolean;
  start: number;
  end: number;
  coverage: number;
  /** Piece projections in oriented source order, listed in target station order. */
  sourcePieces?: readonly (readonly [number, number])[];
};
export type TopologyScene = {
  source: Network;
  target: Network;
  sourceEdges: readonly Edge[];
  targetEdges: readonly Edge[];
  parameters: GPULinearNetworkConflationParameters;
  corridors: readonly (readonly Corridor[])[];
};

export const FORK: TopologyScene = {
  source: [
    [
      [0, 0.5],
      [10, 0.5]
    ], // Geometrically stronger but disconnected from both branches.
    [
      [1, 0],
      [10, 0]
    ],
    [
      [10, 0],
      [16, 6]
    ],
    [
      [10, 0],
      [16, -6]
    ]
  ],
  target: [
    [
      [0, 0],
      [10, 0]
    ],
    [
      [10, 0],
      [16, 6]
    ],
    [
      [10, 0],
      [16, -6]
    ]
  ],
  sourceEdges: [
    [100, 101, 3],
    [1, 2, 3],
    [2, 3, 3],
    [2, 4, 3]
  ],
  targetEdges: [
    [31, 32, 1],
    [32, 33, 1],
    [32, 34, 1]
  ],
  parameters: {bufferDistance: 0.75, maximumDirectionAngle: 0.2},
  corridors: [
    [
      {row: 0, reverse: false, start: 0, end: 1, coverage: 10},
      {row: 1, reverse: false, start: 0.1, end: 1, coverage: 9}
    ],
    [{row: 2, reverse: false, start: 0, end: 1, coverage: 6 * Math.SQRT2}],
    [{row: 3, reverse: false, start: 0, end: 1, coverage: 6 * Math.SQRT2}]
  ]
};

export const PARALLEL: TopologyScene = {
  source: [
    [
      [0, -1],
      [10, -1]
    ],
    [
      [10, 1],
      [0, 1]
    ]
  ],
  target: [
    [
      [0, 0],
      [10, 0]
    ],
    [
      [0, 0.5],
      [10, 0.5]
    ]
  ],
  sourceEdges: [
    [10, 11, 1],
    [21, 20, 3]
  ],
  targetEdges: [
    [30, 31, 1],
    [40, 41, 2]
  ],
  parameters: {bufferDistance: 2, ignoreDirection: true},
  corridors: Array.from({length: 2}, () => [
    {row: 0, reverse: false, start: 0, end: 1, coverage: 10},
    {row: 1, reverse: true, start: 0, end: 1, coverage: 10}
  ])
};

export const SPLIT: TopologyScene = {
  source: [
    [
      [10, 0],
      [5, 0]
    ],
    [
      [0, 0],
      [5, 0]
    ],
    [
      [0, 0.5],
      [6, 0.5]
    ]
  ],
  target: [
    [
      [0, 0],
      [10, 0]
    ]
  ],
  sourceEdges: [
    [3, 2, 1],
    [1, 2, 2],
    [4, 5, 2]
  ],
  targetEdges: [[31, 32, 2]],
  parameters: {bufferDistance: 0.75, ignoreDirection: true},
  corridors: [
    [
      {row: 0, reverse: true, start: 0.5, end: 1, coverage: 5},
      {row: 1, reverse: false, start: 0, end: 0.5, coverage: 5},
      {row: 2, reverse: false, start: 0, end: 0.6, coverage: 6}
    ]
  ]
};

export const OVERLAPPING: TopologyScene = {
  source: [
    [
      [0, 0],
      [7, 0]
    ],
    [
      [5, 0],
      [10, 0]
    ]
  ],
  target: [
    [
      [0, 0],
      [10, 0]
    ]
  ],
  sourceEdges: [
    [1, 2, 1],
    [2, 3, 1]
  ],
  targetEdges: [[31, 32, 1]],
  parameters: {bufferDistance: 0},
  corridors: [
    [
      {row: 0, reverse: false, start: 0, end: 0.7, coverage: 7},
      {row: 1, reverse: false, start: 0.5, end: 1, coverage: 5}
    ]
  ]
};

const LONG_ANCHOR = [
  [0, 2 ** 28],
  [2 ** 28, 2 ** 28]
] as const;
export const COVERAGE_SCALE: TopologyScene = {
  source: [
    [
      [0, 0.5],
      [5, 0.5]
    ],
    [
      [0, 0],
      [6, 0]
    ],
    LONG_ANCHOR
  ],
  target: [
    [
      [0, 0],
      [10, 0]
    ],
    LONG_ANCHOR
  ],
  sourceEdges: [
    [1, 2, 1],
    [3, 4, 1],
    [5, 6, 1]
  ],
  targetEdges: [
    [31, 32, 1],
    [33, 34, 1]
  ],
  parameters: {bufferDistance: 0.75},
  corridors: [
    [
      {row: 0, reverse: false, start: 0, end: 0.5, coverage: 5},
      {row: 1, reverse: false, start: 0, end: 0.6, coverage: 6}
    ],
    [{row: 2, reverse: false, start: 0, end: 1, coverage: 2 ** 28}]
  ]
};

const U_ROAD = [
  [0, 0],
  [10, 0],
  [10, 1],
  [0, 1]
] as const;
export const MIXED_ORIENTATIONS: TopologyScene = {
  source: [
    U_ROAD,
    [
      [0, -0.5],
      [3, -0.5]
    ]
  ],
  target: [U_ROAD],
  sourceEdges: [
    [1, 2, 3],
    [3, 4, 1]
  ],
  targetEdges: [[31, 32, 1]],
  parameters: {bufferDistance: 1.25, ignoreDirection: true},
  corridors: [
    [
      {
        row: 0,
        reverse: false,
        start: 0,
        end: 1,
        coverage: 21,
        sourcePieces: [
          [0, 10],
          [10, 11],
          [11, 21]
        ]
      },
      {
        row: 0,
        reverse: true,
        start: 0,
        end: 1,
        coverage: 20,
        sourcePieces: [
          [0, 10],
          [11, 21]
        ]
      },
      {row: 1, reverse: false, start: 0, end: 3 / 21, coverage: 3}
    ]
  ]
};

const RETROGRADE_ROAD = [
  [6, 0],
  [10, 0],
  [10, 10],
  [0, 10],
  [0, 0],
  [4, 0]
] as const;
export const REVERSED_PIECES: TopologyScene = {
  source: [
    RETROGRADE_ROAD,
    [
      [0, 0],
      [7, 0]
    ]
  ],
  target: [
    [
      [0, 0],
      [10, 0]
    ]
  ],
  sourceEdges: [
    [1, 2, 1],
    [3, 4, 1]
  ],
  targetEdges: [[31, 32, 1]],
  parameters: {bufferDistance: 0},
  corridors: [
    [
      {
        row: 0,
        reverse: false,
        start: 0,
        end: 1,
        coverage: 8,
        sourcePieces: [
          [34, 38],
          [0, 4]
        ]
      },
      {row: 1, reverse: false, start: 0, end: 0.7, coverage: 7}
    ]
  ]
};

export const REVERSED_PROJECTIONS: TopologyScene = {
  ...REVERSED_PIECES,
  source: [
    [
      [0, 0],
      [10, 0]
    ],
    [
      [6, 0],
      [10, 0],
      [10, 3]
    ]
  ],
  target: [RETROGRADE_ROAD],
  corridors: [
    [
      {
        row: 0,
        reverse: false,
        start: 0,
        end: 1,
        coverage: 8,
        sourcePieces: [
          [6, 10],
          [0, 4]
        ]
      },
      {row: 1, reverse: false, start: 0, end: 7 / 38, coverage: 7}
    ]
  ]
};

const DISCONNECTED_ROADS = [
  [
    [0, 0],
    [10, 0]
  ],
  [
    [20, 0],
    [30, 0]
  ]
] as const;
export const DISCONNECTED: TopologyScene = {
  source: DISCONNECTED_ROADS,
  target: DISCONNECTED_ROADS,
  sourceEdges: [
    [1, 2, 1],
    [3, 4, 1]
  ],
  targetEdges: [
    [31, 32, 1],
    [33, 34, 1]
  ],
  parameters: {bufferDistance: 0},
  corridors: [
    [{row: 0, reverse: false, start: 0, end: 1, coverage: 10}],
    [{row: 1, reverse: false, start: 0, end: 1, coverage: 10}]
  ]
};

export const CLOSED_TARGET: TopologyScene = {
  ...DISCONNECTED,
  targetEdges: [
    [31, 32, 0],
    [33, 34, 1]
  ]
};

const RECTANGULAR_LOOP = [
  [0, 0],
  [10, 0],
  [10, 2],
  [0, 2],
  [0, 0]
] as const;

export const LOOP_WITHOUT_CYCLE: TopologyScene = {
  source: [
    [
      [0, 1],
      [10, 1]
    ],
    [
      [2, -0.5],
      [4, -0.5]
    ]
  ],
  target: [RECTANGULAR_LOOP],
  sourceEdges: [
    [1, 2, 3],
    [3, 4, 1]
  ],
  targetEdges: [[31, 31, 1]],
  parameters: {bufferDistance: 1.25, ignoreDirection: true},
  corridors: [
    [
      {row: 0, reverse: false, start: 0, end: 10 / 24, coverage: 10},
      {row: 0, reverse: true, start: 12 / 24, end: 22 / 24, coverage: 10},
      {row: 1, reverse: false, start: 2 / 24, end: 4 / 24, coverage: 2}
    ]
  ]
};

export const LOOP_WITH_CYCLE: TopologyScene = {
  source: [
    [
      [0, 0],
      [10, 0]
    ],
    [
      [10, 2],
      [10, 0]
    ],
    [
      [10, 2],
      [0, 2]
    ],
    [
      [0, 2],
      [0, 0]
    ]
  ],
  target: [RECTANGULAR_LOOP],
  sourceEdges: [
    [1, 2, 1],
    [3, 2, 2],
    [3, 4, 1],
    [4, 1, 1]
  ],
  targetEdges: [[31, 31, 1]],
  parameters: {bufferDistance: 0, ignoreDirection: true},
  corridors: [
    [
      {row: 0, reverse: false, start: 0, end: 10 / 24, coverage: 10},
      {row: 1, reverse: true, start: 10 / 24, end: 12 / 24, coverage: 2},
      {row: 2, reverse: false, start: 12 / 24, end: 22 / 24, coverage: 10},
      {row: 3, reverse: false, start: 22 / 24, end: 1, coverage: 2}
    ]
  ]
};

type Path = {nodes: number[]; rows: number[]; directions: number[]; coverage: number};
const EMPTY_PATH: Path = {nodes: [], rows: [], directions: [], coverage: 0};

function listPaths(scene: TopologyScene, targetRow: number, maximumPathEdgeCount: number): Path[] {
  const corridors = scene.corridors[targetRow];
  if (!corridors.length) return [EMPTY_PATH];
  const [targetStart, targetEnd, targetMask] = scene.targetEdges[targetRow];
  if (targetMask === 0) return [EMPTY_PATH];
  const ownerCount = new Set(corridors.map(corridor => corridor.row)).size;
  const isLoop = targetStart === targetEnd;
  const wantedDirections = [0, 1].filter(direction => (targetMask & (1 << direction)) !== 0);
  const options: Path[] = [];
  function extend(path: Path, endStation: number) {
    for (const corridor of corridors) {
      if (
        corridor.sourcePieces?.some(
          ([start], index, pieces) => index > 0 && start < pieces[index - 1][1]
        )
      )
        continue;
      const edge = scene.sourceEdges[corridor.row];
      const direction = Number(corridor.reverse);
      const start = edge[direction];
      const end = edge[1 - direction];
      if (!wantedDirections.every(wanted => edge[2] & (1 << (wanted ^ direction)))) continue;
      if (path.rows.length && (path.nodes.at(-1) !== start || endStation > corridor.start))
        continue;
      const firstNode = path.nodes[0] ?? start;
      const closes = end === firstNode;
      if ((!isLoop && closes) || path.nodes.slice(1).includes(end)) continue;
      const next = {
        nodes: [...(path.nodes.length ? path.nodes : [start]), end],
        rows: [...path.rows, corridor.row],
        directions: [...path.directions, direction],
        coverage: path.coverage + corridor.coverage
      };
      if (closes === isLoop) options.push(next);
      if (ownerCount > 1 && next.rows.length < maximumPathEdgeCount && !closes) {
        extend(next, corridor.end);
      }
    }
  }
  extend(EMPTY_PATH, 0);
  return [...options, EMPTY_PATH];
}

function hasConsistentJunctionMap(scene: TopologyScene, paths: readonly Path[]): boolean {
  const sourceJunctionOwners = new Map<number, number>();
  const targetJunctionImages = new Map<number, number>();
  const occupiedInteriorJunctions = new Set<number>();
  const occupiedEdges = new Set<number>();
  for (const [targetRow, path] of paths.entries()) {
    if (!path.rows.length) continue;
    for (const row of path.rows) {
      if (occupiedEdges.has(row)) return false;
      occupiedEdges.add(row);
    }
    for (const [station, sourceNode] of path.nodes.entries()) {
      if (occupiedInteriorJunctions.has(sourceNode)) return false;
      if (station > 0 && station < path.rows.length) {
        if (sourceJunctionOwners.has(sourceNode)) return false;
        occupiedInteriorJunctions.add(sourceNode);
      } else {
        const targetNode = scene.targetEdges[targetRow][Number(station !== 0)];
        const owner = sourceJunctionOwners.get(sourceNode) ?? targetNode;
        const image = targetJunctionImages.get(targetNode) ?? sourceNode;
        if (owner !== targetNode || image !== sourceNode) return false;
        sourceJunctionOwners.set(sourceNode, targetNode);
        targetJunctionImages.set(targetNode, sourceNode);
      }
    }
  }
  return true;
}

/** Exhaustively materialize the Cartesian product before checking junction maps and ranking. */
export function matchRoadsExhaustively(scene: TopologyScene, maximumPathEdgeCount: number) {
  const combinations = scene.targetEdges.reduce(
    (prefixes, _, targetRow) =>
      prefixes.flatMap(prefix =>
        listPaths(scene, targetRow, maximumPathEdgeCount).map(path => [...prefix, path])
      ),
    [[]] as Path[][]
  );
  const feasible = combinations.filter(paths => hasConsistentJunctionMap(scene, paths));
  const matched = (paths: Path[]) => paths.filter(path => path.rows.length > 0).length;
  const score = (paths: Path[]) => paths.reduce((sum, path) => sum + path.coverage, 0);
  return feasible.sort(
    (first, second) => matched(second) - matched(first) || score(second) - score(first)
  )[0];
}
