// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makePathEdges} from './redcap-ssd-forest-cut-oracle';

type Edge = readonly [number, number];

/**
 * Enumerates every pair in preorder-edge order. Rebuilds adjacency after deleting
 * both edges, floods components in original row order, then measures residuals in binary64.
 */
export function enumerateForestPairCuts(
  values: readonly (readonly number[])[],
  edges: readonly Edge[],
  orderedEdges: readonly number[],
  minimumRegionSize: number
) {
  function traverse(firstCut = -1, secondCut = -1) {
    const adjacency: number[][] = Array.from({length: values.length}, () => []);
    for (const [edgeIndex, [first, second]] of edges.entries()) {
      if (edgeIndex !== firstCut && edgeIndex !== secondCut) {
        adjacency[first].push(second);
        adjacency[second].push(first);
      }
    }
    const labels = values.map(() => -1);
    const regions: number[][] = [];
    for (const [row, label] of labels.entries()) {
      if (label >= 0) continue;
      const region = [row];
      labels[row] = row;
      for (const member of region) {
        for (const neighbor of adjacency[member]) {
          if (labels[neighbor] >= 0) continue;
          labels[neighbor] = row;
          region.push(neighbor);
        }
      }
      regions.push(region);
    }
    return {labels, regions};
  }

  const original = traverse();
  let best:
    | {
        cuts: readonly [number, number];
        labels: number[];
        componentResiduals: Float64Array;
      }
    | undefined;
  for (const [position, firstCut] of orderedEdges.entries()) {
    for (const secondCut of orderedEdges.slice(position + 1)) {
      const {labels, regions} = traverse(firstCut, secondCut);
      if (regions.some(region => region.length < minimumRegionSize)) continue;

      const componentResiduals = new Float64Array(values.length);
      for (const region of regions) {
        const originalRoot = original.labels[region[0]];
        for (const [column] of values[0].entries()) {
          const origin = values[region[0]][column];
          const mean =
            region.reduce((sum, row) => sum + (values[row][column] - origin), 0) / region.length;
          for (const row of region) {
            componentResiduals[originalRoot] += (values[row][column] - origin - mean) ** 2;
          }
        }
      }
      // Equal component residuals cancel before entering the sum of differences,
      // so a high-variance uncut component cannot hide a better partition elsewhere.
      let difference = 0;
      if (best) {
        for (const [root] of original.regions) {
          difference += componentResiduals[root] - best.componentResiduals[root];
        }
      }
      if (!best || difference < 0) {
        best = {cuts: [firstCut, secondCut], labels, componentResiduals};
      }
    }
  }
  if (best) {
    return {
      cuts: best.cuts,
      labels: best.labels,
      objective: best.componentResiduals.reduce((total, residual) => total + residual, 0)
    };
  }
  return undefined;
}

export type ForestPairCase = {
  name: string;
  values: number[][];
  edges: readonly Edge[];
  regionCount: number;
  minimumRegionSize: number;
  firstRoot?: number;
  expectedUnresolvedCount?: number;
  expected?: {
    cuts: readonly [number, number];
    labels: number[];
    objective: number;
  };
};

export const FOREST_PAIR_CASES: ForestPairCase[] = [
  {
    name: 'nested branches with rows on both sides of both subtree holes',
    values: [
      [0, 0],
      [10, 5],
      [20, -2],
      [22, -2],
      [10, 5],
      [10, 5],
      [1, 0],
      [0, 0],
      [100, 1],
      [104, 1]
    ],
    edges: [
      [0, 1],
      [1, 2],
      [2, 3],
      [1, 4],
      [4, 5],
      [0, 6],
      [6, 7],
      [8, 9]
    ],
    regionCount: 4,
    minimumRegionSize: 2,
    expected: {cuts: [0, 1], labels: [0, 1, 2, 2, 1, 1, 0, 0, 8, 8], objective: 10 + 2 / 3}
  },
  {
    name: 'disjoint branches with all three remainder intervals and a singleton island',
    values: [[0], [1], [10], [11], [-1], [20], [22], [0], [80]],
    edges: [
      [0, 1],
      [0, 2],
      [2, 3],
      [0, 4],
      [0, 5],
      [5, 6],
      [0, 7]
    ],
    regionCount: 4,
    minimumRegionSize: 1,
    expected: {cuts: [1, 4], labels: [0, 0, 2, 2, 0, 5, 5, 0, 8], objective: 4.5}
  },
  {
    name: 'cuts different original components and leaves an island',
    values: [[0], [0], [12], [12], [20], [20], [30], [30], [99]],
    edges: [...makePathEdges(0, 3), ...makePathEdges(4, 7)],
    regionCount: 5,
    minimumRegionSize: 1,
    expected: {cuts: [1, 4], labels: [0, 0, 2, 2, 4, 4, 6, 6, 8], objective: 0}
  },
  {
    name: 'uses separate split denominators for unequal original components',
    values: [[0], [1], [0], [2], [4]],
    edges: [...makePathEdges(0, 1), ...makePathEdges(2, 4)],
    regionCount: 4,
    minimumRegionSize: 1,
    expected: {cuts: [1, 2], labels: [0, 0, 2, 3, 4], objective: 0.5}
  },
  {
    name: 'refines equal leading gains before applying preorder',
    values: [[0], [8192], [0], [0], [1]],
    edges: [...makePathEdges(0, 1), ...makePathEdges(2, 4)],
    regionCount: 4,
    minimumRegionSize: 1,
    expected: {cuts: [0, 2], labels: [0, 1, 2, 2, 4], objective: 0}
  },
  {
    name: 'ranks small differences despite a large unavoidable island residual',
    values: [[0], [0], [1], [1], [1], [2], [2], [0], [2 ** 28]],
    edges: [...makePathEdges(0, 6), [7, 8]],
    regionCount: 4,
    minimumRegionSize: 2,
    expected: {cuts: [1, 4], labels: [0, 0, 2, 2, 2, 5, 5, 7, 7], objective: 2 ** 55}
  },
  {
    name: 'uses the second attribute for both pair selection and residual SSD',
    values: [
      [0, 0],
      [0, 1],
      [0, 8],
      [0, 9],
      [0, 20]
    ],
    edges: makePathEdges(0, 4),
    regionCount: 3,
    minimumRegionSize: 1,
    expected: {cuts: [1, 3], labels: [0, 0, 2, 2, 4], objective: 1}
  },
  {
    name: 'compacts three live edges across a scan-block boundary after 254 singleton roots',
    values: Array.from({length: 258}, (_, row) => [row === 256 ? 4 : row === 257 ? 9 : 0]),
    edges: makePathEdges(254, 257),
    regionCount: 257,
    minimumRegionSize: 1,
    expected: {
      cuts: [1, 2],
      labels: Array.from({length: 258}, (_, row) => (row === 255 ? 254 : row)),
      objective: 0
    }
  },
  {
    name: 'breaks a nonzero SSD tie by the first preorder child before the second',
    values: [[6], [-6], [-6], [6], [0]],
    edges: [
      [4, 3],
      [4, 2],
      [4, 1],
      [4, 0]
    ],
    firstRoot: 4,
    regionCount: 3,
    minimumRegionSize: 1,
    expected: {cuts: [0, 3], labels: [0, 1, 1, 3, 1], objective: 24}
  },
  {
    name: 'applies the floor to the middle region between nested cuts',
    values: [[0], [0], [10], [20], [20], [20]],
    edges: makePathEdges(0, 5),
    regionCount: 3,
    minimumRegionSize: 2,
    expected: {cuts: [1, 3], labels: [0, 0, 2, 2, 4, 4], objective: 50}
  },
  {
    name: 'applies the floor to the shared remainder of disjoint cuts',
    values: [[0], [10], [10], [10], [20], [20], [20]],
    edges: [
      [0, 1],
      [1, 2],
      [2, 3],
      [0, 4],
      [4, 5],
      [5, 6]
    ],
    regionCount: 3,
    minimumRegionSize: 2,
    expected: {cuts: [1, 3], labels: [0, 0, 2, 2, 4, 4, 4], objective: 50}
  },
  {
    name: 'accepts a zero-gain pair at a one-pair budget',
    values: [[5], [5], [5]],
    edges: makePathEdges(0, 2),
    regionCount: 3,
    minimumRegionSize: 1,
    expected: {cuts: [0, 1], labels: [0, 1, 2], objective: 0}
  },
  {
    name: 'rejects an uncut island below the floor',
    values: [[0], [0], [10], [10], [20], [20], [20], [25]],
    edges: makePathEdges(0, 6),
    regionCount: 4,
    minimumRegionSize: 2
  },
  {
    name: 'finds no eligible pair despite enough rows and pair budget',
    values: [[0], [0], [1], [2], [3], [4]],
    edges: [
      [0, 1],
      [0, 2],
      [0, 3],
      [0, 4],
      [0, 5]
    ],
    regionCount: 3,
    minimumRegionSize: 2
  },
  {
    name: 'withholds a pair whose nonzero mean gap would square below the normal range',
    values: Array.from({length: 36}, (_, row) => [row === 1 ? 2 ** -60 : row === 35 ? 1 : 0]),
    edges: [...makePathEdges(0, 26), ...makePathEdges(27, 35)],
    regionCount: 4,
    minimumRegionSize: 9,
    expectedUnresolvedCount: 1,
    expected: {
      cuts: [8, 17],
      labels: Array.from({length: 36}, (_, row) => row - (row % 9)),
      objective: 8 / 9
    }
  },
  {
    name: 'queries complete tiles and fringes above the 16-row reference cap',
    values: Array.from({length: 43}, (_, row) => [
      row < 18 ? 0 : row < 26 ? 8 : row < 41 ? 16 : 100 + (row - 41) * 4
    ]),
    edges: [...makePathEdges(0, 40), [41, 42]],
    regionCount: 4,
    minimumRegionSize: 2,
    expected: {
      cuts: [17, 25],
      labels: Array.from({length: 43}, (_, row) =>
        row < 18 ? 0 : row < 26 ? 18 : row < 41 ? 26 : 41
      ),
      objective: 8
    }
  }
];
