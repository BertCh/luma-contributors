// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MISSING_COMPONENT} from './splat-semantic-components-reference';

type Page = {
  ids: readonly number[];
  labels: readonly number[];
  scores: readonly number[];
  mask: readonly number[];
  validity: readonly number[];
  capacity: number;
  neighbors: readonly (readonly number[])[];
};

type Pair = readonly [number, number];
type Mode = 'labels' | 'scores';

export function packSemanticNeighbors(neighbors: Page['neighbors'], capacity: number) {
  const indices = new Uint32Array(neighbors.length * capacity).fill(MISSING_COMPONENT);
  const counts = Uint32Array.from(neighbors, links => links.length);
  neighbors.forEach((links, row) => indices.set(links.slice(0, capacity), row * capacity));
  return {indices, counts, capacity};
}

/** Recover the stored edges in ascending global ID order without adding a new stride cap. */
export function concatenateSemanticPages(
  pages: readonly Page[],
  pairs: readonly Pair[],
  liveCount: number
) {
  const unsorted = pages.flatMap((page, pageIndex) =>
    page.ids.map((id, localRow) => ({id, page, pageIndex, localRow, rank: 0}))
  );
  const sorted = [...unsorted].sort((left, right) => left.id - right.id);
  const occurrences = new Map<number, typeof sorted>();
  sorted.forEach((row, rank) => {
    row.rank = rank;
    const sameId = occurrences.get(row.id) ?? [];
    sameId.push(row);
    occurrences.set(row.id, sameId);
  });
  const rowMaps = pages.map(page => new Array<number>(page.ids.length));
  for (const row of sorted) rowMaps[row.pageIndex][row.localRow] = row.rank;
  const packedPages = pages.map(page => packSemanticNeighbors(page.neighbors, page.capacity));
  let candidateOverflow = Number(liveCount > pairs.length);
  const neighbors = sorted.map(({pageIndex, localRow}) => {
    const {counts, indices, capacity} = packedPages[pageIndex];
    const count = counts[localRow];
    if (count > capacity) candidateOverflow = 1;
    const begin = localRow * capacity;
    const retained: number[] = [];
    for (const other of indices.subarray(begin, begin + Math.min(count, capacity))) {
      const rank = rowMaps[pageIndex][other];
      if (rank === undefined) candidateOverflow = 1;
      else retained.push(rank);
    }
    return retained;
  });
  for (const [leftId, rightId] of pairs.slice(0, liveCount)) {
    const leftRows = occurrences.get(leftId);
    const rightRows = occurrences.get(rightId);
    if (
      leftId === MISSING_COMPONENT ||
      rightId === MISSING_COMPONENT ||
      leftRows?.length !== 1 ||
      rightRows?.length !== 1 ||
      leftRows[0].pageIndex === rightRows[0].pageIndex
    ) {
      candidateOverflow = 1;
    } else {
      neighbors[leftRows[0].rank].push(rightRows[0].rank);
    }
  }
  const invalidId = (id: number) => id === MISSING_COMPONENT || occurrences.get(id)?.length !== 1;
  const ids = sorted.map(row => row.id);
  const ranks = unsorted.map(row => row.rank);
  return {
    ids,
    ranks,
    candidateOverflow,
    invalidIdentities: ids.some(invalidId),
    labels: Uint32Array.from(sorted, row => row.page.labels[row.localRow]),
    scores: Float32Array.from(sorted, row => row.page.scores[row.localRow]),
    mask: Uint32Array.from(sorted, row => (invalidId(row.id) ? 0 : row.page.mask[row.localRow])),
    validity: Uint32Array.from(sorted, row => row.page.validity[row.localRow]),
    neighbors
  };
}

function isSupportedScore(score: number): boolean {
  const magnitude = Math.abs(score);
  return magnitude === 0 || (magnitude >= 2 ** -126 && magnitude <= 1);
}

export function computeSplatSemanticSeamsReference(
  pages: readonly Page[],
  pairs: readonly Pair[],
  options: {
    mode: Mode;
    liveCount?: number;
    minimumSimilarity?: number;
    seamComplete?: number;
    requiredCount?: number;
  }
) {
  const {
    mode,
    minimumSimilarity = 0.5,
    liveCount = pairs.length,
    seamComplete,
    requiredCount
  } = options;
  const flat = concatenateSemanticPages(pages, pairs, liveCount);
  const inputIncomplete = Number(
    flat.invalidIdentities || (seamComplete !== undefined && seamComplete !== 1)
  );
  const cutoff = Math.fround(minimumSimilarity);
  const validCutoff = mode === 'labels' || isSupportedScore(cutoff);
  const admitted = flat.ids.map((_, rank) => {
    if (flat.mask[rank] === 0 || flat.validity[rank] === 0) return false;
    if (mode === 'labels') return flat.labels[rank] !== MISSING_COMPONENT;
    return validCutoff && isSupportedScore(flat.scores[rank]) && flat.scores[rank] >= cutoff;
  });
  const adjacency = flat.ids.map((): number[] => []);
  for (const [source, links] of flat.neighbors.entries()) {
    if (!admitted[source]) continue;
    for (const other of links) {
      if (admitted[other] && (mode === 'scores' || flat.labels[other] === flat.labels[source])) {
        adjacency[source].push(other);
        adjacency[other].push(source);
      }
    }
  }
  const componentIds = new Array<number>(flat.ids.length).fill(MISSING_COMPONENT);
  const componentSizes = new Array<number>(flat.ids.length).fill(0);
  let componentCount = 0;
  // Ascending rank visits the minimum admitted global ID first. Walk the entire weak component.
  for (const [root, globalId] of flat.ids.entries()) {
    if (!admitted[root] || componentIds[root] !== MISSING_COMPONENT) continue;
    componentCount++;
    const members = [root];
    componentIds[root] = globalId;
    for (let cursor = 0; cursor < members.length; cursor++) {
      for (const neighbor of adjacency[members[cursor]]) {
        if (componentIds[neighbor] !== MISSING_COMPONENT) continue;
        componentIds[neighbor] = globalId;
        members.push(neighbor);
      }
    }
    for (const member of members) componentSizes[member] = members.length;
  }
  const candidateOverflow = Number(
    flat.candidateOverflow ||
      (requiredCount !== undefined && requiredCount !== Math.min(liveCount, pairs.length))
  );
  return {
    componentIds: flat.ranks.map(rank => componentIds[rank]),
    componentSizes: flat.ranks.map(rank => componentSizes[rank]),
    componentCount,
    inputIncomplete,
    candidateOverflow,
    complete: Number(validCutoff && inputIncomplete === 0 && candidateOverflow === 0)
  };
}

export const SEMANTIC_SEAM_PAGES = [
  {
    ids: [900, 70, 80],
    labels: [7, 7, 7],
    scores: [0.8, 0.5, 0.95],
    mask: [1, 2, 0],
    validity: [1, 1, 1],
    capacity: 2,
    neighbors: [[1], [], [0]]
  },
  {
    ids: [],
    labels: [],
    scores: [],
    mask: [],
    validity: [],
    capacity: 1,
    neighbors: []
  },
  {
    ids: [60, 10, 55],
    labels: [7, 7, 9],
    scores: [0.75, 0.25, 0.75],
    mask: [1, 1, 1],
    validity: [1, 1, 1],
    capacity: 1,
    neighbors: [[1], [], []]
  },
  {
    ids: [5, 30, 0xfffffffe],
    labels: [7, 7, 7],
    scores: [0.5, 0.99, 0.8],
    mask: [1, 1, 1],
    validity: [1, 0, 1],
    capacity: 3,
    neighbors: [[1], [], []]
  }
] satisfies readonly Page[];

export const SEMANTIC_SEAM_PAIRS = [
  [70, 60], // One undirected seam joins both page-local clusters.
  [80, 0xfffffffe], // Masked endpoint would otherwise merge the isolated final row.
  [55, 70], // A label mismatch, but both scores pass at 0.5.
  [30, 900], // Invalid endpoint would otherwise bypass the omitted bridge.
  [60, 70], // Reversed duplicate neither inflates size nor creates another component.
  [60, 5], // Dropping this final seam splits row ID 5 from the joined cluster.
  [0xffffffff, 0xffffffff] // Caller keeps this tail outside the live prefix.
] satisfies readonly Pair[];

export const COMPLETE_SEAM_COUNT = SEMANTIC_SEAM_PAIRS.length - 1;
