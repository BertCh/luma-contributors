// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Fixed oracle in stable-ID order. The runtime fixture holds independent, shuffled inputs. */
export const REFERENCE_NEIGHBORHOOD_IDS = ['Alder', 'Birch', 'Cedar', 'Dock', 'Elm', 'Forge'];
export const REFERENCE_INDICATORS = [
  [100, 96, 27, 7],
  [70, 102, 30, 7],
  [100, 96, 33, 7],
  [0, 84, 27, 7],
  [30, 78, 30, 7],
  [0, 84, 33, 7]
];
export const REFERENCE_ROOK_ROWS = [
  [1, 3],
  [0, 2, 4],
  [1, 5],
  [0, 4],
  [1, 3, 5],
  [2, 4]
];
export const SPOPT_MEMBERSHIP = [
  ['Alder', 'Birch', 'Cedar'],
  ['Dock', 'Elm', 'Forge']
];
export const INTERLEAVED_PATH = ['Alder', 'Dock', 'Birch', 'Elm', 'Cedar', 'Forge'];
export const INTERLEAVED_ROOK_ROWS = [[3], [3, 4], [4, 5], [0, 1], [1, 2], [2]];
export const INTERLEAVED_SPOPT_MEMBERSHIP = [
  ['Alder', 'Birch', 'Dock'],
  ['Cedar', 'Elm', 'Forge']
];
export const INTERLEAVED_SSD = 310 / 27;

/** Closed form of StandardScaler followed by scikit-learn PCA with two full-SVD components. */
export const REFERENCE_EIGENVALUES = [32 / 15, 6 / 5];
export const REFERENCE_EXPLAINED_VARIANCE = [16 / 27, 1 / 3];
export const REFERENCE_PROJECTOR = [0.5, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0];

export function referenceStandardized() {
  const count = REFERENCE_INDICATORS.length;
  const columns = REFERENCE_INDICATORS[0].map((_, column) => {
    const values = REFERENCE_INDICATORS.map(row => row[column]);
    const mean = values.reduce((sum, value) => sum + value, 0) / count;
    const deviations = values.map(value => value - mean);
    const variance = deviations.reduce((sum, value) => sum + value ** 2, 0) / count;
    return deviations.map(value => (variance === 0 ? 0 : value / Math.sqrt(variance)));
  });
  return REFERENCE_INDICATORS.map((_, row) => columns.map(column => column[row]));
}

export function referenceScores() {
  // X and Y have population variance 18 after stripping units, and correlation 7/9.
  // The leading direction is (X + Y)/sqrt(2). The second direction is the orthogonal shop count.
  return REFERENCE_INDICATORS.map((indicators, row) => [
    row < 3 ? 4 / 3 : -4 / 3,
    (indicators[2] - 30) / Math.sqrt(6)
  ]);
}

export function referenceConnected(
  rows: readonly number[],
  adjacency: readonly (readonly number[])[]
): boolean {
  const unseen = new Set(rows);
  const pending = [rows[0]];
  unseen.delete(rows[0]);
  for (const row of pending) {
    for (const neighbor of adjacency[row]) {
      if (unseen.delete(neighbor)) pending.push(neighbor);
    }
  }
  return unseen.size === 0;
}

/** Exhaust all connected two-way partitions, with a floor of two and ignoring label permutations. */
export function enumerateReferencePartitions(
  adjacency: readonly (readonly number[])[] | null = REFERENCE_ROOK_ROWS
) {
  const scores = referenceScores();
  const partitions: {membership: string[][]; objective: number}[] = [];
  const withinRegion = (rows: readonly number[]) => {
    // Sum squared distances from the centroid via the equivalent pairwise formula.
    let squaredDistance = 0;
    for (const [index, first] of rows.entries()) {
      for (const second of rows.slice(index + 1)) {
        squaredDistance += (scores[first][0] - scores[second][0]) ** 2;
        squaredDistance += (scores[first][1] - scores[second][1]) ** 2;
      }
    }
    return squaredDistance / rows.length;
  };
  for (let mask = 1; mask < (1 << scores.length) - 1; mask += 2) {
    const first: number[] = [];
    const second: number[] = [];
    scores.forEach((_, row) => (mask & (1 << row) ? first : second).push(row));
    if (first.length < 2 || second.length < 2) continue;
    if (
      adjacency &&
      (!referenceConnected(first, adjacency) || !referenceConnected(second, adjacency))
    )
      continue;
    partitions.push({
      membership: [first, second].map(rows => rows.map(row => REFERENCE_NEIGHBORHOOD_IDS[row])),
      objective: withinRegion(first) + withinRegion(second)
    });
  }
  return partitions.sort((left, right) => left.objective - right.objective);
}

/** z-scores of six evenly spaced samples, independent of the magnitude of their common origin. */
export function referenceNearConstantZScores(): number[] {
  return Array.from({length: 6}, (_, row) => (row - 2.5) / Math.sqrt(35 / 12));
}

/** Compare partitions as sets of nonempty ID sets, independent of labels and draw order. */
export function canonicalMembership(groups: readonly (readonly string[])[]): string[][] {
  return groups
    .map(group => [...group].sort())
    .sort((left, right) => left[0].localeCompare(right[0]));
}
