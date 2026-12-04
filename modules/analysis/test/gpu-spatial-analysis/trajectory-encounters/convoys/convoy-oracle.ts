// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type EncounterObservation = readonly [bucket: number, leftRow: number, rightRow: number];

/** A connected four-track chain splits at bucket 1, reunites at 2, then disappears at 3. */
export const SPLIT_REUNION_OBSERVATIONS: readonly EncounterObservation[] = [
  [2, 1, 3],
  [0, 2, 3],
  [1, 1, 0],
  [4, 0, 2],
  [2, 0, 2],
  [5, 0, 1],
  [0, 0, 1],
  [2, 2, 1],
  [1, 2, 3],
  [0, 1, 2],
  [4, 2, 1],
  [5, 2, 1],
  [2, 3, 1], // Reversed duplicate.
  [2, 0, 0] // Self edge.
];

/** Closed neighborhood sizes are 2, 3, 3, 2 in each bucket. */
export const DENSITY_CHAIN_OBSERVATIONS: readonly EncounterObservation[] = [0, 1].flatMap(
  bucket =>
    [
      [bucket, 0, 1],
      [bucket, 1, 2],
      [bucket, 2, 3],
      [bucket, 2, 1] // A reversed duplicate cannot promote either interior track to core.
    ] satisfies EncounterObservation[]
);

/** Closed neighborhood size is four for every track in both buckets. */
export const DENSITY_CLIQUE_OBSERVATIONS: readonly EncounterObservation[] = [0, 1].flatMap(
  bucket =>
    [
      [bucket, 0, 1],
      [bucket, 0, 2],
      [bucket, 0, 3],
      [bucket, 1, 2],
      [bucket, 1, 3],
      [bucket, 2, 3]
    ] satisfies EncounterObservation[]
);

/** Border 8 is shared by both core cliques, and track 10 is only adjacent to border 9. */
export const BORDER_OBSERVATIONS: readonly EncounterObservation[] = [
  [0, 0, 5],
  [0, 0, 6],
  [0, 0, 7],
  [0, 5, 6],
  [0, 5, 7],
  [0, 6, 7],
  [0, 1, 2],
  [0, 1, 3],
  [0, 1, 4],
  [0, 2, 3],
  [0, 2, 4],
  [0, 3, 4],
  [0, 7, 8],
  [0, 1, 8],
  [0, 0, 9],
  [0, 9, 10]
];

export type ConvoyOracleRow = {
  firstBucket: number;
  lastBucket: number;
  members: number[];
};

/** Exhaustive per-bucket adjacency and core-only breadth-first search. */
function labelBucketClusters(
  observations: readonly EncounterObservation[],
  trackCount: number,
  bucketCount: number,
  minimumGroupSize: number
): number[][] {
  return Array.from({length: bucketCount}, (_, bucketIndex) => {
    const adjacency = Array.from({length: trackCount}, (_, row) =>
      Array.from({length: trackCount}, (_, column) => column === row)
    );
    for (const [bucket, leftRow, rightRow] of observations) {
      if (bucket !== bucketIndex) continue;
      adjacency[leftRow][rightRow] = true;
      adjacency[rightRow][leftRow] = true;
    }
    const core = adjacency.map(neighbors => neighbors.filter(Boolean).length >= minimumGroupSize);
    const labels = Array<number>(trackCount).fill(-1);
    // The outer loop visits core rows in ascending order, so each BFS uses its lowest core row.
    for (let trackRow = 0; trackRow < trackCount; trackRow++) {
      if (!core[trackRow] || labels[trackRow] !== -1) continue;
      labels[trackRow] = trackRow;
      const pending = [trackRow];
      for (const member of pending) {
        for (let neighbor = 0; neighbor < trackCount; neighbor++) {
          if (!core[neighbor] || !adjacency[member][neighbor] || labels[neighbor] !== -1) continue;
          labels[neighbor] = trackRow;
          pending.push(neighbor);
        }
      }
    }
    return labels.map((label, trackRow) => {
      if (core[trackRow]) return label;
      const adjacentCoreLabels = labels.filter(
        (_, neighbor) => core[neighbor] && adjacency[trackRow][neighbor]
      );
      return adjacentCoreLabels.length ? Math.min(...adjacentCoreLabels) : -1;
    });
  });
}

/** Groups the original track rows by full sequences of BFS labels and checks interval extension. */
export function computeConvoysOracle(
  observations: readonly EncounterObservation[],
  trackCount: number,
  bucketCount: number,
  minimumGroupSize: number,
  minimumBucketCount: number
): ConvoyOracleRow[] {
  const labels = labelBucketClusters(observations, trackCount, bucketCount, minimumGroupSize);
  const rows: ConvoyOracleRow[] = [];
  for (let firstBucket = 0; firstBucket < bucketCount; firstBucket++) {
    for (
      let lastBucket = firstBucket + minimumBucketCount - 1;
      lastBucket < bucketCount;
      lastBucket++
    ) {
      const partitions = new Map<string, number[]>();
      for (let trackRow = 0; trackRow < trackCount; trackRow++) {
        const memberships = labels
          .slice(firstBucket, lastBucket + 1)
          .map(bucket => bucket[trackRow]);
        if (memberships.includes(-1)) continue;
        const signature = memberships.join(',');
        let members = partitions.get(signature);
        if (!members) {
          members = [];
          partitions.set(signature, members);
        }
        members.push(trackRow);
      }
      for (const members of partitions.values()) {
        if (members.length < minimumGroupSize) continue;
        const canExtend = (bucket: number): boolean => {
          const component = labels[bucket];
          return Boolean(
            component &&
              component[members[0]] >= 0 &&
              members.every(member => component[member] === component[members[0]])
          );
        };
        if (!canExtend(firstBucket - 1) && !canExtend(lastBucket + 1)) {
          rows.push({firstBucket, lastBucket, members});
        }
      }
    }
  }
  return rows;
}
