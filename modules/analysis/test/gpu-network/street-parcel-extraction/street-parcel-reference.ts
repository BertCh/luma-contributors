// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Point = readonly [number, number];
export type Street = {from: number; to: number; interior?: readonly Point[]};
export type StreetScene = {nodes: readonly Point[]; streets: readonly Street[]};
export type BoundarySegment = {start: Point; end: Point; halfEdge: number};
export type Parcel = {shell: BoundarySegment[]; holes: BoundarySegment[][]};

export const RECTANGULAR_BLOCKS: StreetScene = {
  nodes: [
    [0, 0],
    [2, 0],
    [4, 0],
    [4, 2],
    [2, 2],
    [0, 2],
    [1, 1],
    [1, 0.5],
    [10, 0],
    [13, 0],
    [13, 1],
    [10, 1]
  ],
  streets: [
    {from: 0, to: 1},
    {from: 2, to: 1},
    {from: 2, to: 3},
    {from: 3, to: 4},
    {from: 4, to: 5},
    {from: 5, to: 0},
    {from: 1, to: 4},
    {from: 4, to: 6},
    {from: 6, to: 7},
    {from: 1, to: 0},
    {from: 0, to: 1},
    {from: 8, to: 9},
    {from: 9, to: 10},
    {from: 10, to: 11},
    {from: 11, to: 8}
  ]
};

export const NESTED_BLOCKS: StreetScene = {
  nodes: [
    [0, 0],
    [2, 2]
  ],
  streets: [
    {
      from: 0,
      to: 0,
      interior: [
        [8, 0],
        [8, 8],
        [0, 8]
      ]
    },
    {
      from: 1,
      to: 1,
      interior: [
        [4, 2],
        [4, 4],
        [2, 4]
      ]
    },
    {from: 0, to: 1}
  ]
};

export const TOUCHING_HOLES: StreetScene = {
  nodes: [
    [0, 0],
    [4, 0],
    [4, 4],
    [0, 4],
    [1, 1],
    [2, 1],
    [2, 2],
    [1, 2],
    [3, 2],
    [3, 3],
    [2, 3]
  ],
  streets: [
    {from: 0, to: 1},
    {from: 1, to: 2},
    {from: 2, to: 3},
    {from: 3, to: 0},
    {from: 4, to: 5},
    {from: 5, to: 6},
    {from: 6, to: 7},
    {from: 7, to: 4},
    {from: 6, to: 8},
    {from: 8, to: 9},
    {from: 9, to: 10},
    {from: 10, to: 6}
  ]
};

/** Canonical clockwise rings starting at each hole's lowest x, then lowest y. */
export const TOUCHING_HOLE_DIRECTIONS = [
  [15, 13, 11, 9],
  [23, 21, 19, 17]
];

export const SINGLE_BLOCK: StreetScene = {
  nodes: TOUCHING_HOLES.nodes.slice(0, 4),
  streets: TOUCHING_HOLES.streets.slice(0, 4)
};

const EXTREME_HEIGHT = 2 ** 30;
const EXTREME_INSET = 2 ** -80;
export const EXTREME_TRIANGLE: StreetScene = {
  nodes: [
    [EXTREME_INSET, EXTREME_HEIGHT],
    [EXTREME_HEIGHT, EXTREME_INSET],
    [EXTREME_HEIGHT / 2, EXTREME_HEIGHT / 2]
  ],
  streets: [
    {from: 0, to: 1},
    {from: 1, to: 2},
    {from: 2, to: 0}
  ]
};

export function getInsetBlocks(size: number): StreetScene {
  const inset = size / 2048;
  const far = size - inset;
  return {
    nodes: [
      [0, 0],
      [inset, inset]
    ],
    streets: [
      {
        from: 0,
        to: 0,
        interior: [
          [size, 0],
          [size, size],
          [0, size]
        ]
      },
      {
        from: 1,
        to: 1,
        interior: [
          [far, inset],
          [far, far],
          [inset, far]
        ]
      }
    ]
  };
}

export function signedArea(ring: readonly BoundarySegment[]): number {
  return ring.reduce((sum, {start, end}) => sum + start[0] * end[1] - start[1] * end[0], 0) / 2;
}

function pointKey(point: Point): string {
  return point.join(',');
}

function containsPoint(ring: readonly BoundarySegment[], point: Point): boolean {
  let inside = false;
  for (const {start, end} of ring) {
    if (start[1] > point[1] !== end[1] > point[1]) {
      const intersection =
        start[0] + ((end[0] - start[0]) * (point[1] - start[1])) / (end[1] - start[1]);
      if (point[0] < intersection) inside = !inside;
    }
  }
  return inside;
}

function splitRepeatedVertices(walk: BoundarySegment[]): BoundarySegment[][] {
  const firstVisits = new Map<string, number>();
  for (const [index, segment] of walk.entries()) {
    const key = pointKey(segment.start);
    const first = firstVisits.get(key);
    if (first !== undefined) {
      return [
        ...splitRepeatedVertices(walk.slice(first, index)),
        ...splitRepeatedVertices([...walk.slice(0, first), ...walk.slice(index)])
      ];
    }
    firstVisits.set(key, index);
  }
  return [walk];
}

/** A step shorter than the distance to every other segment stays in the incident face. */
function interiorSideProbe(
  {start, end}: BoundarySegment,
  segments: readonly BoundarySegment[]
): Point {
  const midpoint: Point = [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2];
  const length = Math.hypot(end[0] - start[0], end[1] - start[1]);
  let clearance = length / 2;
  for (const segment of segments) {
    const horizontal = segment.end[0] - segment.start[0];
    const vertical = segment.end[1] - segment.start[1];
    const displacementX = midpoint[0] - segment.start[0];
    const displacementY = midpoint[1] - segment.start[1];
    const fraction = Math.max(
      0,
      Math.min(
        1,
        (displacementX * horizontal + displacementY * vertical) / (horizontal ** 2 + vertical ** 2)
      )
    );
    const distance = Math.hypot(
      displacementX - fraction * horizontal,
      displacementY - fraction * vertical
    );
    if (distance > 0) clearance = Math.min(clearance, distance);
  }
  const step = clearance / 4;
  return [
    midpoint[0] - (step * (end[1] - start[1])) / length,
    midpoint[1] + (step * (end[0] - start[0])) / length
  ];
}

/**
 * Independent bounded-fixture oracle. Delete each undirected segment temporarily, then check
 * connectivity to find bridges. Sort the remaining vertex stars by atan2 and rotate one
 * predecessor from each twin to walk the face on its left.
 */
export function walkStreetParcels(scene: StreetScene): Parcel[] {
  const segments = new Map<string, readonly [BoundarySegment, BoundarySegment]>();
  for (const [edge, street] of scene.streets.entries()) {
    const points = [scene.nodes[street.from], ...(street.interior ?? []), scene.nodes[street.to]];
    for (let vertex = 1; vertex < points.length; vertex++) {
      const start = points[vertex - 1];
      const end = points[vertex];
      const first = pointKey(start);
      const last = pointKey(end);
      const key = [first, last].sort().join('|');
      if (first === last || segments.has(key)) continue;
      segments.set(key, [
        {start, end, halfEdge: 2 * edge},
        {start: end, end: start, halfEdge: 2 * edge + 1}
      ]);
    }
  }
  const allPairs = Array.from(segments.values());
  const pairs = allPairs.filter((pair, removedIndex) => {
    const origin = pointKey(pair[0].start);
    const destination = pointKey(pair[0].end);
    const visited = new Set([origin]);
    const queue = [origin];
    for (const vertex of queue) {
      if (vertex === destination) return true;
      for (const [index, directions] of allPairs.entries()) {
        if (index === removedIndex) continue;
        for (const direction of directions) {
          if (pointKey(direction.start) !== vertex) continue;
          const neighbor = pointKey(direction.end);
          if (!visited.has(neighbor)) {
            visited.add(neighbor);
            queue.push(neighbor);
          }
        }
      }
    }
    return false;
  });

  const stars = new Map<string, BoundarySegment[]>();
  const twins = new Map<BoundarySegment, BoundarySegment>();
  for (const [forward, reverse] of pairs) {
    twins.set(forward, reverse);
    twins.set(reverse, forward);
    for (const segment of [forward, reverse]) {
      const key = pointKey(segment.start);
      const star = stars.get(key) ?? [];
      star.push(segment);
      stars.set(key, star);
    }
  }
  const angle = ({start, end}: BoundarySegment) => Math.atan2(end[1] - start[1], end[0] - start[0]);
  for (const star of stars.values()) star.sort((first, last) => angle(first) - angle(last));

  const visited = new Set<BoundarySegment>();
  const parcels: Parcel[] = [];
  const clockwise: BoundarySegment[][] = [];
  for (const entry of twins.keys()) {
    if (visited.has(entry)) continue;
    const ring: BoundarySegment[] = [];
    let current = entry;
    do {
      if (visited.has(current)) throw new Error('Fixture rotation is not a permutation');
      visited.add(current);
      ring.push(current);
      const star = stars.get(pointKey(current.end))!;
      const twinIndex = star.indexOf(twins.get(current)!);
      current = star[(twinIndex + star.length - 1) % star.length];
    } while (current !== entry);
    for (const simple of splitRepeatedVertices(ring)) {
      const area = signedArea(simple);
      if (area > 0) parcels.push({shell: simple, holes: []});
      if (area < 0) clockwise.push(simple);
    }
  }
  const retainedSegments = pairs.map(([forward]) => forward);
  for (const hole of clockwise) {
    const point = interiorSideProbe(hole[0], retainedSegments);
    const owners = parcels.filter(parcel => containsPoint(parcel.shell, point));
    owners.sort((first, last) => signedArea(first.shell) - signedArea(last.shell));
    owners[0]?.holes.push(hole);
  }
  return parcels;
}

/** Rotate rings and sort polygons for parity without assuming the same walk entry point. */
export function summarizeParcels(parcels: readonly Parcel[]) {
  const summarizeRing = (ring: readonly BoundarySegment[]) => {
    const rows = ring.map(({start, halfEdge}) => [...start, halfEdge]);
    const first = rows.reduce(
      (best, current, index) =>
        current[0] < rows[best][0] || (current[0] === rows[best][0] && current[1] < rows[best][1])
          ? index
          : best,
      0
    );
    return [...rows.slice(first), ...rows.slice(0, first)];
  };
  return parcels
    .map(({shell, holes}) => ({
      shell: summarizeRing(shell),
      holes: holes
        .map(summarizeRing)
        .sort((first, last) => first[0][0] - last[0][0] || first[0][1] - last[0][1])
    }))
    .sort(
      (first, last) => first.shell[0][0] - last.shell[0][0] || first.shell[0][1] - last.shell[0][1]
    );
}
