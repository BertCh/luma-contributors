// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type CoveragePoint = readonly [number, number];
export type CoverageRing = readonly CoveragePoint[];
type CoverageEdge = readonly [CoveragePoint, CoveragePoint];

export const ADJACENT_PARCELS = [
  [
    {
      kind: 'shell',
      vertices: [
        [0, 0],
        [4, 0],
        [5, 2],
        [4, 4],
        [0, 4],
        [0, 0]
      ]
    },
    {
      kind: 'hole',
      vertices: [
        [1, 1],
        [1, 3],
        [3, 3],
        [3, 1],
        [1, 1]
      ]
    }
  ],
  [
    {
      kind: 'shell',
      vertices: [
        [8, 0],
        [8, 4],
        [4, 4],
        [5, 2],
        [4, 0],
        [8, 0]
      ]
    }
  ]
] as const;

// Left and right lobes communicate through a corridor of height 1/4.
export const NARROW_NECK = [
  [
    {
      kind: 'shell',
      vertices: [
        [0, 0],
        [4, 0],
        [4, 2],
        [6, 2],
        [6, 0],
        [10, 0],
        [10, 4],
        [6, 4],
        [6, 2.25],
        [4, 2.25],
        [4, 4],
        [0, 4],
        [0, 0]
      ]
    }
  ]
] as const;

export const SHIFTED_SQUARE = [
  [
    {
      kind: 'shell',
      vertices: [
        [0.125, 0.125],
        [4.125, 0.125],
        [4.125, 4.125],
        [0.125, 4.125],
        [0.125, 0.125]
      ]
    }
  ]
] as const;

// Binary fractions in the fixtures make these double-precision cross products exact.
function turn(first: CoveragePoint, second: CoveragePoint, third: CoveragePoint): number {
  return (
    (second[0] - first[0]) * (third[1] - first[1]) - (second[1] - first[1]) * (third[0] - first[0])
  );
}

function samePoint(first: CoveragePoint, second: CoveragePoint): boolean {
  return first[0] === second[0] && first[1] === second[1];
}

function onEdge(point: CoveragePoint, [first, second]: CoverageEdge): boolean {
  return (
    turn(first, second, point) === 0 &&
    (point[0] - first[0]) * (point[0] - second[0]) <= 0 &&
    (point[1] - first[1]) * (point[1] - second[1]) <= 0
  );
}

function edges(ring: CoverageRing): CoverageEdge[] {
  return ring.slice(1).map((point, index) => [ring[index], point]);
}

export function signedRingArea(ring: CoverageRing): number {
  return (
    edges(ring).reduce(
      (sum, [first, second]) => sum + first[0] * second[1] - first[1] * second[0],
      0
    ) / 2
  );
}

export function locateInRing(point: CoveragePoint, ring: CoverageRing): string {
  let inside = false;
  for (const edge of edges(ring)) {
    if (onEdge(point, edge)) return 'boundary';
    const [first, second] = edge;
    if (first[1] > point[1] === second[1] > point[1]) continue;
    const crossing =
      first[0] + ((second[0] - first[0]) * (point[1] - first[1])) / (second[1] - first[1]);
    if (crossing > point[0]) inside = !inside;
  }
  return inside ? 'inside' : 'outside';
}

export function inspectRingEdges(rings: readonly CoverageRing[]) {
  let invalidContacts = 0;
  let sharedEdges = 0;
  const segments = rings.flatMap((ring, ringIndex) =>
    edges(ring).map((edge, index) => ({edge, ringIndex, index, size: ring.length - 1}))
  );
  for (const [index, first] of segments.entries()) {
    const [start, end] = first.edge;
    if (samePoint(start, end)) invalidContacts++;
    for (const second of segments.slice(index + 1)) {
      const [otherStart, otherEnd] = second.edge;
      const sameDirection = samePoint(start, otherStart) && samePoint(end, otherEnd);
      const oppositeDirection = samePoint(start, otherEnd) && samePoint(end, otherStart);
      if (first.ringIndex !== second.ringIndex && (sameDirection || oppositeDirection)) {
        sharedEdges++;
        continue;
      }
      const proper =
        turn(start, end, otherStart) * turn(start, end, otherEnd) < 0 &&
        turn(otherStart, otherEnd, start) * turn(otherStart, otherEnd, end) < 0;
      const touches = [start, end]
        .filter(point => onEdge(point, second.edge))
        .concat([otherStart, otherEnd].filter(point => onEdge(point, first.edge)));
      const commonEndpoint =
        touches.length === 2 &&
        samePoint(touches[0], touches[1]) &&
        (samePoint(touches[0], start) || samePoint(touches[0], end)) &&
        (samePoint(touches[0], otherStart) || samePoint(touches[0], otherEnd));
      const adjacent =
        second.index === first.index + 1 || (first.index === 0 && second.index === first.size - 1);
      if (
        proper ||
        (touches.length > 0 &&
          !(commonEndpoint && (first.ringIndex !== second.ringIndex || adjacent)))
      ) {
        invalidContacts++;
      }
    }
  }
  return {invalidContacts, sharedEdges};
}

export function readCoverageRings(
  positions: readonly number[],
  offsets: readonly number[]
): CoverageRing[] {
  return offsets.slice(0, -1).map((first, ring) =>
    Array.from({length: offsets[ring + 1] - first}, (_, index) => {
      const word = 2 * (first + index);
      return [positions[word], positions[word + 1]] as const;
    })
  );
}

export const SHIFTED_PARCELS = ADJACENT_PARCELS.map(feature =>
  feature.map(part => ({
    kind: part.kind,
    vertices: part.vertices.map(([x, y]) => [x === 4 || x === 5 ? x + 0.375 : x, y] as const)
  }))
);

export const SHIFTED_PARCELS_AND_SQUARE = [
  ...SHIFTED_PARCELS,
  [
    {
      kind: 'shell',
      vertices: [
        [10, 8],
        [10.25, 8],
        [14, 8],
        [14, 12],
        [10, 12],
        [10, 8]
      ]
    }
  ] as const
];

export const CANCELLATION_TRIANGLE = [
  [
    {
      kind: 'shell',
      vertices: [
        [-1, 0],
        [2 ** -25, 1],
        [1, 2],
        [-1, 0]
      ]
    }
  ]
] as const;

export const POINT_TOUCHING_TRIANGLES = [
  [
    {
      kind: 'shell',
      vertices: [
        [4, 4],
        [2, 5],
        [2, 3.5],
        [4, 4]
      ]
    }
  ],
  [
    {
      kind: 'shell',
      vertices: [
        [4, 4],
        [8, 3],
        [8, 5],
        [4, 4]
      ]
    }
  ]
] as const;

export const DISJOINT_SNAP_CONTACT = [
  [
    {
      kind: 'shell',
      vertices: [
        [0, 0],
        [4.25, 0],
        [4.25, 4],
        [0, 4],
        [0, 0]
      ]
    }
  ],
  [
    {
      kind: 'shell',
      vertices: [
        [4.375, 0],
        [8, 0],
        [8, 4],
        [4.375, 4],
        [4.375, 0]
      ]
    }
  ]
] as const;

export const WINDING_FLIP = [
  [
    {
      kind: 'shell',
      vertices: [
        [0.375, 0.375],
        [1.625, 1.375],
        [1.375, 0.625],
        [0.375, 0.375]
      ]
    }
  ]
] as const;

export const ESCAPING_HOLE = [
  [
    {
      kind: 'shell',
      vertices: [
        [0.453125, -0.453125],
        [6.453125, 11.546875],
        [6.453125, 16.546875],
        [0.453125, 4.546875],
        [0.453125, -0.453125]
      ]
    },
    {
      kind: 'hole',
      // Snap to (2,3), (4,7), (3,4), all strictly below the snapped shell's line y = 2x.
      vertices: [
        [1.5625, 3.4375],
        [3.5625, 7.4375],
        [2.5625, 4.4375],
        [1.5625, 3.4375]
      ]
    }
  ]
] as const;

// A shortcut across the base of the triangular ear sweeps over the whole hole. Both
// shell versions and their hole boundaries are separately simple and disjoint.
export const SHORTCUT_OVER_HOLE = {
  shell: [
    [0, 0],
    [8, 0],
    [8, 4],
    [6, 4],
    [4, 8],
    [2, 4],
    [0, 4],
    [0, 0]
  ],
  shortcut: [
    [0, 0],
    [8, 0],
    [8, 4],
    [6, 4],
    [2, 4],
    [0, 4],
    [0, 0]
  ],
  hole: [
    [3.75, 5],
    [4, 5.5],
    [4.25, 5],
    [3.75, 5]
  ]
} as const;

export function snapCoverageRingToUnitGrid(ring: CoverageRing): CoverageRing {
  return ring.map(([x, y]) => [Math.round(x), Math.round(y)]);
}

/** Check each shared output edge against the two original chains, in either direction. */
export function inspectSharedSourceChains(
  rings: readonly CoverageRing[],
  sources: readonly CoverageRing[]
) {
  const getChains = (ring: CoverageRing, start: CoveragePoint, end: CoveragePoint) => {
    const rows = ring.slice(0, -1);
    const snapped = snapCoverageRingToUnitGrid(rows);
    return rows.flatMap((point, index) => {
      if (!samePoint(snapped[index], start)) return [];
      const chain = [point];
      for (let step = 1; step < rows.length; step++) {
        const row = (index + step) % rows.length;
        chain.push(rows[row]);
        if (samePoint(snapped[row], end)) return [chain];
      }
      return [];
    });
  };
  let shared = 0;
  let introduced = 0;
  for (const [ring, first] of rings.entries()) {
    for (const [neighbor, second] of rings.entries()) {
      if (neighbor <= ring) continue;
      for (const [start, end] of edges(first)) {
        for (const [otherStart, otherEnd] of edges(second)) {
          const same = samePoint(start, otherStart) && samePoint(end, otherEnd);
          const reversed = samePoint(start, otherEnd) && samePoint(end, otherStart);
          if (!same && !reversed) continue;
          const firstChains = getChains(sources[ring], start, end);
          const secondChains = getChains(sources[neighbor], otherStart, otherEnd);
          const matching = firstChains.some(chain =>
            secondChains.some(
              other =>
                chain.length === other.length &&
                chain.every((point, vertex) =>
                  samePoint(point, other[reversed ? other.length - 1 - vertex : vertex])
                )
            )
          );
          if (matching) shared++;
          else introduced++;
        }
      }
    }
  }
  return {shared, introduced};
}
