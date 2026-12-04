// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createMaskPolygonScene,
  getRingSignedArea,
  polygonizeMaskOnCPU,
  type MaskPolygonScene
} from './mask-polygons-oracle';

export type Position = readonly [number, number];
export type Capacities = {polygons: number; rings: number; vertices: number};

export const STAIRCASE_MASK = createMaskPolygonScene([
  [1, 1, 2, 2],
  [1, 1, 1, 2],
  [1, 1, 1, 2],
  [1, 1, 1, 2]
]);

// The two intermediate points have distances 3 / sqrt(17) and 1 / sqrt(17) from
// the chord (2, 0)–(3, 4), so 0.8 removes both of them from the common boundary.
export const STAIRCASE_TOLERANCE = 0.8;
export const STAIRCASE_REMOVED_POINTS: readonly Position[] = [
  [2, 1],
  [3, 1]
];

export const DONUT_MASK = createMaskPolygonScene([
  [1, 1, 1, 1],
  [1, 2, 2, 1],
  [1, 2, 1, 1],
  [1, 1, 1, 1]
]);

// Douglas-Peucker keeps the two endpoints of (2, 3)–(3, 1). Both intermediate
// corners lie 1 / sqrt(5) away, while the two remaining splits exceed 0.5.
export const DONUT_TOLERANCE = 0.5;
export const DONUT_REMOVED_POINTS: readonly Position[] = [
  [2, 2],
  [3, 2]
];

export const SMALL_FEATURE_MASK = {
  ...createMaskPolygonScene([
    [1, 1, 0, 0],
    [1, 1, 0, 2],
    [0, 0, 0, 0]
  ]),
  noDataValue: 0
};

// At high tolerance the ring minimum restores the opposite corner, then the first
// equally distant corner in ring order, leaving the upper-left corner out.
export const SMALL_FEATURE_REMOVED_POINTS: readonly Position[] = [
  [0, 2],
  [3, 2]
];

export const NODATA_HOLE_MASK = {
  ...createMaskPolygonScene([
    [1, 1, 2, 2],
    [1, 0, 0, 2],
    [1, 1, 2, 2]
  ]),
  noDataValue: 0
};

export const DIAGONAL_LOBE_MASK = {
  ...createMaskPolygonScene([
    [0, 0, 1],
    [1, 1, 2],
    [1, 1, 0]
  ]),
  noDataValue: 0,
  connectivity: 8 as const
};

export const DIAGONAL_LOBE_CONTACT: Position = [2, 1];

// The 39 changes of boundary column contribute 78 interior vertices to one shared arc.
export const LONG_SHARED_ARC_MASK = {
  ...createMaskPolygonScene(
    Array.from({length: 40}, (_, row) => (row % 2 === 0 ? [1, 1, 2, 2] : [1, 1, 1, 2]))
  ),
  noDataValue: 0
};

export const THIN_CELL_WIDTH = 2 ** -80;
export const THIN_CELL_HEIGHT = 2 ** -40;
export const THIN_CELL_MASK = createMaskPolygonScene(
  [[1]],
  [THIN_CELL_WIDTH, 0, 0, 0, THIN_CELL_HEIGHT, 0]
);

function samePoint(first: Position, second: Position): boolean {
  return first[0] === second[0] && first[1] === second[1];
}

export function hasUndirectedRingEdge(
  ring: readonly Position[],
  first: Position,
  second: Position
): boolean {
  return ring.slice(1).some((end, vertex) => {
    const start = ring[vertex];
    return (
      (samePoint(start, first) && samePoint(end, second)) ||
      (samePoint(start, second) && samePoint(end, first))
    );
  });
}

/** Even-odd test for a point off the boundary, used at raster cell centers. */
export function ringContainsCellCenter(ring: readonly Position[], [x, y]: Position): boolean {
  let inside = false;
  for (let vertex = 1; vertex < ring.length; vertex++) {
    const [startX, startY] = ring[vertex - 1];
    const [endX, endY] = ring[vertex];
    if (
      startY > y !== endY > y &&
      x < startX + ((endX - startX) * (y - startY)) / (endY - startY)
    ) {
      inside = !inside;
    }
  }
  return inside;
}

/** Signed areas of the two loops delimited by visits to a single contact, in increasing order. */
export function getContactLobeSignedAreas(ring: readonly Position[], contact: Position): number[] {
  const visits = ring
    .slice(0, -1)
    .flatMap((point, vertex) => (samePoint(point, contact) ? [vertex] : []));
  if (visits.length !== 2) {
    throw new Error(`expected two visits to contact ${contact}, got ${visits.length}`);
  }
  const [first, second] = visits;
  return [
    getRingSignedArea(ring.slice(first, second + 1)),
    getRingSignedArea([...ring.slice(second, -1), ...ring.slice(0, first + 1)])
  ].sort((left, right) => left - right);
}

export function reconstructMaskRings(
  positionWords: Uint32Array,
  ringOffsets: Uint32Array,
  polygonOffsets: Uint32Array,
  count: number
): Position[][][] {
  const coordinates = new Float32Array(
    positionWords.buffer,
    positionWords.byteOffset,
    positionWords.length
  );
  return Array.from({length: count}, (_, polygon) => {
    const beginRing = polygonOffsets[polygon];
    const endRing = polygonOffsets[polygon + 1];
    return Array.from({length: endRing - beginRing}, (_, relativeRing) => {
      const ring = beginRing + relativeRing;
      const begin = ringOffsets[ring];
      const end = ringOffsets[ring + 1];
      return Array.from({length: end - begin}, (_, relativeVertex): Position => {
        const word = 2 * (begin + relativeVertex);
        return [coordinates[word], coordinates[word + 1]];
      });
    });
  });
}

/** Directed edge words shared by both features, including the edge ending at explicit closure. */
export function getSharedEdgeWords(
  positionWords: Uint32Array,
  ringOffsets: Uint32Array,
  polygonOffsets: Uint32Array
): {first: string[]; second: string[]} {
  function collect(polygon: number): string[] {
    const edges: string[] = [];
    for (let ring = polygonOffsets[polygon]; ring < polygonOffsets[polygon + 1]; ring++) {
      for (let vertex = ringOffsets[ring]; vertex + 1 < ringOffsets[ring + 1]; vertex++) {
        const word = 2 * vertex;
        edges.push(
          `${positionWords[word]},${positionWords[word + 1]}:${positionWords[word + 2]},${positionWords[word + 3]}`
        );
      }
    }
    return edges;
  }

  const first = collect(0);
  const second = collect(1);
  const reverse = (edge: string) => edge.split(':').reverse().join(':');
  const firstKeys = new Set(first);
  const secondKeys = new Set(second);
  return {
    first: first.filter(edge => secondKeys.has(reverse(edge))).sort(),
    second: second.filter(edge => firstKeys.has(reverse(edge))).sort()
  };
}

export function computeMaskSimplificationOnCPU(
  scene: MaskPolygonScene,
  capacities: Capacities,
  removed: readonly Position[] = []
) {
  const reference = polygonizeMaskOnCPU(scene);
  const positionCoordinates: number[] = [];
  const ringOffsets = [0];
  const polygonOffsets = [0];
  const polygonClassValue: number[] = [];
  const sourceFeatureRows: number[] = [];
  const sourcePolygonArea: number[] = [];
  let requiredRingCount = 0;
  let requiredVertexCount = 0;
  for (const polygon of reference) {
    const rings = polygon.rings.map(({positions}) =>
      positions.filter(
        ([x, y]) => !removed.some(([removedX, removedY]) => x === removedX && y === removedY)
      )
    );
    requiredRingCount += rings.length;
    requiredVertexCount += rings.reduce((sum, ring) => sum + ring.length, 0);
    if (
      polygonClassValue.length < capacities.polygons &&
      requiredRingCount <= capacities.rings &&
      requiredVertexCount <= capacities.vertices
    ) {
      for (const ring of rings) {
        positionCoordinates.push(...ring.flat());
        ringOffsets.push(positionCoordinates.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
      polygonClassValue.push(polygon.classValue);
      sourceFeatureRows.push(polygon.sourceRow);
      sourcePolygonArea.push(polygon.area);
    }
  }
  return {
    positions: new Uint32Array(Float32Array.from(positionCoordinates).buffer),
    ringOffsets: Uint32Array.from(ringOffsets),
    polygonOffsets: Uint32Array.from(polygonOffsets),
    polygonClassValue: Uint32Array.from(polygonClassValue),
    sourceFeatureRows: Uint32Array.from(sourceFeatureRows),
    sourcePolygonArea: new Uint32Array(Float32Array.from(sourcePolygonArea).buffer),
    count: polygonClassValue.length,
    requiredCount: reference.length,
    ringCount: ringOffsets.length - 1,
    requiredRingCount,
    vertexCount: positionCoordinates.length / 2,
    requiredVertexCount,
    overflow: Number(polygonClassValue.length < reference.length),
    complete: Number(polygonClassValue.length === reference.length)
  };
}
