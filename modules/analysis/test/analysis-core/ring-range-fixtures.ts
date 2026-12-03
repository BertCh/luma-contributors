// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import type {GPUSegmentRingAssemblyProps} from '../../src/analysis-core/ring-assembly/segment-ring-assembly-types';
import type {RingPoint, RingSegment} from './ring-range-oracle';

export const EXTREME_RING_COORDINATE = 2 ** 127;
export const RING_TURN_SPACING = 2 ** -100;

export function createExtentRing(magnitude: number, subdivided = false): RingPoint[] {
  // The six-vertex case is B7-RING-01. Thirty-two subdivisions per horizontal edge put
  // the long case on both the cooperative ring-stats path and the wide kernel's second lap.
  const divisions = subdivided ? 32 : 2;
  const horizontal = Array.from(
    {length: divisions + 1},
    (_, index) => magnitude * (2 * (index / divisions) - 1)
  );
  return [
    ...horizontal.map((value): RingPoint => [value, 0]),
    ...horizontal.reverse().map((value): RingPoint => [value, 1 / 4])
  ];
}

export function createNestedRings(mirror: number): RingPoint[][] {
  const magnitude = EXTREME_RING_COORDINATE;
  const outer: RingPoint[] = [
    [-1.5 * magnitude, -1 / 4],
    [1.5 * magnitude, -1 / 4],
    [1.5 * magnitude, 1 / 4],
    [-1.5 * magnitude, 1 / 4]
  ];
  const inner: RingPoint[] = [
    [-1.25 * magnitude, -1 / 8],
    [1.25 * magnitude, -1 / 8],
    [1.25 * magnitude, 1 / 8],
    [-1.25 * magnitude, 1 / 8]
  ];
  // The hole's first edge has x = 2^127. Its unscaled midpoint sum overflows.
  const hole: RingPoint[] = [
    [magnitude, -1 / 32],
    [magnitude, 1 / 32],
    [1.125 * magnitude, 1 / 32],
    [1.125 * magnitude, -1 / 32]
  ];
  return mirrorRings([outer, hole, inner], mirror);
}

export function createTouchingRings(mirror: number): RingPoint[][] {
  const magnitude = EXTREME_RING_COORDINATE;
  const spacing = RING_TURN_SPACING;
  // Both wedges leave the common vertex in directions which round to the same float32 vector.
  // For the second wedge, the tighter continuation is the higher-index outgoing edge.
  const rings: RingPoint[][] = [
    [
      [magnitude, magnitude],
      [0, 2 * spacing],
      [0, spacing]
    ],
    [
      [magnitude, magnitude],
      [2 * spacing, 0],
      [4 * spacing, 0]
    ]
  ];
  return mirrorRings(rings, mirror);
}

function mirrorRings(rings: RingPoint[][], mirror: number): RingPoint[][] {
  return rings.map(ring =>
    ring.map(([horizontal, vertical]): RingPoint => [mirror * horizontal, vertical])
  );
}

export function getRingSegments(ring: readonly RingPoint[], closed = true): RingSegment[] {
  return ring.slice(0, closed ? ring.length : -1).map(([startX, startY], index) => {
    const [endX, endY] = ring[(index + 1) % ring.length];
    return [startX, startY, endX, endY];
  });
}

export type RingRangeAllocate = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
  name: string,
  format: Format,
  length: number,
  values?: readonly number[]
) => GraphDataView<Format>;

export function createRingRangeProps(
  allocate: RingRangeAllocate,
  rings: readonly (readonly RingSegment[])[],
  options: Pick<
    GPUSegmentRingAssemblyProps,
    | 'vertexTolerance'
    | 'spatialContext'
    | 'interiorSide'
    | 'splitTouchingRings'
    | 'cancelOpposingSegments'
    | 'pairedOpposites'
  > & {
    grouped?: boolean;
  } = {}
) {
  const {grouped, ...props} = options;
  const endpoints = rings.flat();
  const ringCapacity = rings.length + 1;
  const vertexCapacity = endpoints.length + ringCapacity;
  const scalar = (name: string) => allocate(name, 'uint32', 1);
  const groups = grouped
    ? allocate(
        'groups',
        'uint32',
        endpoints.length,
        rings.flatMap((ring, index) => ring.map(() => index))
      )
    : undefined;
  const output = {
    positions: allocate('positions', 'float32x2', vertexCapacity),
    ringOffsets: allocate('ring-offsets', 'uint32', ringCapacity + 1),
    ringAreas: allocate('areas', 'float32', ringCapacity),
    ringIsHole: allocate('is-hole', 'uint32', ringCapacity),
    ringShells: allocate('shells', 'uint32', ringCapacity),
    ringGroups: groups && allocate('ring-groups', 'uint32', ringCapacity),
    segmentRings: allocate('segment-rings', 'uint32', endpoints.length),
    segmentVertices: allocate('segment-vertices', 'uint32', endpoints.length),
    segmentFlags: allocate('flags', 'uint32', endpoints.length),
    polygons: {
      kind: 'polygons' as const,
      positions: allocate('polygon-positions', 'float32x2', vertexCapacity),
      ringOffsets: allocate('polygon-ring-offsets', 'uint32', ringCapacity + 1),
      polygonOffsets: allocate('polygon-offsets', 'uint32', ringCapacity + 1),
      featureOffsets: allocate('feature-offsets', 'uint32', ringCapacity + 1),
      shellGroups: groups && allocate('shell-groups', 'uint32', ringCapacity)
    },
    status: {
      count: scalar('count'),
      overflow: scalar('overflow'),
      requiredCount: scalar('required'),
      complete: scalar('complete'),
      candidateOverflow: scalar('candidate-loss'),
      openSegmentCount: scalar('open'),
      touchingSegmentCount: scalar('touching'),
      polygonCount: scalar('polygon-count')
    }
  };
  return {
    ...props,
    id: 'ring-range',
    endpoints: allocate('endpoints', 'float32x4', endpoints.length, endpoints.flat()),
    groups,
    output
  };
}
