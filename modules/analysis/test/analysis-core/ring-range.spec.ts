// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {getExactFloat32ProductWGSL} from '../../src/analysis-core/kernels/exact-float32-product-wgsl';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {UINT64_WGSL} from '../../src/analysis-core/kernels/uint64-wgsl';
import {createWGSLKernelNode} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUSegmentRingAssembly,
  GPU_SEGMENT_RING_ASSEMBLY_FLAG_DANGLING,
  GPU_SEGMENT_RING_ASSEMBLY_FLAG_TOUCHING,
  GPU_SEGMENT_RING_ASSEMBLY_NONE
} from '../../src/analysis-core/ring-assembly/gpu-segment-ring-assembly';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  createEqualAreaShells,
  createExtentRing,
  createMixedShellAreaTieRings,
  createNestedRings,
  createRingRangeProps,
  createShellAreaTieRings,
  createTouchingRings,
  EXTREME_RING_COORDINATE,
  getRingSegments,
  SHELL_AREA_TIE_CASES,
  type RingRangeAllocate
} from './ring-range-fixtures';
import {getRingTopology, type RingPoint, type RingSegment} from './ring-range-oracle';

async function runRingAssembly(
  rings: readonly (readonly RingSegment[])[],
  options: Parameters<typeof createRingRangeProps>[2],
  planningBindingLimit?: number
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const allocate: RingRangeAllocate = (name, format, length, values) => {
    const width = format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1;
    const buffer = values
      ? createInputBuffer(
          device,
          format === 'uint32' ? Uint32Array.from(values) : Float32Array.from(values)
        )
      : createOutputBuffer(device, length * width);
    const view = importGraphBuffer(graph, name, buffer, format, length);
    buffers.set(view, buffer);
    return view;
  };
  try {
    const props = createRingRangeProps(allocate, rings, options);
    const limitsDescriptor = Object.getOwnPropertyDescriptor(device, 'limits');
    try {
      if (planningBindingLimit !== undefined) {
        Object.defineProperty(device, 'limits', {
          configurable: true,
          value: new Proxy(device.limits, {
            get: (target, property) =>
              property === 'maxStorageBufferBindingSize'
                ? planningBindingLimit
                : Reflect.get(target, property, target)
          })
        });
      }
      graph.add(new GPUSegmentRingAssembly(props));
    } finally {
      if (planningBindingLimit !== undefined) {
        if (limitsDescriptor) Object.defineProperty(device, 'limits', limitsDescriptor);
        else Reflect.deleteProperty(device, 'limits');
      }
    }
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const {output} = props;
      const read = (view: GraphDataView<'uint32'>) => readUint32(buffers.get(view)!, view.length);
      const [count] = await read(output.status.count);
      const ringOffsets = await read(output.ringOffsets);
      const positions = count
        ? await readFloat32(buffers.get(output.positions)!, 2 * ringOffsets[count])
        : [];
      const [polygonCount] = await read(output.status.polygonCount);
      const polygonOffsets = await read(output.polygons.polygonOffsets);
      const polygonRingOffsets = await read(output.polygons.ringOffsets);
      const polygonVertexCount = polygonRingOffsets[polygonOffsets[polygonCount]];
      const polygonPositionWords = polygonVertexCount
        ? await readUint32(buffers.get(output.polygons.positions)!, 2 * polygonVertexCount)
        : [];
      return {
        count,
        ringOffsets,
        positions,
        areas: (await readFloat32(buffers.get(output.ringAreas)!, output.ringAreas.length)).slice(
          0,
          count
        ),
        holes: (await read(output.ringIsHole)).slice(0, count),
        shells: (await read(output.ringShells)).slice(0, count),
        ringGroups: output.ringGroups ? (await read(output.ringGroups)).slice(0, count) : [],
        segmentRings: await read(output.segmentRings),
        segmentVertices: await read(output.segmentVertices),
        segmentFlags: await read(output.segmentFlags),
        polygonOffsets,
        polygonRingOffsets,
        polygonCount,
        polygonPositionWords,
        required: (await read(output.status.requiredCount))[0],
        overflow: (await read(output.status.overflow))[0],
        complete: (await read(output.status.complete))[0],
        candidateOverflow: (await read(output.status.candidateOverflow))[0],
        open: (await read(output.status.openSegmentCount))[0],
        touching: (await read(output.status.touchingSegmentCount))[0]
      };
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers.values()) buffer.destroy();
    device.destroy();
  }
}

function getFloatWords(values: readonly number[]): number[] {
  return Array.from(new Uint32Array(Float32Array.from(values).buffer));
}

function expectClosedRings(
  result: Awaited<ReturnType<typeof runRingAssembly>>,
  rings: readonly (readonly RingPoint[])[],
  shellSign: 1 | -1 = 1
) {
  const oracle = getRingTopology(rings, shellSign);
  const closedRings = rings.map(ring => [...ring, ring[0]]);
  const offsets = [0];
  for (const ring of closedRings) offsets.push(offsets[offsets.length - 1] + ring.length);
  const hasAreaOverflow = oracle.areas.some(({overflow}) => overflow);
  expect(result.count).toBe(rings.length);
  expect(result.required).toBe(rings.length);
  expect(result.ringOffsets).toEqual(
    Array.from(
      {length: result.ringOffsets.length},
      (_, index) => offsets[Math.min(index, rings.length)]
    )
  );
  expect(result.positions).toEqual(closedRings.flat(2).map(Math.fround));
  expect(result.holes).toEqual(oracle.holes);
  expect(result.shells).toEqual(oracle.shells);
  expect(result.areas).toEqual(oracle.areas.map(({area}) => area));
  expect(result.overflow).toBe(Number(hasAreaOverflow));
  expect(result.complete).toBe(Number(!hasAreaOverflow));
  expect(result.candidateOverflow).toBe(0);
  expect(result.open).toBe(0);
}

function expectPolygonRingOrder(
  result: Awaited<ReturnType<typeof runRingAssembly>>,
  rings: readonly (readonly RingPoint[])[],
  order: readonly number[]
) {
  expect(result.polygonPositionWords).toEqual(
    getFloatWords(order.flatMap(ring => rings[ring].flat()))
  );
}

it.each([
  [2 ** 127, false],
  [3 * 2 ** 126, false],
  [2 ** 127, true]
] as const)('closes the B7 extent at ±%s with subdivided=%s', async (magnitude, subdivided) => {
  const ring = createExtentRing(magnitude, subdivided);
  const result = await runRingAssembly([getRingSegments(ring)], {vertexTolerance: 1 / 64});
  expectClosedRings(result, [ring]);
  expect(result.polygonCount).toBe(1);
});

it('pins the pre-change cooperative words for an ordinary 66-edge rectangle', async () => {
  const ring = createExtentRing(16, true);
  const result = await runRingAssembly([getRingSegments(ring)], {vertexTolerance: 1 / 64});
  // With the old anchored shoelace reduction, the right edge contributes 8 to twice the area,
  // the 32 top edges contribute 1/4 each, and other edges contribute zero. The sum and every
  // intermediate are exact. Lane 0's second edge is the final top edge, so omitting it loses 1/4.
  expectClosedRings(result, [ring]);
  expect(getFloatWords(result.areas)).toEqual([0x41000000]);
  expect(getFloatWords(result.positions)).toEqual(getFloatWords([...ring, ring[0]].flat()));
  expect(result.ringOffsets).toEqual([0, 67, 67]);
  expect(result.segmentVertices).toEqual(ring.map((_, index) => index));
  expect(result.segmentFlags).toEqual(ring.map(() => 0));
  expect(result.touching).toBe(0);
});

it('keeps the ordinary ring words when a distant group uses wide coordinates', async () => {
  const ordinary: RingSegment[] = [
    [-4, 4, 1, 0],
    [-(2 ** -30), 0, 4, 4],
    [4, 4, -4, 4]
  ];
  const wide = 2 ** 46;
  const farRight = wide + 2 ** 24;
  const distant: RingPoint[] = [
    [wide, 0],
    [farRight, 0],
    [farRight, 4],
    [wide, 4]
  ];
  const options = {vertexTolerance: 1, grouped: true};
  const local = await runRingAssembly([ordinary], options);
  const combined = await runRingAssembly([ordinary, getRingSegments(distant)], options);
  expect(local.count).toBe(1);
  expect(combined.count).toBe(2);
  // The old subtraction rounds 1 + 2^-30 to 1. Neither scene should open that gap.
  expect(local.ringOffsets).toEqual([0, 4, 4]);
  expect(combined.ringOffsets.slice(0, 2)).toEqual(local.ringOffsets.slice(0, 2));
  expect(getFloatWords(combined.positions.slice(0, 8))).toEqual(getFloatWords(local.positions));
  expect(getFloatWords(combined.areas.slice(0, 1))).toEqual(getFloatWords(local.areas));
  expect(combined.holes.slice(0, 1)).toEqual(local.holes);
  expect(combined.shells.slice(0, 1)).toEqual(local.shells);
  expect(combined.ringGroups).toEqual([0, 1]);
  expect(combined.segmentRings.slice(0, 3)).toEqual(local.segmentRings);
  expect(combined.segmentVertices.slice(0, 3)).toEqual(local.segmentVertices);
  expect(combined.segmentFlags.slice(0, 3)).toEqual(local.segmentFlags);
  expect([local.open, local.overflow, local.candidateOverflow, local.complete]).toEqual([
    0, 0, 0, 1
  ]);
  expect([combined.open, combined.overflow, combined.candidateOverflow, combined.complete]).toEqual(
    [0, 0, 0, 1]
  );
});

it.each([1, -1] as const)('preserves shell nesting and orientation in mirror %s', async mirror => {
  const rings = createNestedRings(mirror);
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 1 / 128,
      interiorSide: mirror > 0 ? 'left' : 'right'
    }
  );
  expectClosedRings(result, rings, mirror);
  expect(result.shells).toEqual([0, 2, 2]);
  expect(result.polygonCount).toBe(2);
  expect(result.polygonOffsets).toEqual([0, 1, 3, 3, 3]);
  expect(result.polygonRingOffsets).toEqual([0, 4, 8, 12, 12]);
  expectPolygonRingOrder(result, rings, [0, 2, 1]);
});

it('distinguishes probes on opposite sides of an extreme diagonal within the same shell box', async () => {
  const magnitude = EXTREME_RING_COORDINATE;
  const spacing = 2 ** -60;
  const shell: RingPoint[] = [
    [-magnitude, -magnitude],
    [magnitude, -magnitude],
    [magnitude, magnitude]
  ];
  const exterior: RingPoint[] = [
    [0, spacing],
    [0, 2 * spacing],
    [spacing, 2 * spacing]
  ];
  const interior: RingPoint[] = [
    [0, -2 * spacing],
    [0, -spacing],
    [spacing, -spacing]
  ];
  const rings = [shell, exterior, interior];
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 2 ** -65
    }
  );
  expectClosedRings(result, rings);
  expect(result.shells).toEqual([0, GPU_SEGMENT_RING_ASSEMBLY_NONE, 0]);
  expect(result.polygonOffsets).toEqual([0, 2, 2, 2, 2]);
});

it.each([
  1, -1
] as const)('breaks a rounded turn tie with a nonzero exact residual in mirror %s', async mirror => {
  const rings = createTouchingRings(mirror);
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 2 ** -110,
      interiorSide: mirror > 0 ? 'left' : 'right',
      splitTouchingRings: false
    }
  );
  expectClosedRings(result, rings, mirror);
  expect(result.segmentRings).toEqual([0, 0, 0, 1, 1, 1]);
  expect(result.segmentFlags).toEqual([
    0,
    0,
    GPU_SEGMENT_RING_ASSEMBLY_FLAG_TOUCHING,
    0,
    0,
    GPU_SEGMENT_RING_ASSEMBLY_FLAG_TOUCHING
  ]);
  expect(result.touching).toBe(2);
});

it('rescales the derived tolerance before matching a gap, and flags only the oversized area', async () => {
  const magnitude = EXTREME_RING_COORDINATE;
  const ring: RingPoint[] = [
    [-magnitude, -magnitude],
    [2 ** 106, -magnitude],
    [magnitude, -magnitude],
    [magnitude, magnitude],
    [-magnitude, magnitude]
  ];
  const [first, ...others] = getRingSegments(ring);
  // The exact default tolerance is 2^128 * 2^-21 = 2^107. A broad bucket alone
  // would also accept the 2^108 gap, which must leave the chain open.
  const accepted: RingSegment[] = [[first[0], first[1], 0, first[3]], ...others];
  const closed = await runRingAssembly([accepted], {});
  expectClosedRings(closed, [ring]);
  expect(closed.polygonCount).toBe(1);

  const rejected: RingSegment[] = [[first[0], first[1], -(3 * 2 ** 106), first[3]], ...others];
  const open = await runRingAssembly([rejected], {});
  expect(open.count).toBe(0);
  expect(open.required).toBe(0);
  expect(open.overflow).toBe(0);
  expect(open.open).toBe(rejected.length);
  expect(open.candidateOverflow).toBe(1);
  expect(open.complete).toBe(0);
  expect(open.segmentRings).toEqual(rejected.map(() => GPU_SEGMENT_RING_ASSEMBLY_NONE));
});

it('publishes zero area for an out-and-back ring and leaves it out of polygons', async () => {
  const magnitude = EXTREME_RING_COORDINATE;
  const ring: RingPoint[] = [
    [-magnitude, 0],
    [magnitude, 0]
  ];
  const result = await runRingAssembly([getRingSegments(ring)], {vertexTolerance: 1 / 64});
  expectClosedRings(result, [ring]);
  expect(result.polygonCount).toBe(0);
});

it('retains represented subnormal ordinates and their contribution to an extreme ring', async () => {
  const magnitude = EXTREME_RING_COORDINATE;
  const height = 2 ** -147;
  const ring: RingPoint[] = [
    [-magnitude, 0],
    [magnitude, 0],
    [magnitude, height],
    [-magnitude, height]
  ];
  const result = await runRingAssembly([getRingSegments(ring)], {vertexTolerance: 2 ** -149});
  expectClosedRings(result, [ring]);
  expect(result.areas).toEqual([2 ** -19]);
  expect(result.polygonCount).toBe(1);
});

it('retains a subnormal-height hole inside a separate wide shell', async () => {
  const magnitude = EXTREME_RING_COORDINATE;
  const height = 2 ** -147;
  const width = 2 ** 30;
  const shell: RingPoint[] = [
    [-magnitude, -1 / 8],
    [magnitude, -1 / 8],
    [magnitude, 1 / 8],
    [-magnitude, 1 / 8]
  ];
  const hole: RingPoint[] = [
    [0, 0],
    [0, height],
    [width, height],
    [width, 0]
  ];
  const rings = [shell, hole];
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 2 ** -149
    }
  );
  expectClosedRings(result, rings);
  expect(result.areas).toEqual([2 ** 126, -(2 ** -117)]);
  expect(result.shells).toEqual([0, 0]);
  expect(result.polygonOffsets).toEqual([0, 2, 2, 2]);
  expect(result.polygonRingOffsets).toEqual([0, 4, 8, 8]);
});

it('keeps the exact side of a subnormal wall whose box has ordinary extrema', async () => {
  const wall = 2 ** -147;
  const shell: RingPoint[] = [
    [-2, -2],
    [2, -2],
    [2, -1],
    [wall, -1],
    [wall, 1],
    [2, 1],
    [2, 2],
    [-2, 2]
  ];
  const hole: RingPoint[] = [
    [0, 1 / 2],
    [0, -1 / 2],
    [-1 / 2, -1 / 2],
    [-1 / 2, 1 / 2]
  ];
  const rings = [shell, hole];
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 2 ** -149
    }
  );
  // The hole's downward probe points right, but remains strictly left of the wall.
  // Treating the wall as x=0 would put the same side probe outside.
  expectClosedRings(result, rings);
  expect(result.shells).toEqual([0, 0]);
  expect(result.polygonOffsets).toEqual([0, 2, 2, 2]);
});

it('assigns a hole to the smaller saturated shell at the higher ring index', async () => {
  const magnitude = EXTREME_RING_COORDINATE;
  const outer: RingPoint[] = [
    [-magnitude, -magnitude],
    [magnitude, -magnitude],
    [magnitude, magnitude],
    [-magnitude, magnitude]
  ];
  const inner: RingPoint[] = [
    [0, -magnitude],
    [magnitude, 0],
    [0, magnitude],
    [-magnitude, 0]
  ];
  const hole: RingPoint[] = [
    [0, 0],
    [0, 1],
    [1, 1],
    [1, 0]
  ];
  const rings = [outer, inner, hole];
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 1 / 64
    }
  );
  const maximum = (2 ** 24 - 1) * 2 ** 104;
  // The diamond has half the exact area of the square, with identical bounds and area words.
  expectClosedRings(result, rings);
  expect(getFloatWords(result.areas)).toEqual(getFloatWords([maximum, maximum, -1]));
  expect(result.shells).toEqual([0, 1, 1]);
  expect(result.polygonCount).toBe(2);
  expect(result.polygonOffsets).toEqual([0, 1, 3, 3, 3]);
  expect(result.polygonRingOffsets).toEqual([0, 4, 8, 12, 12]);
});

it.each(
  SHELL_AREA_TIE_CASES
)('compares shell keys for 2^$exponent, shift $secondShift, mirror $mirror', async ({
  exponent,
  secondShift,
  mirror,
  owner
}) => {
  // The finite case straddles a power of two, so its smaller key has larger low words.
  // The mirrored saturated case differs below float64 resolution. Opposite nonzero shifts
  // give genuinely equal areas without shared endpoints.
  const rings = createShellAreaTieRings(2 ** exponent, secondShift, mirror);
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 1 / 64,
      interiorSide: mirror === 1 ? 'left' : 'right'
    }
  );
  expectClosedRings(result, rings, mirror);
  const [firstAreaWord, secondAreaWord] = getFloatWords(result.areas);
  expect(firstAreaWord).toBe(secondAreaWord);
  expect(result.shells).toEqual([0, 1, owner]);
  expect(result.polygonOffsets).toEqual([0, owner === 0 ? 2 : 1, 3, 3, 3]);
  expectPolygonRingOrder(result, rings, owner === 0 ? [0, 2, 1] : [0, 1, 2]);
});

it('keeps the smaller unequal shell when it has the lower index', async () => {
  const [larger, smaller, hole] = createShellAreaTieRings(2 ** 46, [2, -1], 1);
  const rings = [smaller, larger, hole];
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 1 / 64
    }
  );
  expectClosedRings(result, rings);
  expect(result.shells).toEqual([0, 1, 0]);
  expectPolygonRingOrder(result, rings, [0, 2, 1]);
});

it('chooses the earlier ring index when the equal-area shell is visited second', async () => {
  const rings = createEqualAreaShells();
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 1 / 64
    }
  );
  // Both centers have y=0. Morton order visits the negative-x center of ring 1 first.
  expectClosedRings(result, rings);
  expect(result.shells).toEqual([0, 1, 0]);
  expectPolygonRingOrder(result, rings, [0, 2, 1]);
});

it('uses the documented ring-index fallback on a mixed ordinary and wide area tie', async () => {
  const rings = createMixedShellAreaTieRings();
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {
      vertexTolerance: 2 ** -18
    }
  );
  expect(result.count).toBe(3);
  expect(result.areas).toEqual([4, 4, -1 / 4]);
  expect(result.holes).toEqual([0, 0, 1]);
  expect(result.shells).toEqual([0, 1, 0]);
  expect(result.overflow).toBe(0);
  expectPolygonRingOrder(result, rings, [0, 2, 1]);
});

it('compares exact keys split across the records, offsets and BVH leaf ID bindings', async () => {
  const magnitude = EXTREME_RING_COORDINATE;
  const half = magnitude / 2;
  const outer: RingPoint[] = [
    [-magnitude, -magnitude],
    [half, -magnitude],
    [magnitude, -magnitude],
    [magnitude, half],
    [magnitude, magnitude],
    [-half, magnitude],
    [-magnitude, magnitude],
    [-magnitude, -half]
  ];
  const inner: RingPoint[] = [
    [0, -magnitude],
    [magnitude, 0],
    [0, magnitude],
    [-magnitude, 0]
  ];
  const hole: RingPoint[] = [
    [0, 0],
    [0, 1],
    [1, 1],
    [1, 0]
  ];
  const rings = [outer, hole, inner];
  const result = await runRingAssembly(
    rings.map(ring => getRingSegments(ring)),
    {vertexTolerance: 1 / 64, reservedRingCapacity: 16},
    256
  );
  // Key slots 0 and 4 occupy words 0–18 and 76–94. The limits split the key stream
  // after word 15 and word 62, placing the inner key in the leaf-ID suffix.
  expectClosedRings(result, rings);
  expect(result.shells).toEqual([0, 2, 2]);
  expectPolygonRingOrder(result, rings, [0, 2, 1]);
});

it.each([1, -1] as const)('keeps the unbounded reverse walk unowned in mirror %s', async mirror => {
  const magnitude = EXTREME_RING_COORDINATE;
  const boundary: RingPoint[] = [
    [mirror * magnitude, 0],
    [mirror * magnitude, 1 / 4],
    [-mirror * magnitude, 1 / 4],
    [-mirror * magnitude, 0]
  ];
  const bidirected = getRingSegments(boundary).flatMap((edge): RingSegment[] => [
    edge,
    [edge[2], edge[3], edge[0], edge[1]]
  ]);
  const result = await runRingAssembly([bidirected.slice(0, 4), bidirected.slice(4)], {
    vertexTolerance: 1 / 64,
    interiorSide: mirror > 0 ? 'left' : 'right',
    pairedOpposites: true,
    splitTouchingRings: false
  });
  // The reverse walk starts down the same vertical edge as the first upward shell edge.
  // The horizontal ray straddles that edge, so the symbolic normal decides whether it
  // crosses. The probe is just outside the rectangle for either handedness setting.
  expect(result.count).toBe(2);
  expect(result.ringOffsets).toEqual([0, 5, 10, 10]);
  expect(result.areas).toEqual([mirror * 2 ** 126, -mirror * 2 ** 126]);
  expect(result.holes).toEqual([0, 1]);
  expect(result.shells).toEqual([0, GPU_SEGMENT_RING_ASSEMBLY_NONE]);
  expect(result.segmentRings).toEqual([0, 1, 0, 1, 0, 1, 0, 1]);
  expect(result.polygonCount).toBe(1);
  expect(result.overflow).toBe(0);
  expect(result.open).toBe(0);
});

it.each([
  0,
  -(2 ** -30)
])('uses the exact area at the overflow boundary for bottom=%s', async bottom => {
  const magnitude = EXTREME_RING_COORDINATE;
  const top = 1 - 2 ** -24;
  const ring: RingPoint[] = [
    [-magnitude, bottom],
    [magnitude, bottom],
    [magnitude, top],
    [-magnitude, top]
  ];
  const result = await runRingAssembly([getRingSegments(ring)], {vertexTolerance: 2 ** -32});
  expectClosedRings(result, [ring]);
  // Width 2^128 times height 1 - 2^-24 is exactly the largest finite word. The second
  // case adds just 2^98 to the exact area, so both publish that word but only it overflows.
  expect(result.areas).toEqual([(2 ** 24 - 1) * 2 ** 104]);
  expect(result.overflow).toBe(Number(bottom !== 0));
});

it.each([
  false,
  true
])('rejects a two-edge NaN cycle with cancellation=%s', async cancelOpposingSegments => {
  const invalid: RingSegment[] = [
    [0, 0, NaN, 0],
    [NaN, 0, 0, 0]
  ];
  const result = await runRingAssembly([invalid], {
    vertexTolerance: 1 / 64,
    cancelOpposingSegments
  });
  expect(result.count).toBe(0);
  expect(result.required).toBe(0);
  expect(result.overflow).toBe(1);
  expect(result.open).toBe(2);
  expect(result.complete).toBe(0);
  expect(result.segmentRings).toEqual(invalid.map(() => GPU_SEGMENT_RING_ASSEMBLY_NONE));
  expect(result.segmentFlags).toEqual(invalid.map(() => GPU_SEGMENT_RING_ASSEMBLY_FLAG_DANGLING));
});

it('derives the same default tolerance with a leading or trailing non-finite row', async () => {
  const invalid: RingSegment = [NaN, 0, 8, 8];
  const finite: RingSegment[] = [
    [0, 0, 1, 0],
    [1 + 2 ** -23, 0, 0, 1],
    [0, 1, 0, 0]
  ];
  const leading = await runRingAssembly([[invalid, ...finite]], {});
  const trailing = await runRingAssembly([[...finite, invalid]], {});
  for (const result of [leading, trailing]) {
    expect(result.count).toBe(1);
    expect(result.ringOffsets).toEqual([0, 4, 4]);
    expect(result.open).toBe(1);
    expect(result.overflow).toBe(1);
  }
  expect(leading.positions).toEqual(trailing.positions);
  expect(leading.segmentRings).toEqual([GPU_SEGMENT_RING_ASSEMBLY_NONE, 0, 0, 0]);
  expect(trailing.segmentRings).toEqual([0, 0, 0, GPU_SEGMENT_RING_ASSEMBLY_NONE]);
});

it.each([18, 19])('shares factored products and signed carries in %s words', async wordCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const factor = wordCount === 18 ? 2 ** 20 + 1 : 0xffffffff;
  const maximum = 0x7f7fffff;
  const terms = createInputBuffer(
    device,
    new Uint32Array([
      // The first sum cancels products spanning three words before adding three subnormal units.
      maximum,
      maximum,
      factor,
      0,
      maximum,
      maximum,
      factor,
      1,
      1,
      0x3f800000,
      3,
      0,
      // The second sum borrows across the low words before adding a minimum product.
      maximum,
      0xff7fffff,
      factor,
      0,
      1,
      1,
      1,
      0,
      maximum,
      maximum,
      0,
      0
    ])
  );
  const output = createOutputBuffer(device, 2 * wordCount);
  try {
    const termView = importGraphBuffer(graph, 'exact-product-terms', terms, 'uint32', 24);
    const resultView = importGraphBuffer(
      graph,
      'exact-product-words',
      output,
      'uint32',
      2 * wordCount
    );
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'exact-product-probe',
        operation: 'test',
        bindings: [
          {name: 'terms', view: termView, type: 'u32', access: 'read'},
          {name: 'words', view: resultView, type: 'u32', access: 'read_write'}
        ],
        invocationCount: 2,
        declarations: `${UINT64_WGSL}\n${getExactFloat32ProductWGSL(wordCount)}`,
        body: `var sum: array<u32, ${wordCount}>;
  for (var term = 0u; term < 3u; term++) {
    let offset = termsOffset + 4u * (3u * index + term);
    addExactFloat32Product(&sum, terms[offset], terms[offset + 1u], terms[offset + 2u], terms[offset + 3u] != 0u);
  }
  for (var word = 0u; word < ${wordCount}u; word++) {
    words[wordsOffset + ${wordCount}u * index + word] = sum[word];
  }`
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const scaledMaximumProduct = ((2n ** 24n - 1n) ** 2n * BigInt(factor)) << 506n;
      const expected = [3n << 149n, 1n - scaledMaximumProduct].flatMap(sum =>
        Array.from({length: wordCount}, (_, word) =>
          Number((sum >> BigInt(32 * word)) & 0xffffffffn)
        )
      );
      expect(await readUint32(output, 2 * wordCount)).toEqual(expected);
    } finally {
      compiled.destroy();
    }
  } finally {
    output.destroy();
    terms.destroy();
    device.destroy();
  }
});
