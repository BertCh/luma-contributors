// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {Buffer} from 'node:buffer';
import {Buffer as GPUBuffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSegmentRingAssembly} from '../../src/analysis-core/ring-assembly/gpu-segment-ring-assembly';
import {GPUPolygonize} from '../../src/gpu-spatial-analysis/geometry-topology/gpu-polygonize';
import {createReviewPolygonizeProps} from '../gpu-spatial-analysis/geometry-topology/polygonize-review-output-oracles-fixtures';
import {useCPUExecutorTestHooks} from '../gpu-spatial-analysis/segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../utils/gpu-contributor-test-utils';
import {
  createExtentRing,
  createEqualAreaShells,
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
import {
  compareRingTurns,
  getExpectedRingArea,
  getRingTopology,
  getTwiceRingArea,
  type RingSegment
} from './ring-range-oracle';

useCPUExecutorTestHooks();

it('checks the oracle on the B7 rectangle and exact endpoint orientation at both signs', () => {
  const magnitude = EXTREME_RING_COORDINATE;
  const extentRing = createExtentRing(magnitude);
  expect(Math.fround(extentRing[2][0] - extentRing[0][0])).toBe(Infinity);
  expect(getTwiceRingArea(extentRing)).toBe(2n ** 425n);
  expect(getExpectedRingArea(getTwiceRingArea(extentRing))).toEqual({
    area: 2 ** 126,
    overflow: false
  });
  expect(getExpectedRingArea(getTwiceRingArea([...extentRing].reverse()))).toEqual({
    area: -(2 ** 126),
    overflow: false
  });
  expect(
    getTwiceRingArea([
      [-magnitude, 0],
      [magnitude, 0]
    ])
  ).toBe(0n);
  expect(getExpectedRingArea(2n ** 427n)).toEqual({
    area: (2 ** 24 - 1) * 2 ** 104,
    overflow: true
  });
  const largestArea = (2n ** 24n - 1n) * 2n ** 403n;
  expect(getExpectedRingArea(largestArea).overflow).toBe(false);
  expect(getExpectedRingArea(largestArea + 1n).overflow).toBe(true);
  const halfwayAboveOne = 2n ** 299n + 2n ** 275n;
  expect(getExpectedRingArea(halfwayAboveOne).area).toBe(1);
  expect(getExpectedRingArea(halfwayAboveOne + 1n).area).toBe(1 + 2 ** -23);
});

it.each([1, -1] as const)('resolves the nested hole and touching turns in mirror %s', mirror => {
  const nesting = getRingTopology(createNestedRings(mirror), mirror);
  expect(nesting.holes).toEqual([0, 1, 0]);
  expect(nesting.shells).toEqual([0, 2, 2]);
  expect(nesting.areas.map(result => result.area)).toEqual([
    mirror * 1.5 * 2 ** 127,
    -mirror * 2 ** 120,
    mirror * 1.25 * 2 ** 126
  ]);
  const [firstRing, secondRing] = createTouchingRings(mirror);
  expect(compareRingTurns(firstRing[2], firstRing[0], firstRing[1], secondRing[1], mirror)).toBe(1);
  expect(compareRingTurns(secondRing[2], secondRing[0], secondRing[1], firstRing[1], mirror)).toBe(
    1
  );
  expect(getRingTopology([firstRing, secondRing], mirror).areas.map(result => result.area)).toEqual(
    [mirror * 2 ** 26, mirror * 2 ** 27]
  );
});

it.each(
  SHELL_AREA_TIE_CASES
)('checks exact shell ranking for 2^$exponent, shift $secondShift, mirror $mirror', ({
  exponent,
  secondShift,
  mirror,
  owner
}) => {
  const rings = createShellAreaTieRings(2 ** exponent, secondShift, mirror);
  const diamondSum = 2n ** BigInt(2 * exponent + 300);
  // Each of the four edges contributes magnitude² plus horizontalShift * verticalShift.
  const shiftSum = 2n ** 300n;
  const [horizontalShift, verticalShift] = secondShift;
  expect(getTwiceRingArea(rings[0])).toBe(BigInt(mirror) * (diamondSum + shiftSum));
  expect(getTwiceRingArea(rings[1])).toBe(
    BigInt(mirror) * (diamondSum + BigInt(horizontalShift * verticalShift) * shiftSum)
  );
  const oracle = getRingTopology(rings, mirror);
  expect(oracle.areas[0]).toEqual(oracle.areas[1]);
  expect(oracle.areas[0].overflow).toBe(exponent === 127);
  expect(oracle.shells).toEqual([0, 1, owner]);
});

it('confirms the exact equality of the shells with different Morton centers', () => {
  const rings = createEqualAreaShells();
  expect(rings[0][0][0] + rings[0][1][0]).toBe(2 ** 46);
  expect(rings[1][0][0] + rings[1][1][0]).toBe(-(2 ** 46));
  expect(getTwiceRingArea(rings[0])).toBe(12n * 2n ** 345n);
  expect(getTwiceRingArea(rings[1])).toBe(getTwiceRingArea(rings[0]));
  expect(getRingTopology(rings).shells).toEqual([0, 1, 0]);
});

it('quantifies the documented mixed ordinary and wide selection limit', () => {
  const rings = createMixedShellAreaTieRings();
  expect(getTwiceRingArea(rings[0]) - getTwiceRingArea(rings[1])).toBe(2n ** 272n);
  const oracle = getRingTopology(rings);
  expect(oracle.areas.slice(0, 2)).toEqual([
    {area: 4, overflow: false},
    {area: 4, overflow: false}
  ]);
  expect(oracle.shells).toEqual([0, 1, 1]);
});

it('validates the tolerance at construction and declares a gated integer area pass', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const allocate: RingRangeAllocate = (name, format, length) =>
      createTransientView(graph, name, format, length);
    const props = createRingRangeProps(allocate, [getRingSegments(createExtentRing(2 ** 127))]);
    for (const vertexTolerance of [0, 2 ** -150, -(2 ** -149), 2 ** 128, NaN, Infinity]) {
      expect(() => new GPUSegmentRingAssembly({...props, vertexTolerance})).toThrow(
        /ring-range vertexTolerance must be a finite number in \[/
      );
    }
    const nodes = new GPUSegmentRingAssembly({
      ...props,
      vertexTolerance: 2 ** -149
    }).getCommandNodes(graph);
    const sources = getGPUCommandNodeKernelSources(nodes);
    const find = (suffix: string) => sources.find(({id}) => id === `ring-range-${suffix}`)!.source;
    expect(find('quantize-extent')).toContain('ringQuarterPoint(start) - scaledOrigin');
    expect(find('match')).toContain('ringWideCross');
    expect(find('ring-stats')).toContain(
      'ringNeedsExactWord(positions[positionsOffset + 2u * vertex])'
    );
    expect(find('ring-stats')).toContain('partialWide[lane] |= partialWide[lane + stride]');
    expect(find('ring-wide-area')).toContain('workgroupUniformLoad(&areaRange)');
    expect(find('ring-wide-area')).toContain('ringWideMerge');
    expect(find('ring-wide-area')).not.toContain('ringWideStoreShellArea');
    expect(find('ring-shells')).toContain('ringWideContainsProbe');
    expect(find('ring-shells')).toContain('let wideHole = (packedKind & 4u) != 0u;');
    expect(find('ring-shells')).toContain('let wideShell = (shellKind & 4u) != 0u;');
    expect(find('ring-shells')).not.toContain('ringWideShellArea');
    for (const {id, source} of sources) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
    expect(nodes.findIndex(({id}) => id === 'ring-range-ring-wide-area')).toBeLessThan(
      nodes.findIndex(({id}) => id === 'ring-range-publish')
    );
  } finally {
    device.destroy();
  }
});

it.each([
  {partitioned: false, occupied: 'none'},
  {partitioned: true, occupied: 'none'},
  {partitioned: true, occupied: 'records'},
  {partitioned: true, occupied: 'leaf-ids'}
] as const)('shares exact-area storage with partitioned=$partitioned, occupied=$occupied', ({
  partitioned,
  occupied
}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const allocate: RingRangeAllocate = (name, format, length) =>
      createTransientView(graph, name, format, length);
    const rings = createShellAreaTieRings(2 ** 46, [2, -1], 1);
    const props = createRingRangeProps(
      allocate,
      rings.map(ring => getRingSegments(ring)),
      {reservedRingCapacity: partitioned ? 16 : undefined}
    );
    if (partitioned) device.limits.maxStorageBufferBindingSize = 256;
    if (occupied !== 'none') {
      createTransientView(graph, `ring-range-shell-index-${occupied}`, 'uint32', 1);
    }
    const nodes = new GPUSegmentRingAssembly(props).getCommandNodes(graph);
    const area = getWGSLKernelNodeRecord(graph, 'ring-range-ring-wide-area')!;
    const index = getWGSLKernelNodeRecord(graph, 'ring-range-shell-index-records')!;
    const shells = getWGSLKernelNodeRecord(graph, 'ring-range-ring-shells')!;
    const records = area.bindings.find(binding => binding.name === 'areaKeys0')!.view;
    expect(records.length).toBe(partitioned ? 64 : 88);
    expect(records.buffer.id).toBe(
      occupied === 'records'
        ? 'ring-range-internal-shell-area-records'
        : 'ring-range-shell-index-records'
    );
    expect(index.bindings.find(binding => binding.name === 'records')!.view).toBe(records);
    expect(shells.bindings.find(binding => binding.name === 'records')!.view).toBe(records);
    expect(shells.bindings).toHaveLength(8);
    expect(area.bindings).toHaveLength(partitioned ? 8 : 6);
    if (partitioned) {
      for (const [index, name] of ['ringOffsets', 'leafIds'].entries()) {
        const partition = area.bindings.find(
          binding => binding.name === `areaKeys${index + 1}`
        )!.view;
        expect(shells.bindings.find(binding => binding.name === name)!.view).toBe(partition);
      }
      const leaves = shells.bindings.find(binding => binding.name === 'leafIds')!.view;
      expect(leaves.buffer.id).toBe(
        occupied === 'leaf-ids'
          ? 'ring-range-internal-shell-area-leafIds'
          : 'ring-range-shell-index-leaf-ids'
      );
    }
    expect(area.declarations).toContain('ringWideStoreShellAreaWord(base + word, (*sum)[word])');
    expect(area.body.indexOf('ringWideArea(&sum)')).toBeLessThan(
      area.body.indexOf('ringWideStoreShellArea(ring,')
    );
    expect(shells.body).toContain('if (insideBest == aroundBest)');
    expect(shells.body).toContain('if (area == bestArea && area != 0.0 && wideShell && bestWide)');
    expect(shells.body).toContain('areaOrder == 0 && shell > best');
    expect(shells.declarations).toContain(
      'remaining = RING_WIDE_WORDS; remaining > 0u; remaining--'
    );
    expect(shells.declarations).not.toContain('ringWideArea(');
    expect(nodes.findIndex(node => node.id === area.id)).toBeLessThan(
      nodes.findIndex(node => node.id === index.id)
    );
    expect(nodes.findIndex(node => node.id === index.id)).toBeLessThan(
      nodes.findIndex(node => node.id === shells.id)
    );
  } finally {
    device.destroy();
  }
});

it.each([
  'none',
  'records',
  'leaf-ids'
] as const)('preserves archived polygonize shell resource IDs with %s occupied', occupied => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createReviewPolygonizeProps((name, format, length) =>
      createTransientView(graph, name, format, length)
    );
    const indexId = 'polygonize-faces-shell-index';
    if (occupied !== 'none') {
      createTransientView(graph, `${indexId}-${occupied}`, 'uint32', 1);
    }
    graph.add(new GPUPolygonize(props));
    const area = getWGSLKernelNodeRecord(graph, 'polygonize-faces-ring-wide-area')!;
    const shells = getWGSLKernelNodeRecord(graph, 'polygonize-faces-ring-shells')!;
    const records = shells.bindings.find(binding => binding.name === 'records')!.view;
    const leaves = shells.bindings.find(binding => binding.name === 'leafIds')!.view;
    // This fixture has room for exact keys after the records. The leaf view has no key suffix.
    expect(area.bindings.find(binding => binding.name === 'areaKeys0')!.view).toBe(records);
    expect(leaves.length).toBe(8);
    expect(records.buffer.id).toBe(
      occupied === 'records' ? 'polygonize-faces-internal-shell-area-records' : `${indexId}-records`
    );
    expect(leaves.buffer.id).toBe(
      occupied === 'leaf-ids' ? `${indexId}-internal-leaf-ids` : `${indexId}-leaf-ids`
    );
  } finally {
    device.destroy();
  }
});

it('uses private storage and indirect scratch when both ring labels are occupied', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const allocate: RingRangeAllocate = (name, format, length) =>
      createTransientView(graph, name, format, length);
    const props = createRingRangeProps(allocate, [
      getRingSegments([
        [0, 0],
        [1, 0],
        [0, 1]
      ])
    ]);
    for (const prefix of ['rings', 'rings-internal']) {
      allocate(`${prefix}-wide-rings`, 'uint32', 1);
      allocate(`${prefix}-wide-area-dispatch`, 'uint32', 1);
    }
    graph.add(new GPUSegmentRingAssembly({...props, id: 'rings'}));
    const stats = getWGSLKernelNodeRecord(graph, 'rings-ring-stats')!;
    const arm = getWGSLKernelNodeRecord(graph, 'rings-arm-wide-area')!;
    const wideFlags = stats.bindings.find(binding => binding.name === 'wideRings')!.view.buffer;
    const dispatch = arm.bindings.find(binding => binding.name === 'dispatch')!.view.buffer;
    expect(wideFlags.id).toBe('rings-internal-wide-rings-1');
    expect(dispatch.id).toBe('rings-internal-wide-area-dispatch-1');
    expect(dispatch.usage & (GPUBuffer.STORAGE | GPUBuffer.INDIRECT)).toBe(
      GPUBuffer.STORAGE | GPUBuffer.INDIRECT
    );
  } finally {
    device.destroy();
  }
});

/** Reconstruct the fixed 32-ring scene used to record each release-pass digest. */
function createBaselineSegments(geographic: boolean): RingSegment[][] {
  let state = 0x51a7c0de;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  const xLimit = geographic ? 180 : 1e6;
  const yLimit = geographic ? 90 : 1e6;
  return Array.from({length: 32}, (_, index) => {
    const centerX = (random() - 0.5) * xLimit;
    const centerY = (random() - 0.5) * yLimit;
    const vertices = 3 + (index % 8);
    const direction = index % 3 === 0 ? -1 : 1;
    return getRingSegments(
      Array.from({length: vertices}, (_, vertex) => {
        const angle = (vertex * 2 * Math.PI * direction) / vertices;
        const radius = 0.02 + random() * 0.45;
        return [
          centerX + Math.cos(angle) * radius * xLimit,
          centerY + Math.sin(angle) * radius * yLimit
        ];
      })
    );
  });
}

it.each([
  [false, '136086e503c93c84aa78959d14bff17ed5ce91c0adfe2bc7d539fc8aae0e0ec1'],
  [true, 'c322ae3f7616d9d1682a0469a38c152fb29014caced1874a2250c234ff8805ed']
] as const)('preserves all 1,897 release-pass words in geographic=%s', (geographic, digest) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const memory = createCPUGraphMemory();
    const allocate: RingRangeAllocate = (name, format, length, values) => {
      const view = createTransientView(graph, name, format, length);
      if (values) {
        memory.write(
          view,
          format === 'uint32' ? Uint32Array.from(values) : Float32Array.from(values)
        );
      }
      return view;
    };
    const props = createRingRangeProps(allocate, createBaselineSegments(geographic), {
      grouped: true,
      spatialContext: geographic
        ? {coordinateSpace: 'longitude-latitude', metric: 'none'}
        : undefined
    });
    const nodes = new GPUSegmentRingAssembly(props).getCommandNodes(graph);
    const stats = getWGSLKernelNodeRecord(graph, 'ring-range-ring-stats')!;
    // Match the release-pass interpreter harness: these rings fit in one lane each, and
    // its interpreter does not synchronize the cooperative phase. Run that phase headlessly.
    const barrier = stats.body.indexOf('  workgroupBarrier();');
    expect(barrier).toBeGreaterThan(0);
    const smallStats = createWGSLKernelNode(graph, {
      id: stats.id,
      operation: stats.operation,
      bindings: [...stats.bindings],
      invocationCount: stats.invocationCount,
      workgroupSize: stats.workgroupSize[0],
      guardIndex: false,
      declarations: stats.declarations?.replaceAll('var<workgroup>', 'var<private>'),
      body: stats.body.slice(0, barrier)
    });
    executeCommandNodesOnCPU(
      nodes.map(node => (node.id === stats.id ? smallStats : node)),
      memory
    );
    expect(memory.workgroupCounts.get('ring-range-ring-wide-area')).toBe(0);
    const {
      status,
      polygons: {kind: _kind, ...polygons},
      ...rings
    } = props.output;
    const words = [...Object.values(rings), ...Object.values(polygons), ...Object.values(status)]
      .filter(view => view !== undefined)
      .flatMap(view => Array.from(memory.readUint32(view)));
    expect(words).toHaveLength(1897);
    const bytes = Buffer.alloc(words.length * 4);
    words.forEach((word, index) => bytes.writeUInt32LE(word, index * 4));
    // SHA-256 of ordinary-{false,true}.bin from release-pass evidence C1-ring, 2026-12-01.
    expect(createHash('sha256').update(bytes).digest('hex')).toBe(digest);
  } finally {
    device.destroy();
  }
});
