// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSegmentRingAssembly} from '../../src/analysis-core/ring-assembly/gpu-segment-ring-assembly';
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
  createNestedRings,
  createRingRangeProps,
  createTouchingRings,
  EXTREME_RING_COORDINATE,
  getRingSegments,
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
  expect(getTwiceRingArea([[-magnitude, 0], [magnitude, 0]])).toBe(0n);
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
  expect(compareRingTurns(secondRing[2], secondRing[0], secondRing[1], firstRing[1], mirror)).toBe(1);
  expect(getRingTopology([firstRing, secondRing], mirror).areas.map(result => result.area)).toEqual([
    mirror * 2 ** 26,
    mirror * 2 ** 27
  ]);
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
    const nodes = new GPUSegmentRingAssembly({...props, vertexTolerance: 2 ** -149})
      .getCommandNodes(graph);
    const sources = getGPUCommandNodeKernelSources(nodes);
    const find = (suffix: string) => sources.find(({id}) => id === `ring-range-${suffix}`)!.source;
    expect(find('quantize-extent')).toContain('ringQuarterPoint(start) - scaledOrigin');
    expect(find('match')).toContain('ringWideCross');
    expect(find('ring-stats')).toContain('ringNeedsExactWord(positions[positionsOffset + 2u * vertex])');
    expect(find('ring-stats')).toContain('partialWide[lane] |= partialWide[lane + stride]');
    expect(find('ring-wide-area')).toContain('workgroupUniformLoad(&areaRange)');
    expect(find('ring-wide-area')).toContain('ringWideMerge');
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

it('uses private storage and indirect scratch when both ring labels are occupied', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const allocate: RingRangeAllocate = (name, format, length) =>
      createTransientView(graph, name, format, length);
    const props = createRingRangeProps(allocate, [getRingSegments([[0, 0], [1, 0], [0, 1]])]);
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
    expect(dispatch.usage & (Buffer.STORAGE | Buffer.INDIRECT)).toBe(Buffer.STORAGE | Buffer.INDIRECT);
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
        memory.write(view, format === 'uint32' ? Uint32Array.from(values) : Float32Array.from(values));
      }
      return view;
    };
    const props = createRingRangeProps(allocate, createBaselineSegments(geographic), {
      grouped: true,
      spatialContext: geographic ? {coordinateSpace: 'longitude-latitude', metric: 'none'} : undefined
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
    executeCommandNodesOnCPU(nodes.map(node => (node.id === stats.id ? smallStats : node)), memory);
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
