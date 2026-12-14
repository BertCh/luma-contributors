// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUMinimumClearance} from '../../../src/gpu-spatial-analysis/minimum-clearance/index';
import {createWaveHarness} from '../geometry-validity/w5-test-harness';
import {createRandom} from '../outline-geometry/geometry-fixture';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';

useCPUExecutorTestHooks();

async function getNearestWords(
  positions: readonly number[],
  options: {lineOffsets?: number[]; spatialSort?: boolean} = {}
) {
  const harness = createWaveHarness();
  try {
    const vertexCount = positions.length / 2;
    const lineOffsets = options.lineOffsets ?? [0, vertexCount];
    const geometry = {
      kind: 'lines' as const,
      positions: harness.allocate('positions', 'float32x2', vertexCount, positions),
      lineOffsets: harness.allocate('offsets', 'uint32', lineOffsets.length, lineOffsets),
      featureOffsets: options.lineOffsets
        ? harness.allocate('features', 'uint32', 2, [0, lineOffsets.length - 1])
        : undefined
    };
    const clearances = harness.allocate('clearances', 'float32', 1);
    const contributor = new GPUMinimumClearance({
      geometry,
      output: {clearances},
      spatialSort: options.spatialSort
    });
    const createDataView = vi.spyOn(harness.graph, 'createDataView');
    const nodes = contributor.getCommandNodes(harness.graph);
    const nearest = createDataView.mock.results.find(
      ({value}) => value?.buffer.id === 'minimum-clearance-vertex-nearest'
    )?.value as GraphDataView | undefined;
    createDataView.mockRestore();
    // The CPU executor stops at the first workgroup barrier. Check the reducer inputs here.
    const reductionIndex = nodes.findIndex(node => node.id === 'minimum-clearance-feature-minimum');
    expect(reductionIndex).toBeGreaterThan(0);
    expect(nearest).toBeDefined();
    await harness.run(nodes.slice(0, reductionIndex));
    return harness.memory.readUint32(nearest!);
  } finally {
    harness.destroy();
  }
}

function floatWords(...values: number[]) {
  return new Uint32Array(Float32Array.from(values).buffer);
}

it('requires a status destination exactly when the BVH capacity can truncate the search', () => {
  const harness = createWaveHarness();
  try {
    const geometry = {
      kind: 'lines' as const,
      positions: harness.allocate('positions', 'float32x2', 8),
      lineOffsets: harness.allocate('offsets', 'uint32', 3, [0, 4, 8])
    };
    const output = {clearances: harness.allocate('clearances', 'float32', 2)};
    expect(() => new GPUMinimumClearance({geometry, output, leafCapacity: 4})).toThrow(
      /output\.status\.candidateOverflow.*leafCapacity/
    );
    expect(() => new GPUMinimumClearance({geometry, output, leafCapacity: 8})).not.toThrow();
    expect(() => new GPUMinimumClearance({geometry, output})).not.toThrow();
    const candidateOverflow = harness.allocate('overflow', 'uint32', 1);
    const getOverflow = vi.fn(() => candidateOverflow);
    const status = {
      get candidateOverflow() {
        return getOverflow();
      }
    };
    const contributor = new GPUMinimumClearance({
      geometry,
      output: {...output, status},
      leafCapacity: 4
    });
    expect(contributor.props.output.status?.candidateOverflow).toBe(candidateOverflow);
    expect(contributor.getCommandNodes(harness.graph).map(node => node.id)).toContain(
      'minimum-clearance-candidate-overflow'
    );
    expect(getOverflow).toHaveBeenCalledTimes(1);
  } finally {
    harness.destroy();
  }
});

it.each([
  0, 2
])('rejects overlapping outputs with %s positions and allows disjoint words', async vertexCount => {
  const harness = createWaveHarness();
  try {
    const geometry = {
      kind: 'lines' as const,
      positions: harness.allocate(
        'positions',
        'float32x2',
        vertexCount,
        [0, 0, 1, 0].slice(0, vertexCount * 2)
      ),
      lineOffsets: harness.allocate('offsets', 'uint32', 2, [0, vertexCount])
    };
    const storage = harness.allocate('shared', 'uint32', 2);
    const vertexIds = harness.graph.createDataView(storage.buffer, {format: 'uint32', length: 1});
    const candidateOverflow = harness.graph.createDataView(storage.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expect(
      () =>
        new GPUMinimumClearance({
          geometry,
          output: {vertexIds, status: {candidateOverflow: vertexIds}}
        })
    ).toThrow(
      /output\.vertexIds.*output\.status\.candidateOverflow|output\.status\.candidateOverflow.*output\.vertexIds/
    );
    const nodes = new GPUMinimumClearance({
      geometry,
      output: {vertexIds, status: {candidateOverflow}}
    }).getCommandNodes(harness.graph);
    if (vertexCount === 0) {
      await harness.run(nodes);
      expect(await harness.read(storage)).toEqual([0xffffffff, 0]);
    }
  } finally {
    harness.destroy();
  }
});

it.each([16, 2 ** 65, 2 ** -80])('keeps a representable endpoint distance of %s', async extent => {
  expect(await getNearestWords([0, 0, extent, 0])).toEqual(
    floatWords(extent, extent, 0, 0, extent, 0, 0, 0)
  );
});

it('preserves the original float32 projection and distance words', async () => {
  const edgeX = 3.25;
  const edgeY = 1.5;
  const pointX = 1.125;
  const pointY = 0.75;
  const round = Math.fround;
  const lengthSquared = round(round(edgeX * edgeX) + round(edgeY * edgeY));
  const along = round(round(pointX * edgeX) + round(pointY * edgeY));
  const side = round(round(edgeX * pointY) - round(edgeY * pointX));
  const distance = round(Math.sqrt(round(round(side * side) / lengthSquared)));
  const fraction = round(along / lengthSquared);
  const nearest = await getNearestWords([0, 0, edgeX, edgeY, 4, 5, pointX, pointY]);
  expect(nearest.slice(12)).toEqual(floatWords(distance, edgeX * fraction, edgeY * fraction, 0));
});

it('preserves the original witness words for ordinary collinearity', async () => {
  const nearest = await getNearestWords([0, 0, 39, 39, 21, 21]);
  const coordinate = 21 + 2 ** -19;
  expect(nearest.slice(8)).toEqual(floatWords(0, coordinate, coordinate, 0));
});

it('keeps the original words for a confirmed determinant of five', async () => {
  const nearest = await getNearestWords([0, 0, 2703, 2704, 2698, 2699]);
  expect(Array.from(nearest.slice(8))).toEqual([0x3aab6934, 0x4528a004, 0x4528affc, 0]);
});

it('matches the base candidate and witness words on 3072 seeded ordinary triples', async () => {
  const random = createRandom(5);
  const coordinates: number[] = [];
  const casesPerKind = 1024;
  const randomInteger = () => Math.floor(random() * 129) - 64;
  for (let sample = 0; sample < casesPerKind; sample++) {
    coordinates.push(...Array.from({length: 6}, randomInteger));
    coordinates.push(...Array.from({length: 6}, () => random() * 256 - 128));

    // Products fit exactly in f32, but the small nonzero determinant can enter the error band.
    const originX = randomInteger();
    const originY = randomInteger();
    const extent = 512 + Math.floor(random() * 2988);
    const gap = 1 + Math.floor(random() * 16);
    const signX = random() < 0.5 ? -1 : 1;
    const signY = random() < 0.5 ? -1 : 1;
    coordinates.push(
      originX,
      originY,
      originX + signX * extent,
      originY + signY * (extent + 1),
      originX + signX * (extent - gap),
      originY + signY * (extent - gap + 1)
    );
  }

  const harness = createWaveHarness();
  try {
    recordWGSLKernelNodes(harness.graph);
    const positions = harness.allocate(
      'positions',
      'float32x2',
      coordinates.length / 2,
      coordinates
    );
    // Use the production probe's declarations with one invocation per segment/vertex pair.
    new GPUMinimumClearance({
      geometry: {
        kind: 'lines',
        positions,
        lineOffsets: harness.allocate('offsets', 'uint32', 2, [0, positions.length])
      },
      output: {clearances: harness.allocate('clearances', 'float32', 1)}
    }).getCommandNodes(harness.graph);
    const {declarations} = getWGSLKernelNodeRecord(harness.graph, 'minimum-clearance-probe')!;
    const source = declarations!;
    const helpers = source.slice(0, source.indexOf('const VERTEX_COUNT:'));
    const candidates = source.slice(
      source.indexOf('struct Candidate'),
      source.indexOf('// Candidate of one segment row')
    );
    const current = harness.allocate('current-candidates', 'float32x4', positions.length);
    const base = harness.allocate('base-candidates', 'float32x4', positions.length);
    const probe = createWGSLKernelNode(harness.graph, {
      id: 'ordinary-segment-candidates',
      operation: 'MinimumClearanceTest',
      invocationCount: positions.length,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'current', view: current, type: 'f32', access: 'read_write'},
        {name: 'base', view: base, type: 'f32', access: 'read_write'}
      ],
      declarations: `
${helpers}
${candidates}
// segmentCandidate from bed78b077, with names changed to run alongside the current candidate.
struct BaseCandidate {
  distanceSquared: f32,
  point: vec2f,
}
fn baseSegmentCandidate(point: vec2f, a: vec2f, b: vec2f) -> BaseCandidate {
  let edge = b - a;
  let offset = point - a;
  let lengthSquared = dot(edge, edge);
  let along = dot(offset, edge);
  if (along <= 0.0) { return BaseCandidate(dot(offset, offset), a); }
  if (along >= lengthSquared) {
    let toEnd = point - b;
    return BaseCandidate(dot(toEnd, toEnd), b);
  }
  let side = edge.x * offset.y - edge.y * offset.x;
  return BaseCandidate(side * side / lengthSquared, a + edge * (along / lengthSquared));
}
fn loadVertex(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}`,
      body: `let start = index - index % 3u;
  let a = loadVertex(index);
  let b = loadVertex(start + (index + 1u) % 3u);
  let point = loadVertex(start + (index + 2u) % 3u);
  let candidate = segmentCandidate(point, a, b);
  let baseline = baseSegmentCandidate(point, a, b);
  let word = index * 4u;
  current[currentOffset + word] = candidate.squaredValue;
  current[currentOffset + word + 1u] = clearanceSquareRoot(ClearanceSquare(candidate.band, candidate.squaredValue));
  current[currentOffset + word + 2u] = candidate.point.x;
  current[currentOffset + word + 3u] = candidate.point.y;
  base[baseOffset + word] = baseline.distanceSquared;
  base[baseOffset + word + 1u] = sqrt(baseline.distanceSquared);
  base[baseOffset + word + 2u] = baseline.point.x;
  base[baseOffset + word + 3u] = baseline.point.y;`
    });
    await harness.run([probe]);
    expect(harness.memory.workgroupCounts.get(probe.id)).toBeGreaterThan(0);
    const currentWords = harness.memory.readUint32(current);
    const baseWords = harness.memory.readUint32(base);
    const mismatch = currentWords.findIndex((word, index) => word !== baseWords[index]);
    if (mismatch !== -1) {
      const vertex = Math.floor(mismatch / 4);
      const triple = Math.floor(vertex / 3);
      expect(
        currentWords.slice(vertex * 4, vertex * 4 + 4),
        `vertex ${vertex % 3} of triple ${triple}: ${coordinates.slice(triple * 6, triple * 6 + 6)}`
      ).toEqual(baseWords.slice(vertex * 4, vertex * 4 + 4));
    }
  } finally {
    harness.destroy();
  }
});

it.each([
  0, 30, 60
])('F1 keeps the distance and witness for a cancelled determinant at 2^%s', async exponent => {
  const extent = 2 ** exponent;
  const shift = 2 ** (exponent - 24);
  const nearest = await getNearestWords([extent, extent, -extent, -extent + shift, 0, 0]);
  const distance = (extent * shift) / Math.hypot(2 * extent, 2 * extent - shift);
  const actual = new Float32Array(nearest.buffer);
  expect(Math.min(actual[0], actual[4], actual[8])).toBe(Math.fround(distance));
  expect(nearest.slice(8)).toEqual(floatWords(distance, -shift / 4, shift / 4, 0));
});

it('M1 keeps the interior projection when the along-edge dot rounds to the endpoint', async () => {
  const nearest = await getNearestWords([2 ** 30, 0, 0, 0, 1, 1]);
  const actual = new Float32Array(nearest.buffer);
  expect(Math.min(actual[0], actual[4], actual[8])).toBe(1);
  expect(nearest.slice(8)).toEqual(floatWords(1, 1, 0, 0));
});

it('M2 finds exact collinearity when the rounded determinant is nonzero', async () => {
  const nearest = await getNearestWords([16777216, 50331648, -8, -24, 102, 306]);
  expect(nearest.slice(8)).toEqual(floatWords(0, 102, 306, 0));
});

it.each([2 ** 65, 2 ** -80])('finds a nonincident interior projection at scale %s', async scale => {
  const nearest = await getNearestWords([
    0,
    0,
    8 * scale,
    0,
    8 * scale,
    8 * scale,
    3 * scale,
    scale
  ]);
  expect(nearest.slice(12)).toEqual(floatWords(scale, 3 * scale, 0, 0));
});

it.each([
  {exponent: 80, reversed: false},
  {exponent: 80, reversed: true},
  {exponent: -80, reversed: false}
])('retains the separation for opposite endpoints at 2^$exponent, reversed=$reversed', async ({
  exponent,
  reversed
}) => {
  const extent = 2 ** exponent;
  const shift = 2 ** (exponent - 24);
  const endpoints = [
    [extent, extent],
    [-extent, -extent + shift]
  ];
  const nearest = await getNearestWords([
    ...(reversed ? endpoints.reverse() : endpoints).flat(),
    0,
    0
  ]);
  const distance = (extent * shift) / Math.hypot(2 * extent, 2 * extent - shift);
  const actual = new Float32Array(nearest.buffer);
  // The other two vertices cannot contribute a smaller clearance.
  expect(Math.min(actual[0], actual[4], actual[8])).toBe(Math.fround(distance));
});

it('keeps a tiny perpendicular distance and its projection on a very long segment', async () => {
  const extent = 2 ** 127;
  const distance = 2 ** -80;
  const nearest = await getNearestWords([-extent, 0, extent, 0, extent, extent, 1, distance]);
  expect(nearest.slice(12)).toEqual(floatWords(distance, 1, 0, 0));
});

it.each([
  {extent: 1, spatialSort: false},
  {extent: 1, spatialSort: true},
  {extent: 2 ** 65, spatialSort: true},
  {extent: 2 ** -80, spatialSort: false}
])('keeps the lowest multipart partner row for %j', async ({extent, spatialSort}) => {
  const nearest = await getNearestWords(
    [0, 0, 0, 0, extent, extent, extent, extent, -extent, -extent, -extent, -extent],
    {lineOffsets: [0, 2, 4, 6], spatialSort}
  );
  expect(nearest.slice(0, 4)).toEqual(floatWords(Math.SQRT2 * extent, extent, extent, 0));
});
