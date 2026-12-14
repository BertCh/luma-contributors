// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphBufferHandle as GraphBufferHandle} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUBufferSurfaceWithMembership,
  type GPUBufferSurfaceWithMembershipProps
} from '../../../src/gpu-spatial-analysis/geometry-capabilities/buffer-provenance/gpu-buffer-surface-with-membership';
import {GPUBufferSurface} from '../../../src/gpu-spatial-analysis/polygon-buffer/gpu-buffer-surface';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {withTestResourceCleanup} from '../geometry-refinement/geometry-output-review-test-utils';
import {packRectangles, type AllocateView} from './geometry-capabilities-fixtures';
import type {Rectangle} from './geometry-capabilities-oracle';
import {makeBufferMembershipOutput} from './buffer-provenance-fixture';
import {
  BUFFER_DISTANCES,
  BUFFER_IDENTITIES,
  BUFFER_SOURCES,
  bufferRectanglesOnCPU,
  rectangleBoundaryOwnersOnCPU,
  triangleInradiusOnCPU,
  type BufferComponent
} from './buffer-provenance-oracle';

type Position = readonly [number, number];
type Format = 'uint32' | 'float32' | 'float32x2' | 'float32x4';

function makeFixture(
  device: Device,
  resources: {destroy(): void}[],
  pairCapacity = 16,
  boundaryCapacity = 128
) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  const components = (format: Format) =>
    format === 'float32x2' ? 2 : format === 'float32x4' ? 4 : 1;
  const register = (name: string, buffer: Buffer) => {
    resources.push(buffer);
    buffers.set(name, buffer);
    return buffer;
  };
  const allocate: AllocateView = (name, format, length) =>
    importGraphBuffer(
      graph,
      name,
      register(name, createOutputBuffer(device, length * components(format))),
      format,
      length
    );
  const input = <ViewFormat extends Format>(
    name: string,
    format: ViewFormat,
    data: Float32Array | Uint32Array
  ) =>
    importGraphBuffer(
      graph,
      name,
      register(name, createInputBuffer(device, data)),
      format,
      data.length / components(format)
    );
  const buffer = (name: string) => buffers.get(name)!;
  const words = (name: string, count: number) =>
    count > 0 ? readUint32(buffer(name), count) : Promise.resolve([]);
  const scalar = async (name: string) => (await words(name, 1))[0];
  const packed = packRectangles(BUFFER_SOURCES);
  const props: GPUBufferSurfaceWithMembershipProps = {
    geometry: {
      kind: 'polygons',
      positions: input('positions', 'float32x2', packed.positions),
      featureOffsets: input('features', 'uint32', packed.featureOffsets),
      polygonOffsets: input('polygons', 'uint32', packed.polygonOffsets),
      ringOffsets: input('rings', 'uint32', packed.ringOffsets),
      sourceIds: input('source-identities', 'uint32', Uint32Array.from(BUFFER_IDENTITIES))
    },
    parameters: input('parameters', 'float32', Float32Array.of(1, 5, 0, 0)),
    joinStyle: 'mitre',
    vertexTolerance: 1 / 64,
    capacity: {intersections: 256, nodedSegments: 512},
    output: makeBufferMembershipOutput(allocate, pairCapacity, boundaryCapacity)
  };
  return {graph, allocate, input, buffer, words, scalar, props};
}

type Fixture = ReturnType<typeof makeFixture>;

function makeRectangleGeometry(input: Fixture['input'], rectangles: readonly Rectangle[]) {
  const packed = packRectangles(rectangles);
  return {
    kind: 'polygons' as const,
    positions: input('rectangle-positions', 'float32x2', packed.positions),
    featureOffsets: input('rectangle-features', 'uint32', packed.featureOffsets),
    polygonOffsets: input('rectangle-polygons', 'uint32', packed.polygonOffsets),
    ringOffsets: input('rectangle-rings', 'uint32', packed.ringOffsets)
  };
}

function declarePaddedBufferCapture(fixture: Fixture, contributor: GPUBufferSurfaceWithMembership) {
  const {graph, allocate} = fixture;
  const offsetCount = 13;
  const captured = allocate('raw-offsets-capture', 'uint32', offsetCount);
  const create = graph.createTransientBuffer.bind(graph);
  let rawOffsets: GraphBufferHandle | undefined;
  const patch = vi.spyOn(graph, 'createTransientBuffer').mockImplementation(descriptor => {
    const handle = create(descriptor);
    if (descriptor.id === `${contributor.id}-feature-0-raw-ring-offsets`) rawOffsets = handle;
    return handle;
  });
  try {
    graph.add(contributor);
  } finally {
    patch.mockRestore();
  }
  if (!rawOffsets) throw new Error('Missing raw ring offset allocation for the first source');
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'copy-buffer-raw-offsets',
      operation: 'BufferProvenanceTest',
      invocationCount: offsetCount,
      bindings: [
        getWGSLKernelBinding(
          'offsets',
          graph.createDataView(rawOffsets, {format: 'uint32', length: offsetCount})
        ),
        getWGSLKernelBinding('captured', captured, 'read_write')
      ],
      body: 'captured[capturedOffset + index] = offsets[offsetsOffset + index];'
    })
  );
}

async function readRings({buffer, scalar, words}: Fixture): Promise<Position[][][]> {
  const count = await scalar('overlay-count');
  if (count === 0) return [];
  const features = await words('overlay-features', count + 1);
  const polygons = await words('overlay-polygons', features[count] + 1);
  const rings = await words('overlay-rings', polygons[features[count]] + 1);
  const positions = await readFloat32(buffer('overlay-positions'), 2 * rings.at(-1)!);
  return features
    .slice(0, count)
    .map((polygon, feature) =>
      rings
        .slice(polygons[polygon], polygons[features[feature + 1]])
        .map((begin, ring) =>
          Array.from(
            {length: rings[polygons[polygon] + ring + 1] - begin},
            (_, row): Position => [positions[2 * (begin + row)], positions[2 * (begin + row) + 1]]
          )
        )
    );
}

function getBounds(ring: readonly Position[]): Rectangle {
  return [
    Math.min(...ring.map(point => point[0])),
    Math.min(...ring.map(point => point[1])),
    Math.max(...ring.map(point => point[0])),
    Math.max(...ring.map(point => point[1]))
  ];
}

function getSignedArea(ring: readonly Position[]): number {
  return ring.reduce((total, point, index) => {
    const next = ring[(index + 1) % ring.length];
    return total + (point[0] * next[1] - point[1] * next[0]) / 2;
  }, 0);
}

function contains(ring: readonly Position[], [horizontal, vertical]: Position): boolean {
  let inside = false;
  for (const [index, first] of ring.entries()) {
    const second = ring[(index + 1) % ring.length];
    if (
      first[1] > vertical !== second[1] > vertical &&
      horizontal <
        first[0] + ((vertical - first[1]) * (second[0] - first[0])) / (second[1] - first[1])
    ) {
      inside = !inside;
    }
  }
  return inside;
}

async function verifyGeometry(
  fixture: Fixture,
  expected: readonly BufferComponent[],
  ordered: boolean
) {
  const actual = await readRings(fixture);
  expect(actual).toHaveLength(expected.length);
  const observed = actual.map((rings, row) => {
    expect(rings).toHaveLength(1);
    const ring = rings[0];
    expect(ring.length).toBeGreaterThanOrEqual(4);
    const bounds = getBounds(ring);
    const match = ordered
      ? expected[row]
      : expected.find(component => component.bounds.every((value, axis) => value === bounds[axis]));
    expect(match).toBeDefined();
    expect(bounds).toEqual(match!.bounds);
    expect(Math.abs(getSignedArea(ring))).toBeCloseTo(match!.area, 5);
    for (const cell of expected.flatMap(component => component.cells)) {
      const probe: Position = [(cell[0] + cell[2]) / 2, (cell[1] + cell[3]) / 2];
      const covered = match!.cells.some(
        ([west, south, east, north]) =>
          west < probe[0] && probe[0] < east && south < probe[1] && probe[1] < north
      );
      expect(contains(ring, probe)).toBe(covered);
    }
    return match!;
  });
  expect(new Set(observed).size).toBe(expected.length);
  return observed;
}

async function verifyMembership(
  fixture: Fixture,
  observed: readonly BufferComponent[],
  capacity: number
) {
  const {scalar, words} = fixture;
  const count = await scalar('membership-left-count');
  const required = observed.reduce((total, component) => total + component.sources.length, 0);
  const expected: [number, number][] = [];
  for (const [row, component] of observed.entries()) {
    if (expected.length + component.sources.length > capacity) break;
    expected.push(...component.sources.map(source => [row, source] as [number, number]));
  }
  expect(count).toBe(expected.length);
  expect(await scalar('membership-left-required')).toBe(required);
  expect(await scalar('membership-left-overflow')).toBe(Number(required > capacity));
  expect(await scalar('membership-left-candidate-overflow')).toBe(0);
  expect(await scalar('membership-left-uncertain')).toBe(0);
  expect(await scalar('membership-left-complete')).toBe(Number(required <= capacity));
  const outputRows = await words('membership-left-output-rows', count);
  const sourceRows = await words('membership-left-source-rows', count);
  expect(outputRows.map((row, index) => [row, sourceRows[index]])).toEqual(expected);
}

it.each([
  {dissolve: false, pairCapacity: 16},
  {dissolve: true, pairCapacity: 16},
  {dissolve: true, pairCapacity: 2}
])('buffers signed feature distances with dissolve=$dissolve and pair capacity $pairCapacity', async ({
  dissolve,
  pairCapacity
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const fixture = makeFixture(device, resources, pairCapacity);
    const {graph, input, props, scalar, buffer, words} = fixture;
    const contributor = new GPUBufferSurfaceWithMembership({
      ...props,
      dissolve,
      distances: input('distances', 'float32', Float32Array.from(BUFFER_DISTANCES))
    });
    if (!dissolve) declarePaddedBufferCapture(fixture, contributor);
    else graph.add(contributor);
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    expect(await scalar('overlay-overflow')).toBe(0);
    expect(await scalar('overlay-candidate-overflow')).toBe(0);
    const observed = await verifyGeometry(
      fixture,
      bufferRectanglesOnCPU(BUFFER_SOURCES, BUFFER_DISTANCES, dissolve),
      !dissolve
    );
    await verifyMembership(fixture, observed, pairCapacity);
    const edgeCount = await scalar('boundary-count');
    expect(edgeCount).toBeGreaterThanOrEqual(dissolve ? 12 : 16);
    const edges = await readFloat32(buffer('boundary-endpoints'), 4 * edgeCount);
    const expectedOwners: number[] = [];
    let totalLength = 0;
    for (let edge = 0; edge < edgeCount; edge++) {
      const [startX, startY, endX, endY] = edges.slice(4 * edge, 4 * edge + 4);
      const middle: Position = [(startX + endX) / 2, (startY + endY) / 2];
      const owners = rectangleBoundaryOwnersOnCPU(BUFFER_SOURCES, BUFFER_DISTANCES, middle);
      expect(owners).toHaveLength(1);
      expectedOwners.push(owners[0]);
      totalLength += Math.hypot(endX - startX, endY - startY);
    }
    expect(totalLength).toBe(dissolve ? 42 : 60);
    expect(await words('boundary-source-rows', edgeCount)).toEqual(expectedOwners);
    expect(await words('boundary-sources', edgeCount)).toEqual(
      expectedOwners.map(row => BUFFER_IDENTITIES[row])
    );
    if (!dissolve) {
      // Four original vertices, then 12 rows for each offset side. Spare rings repeat 28.
      expect(await words('raw-offsets-capture', 13)).toEqual([0, 4, 16, ...Array(10).fill(28)]);
      expect(await words('representative-source', 4)).toEqual([0, 1, 2, 3]);
      expect(await words('representative-mixed', 4)).toEqual([0, 0, 0, 0]);
    } else {
      expect(await words('representative-source', 2)).toEqual(
        observed.map(component => (component.bounds[0] < 0 ? 0 : 2))
      );
      expect(await words('representative-mixed', 2)).toEqual(
        observed.map(component => (component.bounds[0] < 0 ? 1 : 0))
      );
    }
    if (dissolve && pairCapacity === 16) {
      buffer('distances').write(Float32Array.of(1, 2, NaN, 0));
      submitGraph(device, compiled);
      expect(await scalar('overlay-count')).toBe(1);
      expect(await scalar('overlay-candidate-overflow')).toBe(1);
      expect(await scalar('membership-left-candidate-overflow')).toBe(1);
      expect(await scalar('membership-left-complete')).toBe(0);
      buffer('distances').write(Float32Array.from(BUFFER_DISTANCES));
      submitGraph(device, compiled);
      expect(await scalar('overlay-candidate-overflow')).toBe(0);
      await verifyMembership(fixture, observed, pairCapacity);
    }
  });
});

it('keeps complete feature buffers when the undissolved boundary capacity runs out', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const fixture = makeFixture(device, resources, 16, 5);
    const {graph, input, props, scalar} = fixture;
    graph.add(
      new GPUBufferSurfaceWithMembership({
        ...props,
        dissolve: false,
        distances: input('distances', 'float32', Float32Array.from(BUFFER_DISTANCES))
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    await verifyGeometry(
      fixture,
      bufferRectanglesOnCPU(BUFFER_SOURCES, BUFFER_DISTANCES, false).slice(0, 1),
      true
    );
    expect(await scalar('boundary-count')).toBe(4);
    expect(await scalar('boundary-required')).toBe(16);
    expect(await scalar('boundary-overflow')).toBe(1);
    expect(await scalar('overlay-overflow')).toBe(1);
    expect(await scalar('membership-left-complete')).toBe(0);
  });
});

it('preserves live scalar geometry, row order and representative IDs word for word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const previous = makeFixture(device, resources);
    const current = makeFixture(device, resources);
    previous.graph.add(new GPUBufferSurface(previous.props));
    current.graph.add(new GPUBufferSurfaceWithMembership(current.props));
    for (const fixture of [previous, current]) {
      const compiled = fixture.graph.compile();
      resources.push(compiled);
      submitGraph(device, compiled);
      expect(await fixture.scalar('overlay-overflow')).toBe(0);
      expect(await fixture.scalar('overlay-candidate-overflow')).toBe(0);
    }
    const features = await previous.scalar('overlay-count');
    const rings = await previous.words(
      'overlay-rings',
      previous.props.output.geometry.ringOffsets.length
    );
    const edges = await previous.scalar('boundary-count');
    expect(features).toBeGreaterThan(0);
    expect(await current.scalar('overlay-count')).toBe(features);
    expect(await current.scalar('boundary-count')).toBe(edges);
    for (const [name, length] of [
      ['overlay-features', rings.length],
      ['overlay-polygons', rings.length],
      ['overlay-rings', rings.length],
      ['overlay-positions', 2 * rings.at(-1)!],
      ['boundary-endpoints', 4 * edges],
      ['boundary-sources', edges],
      ['boundary-source-rows', edges],
      ['boundary-operands', edges],
      ['representative-source', features],
      ['representative-operand', features],
      ['representative-mixed', features]
    ] as const) {
      expect(await current.words(name, length)).toEqual(await previous.words(name, length));
    }
    expect(await current.scalar('membership-left-complete')).toBe(1);
  });
});

it('uses logical multiline feature distances for offsets and square caps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const fixture = makeFixture(device, resources);
    const {graph, input, props, scalar, words, buffer} = fixture;
    graph.add(
      new GPUBufferSurfaceWithMembership({
        ...props,
        dissolve: false,
        capStyle: 'square',
        distances: input('distances', 'float32', Float32Array.of(1, 2)),
        geometry: {
          kind: 'lines',
          positions: input(
            'line-positions',
            'float32x2',
            Float32Array.of(0, 0, 4, 0, 0, 8, 4, 8, 0, 16, 4, 16)
          ),
          featureOffsets: input('line-features', 'uint32', Uint32Array.of(0, 2, 3)),
          lineOffsets: input('line-offsets', 'uint32', Uint32Array.of(0, 2, 4, 6)),
          sourceIds: input('line-identities', 'uint32', Uint32Array.of(99, 17))
        }
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    expect(await scalar('overlay-overflow')).toBe(0);
    expect(await scalar('overlay-candidate-overflow')).toBe(0);
    const actual = await readRings(fixture);
    // The horizontal segment sweep is [start - radius, end + radius] x [y - radius, y + radius].
    expect(
      actual.map(([ring]) => getBounds(ring)).sort((first, second) => first[1] - second[1])
    ).toEqual([
      [-1, -1, 5, 1],
      [-1, 7, 5, 9],
      [-2, 14, 6, 18]
    ]);
    expect(
      actual.map(([ring]) => Math.abs(getSignedArea(ring))).sort((first, second) => first - second)
    ).toEqual([12, 12, 32]);
    expect(await scalar('membership-left-count')).toBe(3);
    expect(await words('membership-left-source-rows', 3)).toEqual([0, 0, 1]);
    expect(await scalar('membership-left-complete')).toBe(1);
    buffer('distances').write(Float32Array.of(0, -1));
    buffer('line-positions').write(Float32Array.of(NaN, 0, 4, 0, 0, 8, 4, 8, 0, 16, 4, 16));
    submitGraph(device, compiled);
    expect(await scalar('overlay-count')).toBe(0);
    expect(await scalar('overlay-candidate-overflow')).toBe(1);
    expect(await scalar('membership-left-candidate-overflow')).toBe(1);
    expect(await scalar('membership-left-complete')).toBe(0);
    buffer('line-positions').write(Float32Array.of(0, 0, 4, 0, 0, 8, 4, 8, 0, 16, 4, 16));
    submitGraph(device, compiled);
    expect(await scalar('overlay-count')).toBe(0);
    expect(await scalar('boundary-count')).toBe(0);
    expect(await scalar('membership-left-count')).toBe(0);
    expect(await scalar('overlay-candidate-overflow')).toBe(0);
    expect(await scalar('membership-left-complete')).toBe(1);
  });
});

it('withholds inverted triangular insets that pass the envelope test', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const fixture = makeFixture(device, resources);
    const {graph, input, props, scalar, buffer} = fixture;
    const triangle: readonly [Position, Position, Position] = [
      [0, 0],
      [6, 0],
      [0, 8]
    ];
    const inradius = triangleInradiusOnCPU(...triangle);
    graph.add(
      new GPUBufferSurfaceWithMembership({
        ...props,
        dissolve: false,
        distances: input('distances', 'float32', Float32Array.of(-inradius - 0.25)),
        geometry: {
          kind: 'polygons',
          positions: input('triangle-positions', 'float32x2', Float32Array.from(triangle.flat())),
          featureOffsets: input('triangle-features', 'uint32', Uint32Array.of(0, 1)),
          polygonOffsets: input('triangle-polygons', 'uint32', Uint32Array.of(0, 1)),
          ringOffsets: input('triangle-rings', 'uint32', Uint32Array.of(0, 3))
        }
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    expect(await scalar('overlay-count')).toBe(0);
    expect(await scalar('overlay-candidate-overflow')).toBe(0);
    expect(await scalar('boundary-count')).toBe(0);
    expect(await scalar('membership-left-count')).toBe(0);
    expect(await scalar('membership-left-complete')).toBe(1);
    buffer('distances').write(Float32Array.of(-inradius + 0.25));
    submitGraph(device, compiled);
    const polygons = await readRings(fixture);
    expect(polygons).toHaveLength(1);
    // The three inset half-planes cut out a triangle similar to the original, at scale 1/8.
    expect(Math.abs(getSignedArea(polygons[0][0]))).toBeCloseTo(24 / 64, 5);
    expect(await scalar('membership-left-count')).toBe(1);
    expect(await scalar('membership-left-complete')).toBe(1);
  });
});

it('withholds the whole source group when candidate capacity cuts through it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const {graph, input, props, scalar} = makeFixture(device, resources);
    const rectangle: Rectangle = [0, 0, 4, 4];
    graph.add(
      new GPUBufferSurfaceWithMembership({
        ...props,
        candidateCapacity: 1,
        geometry: makeRectangleGeometry(input, [rectangle, rectangle])
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    expect(await scalar('overlay-count')).toBe(1);
    expect(await scalar('overlay-candidate-overflow')).toBe(0);
    expect(await scalar('membership-left-required')).toBe(1);
    expect(await scalar('membership-left-count')).toBe(0);
    expect(await scalar('membership-left-overflow')).toBe(0);
    expect(await scalar('membership-left-candidate-overflow')).toBe(1);
    expect(await scalar('membership-left-complete')).toBe(0);
  });
});

it.each([
  false,
  true
])('publishes intermediate noding loss and demand with dissolve=%s', async dissolve => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const {graph, input, props, scalar} = makeFixture(device, resources);
    graph.add(
      new GPUBufferSurfaceWithMembership({
        ...props,
        dissolve,
        distances: input('distances', 'float32', Float32Array.of(1)),
        geometry: makeRectangleGeometry(input, [[0, 0, 4, 4]]),
        capacity: {...props.capacity, nodedSegments: 1}
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    expect(await scalar('overlay-count')).toBe(0);
    expect(await scalar('overlay-overflow')).toBe(0);
    expect(await scalar('boundary-overflow')).toBe(0);
    expect(await scalar('overlay-candidate-overflow')).toBe(1);
    expect(await scalar('boundary-candidate-overflow')).toBe(1);
    // The shell and each side of its stroke have four nonzero, noncrossing edges.
    expect(await scalar('output-noded-required')).toBe(12);
    expect(await scalar('membership-left-count')).toBe(0);
    expect(await scalar('membership-left-candidate-overflow')).toBe(1);
    expect(await scalar('membership-left-complete')).toBe(0);
  });
});

it.each([
  'boundary',
  'rings',
  'vertices'
] as const)('retains final %s capacity loss when final noding also exhausts its scratch', async limitingDestination => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const boundaryCapacity = limitingDestination === 'boundary' ? 1 : 128;
    const {graph, input, props, scalar} = makeFixture(device, resources, 16, boundaryCapacity);
    const allocation = props.output.geometry;
    const ringCapacity = limitingDestination === 'rings' ? 1 : allocation.ringOffsets.length - 1;
    const vertexCapacity = limitingDestination === 'vertices' ? 5 : allocation.positions.length;
    const limit = <ViewFormat extends 'uint32' | 'float32x2'>(
      view: {buffer: GraphBufferHandle; format: ViewFormat},
      length: number
    ) => graph.createDataView(view.buffer, {format: view.format, length});
    graph.add(
      new GPUBufferSurfaceWithMembership({
        ...props,
        distances: input('distances', 'float32', Float32Array.of(1, 1, 1, 1)),
        geometry: makeRectangleGeometry(input, [
          [0, 0, 4, 4],
          [10, 0, 14, 4],
          [20, 0, 24, 4],
          [30, 0, 34, 4]
        ]),
        // Each source needs 12 noded edges. Their four dissolved boundaries need 16.
        capacity: {...props.capacity, nodedSegments: 12},
        output: {
          ...props.output,
          featureSources: undefined,
          geometry: {
            ...allocation,
            positions: limit(allocation.positions, vertexCapacity),
            featureOffsets: limit(allocation.featureOffsets, ringCapacity + 1),
            polygonOffsets: limit(allocation.polygonOffsets, ringCapacity + 1),
            ringOffsets: limit(allocation.ringOffsets, ringCapacity + 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    expect(await scalar('output-noded-required')).toBe(16);
    expect(await scalar('overlay-candidate-overflow')).toBe(1);
    expect(await scalar('boundary-candidate-overflow')).toBe(1);
    expect(await scalar('overlay-overflow')).toBe(1);
    const boundaryCount = await scalar('boundary-count');
    const boundaryRequired = await scalar('boundary-required');
    if (limitingDestination === 'boundary') {
      expect(boundaryCount).toBe(1);
      expect(boundaryRequired).toBeGreaterThan(boundaryCount);
      expect(await scalar('boundary-overflow')).toBe(1);
    } else {
      expect(boundaryCount).toBe(boundaryRequired);
      expect(await scalar('boundary-overflow')).toBe(0);
      const ringCount = await scalar('output-ring-count');
      expect(ringCount).toBe(1);
      expect(await scalar('output-required-ring-count')).toBeGreaterThan(ringCount);
    }
    expect(await scalar('membership-left-complete')).toBe(0);
  });
});

it('carries uncertainty from a withheld source through final dissolve and saturates on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const {graph, input, props, scalar, buffer} = makeFixture(device, resources);
    const injectedCounts = input('injected-counts', 'uint32', Uint32Array.of(7, 4));
    const contributor = new GPUBufferSurfaceWithMembership({
      ...props,
      distances: input('distances', 'float32', Float32Array.of(1, 1)),
      geometry: makeRectangleGeometry(input, [
        [0, 0, 4, 4],
        [10, 0, 14, 4]
      ])
    });
    const create = graph.createTransientBuffer.bind(graph);
    const handles = new Map<string, GraphBufferHandle>();
    const patch = vi.spyOn(graph, 'createTransientBuffer').mockImplementation(descriptor => {
      const handle = create(descriptor);
      handles.set(descriptor.id, handle);
      return handle;
    });
    const nodes = (() => {
      try {
        return contributor.getCommandNodes(graph);
      } finally {
        patch.mockRestore();
      }
    })();
    const getStageScalar = (suffix: string) => {
      const handle = handles.get(`${contributor.id}-independent-${suffix}`);
      if (!handle) throw new Error(`Missing source-stage scalar ${suffix}`);
      return graph.createDataView(handle, {format: 'uint32', length: 1});
    };
    const dissolveUncertain = props.output.status.uncertainCount;
    if (!dissolveUncertain) throw new Error('Expected final uncertainty destination');
    // Inject classified evidence at the stage boundaries so this checks status propagation
    // independently of how the noder's predicates produce uncertainty.
    const sourceEvidence = createWGSLKernelNode(graph, {
      id: 'inject-source-uncertainty',
      operation: 'BufferProvenanceTest',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('counts', injectedCounts),
        getWGSLKernelBinding('uncertainty', getStageScalar('uncertain-count'), 'read_write'),
        getWGSLKernelBinding('candidateLoss', getStageScalar('candidate-overflow'), 'read_write')
      ],
      body: `let count = counts[countsOffset];
  uncertainty[uncertaintyOffset] = count;
  candidateLoss[candidateLossOffset] = select(0u, 1u, count != 0u);`
    });
    const dissolveEvidence = createWGSLKernelNode(graph, {
      id: 'inject-dissolve-uncertainty',
      operation: 'BufferProvenanceTest',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('counts', injectedCounts),
        getWGSLKernelBinding('uncertainty', dissolveUncertain, 'read_write')
      ],
      body: 'uncertainty[uncertaintyOffset] = counts[countsOffset + 1u];'
    });
    const evidence = new Map([
      [`${contributor.id}-feature-0-record-noding-status`, sourceEvidence],
      [`${contributor.id}-source-buffer-loss`, dissolveEvidence]
    ]);
    graph.add(
      nodes.flatMap(node => {
        const before = evidence.get(node.id);
        return before ? [before, node] : [node];
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    expect(await scalar('overlay-count')).toBe(1);
    expect(await scalar('overlay-candidate-overflow')).toBe(1);
    expect(await scalar('output-uncertain-count')).toBe(11);
    buffer('injected-counts').write(Uint32Array.of(0xfffffffe, 4));
    submitGraph(device, compiled);
    expect(await scalar('output-uncertain-count')).toBe(0xffffffff);
    buffer('injected-counts').write(Uint32Array.of(0, 0));
    submitGraph(device, compiled);
    expect(await scalar('overlay-count')).toBe(2);
    expect(await scalar('overlay-candidate-overflow')).toBe(0);
    expect(await scalar('output-uncertain-count')).toBe(0);
  });
});
