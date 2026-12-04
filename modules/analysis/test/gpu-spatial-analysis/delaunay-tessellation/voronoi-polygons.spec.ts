// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  importGraphBuffer,
  readPackedBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUVoronoiDiagram} from '../../../src/gpu-spatial-analysis/delaunay-tessellation/gpu-voronoi-diagram';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  clipVoronoiReference,
  containsVoronoiReferencePoint,
  getVoronoiReferenceArea,
  type VoronoiBounds,
  type VoronoiPoint
} from './voronoi-polygon-reference';

type Scene = {
  sites: readonly VoronoiPoint[];
  triangles: readonly number[];
  bounds: VoronoiBounds;
};
type Capacity = {features: number; vertices: number; edges: number};
type Replay = {
  bounds?: VoronoiBounds;
  triangleCount?: number;
  overflow?: number;
  converged?: number;
  complete?: number;
  candidateOverflow?: number;
};

const GUARD_WORD = 0xdeadbeef;
const GUARD_WORD_COUNT = 2;
const RELATIVE_AREA_TOLERANCE = 2e-5;
const RELATIVE_MEMBERSHIP_TOLERANCE = 2e-6;
const DEFAULT_CAPACITY = {features: 8, vertices: 64, edges: 16};

async function makeDiagram(
  scene: Scene,
  capacity: Capacity = DEFAULT_CAPACITY,
  includePolygons = true
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const guardedBuffers: Buffer[] = [];
  const input = <Format extends 'float32x2' | 'float32x4' | 'uint32x3' | 'uint32'>(
    name: string,
    format: Format,
    values: Uint32Array | Float32Array,
    rows: number
  ) => {
    // Graph views with zero rows still need a format-sized backing allocation.
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, rows)};
  };
  const output = <Format extends 'float32x2' | 'float32x4' | 'uint32x2' | 'uint32'>(
    name: string,
    format: Format,
    rows: number,
    guarded = false
  ) => {
    const components = format === 'float32x4' ? 4 : format === 'uint32' ? 1 : 2;
    const words = Math.max(1, rows) * components;
    const buffer = createOutputBuffer(device, words + (guarded ? 2 * GUARD_WORD_COUNT : 0));
    buffers.push(buffer);
    if (guarded) {
      guardedBuffers.push(buffer);
      buffer.write(new Uint32Array(buffer.byteLength / 4).fill(GUARD_WORD));
      const handle = graph.importBuffer(
        {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      return {
        buffer,
        view: graph.createDataView(handle, {format, length: rows, byteOffset: 4 * GUARD_WORD_COUNT})
      };
    }
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, rows)};
  };

  const positions = input(
    'positions',
    'float32x2',
    Float32Array.from(scene.sites.length ? scene.sites.flat() : [0, 0]),
    scene.sites.length
  );
  const triangles = input(
    'triangles',
    'uint32x3',
    // On zero-triangle fixtures the stale candidate triple must be ignored.
    Uint32Array.from(scene.triangles.length ? scene.triangles : [0, 1, 2]),
    Math.max(1, scene.triangles.length / 3)
  );
  const triangleCount = input(
    'triangle-count',
    'uint32',
    Uint32Array.of(scene.triangles.length / 3),
    1
  );
  const clipBounds = input('bounds', 'float32x4', Float32Array.from(scene.bounds), 1);
  const triangleOverflow = input('triangle-overflow', 'uint32', Uint32Array.of(0), 1);
  const triangleConverged = input('triangle-converged', 'uint32', Uint32Array.of(1), 1);
  const triangleComplete = input('triangle-complete', 'uint32', Uint32Array.of(1), 1);
  const triangleCandidateOverflow = input(
    'triangle-candidate-overflow',
    'uint32',
    Uint32Array.of(0),
    1
  );

  const segments = output('segments', 'float32x4', capacity.edges);
  const edgeSites = output('edge-sites', 'uint32x2', capacity.edges);
  const edgeCount = output('edge-count', 'uint32', 1);
  const edgeRequiredCount = output('edge-required-count', 'uint32', 1);
  const edgeOverflow = output('edge-overflow', 'uint32', 1);
  const edgeComplete = output('edge-complete', 'uint32', 1);
  const edgeConverged = output('edge-converged', 'uint32', 1);
  const edgeCandidateOverflow = output('edge-candidate-overflow', 'uint32', 1);
  const cellPositions = output('cell-positions', 'float32x2', capacity.vertices, true);
  const sourceRows = output('source-rows', 'uint32', capacity.features, true);
  const featureOffsets = output('feature-offsets', 'uint32', capacity.features + 1, true);
  const polygonOffsets = output('polygon-offsets', 'uint32', capacity.features + 1, true);
  const ringOffsets = output('ring-offsets', 'uint32', capacity.features + 1, true);
  const status = {
    count: output('cell-count', 'uint32', 1),
    requiredCount: output('cell-required-count', 'uint32', 1),
    vertexCount: output('vertex-count', 'uint32', 1),
    requiredVertexCount: output('required-vertex-count', 'uint32', 1),
    overflow: output('cell-overflow', 'uint32', 1),
    complete: output('cell-complete', 'uint32', 1),
    candidateOverflow: output('cell-candidate-overflow', 'uint32', 1),
    invalidCount: output('cell-invalid-count', 'uint32', 1),
    unresolvedCount: output('cell-unresolved-count', 'uint32', 1)
  };

  try {
    graph.add(
      new GPUVoronoiDiagram({
        positions: positions.view,
        triangles: triangles.view,
        triangleCount: triangleCount.view,
        triangleStatus: {
          overflow: triangleOverflow.view,
          converged: triangleConverged.view,
          complete: triangleComplete.view,
          candidateOverflow: triangleCandidateOverflow.view
        },
        clipBounds: clipBounds.view,
        output: {
          segments: segments.view,
          siteIds: edgeSites.view,
          status: {
            count: edgeCount.view,
            requiredCount: edgeRequiredCount.view,
            overflow: edgeOverflow.view,
            complete: edgeComplete.view,
            converged: edgeConverged.view,
            candidateOverflow: edgeCandidateOverflow.view
          },
          polygons: includePolygons
            ? {
                geometry: {
                  kind: 'polygons',
                  positions: cellPositions.view,
                  featureOffsets: featureOffsets.view,
                  polygonOffsets: polygonOffsets.view,
                  ringOffsets: ringOffsets.view
                },
                sourceFeatureRows: sourceRows.view,
                status: {
                  count: status.count.view,
                  requiredCount: status.requiredCount.view,
                  vertexCount: status.vertexCount.view,
                  requiredVertexCount: status.requiredVertexCount.view,
                  overflow: status.overflow.view,
                  complete: status.complete.view,
                  candidateOverflow: status.candidateOverflow.view,
                  invalidCount: status.invalidCount.view,
                  unresolvedCount: status.unresolvedCount.view
                }
              }
            : undefined
        }
      })
    );
    const compiled = graph.compile();
    const scalar = async (buffer: Buffer) => (await readUint32(buffer, 1))[0];
    const readPrefix = (buffer: Buffer, words: number) =>
      words > 0 ? readUint32(buffer, words) : Promise.resolve([]);
    const readView = async (
      destination: {buffer: Buffer; view: {byteOffset: number}},
      wordCount: number,
      format: 'uint32' | 'float32' = 'uint32'
    ) =>
      wordCount > 0
        ? Array.from(
            await readPackedBuffer(
              destination.buffer,
              destination.view.byteOffset,
              format,
              wordCount
            )
          )
        : [];
    return {
      destroy() {
        compiled.destroy();
        buffers.forEach(buffer => buffer.destroy());
      },
      async submit(replay: Replay = {}) {
        clipBounds.buffer.write(Float32Array.from(replay.bounds ?? scene.bounds));
        triangleCount.buffer.write(
          Uint32Array.of(replay.triangleCount ?? scene.triangles.length / 3)
        );
        triangleOverflow.buffer.write(Uint32Array.of(replay.overflow ?? 0));
        triangleConverged.buffer.write(Uint32Array.of(replay.converged ?? 1));
        triangleComplete.buffer.write(Uint32Array.of(replay.complete ?? 1));
        triangleCandidateOverflow.buffer.write(Uint32Array.of(replay.candidateOverflow ?? 0));
        submitGraph(device, compiled);

        const writtenEdges = await scalar(edgeCount.buffer);
        const edges = {
          count: writtenEdges,
          required: await scalar(edgeRequiredCount.buffer),
          overflow: await scalar(edgeOverflow.buffer),
          complete: await scalar(edgeComplete.buffer),
          converged: await scalar(edgeConverged.buffer),
          candidateOverflow: await scalar(edgeCandidateOverflow.buffer),
          words: await readPrefix(segments.buffer, writtenEdges * 4),
          sites: await readPrefix(edgeSites.buffer, writtenEdges * 2)
        };
        const polygonStatus = {
          count: await scalar(status.count.buffer),
          requiredCount: await scalar(status.requiredCount.buffer),
          vertexCount: await scalar(status.vertexCount.buffer),
          requiredVertexCount: await scalar(status.requiredVertexCount.buffer),
          overflow: await scalar(status.overflow.buffer),
          complete: await scalar(status.complete.buffer),
          invalidCount: await scalar(status.invalidCount.buffer),
          candidateOverflow: await scalar(status.candidateOverflow.buffer),
          unresolvedCount: await scalar(status.unresolvedCount.buffer)
        };
        expect(polygonStatus.count).toBeLessThanOrEqual(capacity.features);
        expect(polygonStatus.vertexCount).toBeLessThanOrEqual(capacity.vertices);
        const source = await readView(sourceRows, capacity.features);
        const offsetCount = polygonStatus.count + 1;
        const features = await readView(featureOffsets, offsetCount);
        const polygons = await readView(polygonOffsets, offsetCount);
        const rings = await readView(ringOffsets, offsetCount);
        const vertices = await readView(cellPositions, 2 * polygonStatus.vertexCount, 'float32');
        const expectedGuards = Array(GUARD_WORD_COUNT).fill(GUARD_WORD);
        for (const buffer of guardedBuffers) {
          const words = await readUint32(buffer);
          expect(words.slice(0, GUARD_WORD_COUNT)).toEqual(expectedGuards);
          expect(words.slice(-GUARD_WORD_COUNT)).toEqual(expectedGuards);
        }
        const cells = new Map<number, VoronoiPoint[]>();
        for (let row = 0; row < polygonStatus.count; row++) {
          const points: VoronoiPoint[] = [];
          for (let vertex = rings[row]; vertex < rings[row + 1]; vertex++) {
            points.push([vertices[vertex * 2], vertices[vertex * 2 + 1]]);
          }
          cells.set(source[row], points);
        }
        return {
          edges,
          polygonStatus,
          cells,
          source,
          features,
          polygons,
          rings
        };
      }
    };
  } catch (error) {
    buffers.forEach(buffer => buffer.destroy());
    throw error;
  }
}

type DiagramReadback = Awaited<ReturnType<Awaited<ReturnType<typeof makeDiagram>>['submit']>>;

function expectOracleAgreement(readback: DiagramReadback, scene: Scene): void {
  // Match the f32 inputs delivered to the GPU while keeping the oracle arithmetic in f64.
  const bounds: VoronoiBounds = [
    Math.fround(scene.bounds[0]),
    Math.fround(scene.bounds[1]),
    Math.fround(scene.bounds[2]),
    Math.fround(scene.bounds[3])
  ];
  const cells = clipVoronoiReference(
    scene.sites.map(([horizontal, vertical]) => [Math.fround(horizontal), Math.fround(vertical)]),
    bounds
  );
  const [minimumX, minimumY, maximumX, maximumY] = bounds;
  const windowArea = (maximumX - minimumX) * (maximumY - minimumY);
  const areaTolerance = RELATIVE_AREA_TOLERANCE * windowArea;
  const membershipTolerance = RELATIVE_MEMBERSHIP_TOLERANCE * windowArea;
  const count = cells.size;
  expect(readback.polygonStatus).toMatchObject({
    count,
    requiredCount: count,
    overflow: 0,
    complete: 1,
    invalidCount: 0,
    candidateOverflow: 0,
    unresolvedCount: 0
  });
  expect(readback.polygonStatus.vertexCount).toBe(readback.polygonStatus.requiredVertexCount);
  expect(Array.from(readback.cells.keys())).toEqual(Array.from(cells.keys()));
  expect(readback.source.slice(count).every(row => row === 0xffffffff)).toBe(true);
  expect(readback.features.slice(0, count + 1)).toEqual(
    Array.from({length: count + 1}, (_, row) => row)
  );
  expect(readback.polygons.slice(0, count + 1)).toEqual(readback.features.slice(0, count + 1));
  expect(readback.rings[count]).toBe(readback.polygonStatus.vertexCount);

  let totalArea = 0;
  for (const [site, ring] of readback.cells) {
    expect(ring.length).toBeGreaterThanOrEqual(4);
    expect(ring[0]).toEqual(ring[ring.length - 1]);
    const expected = cells.get(site)!;
    for (const point of ring) {
      expect(point.every(Number.isFinite)).toBe(true);
      expect(point[0]).toBeGreaterThanOrEqual(minimumX);
      expect(point[0]).toBeLessThanOrEqual(maximumX);
      expect(point[1]).toBeGreaterThanOrEqual(minimumY);
      expect(point[1]).toBeLessThanOrEqual(maximumY);
      expect(containsVoronoiReferencePoint(expected, point, membershipTolerance)).toBe(true);
    }
    const area = getVoronoiReferenceArea(ring);
    expect(area).toBeGreaterThan(0);
    expect(Math.abs(area - getVoronoiReferenceArea(expected))).toBeLessThan(areaTolerance);
    totalArea += area;
  }
  expect(Math.abs(totalArea - (scene.sites.length ? windowArea : 0))).toBeLessThan(areaTolerance);

  // Interior probes compare ownership independently of ring start vertex, winding traversal,
  // or redundant collinear vertices. Skip probes within tolerance of a true shared boundary.
  for (let vertical = 0; vertical < 11; vertical++) {
    for (let horizontal = 0; horizontal < 13; horizontal++) {
      const point: VoronoiPoint = [
        minimumX + ((horizontal + 0.37) * (maximumX - minimumX)) / 13,
        minimumY + ((vertical + 0.61) * (maximumY - minimumY)) / 11
      ];
      const expected = Array.from(cells)
        .filter(([, ring]) => containsVoronoiReferencePoint(ring, point, -membershipTolerance))
        .map(([site]) => site);
      if (expected.length !== 1) continue;
      const owners = Array.from(readback.cells)
        .filter(([, ring]) => containsVoronoiReferencePoint(ring, point))
        .map(([site]) => site);
      expect(owners).toEqual(expected);
    }
  }
}

const CENTER_AND_HULL: Scene = {
  sites: [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1],
    [0, 0],
    [-0, 0]
  ],
  triangles: [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4],
  bounds: [-1.2, -0.8, 0.65, 1.1]
};

it('matches the all-site oracle and preserves legacy edge endpoint words and row order', async () => {
  const debug = await makeDiagram(CENTER_AND_HULL);
  try {
    const baseline = await makeDiagram(CENTER_AND_HULL, DEFAULT_CAPACITY, false);
    try {
      const result = await debug.submit();
      expectOracleAgreement(result, CENTER_AND_HULL);
      expect(result.cells.has(1)).toBe(true); // The site lies outside the clip box and owns positive area.
      expect(result.cells.has(5)).toBe(false); // Signed-zero duplicate belongs to row four.
      expect(result.edges.count).toBeGreaterThan(0);
      expect(result.edges).toEqual((await baseline.submit()).edges);
    } finally {
      baseline.destroy();
    }
  } finally {
    debug.destroy();
  }
});

it('assigns a narrow window just right of the axis bisector entirely to row one', async () => {
  const scene: Scene = {
    sites: [
      [-1, 0],
      [1, 0]
    ],
    triangles: [],
    bounds: [2 ** -27, 0, 2 ** -26, 1]
  };
  const diagram = await makeDiagram(scene);
  try {
    const result = await diagram.submit();
    expect(Array.from(result.cells.keys())).toEqual([1]);
    expect(result.polygonStatus.vertexCount).toBe(5);
    expectOracleAgreement(result, scene);
  } finally {
    diagram.destroy();
  }
});

it('separates two thin cells and pins a strict interior probe for each owner', async () => {
  const width = 2 ** -30;
  const scene: Scene = {
    sites: [
      [0, 0],
      [width, 0]
    ],
    triangles: [],
    bounds: [0, 1, width, 2]
  };
  const diagram = await makeDiagram(scene);
  try {
    const result = await diagram.submit();
    expectOracleAgreement(result, scene);
    expect(Array.from(result.cells.keys())).toEqual([0, 1]);
    const probes: VoronoiPoint[] = [
      [width / 4, 1.5],
      [(3 * width) / 4, 1.5]
    ];
    for (const [owner, point] of probes.entries()) {
      const owners = Array.from(result.cells)
        .filter(([, ring]) => containsVoronoiReferencePoint(ring, point, -width / 32))
        .map(([row]) => row);
      expect(owners).toEqual([owner]);
      expect(getVoronoiReferenceArea(result.cells.get(owner)!)).toBe(width / 2);
    }
  } finally {
    diagram.destroy();
  }
});

it('reports unresolved cells if an oblique bisector is ambiguous across the entire narrow window', async () => {
  const scene: Scene = {
    sites: [
      [-1, -(2 ** -25)],
      [1, 2 ** -25]
    ],
    triangles: [],
    bounds: [2 ** -27, 0, 2 ** -26, 2 ** -20]
  };
  const diagram = await makeDiagram(scene);
  try {
    const result = await diagram.submit();
    expect(result.polygonStatus).toMatchObject({
      count: 0,
      complete: 0,
      unresolvedCount: 2,
      overflow: 0,
      candidateOverflow: 0,
      invalidCount: 0
    });
    expect(result.rings).toEqual([0]);
    expect(result.source.every(row => row === 0xffffffff)).toBe(true);
  } finally {
    diagram.destroy();
  }
});

it.each([
  {triangles: [0, 1, 2, 0, 2, 3]},
  {triangles: [3, 1, 0, 3, 2, 1]}
])('cocircular topology $triangles closes cells and drops boundary-only contacts', async ({
  triangles
}) => {
  const scene: Scene = {
    sites: [
      [0, 0],
      [2, 0],
      [2, 2],
      [0, 2]
    ],
    bounds: [1, -1, 3, 3],
    triangles
  };
  const diagram = await makeDiagram(scene);
  try {
    const result = await diagram.submit();
    expectOracleAgreement(result, scene);
    expect(Array.from(result.cells.keys())).toEqual([1, 2]);
  } finally {
    diagram.destroy();
  }
});

it.each([
  {
    name: 'single unique site',
    sites: [
      [0, 0],
      [-0, 0]
    ],
    triangles: [],
    bounds: [-3, -1, 3, 1]
  },
  {
    name: 'two sites',
    sites: [
      [0, -2],
      [0, 2]
    ],
    triangles: [],
    bounds: [-1, -3, 1, 3]
  },
  {
    name: 'duplicate in the preceding run',
    sites: [
      [2, 0],
      [-2, 0],
      [-2, -0],
      [0, 0]
    ],
    triangles: [],
    bounds: [-3, -1, 3, 1]
  },
  {name: 'no sites', sites: [], triangles: [], bounds: [-1, -1, 1, 1]},
  {
    name: 'window with no visible edges',
    sites: [
      [0, 0],
      [2, 0],
      [0, 2]
    ],
    triangles: [0, 1, 2],
    bounds: [10, -5, 11, -4]
  }
] satisfies (Scene & {name: string})[])('matches the oracle for $name', async scene => {
  const diagram = await makeDiagram(scene);
  try {
    const result = await diagram.submit();
    expect(result.edges.count).toBe(0);
    expectOracleAgreement(result, scene);
    if (scene.name === 'window with no visible edges')
      expect(Array.from(result.cells.keys())).toEqual([1]);
  } finally {
    diagram.destroy();
  }
});

it.each([
  {features: 2, vertices: 9, edges: 0},
  {features: 1, vertices: 10, edges: 0},
  {features: 0, vertices: 10, edges: 0},
  {features: 2, vertices: 0, edges: 0}
])('writes only a prefix of complete rings with capacity %j', async capacity => {
  const scene: Scene = {
    sites: [
      [-1, 0],
      [1, 0]
    ],
    triangles: [],
    bounds: [-2, -1, 2, 1]
  };
  const diagram = await makeDiagram(scene, capacity);
  try {
    const result = await diagram.submit();
    const count = capacity.features > 0 && capacity.vertices > 0 ? 1 : 0;
    const vertexCount = count * 5;
    expect(result.polygonStatus).toEqual({
      count,
      vertexCount,
      requiredCount: 2,
      requiredVertexCount: 10,
      overflow: 1,
      complete: 0,
      candidateOverflow: 0,
      invalidCount: 0,
      unresolvedCount: 0
    });
    expect(Array.from(result.cells.keys())).toEqual(count ? [0] : []);
    expect(result.features).toEqual(count ? [0, 1] : [0]);
    expect(result.polygons).toEqual(result.features);
    expect(result.rings).toEqual(count ? [0, vertexCount] : [0]);
    expect(result.source.slice(count).every(row => row === 0xffffffff)).toBe(true);
    if (count) {
      const ring = result.cells.get(0)!;
      expect(ring[0]).toEqual(ring[ring.length - 1]);
      expect(getVoronoiReferenceArea(ring)).toBe(4);
      expect(
        ring
          .slice(0, -1)
          .map(point => point.join(','))
          .sort()
      ).toEqual(['-2,-1', '-2,1', '0,-1', '0,1']);
    }
  } finally {
    diagram.destroy();
  }
});

it('consumes upstream loss and rewrites polygon status and terminal offsets on replay', async () => {
  const diagram = await makeDiagram(CENTER_AND_HULL, {...DEFAULT_CAPACITY, edges: 1});
  try {
    const start = await diagram.submit();
    expect(start.edges.overflow).toBe(1);
    expectOracleAgreement(start, CENTER_AND_HULL);

    const invalidBounds = await diagram.submit({bounds: [0, -1, 0, 1]});
    expect(invalidBounds.polygonStatus).toMatchObject({
      count: 0,
      requiredCount: 0,
      vertexCount: 0,
      requiredVertexCount: 0,
      complete: 0,
      invalidCount: 1,
      candidateOverflow: 0,
      overflow: 0
    });
    expect(invalidBounds.rings[0]).toBe(0);
    expect(invalidBounds.features[0]).toBe(0);
    expect(invalidBounds.polygons[0]).toBe(0);
    expect(invalidBounds.source.every(row => row === 0xffffffff)).toBe(true);

    const solverLoss = await diagram.submit({converged: 0});
    expect(solverLoss.polygonStatus).toMatchObject({
      count: 0,
      requiredCount: 0,
      complete: 0,
      candidateOverflow: 0,
      overflow: 0,
      invalidCount: 0
    });
    expect(solverLoss.edges.count).toBe(0);
    const certificateLoss = await diagram.submit({complete: 0});
    expect(certificateLoss.polygonStatus).toEqual(solverLoss.polygonStatus);
    expect(certificateLoss.edges).toEqual(solverLoss.edges);
    for (const replay of [{triangleCount: 5}, {overflow: 1}, {candidateOverflow: 1}]) {
      const capacityLoss = await diagram.submit(replay);
      expect(capacityLoss.polygonStatus).toMatchObject({
        count: 0,
        complete: 0,
        candidateOverflow: 1,
        overflow: 0,
        invalidCount: 0
      });
    }

    const missingTopology = await diagram.submit({triangleCount: 0});
    expect(missingTopology.polygonStatus).toMatchObject({
      count: 0,
      complete: 0,
      unresolvedCount: 2,
      candidateOverflow: 0,
      invalidCount: 0
    });
    expectOracleAgreement(await diagram.submit(), CENTER_AND_HULL);
  } finally {
    diagram.destroy();
  }
});

it.each([
  false,
  true
])('consumes the edge certificate and candidate loss on replay with polygons=%s', async includePolygons => {
  const scene: Scene = {
    sites: [
      [0, 0],
      [2, 0],
      [0, 2]
    ],
    triangles: [0, 1, 2],
    bounds: [-1, -1, 3, 3]
  };
  const diagram = await makeDiagram(scene, DEFAULT_CAPACITY, includePolygons);
  try {
    const accepted = await diagram.submit();
    expect(accepted.edges).toMatchObject({
      count: 3,
      required: 3,
      complete: 1,
      converged: 1,
      candidateOverflow: 0,
      overflow: 0
    });
    const uncertified = await diagram.submit({complete: 0});
    expect(uncertified.edges).toEqual({
      count: 0,
      required: 0,
      complete: 0,
      converged: 0,
      candidateOverflow: 0,
      overflow: 0,
      words: [],
      sites: []
    });
    const candidateLoss = await diagram.submit({candidateOverflow: 1});
    expect(candidateLoss.edges).toEqual({...uncertified.edges, candidateOverflow: 1, overflow: 1});
    if (includePolygons) {
      expect(uncertified.polygonStatus).toMatchObject({
        count: 0,
        complete: 0,
        candidateOverflow: 0
      });
      expect(candidateLoss.polygonStatus).toMatchObject({
        count: 0,
        complete: 0,
        candidateOverflow: 1
      });
    }
    expect((await diagram.submit()).edges).toEqual(accepted.edges);
  } finally {
    diagram.destroy();
  }
});

it('reports a 65-neighbor site without publishing a partial ring for it', async () => {
  const rimCount = 65;
  // For the center of a regular rim and two adjacent rim vertices, every other rim
  // point is exterior to the triangle's circumcircle. The f32 radius error is much
  // smaller than the circumcircle gap to the next vertex at this spacing.
  const sites: VoronoiPoint[] = [
    [0, 0],
    ...Array.from({length: rimCount}, (_, row): VoronoiPoint => {
      const angle = (row * 2 * Math.PI) / rimCount;
      return [2 * Math.cos(angle), 2 * Math.sin(angle)];
    })
  ];
  const triangles = Array.from({length: rimCount}, (_, row) => [
    0,
    row + 1,
    ((row + 1) % rimCount) + 1
  ]).flat();
  const bounds: VoronoiBounds = [-3, -3, 3, 3];
  const diagram = await makeDiagram(
    {sites, triangles, bounds},
    {features: 66, vertices: 512, edges: 0}
  );
  try {
    const result = await diagram.submit();
    expect(result.polygonStatus).toMatchObject({
      count: 65,
      requiredCount: 65,
      complete: 0,
      overflow: 0,
      candidateOverflow: 1,
      invalidCount: 0,
      unresolvedCount: 1
    });
    expect(Array.from(result.cells.keys())).toEqual(
      Array.from({length: rimCount}, (_, row) => row + 1)
    );
    const firstRimCell = result.cells.get(1)!;
    const reference = clipVoronoiReference(
      sites.map(([horizontal, vertical]) => [Math.fround(horizontal), Math.fround(vertical)]),
      bounds
    );
    expect(
      Math.abs(getVoronoiReferenceArea(firstRimCell) - getVoronoiReferenceArea(reference.get(1)!))
    ).toBeLessThan(RELATIVE_AREA_TOLERANCE * 36);
  } finally {
    diagram.destroy();
  }
});

it('rejects nonfinite sites and topology referencing a non-owning duplicate', async () => {
  const scenes = [
    {
      sites: [
        [0, 0],
        [Infinity, 1]
      ],
      triangles: [],
      bounds: [-1, -1, 3, 3]
    },
    {
      sites: [
        [0, 0],
        [2, 0],
        [0, 2],
        [-0, 0]
      ],
      triangles: [3, 1, 2],
      bounds: [-1, -1, 3, 3]
    }
  ] satisfies Scene[];
  for (const [index, scene] of scenes.entries()) {
    const diagram = await makeDiagram(scene);
    try {
      const result = await diagram.submit();
      expect(result.polygonStatus).toMatchObject({
        count: 0,
        complete: 0,
        overflow: 0,
        candidateOverflow: 0,
        invalidCount: index === 0 ? 1 : 0,
        unresolvedCount: index === 0 ? 0 : 2
      });
    } finally {
      diagram.destroy();
    }
  }
});

it.each([
  {triangles: [0, 1, 2, 0, 1, 3, 0, 1, 4], unresolvedCount: 2},
  {triangles: [0, 1, 2, 0, 1, 3, 0, 1, 4, 0, 2, 3, 0, 2, 4], unresolvedCount: 3}
])('counts each endpoint of nonmanifold edges once (expected $unresolvedCount)', async fixture => {
  const scene: Scene = {
    sites: [
      [0, 0],
      [2, 0],
      [0, 2],
      [1, -1],
      [2, 2]
    ],
    triangles: fixture.triangles,
    bounds: [-1, -2, 3, 3]
  };
  const diagram = await makeDiagram(scene);
  try {
    const malformed = await diagram.submit();
    expect(malformed.polygonStatus).toMatchObject({
      count: 0,
      requiredCount: 0,
      complete: 0,
      invalidCount: 0,
      unresolvedCount: fixture.unresolvedCount,
      candidateOverflow: 0
    });
    expect(malformed.rings).toEqual([0]);
    // With only the first triangle, the two isolated sites are rows three and four.
    const replayed = await diagram.submit({triangleCount: 1});
    expect(replayed.polygonStatus).toMatchObject({
      count: 0,
      complete: 0,
      invalidCount: 0,
      unresolvedCount: 2
    });
  } finally {
    diagram.destroy();
  }
});
