// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUVolumeIsosurface,
  type GPUVolumeIsosurfaceOutput,
  type GPUVolumeIsosurfaceProps
} from '../../../src/raster-analysis/volume-isosurface/gpu-volume-isosurface';
import {getGPUVolumeIsosurfaceParameterValues} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  countVolumeMeshEdges,
  evaluateTrilinearGradient,
  makeSaddleVolume,
  makeSphereVolume,
  makeTorusVolume,
  traceVolumeIsosurface
} from './volume-isosurface-oracle';
import {
  CLASSIC_PLANE_WORDS,
  getBodyDiagonalTopology,
  getSignedVolume,
  makeBodyDiagonalVolume,
  makeCaseThirteenTunnel,
  makeClassicPlane,
  makeOppositeCheckerboardFaces,
  summarizeVolumeTopology,
  surroundCaseThirteenWithFaceNeighbors,
  validateTopologyReadbackCount,
  type TopologyTriangle,
  type VolumeTopologyFixture
} from './volume-topology-reference';
import {SCIKIT_IMAGE_TOPOLOGY} from './volume-topology-scikit-image-fixtures';

const STATUS_KEYS = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete'
] as const;
const SENTINEL = 0x7fc12345;

function declareTopologyMesh(
  fixture: ReturnType<typeof makeSpatialFixture>,
  volume: VolumeTopologyFixture,
  topology: GPUVolumeIsosurfaceProps['topology'],
  vertexCapacity = 512,
  triangleCapacity = 1024
) {
  const values = fixture.view('float32', volume.values, 20);
  const validity = volume.validity && fixture.view('uint32', volume.validity, 24);
  const parameters = fixture.view(
    'float32',
    getGPUVolumeIsosurfaceParameterValues(volume.grid, volume.isovalue),
    16
  );
  const positionWords = new Uint32Array(3 * vertexCapacity).fill(SENTINEL);
  const positions = fixture.view('float32x3', positionWords, 16);
  const normals = fixture.view('float32x3', positionWords, 20);
  const triangleWords = fixture.view(
    'uint32',
    new Uint32Array(3 * triangleCapacity).fill(SENTINEL),
    28
  );
  const sourceCellRows = fixture.view(
    'uint32',
    new Uint32Array(triangleCapacity).fill(SENTINEL),
    8
  );
  const statusPorts = STATUS_KEYS.map(() => fixture.view('uint32', Uint32Array.of(SENTINEL), 12));
  const status = Object.fromEntries(
    STATUS_KEYS.map((key, index) => [key, statusPorts[index].view])
  ) as GPUVolumeIsosurfaceOutput['status'];
  const triangles = fixture.graph.createDataView(triangleWords.view.buffer, {
    format: 'uint32x3',
    byteOffset: 28,
    length: triangleCapacity
  });
  fixture.graph.add(
    new GPUVolumeIsosurface({
      id: `volume-${topology ?? 'default'}`,
      grid: volume.grid,
      topology,
      values: values.view,
      validity: validity?.view,
      parameters: parameters.view,
      output: {
        positions: positions.view,
        normals: normals.view,
        triangles,
        sourceCellRows: sourceCellRows.view,
        status
      }
    })
  );

  return {
    values,
    parameters,
    read: async () => {
      const [statusWords, positionsFlat, normalsFlat, indices, sources] = await Promise.all([
        Promise.all(statusPorts.map(port => readIntegers(port.buffer, 12))),
        readFloats(positions.buffer, 16),
        readFloats(normals.buffer, 20),
        readIntegers(triangleWords.buffer, 28),
        readIntegers(sourceCellRows.buffer, 8)
      ]);
      const counts = Object.fromEntries(
        STATUS_KEYS.map((key, index) => [key, statusWords[index][0]])
      ) as Record<(typeof STATUS_KEYS)[number], number>;
      validateTopologyReadbackCount('count', counts.count, triangleCapacity);
      validateTopologyReadbackCount('vertexCount', counts.vertexCount, vertexCapacity);
      const faces: TopologyTriangle[] = [];
      for (let triangle = 0; triangle < counts.count; triangle++) {
        const word = 3 * triangle;
        faces.push([indices[word], indices[word + 1], indices[word + 2]]);
      }
      return {
        counts,
        faces,
        sources: sources.slice(0, counts.count),
        positions: positionsFlat.slice(0, 3 * counts.vertexCount),
        normals: normalsFlat.slice(0, 3 * counts.vertexCount)
      };
    },
    readVertexWords: () =>
      Promise.all([readIntegers(positions.buffer, 16), readIntegers(normals.buffer, 20)]),
    readIndexWords: () => readIntegers(triangleWords.buffer, 28)
  };
}

type TopologyMeshReadback = Awaited<ReturnType<ReturnType<typeof declareTopologyMesh>['read']>>;

const CENTER_CELL_ROW = 13;

function getCenterBridgeVertices(mesh: TopologyMeshReadback, edgeVertexCount: number) {
  const vertices = new Set<number>();
  for (const [triangle, face] of mesh.faces.entries()) {
    if (mesh.sources[triangle] === CENTER_CELL_ROW) {
      for (const vertex of face) {
        if (vertex >= edgeVertexCount) {
          vertices.add(vertex);
        }
      }
    }
  }
  return [...vertices];
}

function expectIndexedTopology(
  mesh: TopologyMeshReadback,
  expected: {euler: number; components: number; boundaryEdges: number; signedVolumeSign?: number}
) {
  expect(mesh.counts).toMatchObject({
    complete: 1,
    overflow: 0,
    requiredCount: mesh.counts.count,
    requiredVertexCount: mesh.counts.vertexCount
  });
  expect(mesh.positions.every(Number.isFinite)).toBe(true);
  expect(mesh.normals.every(Number.isFinite)).toBe(true);
  for (const face of mesh.faces) {
    expect(new Set(face).size).toBe(3);
    expect(face.every(vertex => vertex < mesh.counts.vertexCount)).toBe(true);
  }
  expect(summarizeVolumeTopology(mesh.faces)).toEqual({
    euler: expected.euler,
    components: expected.components,
    boundaryEdges: expected.boundaryEdges,
    nonManifoldEdges: 0,
    inconsistentEdges: 0,
    nonManifoldVertices: 0
  });
  if (expected.signedVolumeSign !== undefined) {
    expect(Math.sign(getSignedVolume(mesh.positions, mesh.faces))).toBe(expected.signedVolumeSign);
  }
}

it.each([
  [2, -1, SCIKIT_IMAGE_TOPOLOGY.separatedPositiveBody],
  [4, -1, SCIKIT_IMAGE_TOPOLOGY.joinedPositiveBody],
  [4, 1, SCIKIT_IMAGE_TOPOLOGY.joinedNegativeBody],
  // Lewiner 0.24.0 connects this sign orientation. The analytic separating plane wins.
  [2, 1, {euler: 4, components: 2, boundaryEdges: 0, signedVolumeSign: 1}]
] as const)('resolves the padded body diagonal, strength %s and polarity %s', async (strength, polarity, expected) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const mesh = declareTopologyMesh(
      fixture,
      makeBodyDiagonalVolume(strength, true, polarity),
      'mc33'
    );
    await fixture.run();
    await mesh.read().then(result => expectIndexedTopology(result, expected));
  } finally {
    fixture.destroy();
  }
});

it.each(
  [0, 1, 2].flatMap(sweepAxis => [false, true].map(joined => [sweepAxis, joined] as const))
)('certifies matching checkerboard faces on axis %s, joined=%s', async (sweepAxis, joined) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeOppositeCheckerboardFaces(joined, sweepAxis);
    const mesh = declareTopologyMesh(fixture, volume, 'mc33');
    await fixture.run();
    expectIndexedTopology(await mesh.read(), {
      euler: joined ? 0 : 2,
      components: joined ? 1 : 2,
      boundaryEdges: 8
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  3 - 1 / 1024,
  3 + 1 / 1024,
  64
])('certifies the analytic body-diagonal topology at strength %s', async strength => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeBodyDiagonalVolume(strength, false);
    // The skewed review case joins via the negative diagonal in the z=3/4 slice.
    if (strength === 64) {
      volume.values[7] = -1;
    }
    const expected =
      strength === 64
        ? {euler: 0, components: 1, boundaryEdges: 6}
        : getBodyDiagonalTopology(strength);
    const mesh = declareTopologyMesh(fixture, volume, 'mc33');
    await fixture.run();
    const result = await mesh.read();
    expectIndexedTopology(result, expected);
    expect(result.counts).toMatchObject({count: expected.components === 1 ? 6 : 2, vertexCount: 6});
  } finally {
    fixture.destroy();
  }
});

it.each([
  [makeSphereVolume(), SCIKIT_IMAGE_TOPOLOGY.sphere],
  [makeTorusVolume(), SCIKIT_IMAGE_TOPOLOGY.torus]
] as const)('matches scikit-image and the analytic genus on a closed field', async (volume, expected) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = summarizeVolumeTopology(traceVolumeIsosurface(volume).triangles);
    expect(reference).toMatchObject({
      euler: expected.euler,
      components: expected.components,
      boundaryEdges: 0
    });
    const mesh = declareTopologyMesh(fixture, volume, 'mc33');
    await fixture.run();
    expectIndexedTopology(await mesh.read(), expected);
  } finally {
    fixture.destroy();
  }
});

it('shares only the two correct face segments, with opposite orientation and both source cubes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const mesh = declareTopologyMesh(fixture, makeSaddleVolume([-1, 2, -1, 2]), 'mc33');
    await fixture.run();
    const result = await mesh.read();
    const {faces, positions, sources} = result;
    expectIndexedTopology(result, SCIKIT_IMAGE_TOPOLOGY.sharedFace);
    const seam = countVolumeMeshEdges(faces).filter(edge =>
      edge.vertices.every(vertex => positions[3 * vertex] === 1)
    );
    const actualSegments = seam
      .map(({vertices, count, direction}) => {
        expect(count).toBe(2);
        expect(direction).toBe(0);
        const sourceRows = faces.flatMap((triangle, index) =>
          vertices.every(vertex => triangle.includes(vertex)) ? [sources[index]] : []
        );
        expect(sourceRows.sort()).toEqual([0, 1]);
        return vertices
          .map(vertex => positions.slice(3 * vertex + 1, 3 * vertex + 3))
          .sort(([firstVertical], [secondVertical]) => firstVertical - secondVertical);
      })
      .sort(([first], [second]) => first[0] - second[0]);
    const expected = SCIKIT_IMAGE_TOPOLOGY.sharedFace.segments.flat(2);
    expect(actualSegments.flat(2)).toHaveLength(expected.length);
    for (const [index, coordinate] of actualSegments.flat(2).entries()) {
      expect(Math.abs(coordinate - expected[index])).toBeLessThan(2e-6);
    }
    mesh.values.buffer.write(makeSaddleVolume([-1, 1, -1, 1]).values, 20);
    await fixture.run();
    expect((await mesh.read()).counts).toMatchObject({overflow: 0, complete: 0});
  } finally {
    fixture.destroy();
  }
});

it.each([
  1, -1
])('distinguishes the published 13.5.2 tunnel and disk at polarity %s', async polarity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeCaseThirteenTunnel();
    volume.values = volume.values.map(value => polarity * value);
    const mesh = declareTopologyMesh(fixture, volume, 'mc33');
    await fixture.run();
    const result = await mesh.read();
    expectIndexedTopology(result, {euler: 1, components: 2, boundaryEdges: 12});
    const {values} = volume;
    const cornerValue = values[1];
    // The isolated component encloses corner 1. Its three crossings are on edges 0, 3 and 4.
    const crossings = [
      [values[0] / (values[0] - cornerValue), 0, 0],
      [1, -cornerValue / (values[3] - cornerValue), 0],
      [1, 0, -cornerValue / (values[5] - cornerValue)]
    ];
    const diskVertices = crossings.map(crossing => {
      for (let vertex = 0; vertex < result.counts.vertexCount; vertex++) {
        if (
          crossing.every(
            (coordinate, axis) => Math.abs(result.positions[3 * vertex + axis] - coordinate) < 2e-6
          )
        ) {
          return vertex;
        }
      }
      throw new Error(`no vertex at corner 1 crossing ${crossing.join(', ')}`);
    });
    const disk = result.faces.filter(face => face.some(vertex => diskVertices.includes(vertex)));
    expect(disk).toHaveLength(1);
    expect(new Set(disk[0])).toEqual(new Set(diskVertices));
    const [first, second, third] = disk[0].map(vertex =>
      result.positions.slice(3 * vertex, 3 * vertex + 3)
    );
    const firstSide = second.map((coordinate, axis) => coordinate - first[axis]);
    const secondSide = third.map((coordinate, axis) => coordinate - first[axis]);
    const normal = firstSide.map((_, axis) => {
      const next = (axis + 1) % 3;
      const last = (axis + 2) % 3;
      return firstSide[next] * secondSide[last] - firstSide[last] * secondSide[next];
    });
    expect(Math.sign(-normal[0] + normal[1] + normal[2])).toBe(polarity);
    // The six-edge and three-edge cycles cannot form a wholly off-face strip.
    expect(result.counts.vertexCount).toBeGreaterThan(12);
    expect(result.counts.count).toBe(10 + 2 * (result.counts.vertexCount - 12));
  } finally {
    fixture.destroy();
  }
});

it('keeps private tunnel bridges off shared faces and normalizes the gradient at their displaced positions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const center = makeCaseThirteenTunnel();
    const volume = surroundCaseThirteenWithFaceNeighbors(center);
    const edgeVertexCount = traceVolumeIsosurface(volume).edgeVertices.length;
    const boundary = traceVolumeIsosurface(center);
    const boundaryEdges = countVolumeMeshEdges(boundary.triangles).filter(edge => edge.count === 1);
    const mesh = declareTopologyMesh(fixture, volume, 'mc33');
    await fixture.run();
    const result = await mesh.read();
    expect(result.counts).toMatchObject({complete: 1, overflow: 0});
    const bridges = getCenterBridgeVertices(result, edgeVertexCount);
    expect(bridges.length).toBeGreaterThan(0);
    for (const vertex of bridges) {
      const point: [number, number, number] = [
        result.positions[3 * vertex] - 1,
        result.positions[3 * vertex + 1] - 1,
        result.positions[3 * vertex + 2] - 1
      ];
      expect(point.every(coordinate => coordinate > 0 && coordinate < 1)).toBe(true);
      const gradient = evaluateTrilinearGradient(center.values, point, center.grid.spacing);
      const length = Math.hypot(...gradient);
      expect(length).toBeGreaterThan(0);
      for (const [axis, component] of gradient.entries()) {
        expect(Math.abs(result.normals[3 * vertex + axis] - component / length)).toBeLessThan(2e-5);
      }
    }

    const actualEdges = countVolumeMeshEdges(result.faces);
    const cellStrides = [1, 3, 9];
    for (const [axis, stride] of cellStrides.entries()) {
      for (const side of [0, 1]) {
        const expected = boundaryEdges.filter(edge =>
          edge.vertices.every(vertex => boundary.positions[vertex][axis] === side)
        );
        // Every face of the published cell is a checkerboard with two contour segments.
        expect(expected).toHaveLength(2);
        const actual = actualEdges.filter(edge =>
          edge.vertices.every(vertex => {
            const coordinates = result.positions.slice(3 * vertex, 3 * vertex + 3);
            return (
              coordinates[axis] === 1 + side &&
              coordinates.every(coordinate => coordinate >= 1 && coordinate <= 2)
            );
          })
        );
        expect(actual).toHaveLength(expected.length);
        for (const segment of expected) {
          const matching = actual.filter(edge =>
            segment.vertices.every(expectedVertex =>
              edge.vertices.some(vertex =>
                boundary.positions[expectedVertex].every(
                  (coordinate, dimension) =>
                    Math.abs(result.positions[3 * vertex + dimension] - 1 - coordinate) < 2e-6
                )
              )
            )
          );
          expect(matching).toHaveLength(1);
          const [{vertices, count, direction}] = matching;
          expect(count).toBe(2);
          expect(direction).toBe(0);
          const sources = result.faces.flatMap((face, index) =>
            vertices.every(vertex => face.includes(vertex)) ? [result.sources[index]] : []
          );
          expect(new Set(sources)).toEqual(
            new Set([CENTER_CELL_ROW, CENTER_CELL_ROW + (2 * side - 1) * stride])
          );
        }
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves classic vertex and index words on a cell whose interior route changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeBodyDiagonalVolume(4, true);
    const defaultRoute = declareTopologyMesh(fixture, volume, undefined);
    const classic = declareTopologyMesh(fixture, volume, 'face-decider');
    const interior = declareTopologyMesh(fixture, volume, 'mc33');
    await fixture.run();
    expect(await defaultRoute.readVertexWords()).toEqual(await classic.readVertexWords());
    expect(await defaultRoute.readIndexWords()).toEqual(await classic.readIndexWords());
    const classicMesh = await classic.read();
    const baseline = traceVolumeIsosurface(volume);
    expect(classicMesh.positions).toEqual(baseline.positions.flat().map(Math.fround));
    expect(classicMesh.faces).toEqual(baseline.triangles);
    expectIndexedTopology(classicMesh, {
      euler: 4,
      components: 2,
      boundaryEdges: 0,
      signedVolumeSign: 1
    });
    expectIndexedTopology(await interior.read(), SCIKIT_IMAGE_TOPOLOGY.joinedNegativeBody);
  } finally {
    fixture.destroy();
  }
});

it.each([
  ['default', undefined],
  ['face-decider', 'face-decider']
] as const)('matches the frozen classic position, normal and index words for %s', async (_route, topology) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const mesh = declareTopologyMesh(fixture, makeClassicPlane(), topology, 8, 8);
    await fixture.run();
    const result = await mesh.read();
    expect(result.counts).toMatchObject({count: 2, vertexCount: 4, complete: 1});
    const [positions, normals] = await mesh.readVertexWords();
    const indices = await mesh.readIndexWords();
    expect(positions.slice(0, 3 * result.counts.vertexCount)).toEqual(
      CLASSIC_PLANE_WORDS.positions
    );
    expect(normals.slice(0, 3 * result.counts.vertexCount)).toEqual(CLASSIC_PLANE_WORDS.normals);
    expect(indices.slice(0, 3 * result.counts.count)).toEqual(CLASSIC_PLANE_WORDS.indices);
  } finally {
    fixture.destroy();
  }
});

it('reports topology-dependent count-only overflow when the live isovalue moves', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeBodyDiagonalVolume(4, false);
    const measured = declareTopologyMesh(fixture, volume, 'mc33', 0, 0);
    const setLevel = (level: number) =>
      measured.parameters.buffer.write(
        getGPUVolumeIsosurfaceParameterValues(volume.grid, level),
        16
      );
    await fixture.run();
    expect((await measured.read()).counts).toMatchObject({
      count: 0,
      requiredCount: 6,
      vertexCount: 0,
      requiredVertexCount: 6,
      overflow: 1,
      complete: 0
    });
    setLevel(-0.5);
    await fixture.run();
    expect((await measured.read()).counts).toMatchObject({
      requiredCount: 2,
      requiredVertexCount: 6,
      overflow: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('ends the triangle prefix at the first unavailable private tunnel vertex', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const completeFixture = makeSpatialFixture(device);
  const reducedFixture = makeSpatialFixture(device);
  try {
    const volume = surroundCaseThirteenWithFaceNeighbors();
    const edgeVertexCount = traceVolumeIsosurface(volume).edgeVertices.length;
    const full = declareTopologyMesh(completeFixture, volume, 'mc33', 128, 128);
    await completeFixture.run();
    const baseline = await full.read();
    expect(baseline.counts).toMatchObject({complete: 1, overflow: 0});
    const bridges = getCenterBridgeVertices(baseline, edgeVertexCount);
    expect(bridges.length).toBeGreaterThan(0);
    // Twelve central crossings and two outward crossings per face are all shared grid vertices.
    const capacity = 24;
    expect(edgeVertexCount).toBe(capacity);
    expect(Math.min(...bridges)).toBe(capacity);
    const firstUnavailable = baseline.faces.findIndex(face =>
      face.some(vertex => vertex >= capacity)
    );
    // Face neighbors preceding the central cube have stored grid-edge vertices.
    expect(firstUnavailable).toBeGreaterThan(0);
    expect(baseline.sources[firstUnavailable]).toBe(CENTER_CELL_ROW);

    const reduced = declareTopologyMesh(reducedFixture, volume, 'mc33', capacity, 128);
    await reducedFixture.run();
    const result = await reduced.read();
    expect(result.counts).toEqual({
      count: firstUnavailable,
      requiredCount: baseline.counts.count,
      vertexCount: capacity,
      requiredVertexCount: baseline.counts.vertexCount,
      overflow: 1,
      complete: 0
    });
    expect(result.faces).toEqual(baseline.faces.slice(0, firstUnavailable));
    expect(result.sources).toEqual(baseline.sources.slice(0, firstUnavailable));
  } finally {
    reducedFixture.destroy();
    completeFixture.destroy();
  }
});

it('withholds the topology certificate on a singular saddle and republishes it after replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeBodyDiagonalVolume(4, false);
    const mesh = declareTopologyMesh(fixture, volume, 'mc33');
    for (const [level, count, complete] of [
      [0, 6, 1],
      [-0.25, 2, 0],
      [-0.5, 2, 1],
      [0, 6, 1]
    ]) {
      mesh.parameters.buffer.write(getGPUVolumeIsosurfaceParameterValues(volume.grid, level), 16);
      await fixture.run();
      expect((await mesh.read()).counts).toEqual({
        count,
        requiredCount: count,
        vertexCount: 6,
        requiredVertexCount: 6,
        overflow: 0,
        complete
      });
    }
    mesh.values.buffer.write(Float32Array.of(-9, 1, 1, 1, 1, 1, 1, -1), 20);
    await fixture.run();
    expectIndexedTopology(await mesh.read(), {euler: 2, components: 2, boundaryEdges: 6});
  } finally {
    fixture.destroy();
  }
});
