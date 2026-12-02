// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPULabelSurfaceNets,
  type GPULabelSurfaceNetsOutput,
  type GPULabelSurfaceNetsStatus,
  GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS
} from '../../../src/raster-analysis/label-surface-nets';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  getLabelPairTopology,
  makeLabelBall,
  makeLabelCheckerboardFace,
  makeLabelClampCase,
  makeLabelJunction,
  makeLabelScanCarryCase,
  makeMaskedLabelPlane,
  sampleLabelVolume,
  traceLabelSurfaceNets
} from './label-surface-nets-oracle';

const SENTINEL = 123456;
const POSITION_OFFSET = 20;
const TRIANGLE_OFFSET = 28;
const PAIR_OFFSET = 44;
const SOURCE_OFFSET = 12;
const STATUS_OFFSET = 16;
const LABEL_OFFSET = 24;
const VALIDITY_OFFSET = 52;

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] satisfies (keyof GPULabelSurfaceNetsStatus)[];

function makeMesh(
  fixture: ReturnType<typeof makeSpatialFixture>,
  vertexCapacity: number,
  triangleCapacity: number
) {
  const positions = fixture.view(
    'float32x3',
    new Float32Array(3 * vertexCapacity).fill(SENTINEL),
    POSITION_OFFSET
  );
  const triangleWords = fixture.view(
    'uint32',
    new Uint32Array(3 * triangleCapacity).fill(SENTINEL),
    TRIANGLE_OFFSET
  );
  const pairWords = fixture.view(
    'uint32',
    new Uint32Array(2 * triangleCapacity).fill(SENTINEL),
    PAIR_OFFSET
  );
  const sourceCells = fixture.view(
    'uint32',
    new Uint32Array(triangleCapacity).fill(SENTINEL),
    SOURCE_OFFSET
  );
  const statusWords = STATUS_FIELDS.map(
    name => [name, fixture.view('uint32', new Uint32Array([SENTINEL]), STATUS_OFFSET)] as const
  );
  const output: GPULabelSurfaceNetsOutput = {
    positions: positions.view,
    triangles: fixture.graph.createDataView(triangleWords.view.buffer, {
      format: 'uint32x3',
      byteOffset: TRIANGLE_OFFSET,
      length: triangleCapacity
    }),
    labelPairs: fixture.graph.createDataView(pairWords.view.buffer, {
      format: 'uint32x2',
      byteOffset: PAIR_OFFSET,
      length: triangleCapacity
    }),
    sourceCellRows: sourceCells.view,
    status: Object.fromEntries(
      statusWords.map(([name, word]) => [name, word.view])
    ) as GPULabelSurfaceNetsStatus
  };
  return {
    output,
    resetMesh() {
      positions.buffer.write(new Float32Array(3 * vertexCapacity).fill(SENTINEL), POSITION_OFFSET);
      triangleWords.buffer.write(
        new Uint32Array(3 * triangleCapacity).fill(SENTINEL),
        TRIANGLE_OFFSET
      );
      pairWords.buffer.write(new Uint32Array(2 * triangleCapacity).fill(SENTINEL), PAIR_OFFSET);
      sourceCells.buffer.write(new Uint32Array(triangleCapacity).fill(SENTINEL), SOURCE_OFFSET);
    },
    async read() {
      const [positionValues, triangleValues, pairValues, sourceValues, statusValues] =
        await Promise.all([
          readFloats(positions.buffer, POSITION_OFFSET),
          readIntegers(triangleWords.buffer, TRIANGLE_OFFSET),
          readIntegers(pairWords.buffer, PAIR_OFFSET),
          readIntegers(sourceCells.buffer, SOURCE_OFFSET),
          Promise.all(
            statusWords.map(
              async ([name, word]) =>
                [name, (await readIntegers(word.buffer, STATUS_OFFSET))[0]] as const
            )
          )
        ]);
      return {
        positions: positionValues.slice(0, 3 * vertexCapacity),
        triangles: triangleValues.slice(0, 3 * triangleCapacity),
        pairs: pairValues.slice(0, 2 * triangleCapacity),
        sources: sourceValues.slice(0, triangleCapacity),
        status: Object.fromEntries(statusValues) as Record<keyof GPULabelSurfaceNetsStatus, number>
      };
    }
  };
}

async function expectMesh(
  mesh: ReturnType<typeof makeMesh>,
  expected: ReturnType<typeof traceLabelSurfaceNets>
) {
  const actual = await mesh.read();
  const vertexCount = Math.min(expected.positions.length, mesh.output.positions.length);
  const firstUnaddressable = expected.triangles.findIndex(triangle =>
    triangle.some(vertex => vertex >= vertexCount)
  );
  const addressable = firstUnaddressable < 0 ? expected.triangles.length : firstUnaddressable;
  const count = Math.min(addressable, mesh.output.triangles.length);
  const overflow = Number(
    count < expected.triangles.length || vertexCount < expected.positions.length
  );
  expect(actual.status).toEqual({
    count,
    requiredCount: expected.triangles.length,
    vertexCount,
    requiredVertexCount: expected.positions.length,
    overflow,
    complete: 1 - overflow,
    iterationCount: expected.iterationCount,
    converged: expected.converged,
    iterationLimitReached: expected.iterationLimitReached
  });
  const expectedPositions = expected.positions.slice(0, vertexCount).flat();
  for (const [word, value] of expectedPositions.entries()) {
    const coordinate = actual.positions[word];
    expect(
      Number.isFinite(coordinate) && Math.abs(coordinate - value) <= 2e-6,
      `position word ${word}: ${coordinate} versus ${value} (absolute tolerance 2e-6)`
    ).toBe(true);
  }
  expect(actual.triangles.slice(0, 3 * count)).toEqual(expected.triangles.slice(0, count).flat());
  expect(actual.pairs.slice(0, 2 * count)).toEqual(expected.labelPairs.slice(0, count).flat());
  expect(actual.sources.slice(0, count)).toEqual(expected.sourceCellRows.slice(0, count));
  expect(actual.positions.slice(3 * vertexCount)).toEqual(
    Array(3 * (mesh.output.positions.length - vertexCount)).fill(SENTINEL)
  );
  expect(actual.triangles.slice(3 * count)).toEqual(
    Array(3 * (mesh.output.triangles.length - count)).fill(SENTINEL)
  );
  expect(actual.pairs.slice(2 * count)).toEqual(
    Array(2 * (mesh.output.triangles.length - count)).fill(SENTINEL)
  );
  expect(actual.sources.slice(count)).toEqual(
    Array(mesh.output.triangles.length - count).fill(SENTINEL)
  );

  const triangles = Array.from({length: count}, (_, row): [number, number, number] => [
    actual.triangles[3 * row],
    actual.triangles[3 * row + 1],
    actual.triangles[3 * row + 2]
  ]);
  const pairs = Array.from({length: count}, (_, row): [number, number] => [
    actual.pairs[2 * row],
    actual.pairs[2 * row + 1]
  ]);
  return {actual, topology: getLabelPairTopology(triangles, pairs)};
}

function getSignedXNormals({
  positions,
  triangles,
  status
}: Awaited<ReturnType<ReturnType<typeof makeMesh>['read']>>) {
  return Array.from({length: status.count}, (_, row) => {
    const [first, second, third] = triangles.slice(3 * row, 3 * row + 3);
    const firstY = positions[3 * second + 1] - positions[3 * first + 1];
    const firstZ = positions[3 * second + 2] - positions[3 * first + 2];
    const secondY = positions[3 * third + 1] - positions[3 * first + 1];
    const secondZ = positions[3 * third + 2] - positions[3 * first + 2];
    return firstY * secondZ - firstZ * secondY;
  });
}

it('matches a closed ball with Euler characteristic two and balanced edge incidences', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeLabelBall();
    const labels = fixture.view('uint32', volume.labels, LABEL_OFFSET);
    const mesh = makeMesh(fixture, 180, 300);
    fixture.graph.add(
      new GPULabelSurfaceNets({grid: volume.grid, labels: labels.view, output: mesh.output})
    );
    await fixture.run();
    const {topology} = await expectMesh(mesh, traceLabelSurfaceNets(volume));
    expect(Array.from(topology.keys())).toEqual(['0,7']);
    const pair = topology.get('0,7')!;
    expect(pair.euler).toBe(2);
    expect(
      Array.from(pair.edges.values()).every(edge => edge.count === 2 && edge.direction === 0)
    ).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it('retains four incident faces on an unresolved checkerboard edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeLabelCheckerboardFace();
    const labels = fixture.view('uint32', volume.labels, LABEL_OFFSET);
    const mesh = makeMesh(fixture, 30, 30);
    fixture.graph.add(
      new GPULabelSurfaceNets({grid: volume.grid, labels: labels.view, output: mesh.output})
    );
    await fixture.run();
    const {topology} = await expectMesh(mesh, traceLabelSurfaceNets(volume));
    const pair = topology.get('0,7')!;
    expect(Array.from(pair.edges.values()).filter(edge => edge.count > 2)).toEqual([
      {count: 4, direction: 0}
    ]);
  } finally {
    fixture.destroy();
  }
});

it('retains three interfaces and exact high labels across smoothed, empty, and missing-data replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeLabelJunction();
    const labels = fixture.view('uint32', volume.labels, LABEL_OFFSET);
    const mesh = makeMesh(fixture, 64, 128);
    const maximumIterations = 2;
    fixture.graph.add(
      new GPULabelSurfaceNets({
        grid: volume.grid,
        labels: labels.view,
        output: mesh.output,
        maximumIterations
      })
    );

    await fixture.run();
    const {topology, actual} = await expectMesh(
      mesh,
      traceLabelSurfaceNets(volume, maximumIterations)
    );
    const junctionPairs = ['0,4294967294', '0,7', '7,4294967294'];
    expect(Array.from(topology.keys()).sort()).toEqual(junctionPairs);
    expect(
      Array.from(topology.get(junctionPairs[0])!.vertices).some(vertex =>
        junctionPairs.every(pair => topology.get(pair)!.vertices.has(vertex))
      )
    ).toBe(true);
    expect(actual.status.iterationLimitReached).toBe(1);

    for (const frame of [
      {...volume, labels: new Uint32Array(volume.labels.length)},
      {...volume, labels: volume.labels.map((label, row) => (row === 0 ? 0xffffffff : label))}
    ]) {
      mesh.resetMesh();
      labels.buffer.write(frame.labels, LABEL_OFFSET);
      await fixture.run();
      await expectMesh(mesh, traceLabelSurfaceNets(frame, maximumIterations));
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves the two exact requirements and writes only the addressable triangle prefix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = sampleLabelVolume({nx: 3, ny: 3, nz: 3}, (x, y, z) =>
      x === 1 && y === 1 && z === 1 ? 7 : 0
    );
    const labels = fixture.view('uint32', volume.labels, LABEL_OFFSET);
    const configurations = [
      [7, 16, 6],
      [8, 5, 5],
      [0, 16, 0],
      [8, 0, 0]
    ] as const;
    const meshes = configurations.map(([vertexCapacity, triangleCapacity], index) => {
      const mesh = makeMesh(fixture, vertexCapacity, triangleCapacity);
      fixture.graph.add(
        new GPULabelSurfaceNets({
          id: `capacity-${index}`,
          grid: volume.grid,
          labels: labels.view,
          output: mesh.output
        })
      );
      return mesh;
    });
    await fixture.run();
    const expected = traceLabelSurfaceNets(volume);
    for (const [index, mesh] of meshes.entries()) {
      const {actual} = await expectMesh(mesh, expected);
      expect(actual.status.count).toBe(configurations[index][2]);
      expect(actual.status.requiredCount).toBe(12);
      expect(actual.status.requiredVertexCount).toBe(8);
      expect(actual.status.overflow).toBe(1);
    }
  } finally {
    fixture.destroy();
  }
});

it('clamps Jacobi motion and stops later passes after a fixed-point sweep', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const clampVolume = makeLabelClampCase();
    const isolated = sampleLabelVolume({nx: 2, ny: 2, nz: 2}, (x, y, z) =>
      x + y + z === 3 ? 1 : 0
    );
    const clamp = makeMesh(fixture, 3, 2);
    const fixedPoint = makeMesh(fixture, 2, 2);
    fixture.graph.add(
      new GPULabelSurfaceNets({
        id: 'clamp',
        grid: clampVolume.grid,
        labels: fixture.view('uint32', clampVolume.labels).view,
        maximumIterations: 1,
        output: clamp.output
      })
    );
    fixture.graph.add(
      new GPULabelSurfaceNets({
        id: 'fixed-point',
        grid: isolated.grid,
        labels: fixture.view('uint32', isolated.labels).view,
        maximumIterations: 3,
        output: fixedPoint.output
      })
    );
    await fixture.run();
    const clamped = await expectMesh(clamp, traceLabelSurfaceNets(clampVolume, 1));
    expect(clamped.actual.positions[0]).toBe(1);
    const stable = await expectMesh(fixedPoint, traceLabelSurfaceNets(isolated, 3));
    expect(stable.actual.status.iterationCount).toBe(1);
    expect(stable.actual.status.converged).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('replays sample validity independently of label contents', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = sampleLabelVolume({nx: 3, ny: 3, nz: 3}, (x, y, z) =>
      x === 1 && y === 1 && z === 1 ? 7 : 0
    );
    const validityValues = new Uint32Array(volume.labels.length).fill(2);
    const labels = fixture.view('uint32', volume.labels, LABEL_OFFSET);
    const validity = fixture.view('uint32', validityValues, VALIDITY_OFFSET);
    const mesh = makeMesh(fixture, 10, 14);
    fixture.graph.add(
      new GPULabelSurfaceNets({
        grid: volume.grid,
        labels: labels.view,
        validity: validity.view,
        output: mesh.output
      })
    );
    const center = 13;
    for (const [validityWord, requiredVertexCount, requiredCount] of [
      [2, 8, 12],
      [0, 0, 0],
      [2, 8, 12]
    ]) {
      validityValues[center] = validityWord;
      validity.buffer.write(
        new Uint32Array([validityWord]),
        VALIDITY_OFFSET + center * Uint32Array.BYTES_PER_ELEMENT
      );
      mesh.resetMesh();
      await fixture.run();
      const {actual} = await expectMesh(
        mesh,
        traceLabelSurfaceNets({...volume, validity: validityValues})
      );
      expect(actual.status).toMatchObject({requiredVertexCount, requiredCount, complete: 1});
    }
    // A present validity word still leaves the reserved category missing.
    volume.labels[0] = 0xffffffff;
    labels.buffer.write(new Uint32Array([volume.labels[0]]), LABEL_OFFSET);
    mesh.resetMesh();
    await fixture.run();
    const {actual} = await expectMesh(
      mesh,
      traceLabelSurfaceNets({...volume, validity: validityValues})
    );
    expect(actual.status).toMatchObject({requiredVertexCount: 7, requiredCount: 6, complete: 1});
  } finally {
    fixture.destroy();
  }
});

it('detects smoothing changes past row 255 and carries vertex and triangle prefixes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const late = makeLabelScanCarryCase();
    const labels = fixture.view('uint32', late.labels, LABEL_OFFSET);
    const mesh = makeMesh(fixture, 20, 30);
    const maximumIterations = 1;
    fixture.graph.add(
      new GPULabelSurfaceNets({
        grid: late.grid,
        labels: labels.view,
        maximumIterations,
        output: mesh.output
      })
    );
    const lateBeforeSmoothing = traceLabelSurfaceNets(late);
    expect(lateBeforeSmoothing.vertexCellRows).toHaveLength(8);
    expect(lateBeforeSmoothing.vertexCellRows.every(row => row > 255)).toBe(true);
    await fixture.run();
    const {actual: first} = await expectMesh(mesh, traceLabelSurfaceNets(late, maximumIterations));
    expect(first.status).toMatchObject({
      requiredVertexCount: 8,
      requiredCount: 12,
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1
    });
    expect(first.positions[0]).toBeGreaterThan(lateBeforeSmoothing.positions[0][0]);

    const both = makeLabelScanCarryCase(true);
    mesh.resetMesh();
    labels.buffer.write(both.labels, LABEL_OFFSET);
    await fixture.run();
    const {actual: second} = await expectMesh(mesh, traceLabelSurfaceNets(both, maximumIterations));
    expect(second.status).toMatchObject({
      vertexCount: 16,
      requiredVertexCount: 16,
      count: 24,
      requiredCount: 24
    });
    expect(second.triangles.slice(36, 72)).toEqual(
      first.triangles.slice(0, 36).map(index => index + 8)
    );
    expect(second.sources.slice(12, 24)).toEqual(first.sources.slice(0, 12));
  } finally {
    fixture.destroy();
  }
});

it('keeps both triangles facing the higher label after four sweeps on a masked plane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeMaskedLabelPlane();
    const labels = fixture.view('uint32', volume.labels, LABEL_OFFSET);
    const validity = fixture.view('uint32', volume.validity, VALIDITY_OFFSET);
    const mesh = makeMesh(fixture, 6, 2);
    fixture.graph.add(
      new GPULabelSurfaceNets({
        grid: volume.grid,
        labels: labels.view,
        validity: validity.view,
        maximumIterations: 4,
        output: mesh.output
      })
    );
    await fixture.run();
    const {actual} = await expectMesh(mesh, traceLabelSurfaceNets(volume, 4));
    expect(actual.status).toMatchObject({count: 2, complete: 1, iterationCount: 4});
    expect(actual.pairs).toEqual([0, 1, 0, 1]);
    expect(actual.triangles).toEqual([4, 3, 1, 4, 1, 2]);
    for (const normal of getSignedXNormals(actual)) {
      expect(normal).toBeGreaterThan(0);
    }
    expect(actual.positions).not.toEqual(traceLabelSurfaceNets(volume).positions.flat());
  } finally {
    fixture.destroy();
  }
});

it('keeps the full planar interface when smoothing converges to zero area', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {nx: 2, ny: 5, nz: 5};
    const volume = sampleLabelVolume(grid, x => x);
    const mask = sampleLabelVolume(grid, (_x, y, z) => Number(y >= 2 && z >= 2));
    const labels = fixture.view('uint32', volume.labels, LABEL_OFFSET);
    const validity = fixture.view('uint32', mask.labels, VALIDITY_OFFSET);
    const unsmoothed = makeMesh(fixture, 4, 2);
    const smoothed = makeMesh(fixture, 4, 2);
    const inputs = {grid, labels: labels.view, validity: validity.view};
    fixture.graph.add(
      new GPULabelSurfaceNets({id: 'plane-initial', ...inputs, output: unsmoothed.output})
    );
    const maximumIterations = GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS;
    fixture.graph.add(
      new GPULabelSurfaceNets({
        id: 'plane-smoothed',
        ...inputs,
        maximumIterations,
        output: smoothed.output
      })
    );
    await fixture.run();
    const [initial, final] = await Promise.all([unsmoothed.read(), smoothed.read()]);
    for (const mesh of [initial, final]) {
      expect(mesh.status).toMatchObject({
        vertexCount: 4,
        requiredVertexCount: 4,
        count: 2,
        requiredCount: 2,
        complete: 1,
        overflow: 0
      });
      expect(mesh.positions.filter((_coordinate, word) => word % 3 === 0)).toEqual([
        0.5, 0.5, 0.5, 0.5
      ]);
      expect(mesh.pairs).toEqual([0, 1, 0, 1]);
    }
    // The initial triangles split a unit square in the YZ plane. Measure both meshes directly.
    expect(getSignedXNormals(initial)).toEqual([1, 1]);
    expect(getSignedXNormals(final)).toEqual([0, 0]);
    expect(final.triangles).toEqual(initial.triangles);
    expect(final.status).toMatchObject({converged: 1, iterationLimitReached: 0});
    expect(final.status.iterationCount).toBeGreaterThan(1);
    expect(final.status.iterationCount).toBeLessThanOrEqual(maximumIterations);
  } finally {
    fixture.destroy();
  }
});

it('classifies adjacent uint32 labels that round to the same float32 value', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const firstLabel = 0x01000000;
    const secondLabel = 0x01000001;
    expect(Math.fround(firstLabel)).toBe(Math.fround(secondLabel));
    const volume = sampleLabelVolume({nx: 2, ny: 3, nz: 3}, x =>
      x === 0 ? firstLabel : secondLabel
    );
    const labels = fixture.view('uint32', volume.labels, LABEL_OFFSET);
    const mesh = makeMesh(fixture, 4, 2);
    fixture.graph.add(
      new GPULabelSurfaceNets({grid: volume.grid, labels: labels.view, output: mesh.output})
    );
    await fixture.run();
    const {actual} = await expectMesh(mesh, traceLabelSurfaceNets(volume));
    expect(actual.status).toMatchObject({
      vertexCount: 4,
      requiredVertexCount: 4,
      count: 2,
      requiredCount: 2,
      complete: 1
    });
    expect(actual.pairs).toEqual([firstLabel, secondLabel, firstLabel, secondLabel]);
  } finally {
    fixture.destroy();
  }
});
