// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUVolumeIsosurface,
  type GPUVolumeIsosurfaceOutput,
  type GPUVolumeIsosurfaceStatus
} from '../../../src/raster-analysis/volume-isosurface/gpu-volume-isosurface';
import {getGPUVolumeIsosurfaceParameterValues} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  countVolumeMeshEdges,
  evaluateTrilinear,
  evaluateTrilinearGradient,
  getNineEdgeLevelResidual,
  makeSaddleVolume,
  makeSphereVolume,
  makeTorusVolume,
  sampleVolume,
  traceVolumeIsosurface
} from './volume-isosurface-oracle';

const SENTINEL = 123456;
const GRID = {nx: 2, ny: 2, nz: 2, origin: [0, 0, 0], spacing: [1, 1, 1]} as const;
const NINE_EDGE_VALUES = Float32Array.of(-1, -1, 1, -1, 1, -1, -1, 1);
const STATUS_NAMES = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete'
] as const;

function makeOutput(
  fixture: ReturnType<typeof makeSpatialFixture>,
  vertexCapacity: number,
  triangleCapacity: number
) {
  const positions = fixture.view(
    'float32x3',
    new Float32Array(3 * vertexCapacity).fill(SENTINEL),
    16
  );
  const normals = fixture.view(
    'float32x3',
    new Float32Array(3 * vertexCapacity).fill(SENTINEL),
    20
  );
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
  const status = Object.fromEntries(
    STATUS_NAMES.map(name => [name, fixture.view('uint32', new Uint32Array([SENTINEL]), 12)])
  ) as Record<(typeof STATUS_NAMES)[number], ReturnType<typeof fixture.view<'uint32'>>>;
  const triangles = fixture.graph.createDataView(triangleWords.view.buffer, {
    format: 'uint32x3',
    byteOffset: 28,
    length: triangleCapacity
  });
  const output: GPUVolumeIsosurfaceOutput = {
    positions: positions.view,
    normals: normals.view,
    triangles,
    sourceCellRows: sourceCellRows.view,
    status: Object.fromEntries(
      STATUS_NAMES.map(name => [name, status[name].view])
    ) as GPUVolumeIsosurfaceStatus
  };
  return {
    output,
    readStatus: async () =>
      Object.fromEntries(
        await Promise.all(
          STATUS_NAMES.map(async name => [name, (await readIntegers(status[name].buffer, 12))[0]])
        )
      ),
    readPositions: () => readFloats(positions.buffer, 16),
    readNormals: () => readFloats(normals.buffer, 20),
    readTriangles: () => readIntegers(triangleWords.buffer, 28),
    readSources: () => readIntegers(sourceCellRows.buffer, 8)
  };
}

function expectCoordinates(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, coordinate] of expected.entries()) {
    expect(
      Number.isFinite(actual[index]) && Math.abs(actual[index] - coordinate) <= 3e-6,
      `coordinate ${index}: ${actual[index]} versus ${coordinate} (3e-6 absolute)`
    ).toBe(true);
  }
}

function expectUnitNormals(normals: readonly number[]) {
  for (let index = 0; index < normals.length; index += 3) {
    const magnitude = Math.hypot(normals[index], normals[index + 1], normals[index + 2]);
    expect(Number.isFinite(magnitude) && Math.abs(magnitude - 1) < 2e-5).toBe(true);
  }
}

function unpackTriangles(words: readonly number[]): [number, number, number][] {
  const triangles: [number, number, number][] = [];
  for (let word = 0; word < words.length; word += 3) {
    triangles.push([words[word], words[word + 1], words[word + 2]]);
  }
  return triangles;
}

it.each([
  ['sphere', makeSphereVolume(), 2],
  ['torus', makeTorusVolume(), 0]
] as const)('matches a closed indexed %s on a fixed volume', async (_name, volume, euler) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const expected = traceVolumeIsosurface(volume);
    const values = fixture.view('float32', volume.values, 20);
    const mesh = makeOutput(fixture, 1024, 2048);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid: volume.grid,
        values: values.view,
        output: mesh.output
      })
    );
    await fixture.run();
    const vertexCount = expected.positions.length;
    const triangleCount = expected.triangles.length;
    expect(await mesh.readStatus()).toEqual({
      count: triangleCount,
      requiredCount: triangleCount,
      vertexCount,
      requiredVertexCount: vertexCount,
      overflow: 0,
      complete: 1
    });
    const [positions, normals, indices, sources] = await Promise.all([
      mesh.readPositions(),
      mesh.readNormals(),
      mesh.readTriangles(),
      mesh.readSources()
    ]);
    expectCoordinates(positions.slice(0, 3 * vertexCount), expected.positions.flat());
    expectUnitNormals(normals.slice(0, 3 * vertexCount));
    expect(indices.slice(0, 3 * triangleCount)).toEqual(expected.triangles.flat());
    expect(sources.slice(0, triangleCount)).toEqual(expected.sourceCellRows);
    const edges = countVolumeMeshEdges(unpackTriangles(indices.slice(0, 3 * triangleCount)));
    expect(edges.every(edge => edge.count === 2 && edge.direction === 0)).toBe(true);
    expect(vertexCount - edges.length + triangleCount).toBe(euler);
    expect(positions[3 * vertexCount]).toBe(SENTINEL);
    expect(normals[3 * vertexCount]).toBe(SENTINEL);
    expect(indices[3 * triangleCount]).toBe(SENTINEL);
    expect(sources[triangleCount]).toBe(SENTINEL);
  } finally {
    fixture.destroy();
  }
});

it('replays both asymmetric saddle decisions and the canonical tie on a shared face', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const frames = [
      makeSaddleVolume([-3, 1, -2, 1]),
      makeSaddleVolume([-1, 3, -1, 2]),
      makeSaddleVolume([-1, 1, -1, 1]),
      // Both unscaled products overflow f32 although their ordering is well-defined.
      makeSaddleVolume([-3e30, 1e30, -2e30, 1e30]),
      // Both unscaled products are below the smallest positive f32.
      makeSaddleVolume([-1e-32, 3e-32, -1e-32, 2e-32])
    ];
    const epsilon = 2 ** -23;
    const nearTie = makeSaddleVolume([-(1 + epsilon), 1, -(1 - epsilon), 1]);
    frames.push(nearTie);
    const values = fixture.view('float32', frames[0].values);
    const mesh = makeOutput(fixture, 32, 32);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid: frames[0].grid,
        values: values.view,
        output: mesh.output
      })
    );
    for (const frame of frames) {
      values.buffer.write(frame.values);
      await fixture.run();
      const expected = traceVolumeIsosurface(frame);
      const vertexCount = expected.positions.length;
      const triangleCount = expected.triangles.length;
      expect(await mesh.readStatus()).toEqual({
        count: triangleCount,
        requiredCount: triangleCount,
        vertexCount,
        requiredVertexCount: vertexCount,
        overflow: 0,
        complete: 1
      });
      const positions = (await mesh.readPositions()).slice(0, 3 * vertexCount);
      const indices = (await mesh.readTriangles()).slice(0, 3 * triangleCount);
      expectCoordinates(positions, expected.positions.flat());
      expect(indices).toEqual(expected.triangles.flat());
      const shared = countVolumeMeshEdges(unpackTriangles(indices)).filter(edge =>
        edge.vertices.every(vertex => positions[3 * vertex] === 1)
      );
      // Tiny negatives can round a crossing on an incident axial edge onto the shared face.
      if (frame === frames[0] || frame === frames[1] || frame === frames[2] || frame === nearTie) {
        expect(shared).toHaveLength(2);
        expect(shared.every(edge => edge.count === 2 && edge.direction === 0)).toBe(true);
      }
      if (frame === nearTie) {
        const faceSide = (vertex: number) => {
          const vertical = positions[3 * vertex + 1];
          const depth = positions[3 * vertex + 2];
          if (depth === 0) return 'bottom';
          if (depth === 1) return 'top';
          if (vertical === 0) return 'left';
          if (vertical === 1) return 'right';
          throw new Error('expected a crossing on a perimeter edge of the shared face');
        };
        // AC - BD = -epsilon² exactly, so the contour isolates the two negative corners.
        expect(shared.map(edge => edge.vertices.map(faceSide).sort().join('/')).sort()).toEqual([
          'bottom/left',
          'right/top'
        ]);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('publishes exact independent overflow counts and only addressable live triangle prefixes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const hub = {
      grid: GRID,
      values: NINE_EDGE_VALUES,
      isovalue: 0
    };
    const expected = traceVolumeIsosurface(hub);
    const values = fixture.view('float32', hub.values);
    const mesh = makeOutput(fixture, 10, 9);
    const shortVertices = makeOutput(fixture, 9, 9);
    const shortTriangles = makeOutput(fixture, 10, 2);
    const queryOnly = makeOutput(fixture, 0, 0);
    queryOnly.output.normals = queryOnly.output.positions;
    for (const [id, destination] of [
      ['full', mesh],
      ['short-vertices', shortVertices],
      ['short-triangles', shortTriangles],
      ['query-only', queryOnly]
    ] as const) {
      fixture.graph.add(
        new GPUVolumeIsosurface({
          id,
          grid: GRID,
          values: values.view,
          output: destination.output
        })
      );
    }
    await fixture.run();
    expect(await mesh.readStatus()).toEqual({
      count: 9,
      requiredCount: 9,
      vertexCount: 10,
      requiredVertexCount: 10,
      overflow: 0,
      complete: 1
    });
    const positions = await mesh.readPositions();
    expectCoordinates(positions, expected.positions.flat());
    const hubPosition = positions.slice(27, 30);
    expectCoordinates(hubPosition, [0.23705031066698112, 0.7629496893330189, 0.3725076310481132]);
    expect(Math.abs(getNineEdgeLevelResidual(hubPosition))).toBeLessThan(2e-6);
    expect(await mesh.readTriangles()).toEqual(expected.triangles.flat());
    expect(await shortVertices.readStatus()).toEqual({
      count: 0,
      requiredCount: 9,
      vertexCount: 9,
      requiredVertexCount: 10,
      overflow: 1,
      complete: 0
    });
    expect(await shortTriangles.readStatus()).toEqual({
      count: 2,
      requiredCount: 9,
      vertexCount: 10,
      requiredVertexCount: 10,
      overflow: 1,
      complete: 0
    });
    expect(await shortTriangles.readTriangles()).toEqual(expected.triangles.slice(0, 2).flat());
    expect(await queryOnly.readStatus()).toEqual({
      count: 0,
      requiredCount: 9,
      vertexCount: 0,
      requiredVertexCount: 10,
      overflow: 1,
      complete: 0
    });

    values.buffer.write(new Float32Array(8).fill(1));
    await fixture.run();
    expect(await shortVertices.readStatus()).toEqual({
      count: 0,
      requiredCount: 0,
      vertexCount: 0,
      requiredVertexCount: 0,
      overflow: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('resolves a steep trilinear level next to the corner of a nine-edge fan', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const samples = Float32Array.of(-1, 2 ** 40, 1, -1, 1, -1, -1, -1);
    const values = fixture.view('float32', samples);
    const mesh = makeOutput(fixture, 10, 9);
    fixture.graph.add(
      new GPUVolumeIsosurface({grid: GRID, values: values.view, output: mesh.output})
    );
    await fixture.run();
    expect(await mesh.readStatus()).toMatchObject({vertexCount: 10, count: 9, complete: 1});
    const positions = await mesh.readPositions();
    const point: [number, number, number] = [positions[27], positions[28], positions[29]];
    expect(point[0]).toBeGreaterThan(0);
    expect(point[0]).toBeLessThan(2 ** -39);
    expect(Math.abs(evaluateTrilinear(samples, point))).toBeLessThan(2e-6);
  } finally {
    fixture.destroy();
  }
});

it('preserves the nine-edge fan when its integer column and origin cancel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  let reference: number[] | undefined;
  for (const cellColumn of [0, 2 ** 20]) {
    const fixture = makeSpatialFixture(device);
    try {
      const grid = {...GRID, nx: cellColumn + 2, origin: [-cellColumn, 0, 0]} as const;
      const samples = new Float32Array(4 * grid.nx);
      const validity = new Uint32Array(samples.length);
      for (let sliceRow = 0; sliceRow < 4; sliceRow++) {
        const first = cellColumn + grid.nx * sliceRow;
        samples.set(NINE_EDGE_VALUES.subarray(2 * sliceRow, 2 * sliceRow + 2), first);
        validity.fill(1, first, first + 2);
      }
      const mesh = makeOutput(fixture, 10, 9);
      fixture.graph.add(
        new GPUVolumeIsosurface({
          grid,
          values: fixture.view('float32', samples).view,
          validity: fixture.view('uint32', validity).view,
          output: mesh.output
        })
      );
      await fixture.run();
      expect(await mesh.readStatus()).toMatchObject({vertexCount: 10, count: 9, complete: 1});
      expect(await mesh.readSources()).toEqual(Array(9).fill(cellColumn));
      const positions = await mesh.readPositions();
      if (reference) {
        expectCoordinates(positions, reference);
      } else {
        reference = positions;
        expect(Math.abs(getNineEdgeLevelResidual(positions.slice(27, 30)))).toBeLessThan(2e-6);
      }
    } finally {
      fixture.destroy();
    }
  }
}, 120_000);

it('points the fan normal along the local trilinear gradient in an anisotropic grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const samples = Float32Array.of(-2, 8, 1, -3, 5, -7, -3, -5);
    const parameters = fixture.view('float32', getGPUVolumeIsosurfaceParameterValues(GRID));
    const mesh = makeOutput(fixture, 10, 9);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid: GRID,
        values: fixture.view('float32', samples).view,
        parameters: parameters.view,
        output: mesh.output
      })
    );
    for (const spacing of [GRID.spacing, [2, 0.5, 4]] as const) {
      parameters.buffer.write(getGPUVolumeIsosurfaceParameterValues({...GRID, spacing}));
      await fixture.run();
      expect(await mesh.readStatus()).toMatchObject({vertexCount: 10, count: 9, complete: 1});
      const positions = await mesh.readPositions();
      const local: [number, number, number] = [
        positions[27] / spacing[0],
        positions[28] / spacing[1],
        positions[29] / spacing[2]
      ];
      const gradient = evaluateTrilinearGradient(samples, local, spacing);
      const normal = (await mesh.readNormals()).slice(27, 30);
      expectUnitNormals(normal);
      const dot = gradient.reduce((sum, component, axis) => sum + normal[axis] * component, 0);
      expect(dot / Math.hypot(...gradient)).toBeGreaterThan(0.99999);
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps the gradient contribution of an edge fraction below float32 range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {...GRID, spacing: [2 ** 100, 2 ** -126, 1]} as const;
    const samples = Float32Array.of(
      -(2 ** -100),
      2 ** 100,
      -(2 ** -100),
      2 ** 125,
      -(2 ** -100),
      2 ** 100,
      -(2 ** -100),
      2 ** 125
    );
    const mesh = makeOutput(fixture, 4, 2);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid,
        values: fixture.view('float32', samples).view,
        output: mesh.output
      })
    );
    await fixture.run();
    expect(await mesh.readStatus()).toMatchObject({vertexCount: 4, count: 2, complete: 1});
    const positions = await mesh.readPositions();
    expect(positions[0]).toBe(2 ** -100);
    expect(positions.slice(1, 3)).toEqual([0, 0]);
    const normal = (await mesh.readNormals()).slice(0, 3);
    expectUnitNormals(normal);
    expect(normal[1]).toBeGreaterThan(0.99999);
    expect(Math.abs(normal[0])).toBeLessThan(1e-12);
  } finally {
    fixture.destroy();
  }
});

it('rounds crossings to the nearest float32 and keeps every vertex on its source edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {...GRID, origin: [3, 0, 0]} as const;
    const samples = Float32Array.from({length: 8}, (_, corner) =>
      corner % 2 === 0 ? -(2 ** -60) : 0.1
    );
    const values = fixture.view('float32', samples);
    const parameters = fixture.view('float32', getGPUVolumeIsosurfaceParameterValues(grid));
    const mesh = makeOutput(fixture, 4, 2);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid,
        values: values.view,
        parameters: parameters.view,
        output: mesh.output
      })
    );
    async function expectEdges(lower: number, upper: number, rounded: number) {
      await fixture.run();
      expect(await mesh.readStatus()).toMatchObject({vertexCount: 4, count: 2, complete: 1});
      const positions = await mesh.readPositions();
      for (let edge = 0; edge < 4; edge++) {
        const horizontal = positions[3 * edge];
        expect(horizontal).toBeGreaterThanOrEqual(lower);
        expect(horizontal).toBeLessThanOrEqual(upper);
        expect(horizontal).toBe(rounded);
        expect(positions.slice(3 * edge + 1, 3 * edge + 3)).toEqual([edge % 2, edge >> 1]);
      }
    }
    await expectEdges(3, 4, 3);

    const unit = 2 ** -23;
    values.buffer.write(Float32Array.of(-1, 1, -1, 1, -1, 1, -1, 1));
    for (const lower of [1, 1 + unit]) {
      parameters.buffer.write(
        getGPUVolumeIsosurfaceParameterValues({
          ...GRID,
          origin: [lower, 0, 0],
          spacing: [unit, 1, 1]
        })
      );
      await expectEdges(lower, lower + unit, Math.fround(lower + unit / 2));
    }

    // The exact fraction falls just below an interior rounding midpoint.
    values.buffer.write(
      Float32Array.from({length: 8}, (_, corner) => (corner % 2 === 0 ? -3 + 2 * unit : 5))
    );
    parameters.buffer.write(
      getGPUVolumeIsosurfaceParameterValues({...GRID, origin: [1, 0, 0], spacing: [4 * unit, 1, 1]})
    );
    await expectEdges(1, 1 + 4 * unit, 1 + unit);
  } finally {
    fixture.destroy();
  }
});

it('updates affine, isovalue and validity at replay and uses world-space gradient normals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {...GRID, origin: [10, 20, 30], spacing: [2, 4, 8]} as const;
    const volume = sampleVolume(
      grid,
      (horizontal, vertical, depth) => horizontal - 10 + (vertical - 20) + (depth - 30) - 1
    );
    const values = fixture.view('float32', volume.values);
    const validity = fixture.view('uint32', new Uint32Array(8).fill(1));
    const parameters = fixture.view('float32', getGPUVolumeIsosurfaceParameterValues(grid), 16);
    const mesh = makeOutput(fixture, 8, 8);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid,
        values: values.view,
        validity: validity.view,
        parameters: parameters.view,
        output: mesh.output
      })
    );
    await fixture.run();
    expectCoordinates(
      (await mesh.readPositions()).slice(0, 9),
      traceVolumeIsosurface(volume).positions.flat()
    );
    const normals = (await mesh.readNormals()).slice(0, 9);
    expectCoordinates(normals, Array(9).fill(1 / Math.sqrt(3)));

    const moved = {...grid, origin: [-10, 1, 3]} as const;
    parameters.buffer.write(getGPUVolumeIsosurfaceParameterValues(moved, 0.5), 16);
    await fixture.run();
    const expected = traceVolumeIsosurface({...volume, grid: moved, isovalue: 0.5});
    expectCoordinates((await mesh.readPositions()).slice(0, 9), expected.positions.flat());
    expect(await mesh.readStatus()).toEqual({
      count: 1,
      requiredCount: 1,
      vertexCount: 3,
      requiredVertexCount: 3,
      overflow: 0,
      complete: 1
    });

    const empty = {
      count: 0,
      requiredCount: 0,
      vertexCount: 0,
      requiredVertexCount: 0,
      overflow: 0,
      complete: 1
    };
    validity.buffer.write(new Uint32Array([1, 1, 1, 1, 1, 1, 1, 0]));
    await fixture.run();
    expect(await mesh.readStatus()).toEqual(empty);
    validity.buffer.write(new Uint32Array(8).fill(1));
    const missing = volume.values.slice();
    missing[7] = Infinity;
    values.buffer.write(missing);
    await fixture.run();
    expect(await mesh.readStatus()).toEqual(empty);

    values.buffer.write(volume.values);
    parameters.buffer.write(new Float32Array([0, 0, 0, 0, 1, 1, 0]), 16);
    await fixture.run();
    expect(await mesh.readStatus()).toEqual({...empty, complete: 0});
  } finally {
    fixture.destroy();
  }
});

it('retains triangles before the first vertex-capacity failure in a later cube', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeSaddleVolume([1, 1, 1, 1]);
    volume.values[0] = -1;
    volume.values[2] = -1;
    const expected = traceVolumeIsosurface(volume);
    expect(expected.sourceCellRows).toEqual([0, 1]);
    const values = fixture.view('float32', volume.values);
    const mesh = makeOutput(fixture, 3, 2);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid: volume.grid,
        values: values.view,
        output: mesh.output
      })
    );

    await fixture.run();
    expect(await mesh.readStatus()).toEqual({
      count: 1,
      requiredCount: 2,
      vertexCount: 3,
      requiredVertexCount: 6,
      overflow: 1,
      complete: 0
    });
    expectCoordinates(await mesh.readPositions(), expected.positions.slice(0, 3).flat());
    expect((await mesh.readTriangles()).slice(0, 3)).toEqual(expected.triangles[0]);
    expect((await mesh.readSources())[0]).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('preserves the sub-ULP field residual when large world positions cancel at the crossing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const magnitude = 2 ** 60;
    const grid = {...GRID, origin: [-magnitude, 0, 0], spacing: [2 * magnitude, 1, 1]} as const;
    const volume = sampleVolume(grid, horizontal => horizontal, 1);
    const values = fixture.view('float32', volume.values);
    const mesh = makeOutput(fixture, 4, 2);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid,
        values: values.view,
        isovalue: 1,
        output: mesh.output
      })
    );
    await fixture.run();
    expect(await mesh.readStatus()).toEqual({
      count: 2,
      requiredCount: 2,
      vertexCount: 4,
      requiredVertexCount: 4,
      overflow: 0,
      complete: 1
    });
    expect((await mesh.readPositions()).filter((_, word) => word % 3 === 0)).toEqual([1, 1, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('normalizes each crossing of a diagonal plane despite the unused thin axis', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {...GRID, spacing: [1, 1, 2 ** -126]} as const;
    const volume = sampleVolume(grid, (horizontal, vertical) => horizontal + vertical - 0.5);
    const values = fixture.view('float32', volume.values);
    const mesh = makeOutput(fixture, 4, 2);
    fixture.graph.add(new GPUVolumeIsosurface({grid, values: values.view, output: mesh.output}));
    await fixture.run();
    expect(await mesh.readStatus()).toEqual({
      count: 2,
      requiredCount: 2,
      vertexCount: 4,
      requiredVertexCount: 4,
      overflow: 0,
      complete: 1
    });
    const component = Math.SQRT1_2;
    expectCoordinates(
      await mesh.readNormals(),
      Array.from({length: 4}, () => [component, component, 0]).flat()
    );
  } finally {
    fixture.destroy();
  }
});

it('refuses raw live displacement and endpoint overflow, then recovers on valid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {...GRID, nx: 3};
    const volume = sampleVolume(grid, horizontal => horizontal - 0.5);
    const values = fixture.view('float32', volume.values);
    const parameters = fixture.view('float32', getGPUVolumeIsosurfaceParameterValues(grid));
    const mesh = makeOutput(fixture, 4, 2);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid,
        values: values.view,
        parameters: parameters.view,
        output: mesh.output
      })
    );
    const complete = {
      count: 2,
      requiredCount: 2,
      vertexCount: 4,
      requiredVertexCount: 4,
      overflow: 0,
      complete: 1
    };
    const invalid = {
      count: 0,
      requiredCount: 0,
      vertexCount: 0,
      requiredVertexCount: 0,
      overflow: 0,
      complete: 0
    };
    await fixture.run();
    expect(await mesh.readStatus()).toEqual(complete);
    for (const [origin, spacing] of [
      [0, 2 ** 127],
      [2 ** 127, 2 ** 126]
    ]) {
      parameters.buffer.write(new Float32Array([origin, 0, 0, spacing, 1, 1, 0]));
      await fixture.run();
      expect(await mesh.readStatus()).toEqual(invalid);
    }
    parameters.buffer.write(new Float32Array([0, 0, 0, 2 ** 126, 1, 1, 0]));
    await fixture.run();
    expect(await mesh.readStatus()).toEqual(complete);
    expect((await mesh.readPositions()).filter((_, word) => word % 3 === 0)).toEqual(
      Array(4).fill(2 ** 125)
    );
  } finally {
    fixture.destroy();
  }
});
