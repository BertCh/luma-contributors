// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getGPUVectorFormatInfo, type GPUVectorFormat} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {
  importGraphBuffer,
  GPUParameterBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUVolumeVoxelization,
  getGPUVolumeVoxelizationParameterValues,
  type GPUVolumeVoxelizationPlacement,
  type GPUVolumeVoxelizationProps
} from '../../../src/raster-analysis/voxelization/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BOUNDARY_POINTS,
  CORNER_TRIANGLE,
  countPointsOnCPU,
  createBoxMesh,
  EXTRUSIONS,
  FACE_TRIANGLE,
  isInsideExtrusionsOnCPU,
  isInsideMeshOnCPU,
  mapVolumeOnCPU,
  MAXIMUM_FINITE_F32,
  NARROW_FOOTPRINT,
  NARROW_SURFACE_TRIANGLE,
  overlapsVoxelOnCPU,
  packOccupancyOnCPU,
  SEPARATED_TRIANGLE,
  SLOPED_TETRAHEDRON,
  TANGENT_TETRAHEDRON,
  THIN_TRIANGLE,
  WRAPPING_FOOTPRINT_POLYGONS,
  type Position
} from './voxelization-oracle';

function createFixture(
  device: Device,
  dimensions: Position,
  placement: GPUVolumeVoxelizationPlacement = {origin: [0, 0, 0], voxelSize: 1}
) {
  const graph = new GPUCommandGraph(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'volume-placement',
    format: 'float32',
    length: 4,
    values: getGPUVolumeVoxelizationParameterValues(placement)
  });
  const grid = {dimensions, parameters: parameters.importToGraph(graph)};
  const buffers: Buffer[] = [];
  const upload = <Format extends GPUVectorFormat>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) => {
    const rowCount = data.byteLength / getGPUVectorFormatInfo(format).byteLength;
    const buffer = data.length ? createInputBuffer(device, data) : createOutputBuffer(device, 1);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, rowCount)};
  };
  const allocate = (name: string, count: number) => {
    const buffer = createOutputBuffer(device, count);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32', count)};
  };
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const occupancy = allocate('occupancy', Math.ceil(cellCount / 32));
  const density = allocate('density', cellCount);
  const invalidCount = allocate('invalid-count', 1);
  const candidateOverflow = allocate('candidate-overflow', 1);
  const complete = allocate('complete', 1);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  return {
    upload,
    parameters,
    add(input: GPUVolumeVoxelizationProps['input']) {
      graph.add(
        new GPUVolumeVoxelization({
          grid,
          input,
          output: {
            occupancy: occupancy.view,
            density: density.view,
            status: {
              invalidCount: invalidCount.view,
              candidateOverflow: candidateOverflow.view,
              complete: complete.view
            }
          }
        })
      );
      compiled = graph.compile();
    },
    async expectResult(
      expected: number[],
      status = {invalidCount: 0, candidateOverflow: 0, complete: 1}
    ) {
      if (!compiled) throw new Error('compile the volume graph before submitting it');
      // Dirty caller outputs on every replay, including occupancy tail bits and all status words.
      for (const output of [occupancy, density, invalidCount, candidateOverflow, complete]) {
        output.buffer.write(new Uint32Array(output.view.length).fill(0xffffffff));
      }
      submitGraph(device, compiled, undefined);
      expect(await readUint32(density.buffer)).toEqual(expected);
      expect(await readUint32(occupancy.buffer)).toEqual(packOccupancyOnCPU(expected));
      expect(await readUint32(invalidCount.buffer)).toEqual([status.invalidCount]);
      expect(await readUint32(candidateOverflow.buffer)).toEqual([status.candidateOverflow]);
      expect(await readUint32(complete.buffer)).toEqual([status.complete]);
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
      parameters.destroy();
    }
  };
}

it.each([
  'surface',
  'solid'
] as const)('voxelizes a watertight indexed box in %s mode regardless of triangle order', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [6, 6, 6] as const;
  const {positions, indices, triangles} = createBoxMesh(1.25, 4.75);
  const fixture = createFixture(device, dimensions);
  try {
    const vertices = fixture.upload('vertices', 'float32x3', new Float32Array(positions.flat()));
    const faces = fixture.upload('faces', 'uint32x3', new Uint32Array(indices));
    fixture.add({
      kind: 'mesh',
      mode,
      positions: vertices.view,
      indices: faces.view,
      candidateCapacity: 512
    });
    const expected = mapVolumeOnCPU(dimensions, (minimum, center) =>
      Number(
        mode === 'surface'
          ? triangles.some(triangle => overlapsVoxelOnCPU(triangle, minimum))
          : isInsideMeshOnCPU(triangles, center)
      )
    );
    expect(expected.filter(Boolean)).toHaveLength(mode === 'surface' ? 56 : 64);
    await fixture.expectResult(expected);

    // Reverse both triangle order and winding. Rays through the face diagonals still count once.
    faces.buffer.write(new Uint32Array([...indices].reverse()));
    await fixture.expectResult(expected);

    const editedIndices = [...indices];
    editedIndices[12] = positions.length;
    faces.buffer.write(new Uint32Array(editedIndices));
    const surviving = triangles.filter((_, triangle) => triangle !== 4);
    await fixture.expectResult(
      mapVolumeOnCPU(dimensions, (minimum, center) =>
        Number(
          mode === 'surface'
            ? surviving.some(triangle => overlapsVoxelOnCPU(triangle, minimum))
            : isInsideMeshOnCPU(surviving, center)
        )
      ),
      {invalidCount: 1, candidateOverflow: 0, complete: 0}
    );
  } finally {
    fixture.destroy();
  }
});

it('counts solid crossings above a clipped grid and returns literal parity for an open mesh', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [6, 6, 2] as const;
  const {triangles} = createBoxMesh(1.25, 4.75);
  const openRoof = triangles.slice(2, 4);
  const fixture = createFixture(device, dimensions, {origin: [0, 0, 2], voxelSize: 1});
  try {
    fixture.add({
      kind: 'mesh',
      mode: 'solid',
      positions: fixture.upload('roof', 'float32x3', new Float32Array(openRoof.flat(2))).view,
      candidateCapacity: 32
    });
    const expected = mapVolumeOnCPU(dimensions, (_, [x, y, z]) =>
      Number(isInsideMeshOnCPU(openRoof, [x, y, z + 2]))
    );
    expect(expected.filter(Boolean)).toHaveLength(32);
    await fixture.expectResult(expected);
  } finally {
    fixture.destroy();
  }
});

it('includes both closed voxel faces on exact contact and excludes separated AABB candidates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [3, 3, 3] as const;
  const fixture = createFixture(device, dimensions);
  try {
    fixture.add({
      kind: 'mesh',
      mode: 'surface',
      positions: fixture.upload(
        'face-triangle',
        'float32x3',
        new Float32Array(FACE_TRIANGLE.flat())
      ).view,
      candidateCapacity: 18
    });
    const expected = mapVolumeOnCPU(dimensions, minimum =>
      Number(overlapsVoxelOnCPU(FACE_TRIANGLE, minimum))
    );
    expect(expected.filter(Boolean)).toHaveLength(16);
    await fixture.expectResult(expected);
  } finally {
    fixture.destroy();
  }
});

it.each([
  'surface',
  'solid'
] as const)('suppresses %s output on candidate overflow and permits a later valid submission', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [3, 3, 3] as const;
  const fixture = createFixture(device, dimensions);
  try {
    const positions = fixture.upload(
      'triangle',
      'float32x3',
      new Float32Array([0.25, 0.25, 0.75, 2.75, 0.25, 0.75, 0.25, 2.75, 0.75])
    );
    fixture.add({kind: 'mesh', mode, positions: positions.view, candidateCapacity: 1});
    const empty = Array<number>(27).fill(0);
    await fixture.expectResult(empty, {invalidCount: 0, candidateOverflow: 1, complete: 0});

    positions.buffer.write(
      new Float32Array([0.25, 0.25, 0.75, 0.875, 0.25, 0.75, 0.25, 0.875, 0.75])
    );
    await fixture.expectResult([1, ...empty.slice(1)]);

    positions.buffer.write(new Float32Array(9).fill(0.25));
    await fixture.expectResult(empty, {invalidCount: 1, candidateOverflow: 0, complete: 0});
  } finally {
    fixture.destroy();
  }
});

it('reuses footprint coverage for holes and overlapping height ranges, validates rows on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [6, 6, 4] as const;
  const fixture = createFixture(device, dimensions, {origin: [10, -8, 100], voxelSize: 2});
  try {
    const positions = fixture.upload(
      'footprint-positions',
      'float32x2',
      new Float32Array(
        EXTRUSIONS.flatMap(feature =>
          feature.rings.flatMap(ring => ring.flatMap(([x, y]) => [10 + x * 2, -8 + y * 2]))
        )
      )
    );
    const featureOffsets = fixture.upload('feature-offsets', 'uint32', new Uint32Array([0, 1, 2]));
    const polygonOffsets = fixture.upload('polygon-offsets', 'uint32', new Uint32Array([0, 2, 3]));
    const ringOffsets = fixture.upload('ring-offsets', 'uint32', new Uint32Array([0, 4, 8, 12]));
    const heightRanges = fixture.upload(
      'heights',
      'float32x2',
      new Float32Array(
        EXTRUSIONS.flatMap(feature => feature.heights.map(height => 100 + height * 2))
      )
    );
    fixture.add({
      kind: 'extruded-polygons',
      positions: positions.view,
      featureOffsets: featureOffsets.view,
      polygonOffsets: polygonOffsets.view,
      ringOffsets: ringOffsets.view,
      heightRanges: heightRanges.view,
      crossingCapacity: 12
    });
    const reference = (extrusions: typeof EXTRUSIONS) =>
      mapVolumeOnCPU(dimensions, (_, center) =>
        Number(isInsideExtrusionsOnCPU(extrusions, center))
      );
    const expected = reference(EXTRUSIONS);
    expect(expected.filter(Boolean)).toHaveLength(26);
    await fixture.expectResult(expected);

    heightRanges.buffer.write(new Float32Array([101, 105, 110, 109]));
    await fixture.expectResult(reference(EXTRUSIONS.slice(0, 1)), {
      invalidCount: 1,
      candidateOverflow: 0,
      complete: 0
    });
    heightRanges.buffer.write(new Float32Array([101, 105, 103, 109]));
    ringOffsets.buffer.write(new Uint32Array([0, 4, 8, 99]));
    await fixture.expectResult(reference([]), {invalidCount: 1, candidateOverflow: 0, complete: 0});
    ringOffsets.buffer.write(new Uint32Array([0, 4, 8, 12]));
    await fixture.expectResult(expected);
  } finally {
    fixture.destroy();
  }
});

it('propagates a footprint crossing overflow even when another feature fits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, [3, 3, 2]);
  try {
    fixture.add({
      kind: 'extruded-polygons',
      positions: fixture.upload(
        'positions',
        'float32x2',
        new Float32Array([0, 0, 3, 0, 3, 3, 0, 3, 0, 0, 1, 0, 1, 1, 0, 1])
      ).view,
      featureOffsets: fixture.upload('features', 'uint32', new Uint32Array([0, 1, 2])).view,
      polygonOffsets: fixture.upload('polygons', 'uint32', new Uint32Array([0, 1, 2])).view,
      ringOffsets: fixture.upload('rings', 'uint32', new Uint32Array([0, 4, 8])).view,
      heightRanges: fixture.upload('heights', 'float32x2', new Float32Array([0, 2, 0, 2])).view,
      crossingCapacity: 2
    });
    await fixture.expectResult(Array<number>(18).fill(0), {
      invalidCount: 0,
      candidateOverflow: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('counts points in half-open cells, packs across word boundaries and replays grid parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [3, 3, 4] as const;
  const origin = [10, -2, 4] as const;
  const points: readonly Position[] = [...BOUNDARY_POINTS, [11, -1, 7], [12, -1, 7], [13, 0, 8]];
  const fixture = createFixture(device, dimensions, {origin, voxelSize: 1});
  try {
    fixture.add({
      kind: 'points',
      positions: fixture.upload('positions', 'float32x3', new Float32Array(points.flat())).view
    });
    const status = {invalidCount: 1, candidateOverflow: 0, complete: 0};
    const expected = countPointsOnCPU(points, dimensions, origin, 1);
    expect(expected[31]).toBe(1);
    expect(expected[32]).toBe(1);
    await fixture.expectResult(expected, status);

    const shiftedOrigin = [11, -2, 4] as const;
    fixture.parameters.write(
      getGPUVolumeVoxelizationParameterValues({origin: shiftedOrigin, voxelSize: 0.5})
    );
    await fixture.expectResult(countPointsOnCPU(points, dimensions, shiftedOrigin, 0.5), status);

    fixture.parameters.write(new Float32Array([11, -2, 4, 0]));
    await fixture.expectResult(Array<number>(36).fill(0), {
      invalidCount: 0,
      candidateOverflow: 0,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('rewrites the entire volume for an empty point cloud', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, [2, 2, 2]);
  try {
    fixture.add({
      kind: 'points',
      positions: fixture.upload('empty', 'float32x3', new Float32Array()).view
    });
    await fixture.expectResult(Array<number>(8).fill(0));
  } finally {
    fixture.destroy();
  }
});

it('blocks footprint emission before a uint32 crossing prefix could wrap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const height = 8192;
  const fixture = createFixture(device, [1, height, 1]);
  try {
    const polygonCount = WRAPPING_FOOTPRINT_POLYGONS;
    const positions = new Float32Array(polygonCount * 6);
    const polygonOffsets = new Uint32Array(polygonCount + 1);
    const ringOffsets = new Uint32Array(polygonCount + 1);
    for (let polygon = 0; polygon < polygonCount; polygon++) {
      positions.set([2 * polygon, 0, 2 * polygon + 1, 0, 2 * polygon, height], polygon * 6);
      polygonOffsets[polygon + 1] = polygon + 1;
      ringOffsets[polygon + 1] = (polygon + 1) * 3;
    }
    expect((polygonCount - 1) * height * 2).toBe(2 ** 32);
    fixture.add({
      kind: 'extruded-polygons',
      positions: fixture.upload('positions', 'float32x2', positions).view,
      featureOffsets: fixture.upload('features', 'uint32', new Uint32Array([0, polygonCount])).view,
      polygonOffsets: fixture.upload('polygons', 'uint32', polygonOffsets).view,
      ringOffsets: fixture.upload('rings', 'uint32', ringOffsets).view,
      heightRanges: fixture.upload('heights', 'float32x2', new Float32Array([0, 1])).view,
      crossingCapacity: 2
    });
    await fixture.expectResult(Array<number>(height).fill(0), {
      invalidCount: 0,
      candidateOverflow: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('compares heights on both sides of a translated voxel center', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, [1, 1, 1], {origin: [0, 0, -0.5], voxelSize: 1});
  try {
    const gap = 2 ** -26;
    const heights = fixture.upload('z-interval', 'float32x2', new Float32Array([-0.25, gap]));
    fixture.add({
      kind: 'extruded-polygons',
      positions: fixture.upload('square', 'float32x2', new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]))
        .view,
      featureOffsets: fixture.upload('feature', 'uint32', new Uint32Array([0, 1])).view,
      polygonOffsets: fixture.upload('polygon', 'uint32', new Uint32Array([0, 1])).view,
      ringOffsets: fixture.upload('ring', 'uint32', new Uint32Array([0, 4])).view,
      heightRanges: heights.view,
      crossingCapacity: 2
    });
    await fixture.expectResult([1]);
    for (const [base, top, occupied] of [
      [-0.25, -gap, 0],
      [-0.25, 0, 0],
      [-gap, 0.25, 1],
      [gap, 0.25, 0],
      [0, 0.25, 1]
    ]) {
      heights.buffer.write(new Float32Array([base, top]));
      await fixture.expectResult([occupied]);
    }
    for (const invalid of [NaN, Infinity, -Infinity]) {
      heights.buffer.write(new Float32Array([-0.25, invalid]));
      await fixture.expectResult([0], {invalidCount: 1, candidateOverflow: 0, complete: 0});
    }
    heights.buffer.write(new Float32Array([-0.25, gap]));
    await fixture.expectResult([1]);
  } finally {
    fixture.destroy();
  }
});

it('places points on both sides of translated grid planes and handles finite operands at float32 extremes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [2, 1, 1] as const;
  const origin = [-1, 0, 0] as const;
  const gap = 2 ** -26;
  const maximum = MAXIMUM_FINITE_F32;
  const points: readonly Position[] = [
    [-gap, 0, 0],
    [0, 0, 0],
    [gap, 0, 0],
    [NaN, 0, 0],
    [Infinity, 0, 0],
    [-Infinity, 0, 0]
  ];
  const fixture = createFixture(device, dimensions, {origin, voxelSize: 1});
  try {
    const positions = fixture.upload('points', 'float32x3', new Float32Array(points.flat()));
    fixture.add({kind: 'points', positions: positions.view});
    const expected = countPointsOnCPU(points, dimensions, origin, 1);
    expect(expected).toEqual([1, 2]);
    await fixture.expectResult(expected, {invalidCount: 3, candidateOverflow: 0, complete: 0});

    // The last cell is [-1, 0). Its nearly-zero negative point stays in the grid.
    fixture.parameters.write(
      getGPUVolumeVoxelizationParameterValues({origin: [-2, 0, 0], voxelSize: 1})
    );
    await fixture.expectResult([0, 1], {invalidCount: 3, candidateOverflow: 0, complete: 0});

    // The second voxel is [0, MAXIMUM_FINITE_F32), even though x - origin would overflow at MAX.
    fixture.parameters.write(
      getGPUVolumeVoxelizationParameterValues({origin: [-maximum, 0, 0], voxelSize: maximum})
    );
    positions.buffer.write(
      new Float32Array([
        -maximum,
        0,
        0,
        0,
        0,
        0,
        maximum,
        0,
        0,
        NaN,
        0,
        0,
        Infinity,
        0,
        0,
        -Infinity,
        0,
        0
      ])
    );
    await fixture.expectResult([1, 1], {invalidCount: 3, candidateOverflow: 0, complete: 0});
  } finally {
    fixture.destroy();
  }
});

it('classifies thin triangles consistently for cyclic vertex order and rejects a distant plane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, [1, 1, 1]);
  try {
    const positions = fixture.upload(
      'triangle',
      'float32x3',
      new Float32Array(THIN_TRIANGLE.flat())
    );
    fixture.add({kind: 'mesh', mode: 'surface', positions: positions.view, candidateCapacity: 1});
    for (let offset = 0; offset < 3; offset++) {
      const order = [
        ...THIN_TRIANGLE.slice(offset),
        ...THIN_TRIANGLE.slice(0, offset)
      ] as unknown as typeof THIN_TRIANGLE;
      const expected = Number(overlapsVoxelOnCPU(order, [0, 0, 0]));
      expect(expected).toBe(1);
      positions.buffer.write(new Float32Array(order.flat()));
      await fixture.expectResult([expected]);
    }
    expect(overlapsVoxelOnCPU(SEPARATED_TRIANGLE, [0, 0, 0])).toBe(false);
    positions.buffer.write(new Float32Array(SEPARATED_TRIANGLE.flat()));
    await fixture.expectResult([0]);
  } finally {
    fixture.destroy();
  }
});

it('retains both surface bits when scene-space triangle coordinates collapse in voxel units', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, [2, 1, 1], {origin: [-1, 0, 0], voxelSize: 1});
  try {
    const positions = fixture.upload(
      'triangle',
      'float32x3',
      new Float32Array(NARROW_SURFACE_TRIANGLE.flat())
    );
    fixture.add({kind: 'mesh', mode: 'surface', positions: positions.view, candidateCapacity: 2});
    await fixture.expectResult([1, 1]);
    const shift = 2 * NARROW_SURFACE_TRIANGLE[1][0];
    positions.buffer.write(
      new Float32Array(NARROW_SURFACE_TRIANGLE.flatMap(([x, y, z]) => [x - shift, y, z]))
    );
    await fixture.expectResult([1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('covers a translated center inside a narrow footprint even when its edges round together', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, [1, 1, 1], {origin: [-0.5, 0, 0], voxelSize: 1});
  try {
    const positions = fixture.upload(
      'footprint',
      'float32x2',
      new Float32Array(NARROW_FOOTPRINT.flat())
    );
    fixture.add({
      kind: 'extruded-polygons',
      positions: positions.view,
      featureOffsets: fixture.upload('feature', 'uint32', new Uint32Array([0, 1])).view,
      polygonOffsets: fixture.upload('polygon', 'uint32', new Uint32Array([0, 1])).view,
      ringOffsets: fixture.upload('ring', 'uint32', new Uint32Array([0, 4])).view,
      heightRanges: fixture.upload('height', 'float32x2', new Float32Array([0, 1])).view,
      crossingCapacity: 2
    });
    await fixture.expectResult([1]);
    const shift = 2 * NARROW_FOOTPRINT[1][0];
    positions.buffer.write(new Float32Array(NARROW_FOOTPRINT.flatMap(([x, y]) => [x - shift, y])));
    await fixture.expectResult([0]);

    fixture.parameters.write(
      getGPUVolumeVoxelizationParameterValues({origin: [0, -0.5, 0], voxelSize: 1})
    );
    positions.buffer.write(new Float32Array(NARROW_FOOTPRINT.flatMap(([x, y]) => [y, x])));
    await fixture.expectResult([1]);
  } finally {
    fixture.destroy();
  }
});

it('marks the voxel when a surface triangle touches only its origin corner', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, [1, 1, 1]);
  try {
    const positions = fixture.upload(
      'triangle',
      'float32x3',
      new Float32Array(CORNER_TRIANGLE.flat())
    );
    fixture.add({kind: 'mesh', mode: 'surface', positions: positions.view, candidateCapacity: 1});
    await fixture.expectResult([1]);
  } finally {
    fixture.destroy();
  }
});

it('uses exact plane signs for a sloped tetrahedron and excludes a tangential apex', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, [1, 1, 1]);
  try {
    const positions = fixture.upload(
      'tetrahedron',
      'float32x3',
      new Float32Array(SLOPED_TETRAHEDRON.flat(2))
    );
    fixture.add({kind: 'mesh', mode: 'solid', positions: positions.view, candidateCapacity: 4});
    expect(isInsideMeshOnCPU(SLOPED_TETRAHEDRON, [0.5, 0.5, 0.5])).toBe(true);
    await fixture.expectResult([1]);

    expect(isInsideMeshOnCPU(TANGENT_TETRAHEDRON, [0.5, 0.5, 0.5])).toBe(false);
    positions.buffer.write(new Float32Array(TANGENT_TETRAHEDRON.flat(2)));
    await fixture.expectResult([0]);
  } finally {
    fixture.destroy();
  }
});

it('checks raw mesh words before normalization and safely scales extreme footprint coordinates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximum = MAXIMUM_FINITE_F32;
  const dimensions = [1, 1, 1] as const;
  const mesh = createFixture(device, dimensions, {origin: [-maximum, 0, 0], voxelSize: 1});
  try {
    const triangle = [-maximum, 0.25, 0.25, -maximum, 0.75, 0.25, -maximum, 0.25, 0.75];
    const positions = mesh.upload('mesh-positions', 'float32x3', new Float32Array(triangle));
    mesh.add({kind: 'mesh', mode: 'surface', positions: positions.view, candidateCapacity: 1});
    await mesh.expectResult([1]);
    for (const coordinate of [NaN, Infinity, -Infinity, maximum]) {
      positions.buffer.write(new Float32Array([coordinate, ...triangle.slice(1)]));
      await mesh.expectResult([0], {invalidCount: 1, candidateOverflow: 0, complete: 0});
    }
    positions.buffer.write(new Float32Array(triangle));
    await mesh.expectResult([1]);
  } finally {
    mesh.destroy();
  }

  const extrusion = createFixture(device, dimensions, {
    origin: [-maximum, 0, -maximum],
    voxelSize: maximum
  });
  try {
    const square = [-maximum, 0, maximum, 0, maximum, maximum, -maximum, maximum];
    const positions = extrusion.upload(
      'footprint-positions',
      'float32x2',
      new Float32Array(square)
    );
    extrusion.add({
      kind: 'extruded-polygons',
      positions: positions.view,
      featureOffsets: extrusion.upload('feature', 'uint32', new Uint32Array([0, 1])).view,
      polygonOffsets: extrusion.upload('polygon', 'uint32', new Uint32Array([0, 1])).view,
      ringOffsets: extrusion.upload('ring', 'uint32', new Uint32Array([0, 4])).view,
      heightRanges: extrusion.upload('height', 'float32x2', new Float32Array([-maximum, maximum]))
        .view,
      crossingCapacity: 2
    });
    await extrusion.expectResult([1]);
    for (const coordinate of [NaN, Infinity, -Infinity]) {
      positions.buffer.write(new Float32Array([coordinate, ...square.slice(1)]));
      await extrusion.expectResult([0], {invalidCount: 1, candidateOverflow: 0, complete: 0});
    }
    positions.buffer.write(new Float32Array(square));
    await extrusion.expectResult([1]);
  } finally {
    extrusion.destroy();
  }
});
