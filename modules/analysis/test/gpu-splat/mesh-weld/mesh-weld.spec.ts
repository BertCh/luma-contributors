// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUIndexedMesh} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import {getGPUIndexedMeshVoxelizationInputs} from '../../../src/gpu-spatial-analysis/indexed-mesh-handoffs/index';
import {GPUVolumeVoxelization} from '../../../src/raster-analysis/voxelization/gpu-volume-voxelization';
import {getGPUVolumeVoxelizationParameterValues} from '../../../src/raster-analysis/voxelization/voxelization-parameters';
import {GPUMeshExpansion} from '../../../src/splat-analysis/mesh-weld/gpu-mesh-expansion';
import {GPUMeshWeld} from '../../../src/splat-analysis/mesh-weld/gpu-mesh-weld';
import {getGPUMeshWeldParameterValues} from '../../../src/splat-analysis/mesh-weld/mesh-weld-parameters';
import {GPUSplatToMesh} from '../../../src/splat-analysis/operations/gpu-splat-to-mesh';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  getStatusViews,
  importIndexedMeshStatus,
  importMeshBuffer,
  INDEXED_STATUS_FIELDS,
  makeExpansionOutput,
  makePackedCompactStatusPair,
  makeStatusStorage,
  makeTriangles,
  makeWeldOutput,
  MESH_FRAME,
  readStatus,
  setStatusWord
} from './mesh-weld-fixture';
import {
  EXACT_QUOTIENT_SOUP,
  expandMeshOnCPU,
  weldMeshOnCPU,
  WELD_SOUP
} from './mesh-weld-reference';
import {TRIMESH_WELD_FIXTURE} from './trimesh-weld-fixture';

const SOURCE_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'candidateOverflow',
  'unresolvedCount',
  'precisionCullCount'
] as const;

it('publishes count and overflow into adjoining words in different dispatches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const sourceStatus = makeStatusStorage(
      fixture,
      ['count', 'requiredCount', 'overflow'] as const,
      {
        count: 4,
        requiredCount: 4,
        overflow: 0
      }
    );
    const welded = makeWeldOutput(fixture, 12, 4);
    const weldPair = makePackedCompactStatusPair(fixture);
    const weld = new GPUMeshWeld({
      frame: MESH_FRAME,
      weldTolerance: 1,
      input: {
        positions: fixture.view('float32x3', WELD_SOUP).view,
        status: getStatusViews(sourceStatus)
      },
      output: {...welded.output, status: {...welded.output.status, ...getStatusViews(weldPair)}}
    });
    const expanded = makeExpansionOutput(fixture, 2);
    const expansionPair = makePackedCompactStatusPair(fixture);
    fixture.graph.add(weld);
    fixture.graph.add(
      new GPUMeshExpansion({
        input: weld.mesh,
        output: {
          ...expanded.output,
          status: {...expanded.output.status, ...getStatusViews(expansionPair)}
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(weldPair.count.buffer)).toEqual([4, 0]);
    expect(await readIntegers(expansionPair.count.buffer)).toEqual([2, 1]);
  } finally {
    fixture.destroy();
  }
});

async function expectWeldResult(
  result: ReturnType<typeof makeWeldOutput>,
  expected: ReturnType<typeof weldMeshOnCPU>,
  complete: number
) {
  expect(await readStatus(result.status)).toEqual({
    count: expected.triangleSourceRows.length,
    requiredCount: expected.requiredCount,
    vertexCount: expected.vertexSourceRows.length,
    requiredVertexCount: expected.requiredVertexCount,
    overflow: expected.overflow,
    complete,
    invalidCount: expected.invalidCount,
    approximation: 1
  });
  const positions = await readFloats(result.positions.buffer, result.positions.view.byteOffset);
  const triangles = await readIntegers(result.triangles.buffer, result.triangles.view.byteOffset);
  const vertexSourceRows = await readIntegers(
    result.vertexSourceRows.buffer,
    result.vertexSourceRows.view.byteOffset
  );
  const triangleSourceRows = await readIntegers(
    result.triangleSourceRows.buffer,
    result.triangleSourceRows.view.byteOffset
  );
  expect(positions.slice(0, expected.positions.length)).toEqual(expected.positions);
  expect(triangles.slice(0, expected.triangles.length)).toEqual(expected.triangles);
  expect(vertexSourceRows.slice(0, expected.vertexSourceRows.length)).toEqual(
    expected.vertexSourceRows
  );
  expect(triangleSourceRows.slice(0, expected.triangleSourceRows.length)).toEqual(
    expected.triangleSourceRows
  );
  return {positions, triangles, vertexSourceRows, triangleSourceRows};
}

async function expectExpansionResult(
  result: ReturnType<typeof makeExpansionOutput>,
  expected: ReturnType<typeof expandMeshOnCPU>,
  complete: number
) {
  expect(await readStatus(result.status)).toEqual({
    count: expected.triangleSourceRows.length,
    requiredCount: expected.requiredCount,
    overflow: expected.overflow,
    complete,
    invalidCount: expected.invalidCount
  });
  const positions = await readFloats(result.positions.buffer, result.positions.view.byteOffset);
  const triangleSourceRows = await readIntegers(
    result.triangleSourceRows.buffer,
    result.triangleSourceRows.view.byteOffset
  );
  expect(positions.slice(0, expected.positions.length)).toEqual(expected.positions);
  expect(triangleSourceRows.slice(0, expected.triangleSourceRows.length)).toEqual(
    expected.triangleSourceRows
  );
  return {positions, triangleSourceRows};
}

it.each([
  {vertices: 12, faces: 7},
  {vertices: 5, faces: 7},
  {vertices: 12, faces: 1},
  {vertices: 0, faces: 0}
])('welds by signed XYZ keys with $vertices vertex and $faces face capacity', async ({
  vertices,
  faces
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = fixture.view('float32x3', WELD_SOUP, 20);
    const liveTriangles = TRIMESH_WELD_FIXTURE.inputTriangleCount;
    const sourceStatus = makeStatusStorage(fixture, SOURCE_STATUS_FIELDS, {
      count: liveTriangles,
      requiredCount: liveTriangles,
      overflow: 0,
      complete: 1,
      candidateOverflow: 0,
      unresolvedCount: 0,
      precisionCullCount: 0
    });
    const result = makeWeldOutput(fixture, vertices, faces);
    fixture.graph.add(
      new GPUMeshWeld({
        input: {positions: source.view, status: getStatusViews(sourceStatus)},
        output: result.output,
        frame: MESH_FRAME,
        weldTolerance: 1
      })
    );
    const zeroCapacityBackings =
      vertices === 0 && faces === 0
        ? [result.positions, result.triangles, result.vertexSourceRows, result.triangleSourceRows]
        : [];
    const before = await Promise.all(zeroCapacityBackings.map(({buffer}) => buffer.readAsync()));
    await fixture.run();
    const expected = weldMeshOnCPU(WELD_SOUP, liveTriangles, 1, vertices, faces);
    const clipped = vertices < 7 || faces < 4;
    expect(expected.invalidCount).toBe(0);
    expect(expected.overflow).toBe(Number(clipped));
    const {positions, triangles, vertexSourceRows, triangleSourceRows} = await expectWeldResult(
      result,
      expected,
      Number(!clipped)
    );
    expect(positions.slice(expected.positions.length)).toEqual(
      Array(3 * Math.max(1, vertices) - expected.positions.length).fill(-99)
    );
    expect(triangles.slice(expected.triangles.length)).toEqual(
      Array(3 * Math.max(1, faces) - expected.triangles.length).fill(0xffffffff)
    );
    expect(vertexSourceRows.slice(expected.vertexSourceRows.length)).toEqual(
      Array(Math.max(1, vertices) - expected.vertexSourceRows.length).fill(0xffffffff)
    );
    expect(triangleSourceRows.slice(expected.triangleSourceRows.length)).toEqual(
      Array(Math.max(1, faces) - expected.triangleSourceRows.length).fill(0xffffffff)
    );
    if (!clipped) {
      expect(vertexSourceRows.slice(0, expected.vertexSourceRows.length)).toEqual(
        TRIMESH_WELD_FIXTURE.vertexSourceRows
      );
      expect(triangles.slice(0, expected.triangles.length)).toEqual(TRIMESH_WELD_FIXTURE.triangles);
    }
    const after = await Promise.all(zeroCapacityBackings.map(({buffer}) => buffer.readAsync()));
    expect(after).toEqual(before);
  } finally {
    fixture.destroy();
  }
});

it('replays radix welding and expansion with live tolerance, source status and counts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // 261 physical corners cross the published sort's bitonic threshold. A late tied
    // corner in the second workgroup must never replace its earlier representative.
    const soup = new Float32Array(87 * 9);
    soup.set(WELD_SOUP);
    for (let row = 5; row < 87; row++) {
      soup.set([-2.125, 0, 0, 0.125, 0, 0, 0, 1.125, 0], row * 9);
    }
    const source = fixture.view('float32x3', soup, 20);
    const sourceStatus = makeStatusStorage(fixture, SOURCE_STATUS_FIELDS, {
      count: 87,
      requiredCount: 87,
      overflow: 0,
      complete: 1,
      candidateOverflow: 0,
      unresolvedCount: 0,
      precisionCullCount: 0
    });
    const parameters = fixture.view('float32', getGPUMeshWeldParameterValues(1), 16);
    const result = makeWeldOutput(fixture, 16, 87);
    const weld = new GPUMeshWeld({
      input: {positions: source.view, status: getStatusViews(sourceStatus)},
      output: result.output,
      frame: MESH_FRAME,
      parameters: parameters.view
    });
    const expansion = makeExpansionOutput(fixture, 87);
    fixture.graph.add(weld);
    fixture.graph.add(new GPUMeshExpansion({input: weld.mesh, output: expansion.output}));
    const expectReplay = async (liveTriangles: number, tolerance: number, complete: number) => {
      await fixture.run();
      const expected = weldMeshOnCPU(soup, liveTriangles, tolerance, 16, 87);
      await expectWeldResult(result, expected, complete);
      const expanded = expandMeshOnCPU(
        Float32Array.from(expected.positions),
        Uint32Array.from(expected.triangles),
        expected.vertexSourceRows.length,
        expected.triangleSourceRows.length,
        87
      );
      await expectExpansionResult(expansion, expanded, complete);
    };
    await expectReplay(87, 1, 0); // One face falls outside the signed 24-bit key domain.

    parameters.buffer.write(getGPUMeshWeldParameterValues(1.25), parameters.view.byteOffset);
    await expectReplay(87, 1.25, 1); // The same extreme position is now in range.
    for (const name of [
      'overflow',
      'candidateOverflow',
      'unresolvedCount',
      'precisionCullCount',
      'complete'
    ] as const) {
      setStatusWord(sourceStatus[name], name === 'complete' ? 0 : 1);
      await expectReplay(87, 1.25, 0);
      setStatusWord(sourceStatus[name], name === 'complete' ? 1 : 0);
    }
    setStatusWord(sourceStatus.count, 0xffffffff);
    setStatusWord(sourceStatus.requiredCount, 0xffffffff);
    await expectReplay(87, 1.25, 0); // Clamped malformed upstream count.

    setStatusWord(sourceStatus.count, 87);
    setStatusWord(sourceStatus.requiredCount, 87);
    parameters.buffer.write(Float32Array.of(NaN), parameters.view.byteOffset);
    await expectReplay(87, NaN, 0);
    setStatusWord(sourceStatus.count, 0);
    setStatusWord(sourceStatus.requiredCount, 0);
    await expectReplay(0, NaN, 1);
  } finally {
    fixture.destroy();
  }
});

it('gathers live indices with a planar metric of none and vertex-only normals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const normalBuffer = device.createBuffer({byteLength: 48, usage: Buffer.VERTEX});
  try {
    const positions = Float32Array.of(2, 0, 1, 0, 1, -0, -2, 0, 0, 9, 9, 9);
    const triangles = Uint32Array.of(2, 0, 1, 0, 3, 1, 1, 1, 0, 0, 1, 2, 0, 4, 1);
    const inputStatus = makeStatusStorage(fixture, INDEXED_STATUS_FIELDS, {
      count: 3,
      requiredCount: 3,
      vertexCount: 3,
      requiredVertexCount: 3,
      overflow: 0,
      complete: 1
    });
    const normalHandle = fixture.graph.importBuffer(
      {id: 'vertex-only-normals', byteLength: normalBuffer.byteLength, usage: Buffer.VERTEX},
      normalBuffer
    );
    const input = new GPUIndexedMesh('expansion-source', {
      frame: {...MESH_FRAME, spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
      positions: fixture.view('float32x3', positions, 20).view,
      triangles: makeTriangles(fixture, triangles).view,
      normals: fixture.graph.createDataView(normalHandle, {format: 'float32x3', length: 4}),
      status: getStatusViews(inputStatus)
    });
    const full = makeExpansionOutput(fixture, 5);
    const short = makeExpansionOutput(fixture, 1);
    const empty = makeExpansionOutput(fixture, 0);
    const expansion = new GPUMeshExpansion({id: 'full-expansion', input, output: full.output});
    expect(expansion.frame).toEqual(input.frame);
    expect(expansion.spatialContext.metric).toBe('none');
    fixture.graph.add(expansion);
    fixture.graph.add(new GPUMeshExpansion({id: 'short-expansion', input, output: short.output}));
    fixture.graph.add(
      new GPUMeshExpansion({id: 'zero-capacity-expansion', input, output: empty.output})
    );
    // First run has three advertised faces, with one outside the live vertex prefix.
    await fixture.run();
    const {positions: expanded} = await expectExpansionResult(
      full,
      expandMeshOnCPU(positions, triangles, 3, 3, 5),
      0
    );
    expect(expanded.slice(18)).toEqual(Array(27).fill(-99));

    // With four live vertices every advertised face is valid. The limited outputs lose faces.
    setStatusWord(inputStatus.vertexCount, 4);
    setStatusWord(inputStatus.requiredVertexCount, 4);
    await fixture.run();
    const valid = expandMeshOnCPU(positions, triangles, 4, 3, 5);
    const clipped = expandMeshOnCPU(positions, triangles, 4, 3, 1);
    expect(clipped.invalidCount).toBe(0);
    expect(clipped.overflow).toBe(1);
    await expectExpansionResult(full, valid, 1);
    const shortGather = await expectExpansionResult(short, clipped, 0);
    expect(shortGather.positions).toEqual([-2, 0, 0, 2, 0, 1, 0, 1, -0]);
    const canaries = await expectExpansionResult(
      empty,
      expandMeshOnCPU(positions, triangles, 4, 3, 0),
      0
    );
    expect(canaries.positions).toEqual([-99, -99, -99]);
    expect(canaries.triangleSourceRows).toEqual([0xffffffff]);

    // Feed both raw overreported counts. The last physical face also exceeds vertex storage.
    for (const name of ['count', 'requiredCount', 'vertexCount', 'requiredVertexCount'] as const) {
      setStatusWord(inputStatus[name], 0xffffffff);
    }
    await fixture.run();
    await expectExpansionResult(
      full,
      expandMeshOnCPU(positions, triangles, 0xffffffff, 0xffffffff, 5),
      0
    );
    setStatusWord(inputStatus.count, 0);
    setStatusWord(inputStatus.requiredCount, 0);
    setStatusWord(inputStatus.vertexCount, 3);
    setStatusWord(inputStatus.requiredVertexCount, 3);
    await fixture.run();
    await expectExpansionResult(full, expandMeshOnCPU(positions, triangles, 3, 0, 5), 1);
    await expectExpansionResult(short, expandMeshOnCPU(positions, triangles, 3, 0, 1), 1);
  } finally {
    fixture.destroy();
    normalBuffer.destroy();
  }
});

it('keeps 0.75 with key 7 at float32 spacing 0.1', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const status = makeStatusStorage(
      fixture,
      ['count', 'requiredCount', 'overflow', 'complete'] as const,
      {
        count: 1,
        requiredCount: 1,
        overflow: 0,
        complete: 1
      }
    );
    const result = makeWeldOutput(fixture, 3, 1);
    fixture.graph.add(
      new GPUMeshWeld({
        input: {
          positions: fixture.view('float32x3', EXACT_QUOTIENT_SOUP).view,
          status: getStatusViews(status)
        },
        frame: MESH_FRAME,
        weldTolerance: 0.1,
        output: result.output
      })
    );
    await fixture.run();
    await expectWeldResult(
      result,
      {
        positions: [0.75, 0, 0, Math.fround(0.8), 0, 0],
        triangles: [0, 0, 1],
        vertexSourceRows: [0, 2],
        triangleSourceRows: [0],
        requiredVertexCount: 2,
        requiredCount: 1,
        invalidCount: 0,
        overflow: 0
      },
      1
    );
  } finally {
    fixture.destroy();
  }
});

it('quantizes subnormals and rejects only faces past either signed key limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const tolerance = 2 ** -126;
    const leastSubnormal = 2 ** -149;
    const edge = 8_388_607 * tolerance;
    const beyond = 8_388_607.5 * tolerance;
    const soup = Float32Array.of(
      -leastSubnormal,
      0,
      0,
      tolerance / 2,
      0,
      0,
      tolerance / 2 + leastSubnormal,
      0,
      0,
      -edge,
      0,
      0,
      edge,
      0,
      0,
      0,
      tolerance,
      0,
      -beyond,
      0,
      0,
      0,
      0,
      tolerance,
      0,
      0,
      -tolerance,
      beyond,
      0,
      0,
      0,
      0,
      tolerance,
      0,
      0,
      -tolerance,
      Infinity,
      0,
      0,
      NaN,
      0,
      tolerance,
      0,
      0,
      0
    );
    const status = makeStatusStorage(fixture, ['count', 'requiredCount', 'overflow'] as const, {
      count: 5,
      requiredCount: 5,
      overflow: 0
    });
    const result = makeWeldOutput(fixture, 6, 5);
    fixture.graph.add(
      new GPUMeshWeld({
        input: {positions: fixture.view('float32x3', soup).view, status: getStatusViews(status)},
        frame: MESH_FRAME,
        weldTolerance: tolerance,
        output: result.output
      })
    );
    await fixture.run();
    const expected = weldMeshOnCPU(soup, 5, tolerance, 6, 5);
    expect(expected.vertexSourceRows).toEqual([3, 0, 5, 2, 4]);
    expect(expected.triangles).toEqual([1, 1, 3, 0, 4, 2]);
    expect(expected.invalidCount).toBe(3);
    await expectWeldResult(result, expected, 0);
  } finally {
    fixture.destroy();
  }
});

it('publishes a complete empty mesh and soup for zero-sized bindings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const soup = fixture.view('float32x3', new Float32Array(0));
    const status = makeStatusStorage(fixture, ['count', 'requiredCount', 'overflow'] as const, {
      count: 0,
      requiredCount: 0,
      overflow: 0
    });
    const result = makeWeldOutput(fixture, 0, 0);
    const weld = new GPUMeshWeld({
      input: {positions: soup.view, status: getStatusViews(status)},
      frame: MESH_FRAME,
      output: result.output,
      weldTolerance: 1
    });
    const expansion = makeExpansionOutput(fixture, 0);
    fixture.graph.add(weld);
    fixture.graph.add(new GPUMeshExpansion({input: weld.mesh, output: expansion.output}));
    await fixture.run();
    await expectWeldResult(result, weldMeshOnCPU(new Float32Array(0), 0, 1, 0, 0), 1);
    await expectExpansionResult(
      expansion,
      expandMeshOnCPU(new Float32Array(0), new Uint32Array(0), 0, 0, 0),
      1
    );
  } finally {
    fixture.destroy();
  }
});

it('feeds a welded GPUSplatToMesh plane into indexed volume voxelization', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const producer = makeSpatialFixture(device);
  const consumer = makeSpatialFixture(device);
  try {
    const soup = producer.view('float32x3', new Float32Array(36).fill(NaN), 16);
    const sourceStatus = makeStatusStorage(producer, [
      'count',
      'requiredCount',
      'overflow',
      'complete'
    ] as const);
    const splatOutput = {positions: soup.view, status: getStatusViews(sourceStatus)};
    producer.graph.add(
      new GPUSplatToMesh({
        grid: {origin: [0, 0, 0], dimensions: [2, 2, 2], cellSize: 1},
        field: producer.view('float32', Float32Array.of(-1, -1, -1, -1, 1, 1, 1, 1)).view,
        output: splatOutput
      })
    );
    const result = makeWeldOutput(producer, 12, 4);
    const weld = new GPUMeshWeld({
      input: splatOutput,
      frame: MESH_FRAME,
      weldTolerance: 0.25,
      output: result.output
    });
    producer.graph.add(weld);
    await producer.run();

    expect(await readStatus(sourceStatus)).toEqual({
      count: 2,
      requiredCount: 2,
      overflow: 0,
      complete: 1
    });
    const source = Float32Array.from(await readFloats(soup.buffer, soup.view.byteOffset));
    const expected = weldMeshOnCPU(source, 2, 0.25, 12, 4);
    expect(expected.requiredVertexCount).toBe(4);
    await expectWeldResult(result, expected, 1);
    const status = await readStatus(result.status);
    const mesh = new GPUIndexedMesh('voxelization-mesh', {
      frame: weld.mesh.frame,
      positions: importMeshBuffer(consumer.graph, 'indexed-positions', result.positions),
      triangles: importMeshBuffer(consumer.graph, 'indexed-triangles', result.triangles),
      status: importIndexedMeshStatus(consumer.graph, result.status)
    });
    const inputs = getGPUIndexedMeshVoxelizationInputs(consumer.graph, mesh, status, MESH_FRAME, {
      mode: 'surface',
      candidateCapacity: 32
    });
    expect(inputs.input.positions.length).toBe(4);
    expect(inputs.input.indices?.length).toBe(2);
    const occupancy = consumer.view('uint32', new Uint32Array(2).fill(0xffffffff));
    const density = consumer.view('uint32', new Uint32Array(50).fill(99));
    const voxelStatus = makeStatusStorage(consumer, [
      'complete',
      'invalidCount',
      'candidateOverflow'
    ] as const);
    consumer.graph.add(
      new GPUVolumeVoxelization({
        ...inputs,
        grid: {
          dimensions: [5, 5, 2],
          parameters: consumer.view(
            'float32',
            getGPUVolumeVoxelizationParameterValues({
              origin: [-0.125, -0.125, 0.75],
              voxelSize: 0.5
            })
          ).view
        },
        output: {
          occupancy: occupancy.view,
          density: density.view,
          status: getStatusViews(voxelStatus)
        }
      })
    );
    await consumer.run();
    // Occupied cells are the middle 3x3 of layer zero. Its four corner boxes include a pair
    // strictly on opposite sides of either diagonal. Layer one and the XY border are empty.
    const expectedDensity = Array.from({length: 50}, (_, index) => {
      const column = index % 5;
      const row = Math.floor(index / 5);
      return Number(row >= 1 && row <= 3 && column >= 1 && column <= 3);
    });
    expect(await readIntegers(density.buffer)).toEqual(expectedDensity);
    expect(await readIntegers(occupancy.buffer)).toEqual([0x739c0, 0]);
    expect(await readStatus(voxelStatus)).toEqual({
      complete: 1,
      invalidCount: 0,
      candidateOverflow: 0
    });
  } finally {
    consumer.destroy();
    producer.destroy();
  }
});
