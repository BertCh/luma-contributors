// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUMeshNormals} from '@luma.gl/graph/gpu-geometry';
import {convertGLTFToMeshArrow} from '@loaders.gl/scene/gltf/mesh-arrow';
import {expect, it, onTestFinished} from 'vitest';
import {readPackedBuffer} from '../../../src/analysis-core/kernels/packed-readback';
import {getGPUTerrainAdaptiveMesh} from '../../../src/gpu-spatial-analysis/indexed-mesh-handoffs/index';
import {
  GPUTerrainAdaptiveMesh,
  getGPUTerrainAdaptiveMeshParameterValues
} from '../../../src/gpu-terrain/terrain-adaptive-mesh/index';
import {exportGPUIndexedMeshToOBJ} from '../../../src/geospatial-analysis/mesh-io/export-gpu-indexed-mesh-to-obj';
import {MeshArrowIngress} from '../../../src/geospatial-analysis/mesh-io/mesh-arrow-ingress';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  EXPECTED_WORLD,
  LOCAL_FACE_NORMAL,
  MESH_FRAME,
  UNWRITTEN_WORD,
  getOBJRecords,
  makeMeshIOTestStorage,
  makeSyntheticGLTF
} from './mesh-io-reference';

it('computes geometric normals and concurrently exports both placements through shared direct mappings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const storage = makeMeshIOTestStorage(device, {mapReadStatus: true});
  const {graph, resolveBuffer} = storage;
  onTestFinished(storage.destroy);
  const ingress = new MeshArrowIngress(convertGLTFToMeshArrow(makeSyntheticGLTF()));
  expect(ingress.placements).toHaveLength(2);
  const meshes = ingress.upload(graph, [storage.output], resolveBuffer);
  const [mesh] = meshes;
  const primitive = ingress.geometries[0];
  const positions = graph.createDataView(mesh.positions.buffer, {
    format: 'float32x3',
    byteOffset: mesh.positions.byteOffset,
    length: primitive.vertexCount
  });
  const indices = graph.createDataView(mesh.triangles.buffer, {
    format: 'uint32',
    byteOffset: mesh.triangles.byteOffset,
    length: primitive.count * 3
  });
  const normals = storage.makeView('face-normals', 'float32x3', primitive.count);
  graph.add(new GPUMeshNormals({positions, indices, normals}));
  const compiled = graph.compile();
  try {
    const command = device.createCommandEncoder();
    compiled.encode(command, {parameters: undefined});
    device.submit(command.finish());
    const faceNormals = await readPackedBuffer(
      resolveBuffer(normals.buffer)!,
      normals.byteOffset,
      'float32',
      6
    );
    expect(Array.from(faceNormals).every(Number.isFinite)).toBe(true);
    for (let component = 0; component < faceNormals.length; component++) {
      expect(faceNormals[component]).toBeCloseTo(LOCAL_FACE_NORMAL[component % 3], 6);
    }
    const statusHandle = mesh.status.vertexCount.buffer;
    const originalStatus = resolveBuffer(statusHandle)!;
    const secondStatusWrapper = device.createBuffer({
      handle: originalStatus.handle,
      byteLength: originalStatus.byteLength,
      usage: originalStatus.usage
    });
    onTestFinished(() => secondStatusWrapper.destroy());
    const placements = await Promise.all(
      ingress.placements.map((placement, index) => {
        expect(meshes[placement.geometryIndex]).toBe(mesh);
        return exportGPUIndexedMeshToOBJ(graph, mesh, {
          resolveBuffer: handle =>
            index === 1 && handle === statusHandle ? secondStatusWrapper : resolveBuffer(handle),
          worldMatrix: placement.worldMatrix
        });
      })
    );
    for (const [index, bytes] of placements.entries()) {
      const expected = EXPECTED_WORLD[index];
      expect(getOBJRecords(bytes, 'v')).toEqual(
        expected.positions.map(row => 'v ' + row.join(' '))
      );
      const records = getOBJRecords(bytes, 'vn');
      expect(records).toHaveLength(4);
      for (const [vertex, record] of records.entries()) {
        const components = record.slice(3).split(' ').map(Number);
        expect(components.every(Number.isFinite)).toBe(true);
        for (let axis = 0; axis < 3; axis++) {
          expect(components[axis]).toBeCloseTo(expected.vertexNormals[vertex][axis], 7);
        }
      }
      expect(getOBJRecords(bytes, 'f')).toEqual(
        expected.faces.map(face => 'f ' + face.map(index => `${index + 1}//${index + 1}`).join(' '))
      );
    }
  } finally {
    compiled.destroy();
  }
});

it('refuses positions and normals that overlap through separate wrappers of one GPU buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const storage = makeMeshIOTestStorage(device);
  const {graph, output, resolveBuffer} = storage;
  onTestFinished(storage.destroy);
  const positions = resolveBuffer(output.positions.buffer)!;
  const alias = device.createBuffer({
    handle: positions.handle,
    byteLength: positions.byteLength,
    usage: positions.usage
  });
  onTestFinished(() => alias.destroy());
  const normalHandle = graph.importBuffer(
    {
      id: 'normal-alias',
      byteLength: alias.byteLength,
      usage: alias.usage
    },
    alias
  );
  const normals = graph.createDataView(normalHandle, {
    format: 'float32x3',
    length: output.positions.length,
    byteOffset: output.positions.byteOffset
  });
  const ingress = new MeshArrowIngress(convertGLTFToMeshArrow(makeSyntheticGLTF()));
  expect(alias).not.toBe(positions);
  expect(alias.handle).toBe(positions.handle);
  expect(() =>
    ingress.upload(graph, [{...output, normals}], handle =>
      handle === normalHandle ? alias : resolveBuffer(handle)
    )
  ).toThrow('mesh-arrow-ingress outputs[0].normals must not overlap outputs[0].positions');
  const words = await readPackedBuffer(positions, output.positions.byteOffset, 'uint32', 12);
  expect(Array.from(words)).toEqual(Array(12).fill(UNWRITTEN_WORD));
});

it('exports the live corners and counterclockwise faces of a submitted adaptive terrain mesh', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const storage = makeMeshIOTestStorage(device, {
    vertexCapacity: 9,
    triangleCapacity: 8,
    normals: false,
    makeTerrainStatus: true
  });
  const {graph, output, resolveBuffer} = storage;
  onTestFinished(storage.destroy);
  const grid = makeGPURasterMetadata({width: 3, height: 3});
  const elevation = storage.makeView('elevation', 'float32', 9);
  resolveBuffer(elevation.buffer)!.write(new Float32Array(9).fill(2), elevation.byteOffset);
  const parameterValues = getGPUTerrainAdaptiveMeshParameterValues(grid, 0);
  const parameters = storage.makeView('parameters', 'float32', parameterValues.length);
  resolveBuffer(parameters.buffer)!.write(parameterValues, parameters.byteOffset);
  const terrain = {
    vertices: output.positions,
    vertexSourceRows: output.vertexSourceRows,
    triangles: output.triangles,
    status: storage.terrainStatus!
  };
  graph.add(
    new GPUTerrainAdaptiveMesh({
      grid,
      elevation: makeGPURasterBand(elevation, grid),
      parameters,
      output: terrain
    })
  );
  const mesh = getGPUTerrainAdaptiveMesh('terrain-obj', terrain, {
    ...MESH_FRAME,
    id: 'flat-area-grid'
  });
  const compiled = graph.compile();
  try {
    const command = device.createCommandEncoder();
    compiled.encode(command, {parameters: undefined});
    device.submit(command.finish());
    const bytes = await exportGPUIndexedMeshToOBJ(graph, mesh, storage);
    // Uniform elevation leaves only the corner samples. In the south-going area grid,
    // these are the half-pixel centers and the two counterclockwise diagonal faces.
    expect(getOBJRecords(bytes, 'v')).toEqual([
      'v 0.5 -0.5 2',
      'v 2.5 -0.5 2',
      'v 0.5 -2.5 2',
      'v 2.5 -2.5 2'
    ]);
    expect(getOBJRecords(bytes, 'f')).toEqual(['f 1 3 4', 'f 4 2 1']);
  } finally {
    compiled.destroy();
  }
});
