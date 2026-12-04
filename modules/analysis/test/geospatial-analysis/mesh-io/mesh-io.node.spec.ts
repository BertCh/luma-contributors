// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer as NodeBuffer} from 'node:buffer';
import {spawnSync} from 'node:child_process';
import {makeMeshArrowTable} from '@loaders.gl/core/schema-utils';
import {convertGLTFToMeshArrow, type GLTFMeshArrow} from '@loaders.gl/scene/gltf/mesh-arrow';
import {expect, it} from 'vitest';
import analysisManifest from '../../../package.json';
import {readPackedBuffer} from '../../../src/analysis-core/kernels/packed-readback';
import type {GPUIndexedMeshPort} from '../../../src/geospatial-analysis/index';
import {exportGPUIndexedMeshToOBJ} from '../../../src/geospatial-analysis/mesh-io/export-gpu-indexed-mesh-to-obj';
import {MeshArrowIngress} from '../../../src/geospatial-analysis/mesh-io/mesh-arrow-ingress';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  EXPECTED_WORLD,
  LOCAL_INDICES,
  LOCAL_POSITIONS,
  UNWRITTEN_WORD,
  getOBJRecords,
  makeMeshIOTestStorage,
  makeSyntheticGLTF
} from './mesh-io-reference';

const TRIANGLE_LIST = {topology: 'triangle-list', mode: 4} as const;
const TRIANGLE_POSITIONS = Float32Array.of(1, 0, 0, 3, 0, 2, 3, 1, 3);

it('declares the runtime scene dependency and exposes both adapters through the public family', async () => {
  expect(analysisManifest.dependencies).toMatchObject({'@loaders.gl/scene': '~5.0.3'});
  const geospatialAnalysis = await import('@luma-contributors/analysis/geospatial-analysis');
  expect(geospatialAnalysis.MeshArrowIngress).toBe(MeshArrowIngress);
  expect(geospatialAnalysis.exportGPUIndexedMeshToOBJ).toBe(exportGPUIndexedMeshToOBJ);
});

function sceneWithTable(table: GLTFMeshArrow['geometries'][number]['table']): GLTFMeshArrow {
  const scene = convertGLTFToMeshArrow(makeSyntheticGLTF());
  return {...scene, geometries: [{...scene.geometries[0], table}]};
}

it('snapshots one indexed primitive, its local rows and both reusable placements', async () => {
  const source = makeSyntheticGLTF();
  const scene = convertGLTFToMeshArrow(source);
  const ingress = new MeshArrowIngress(scene);
  expect(ingress.geometries).toEqual([
    {meshIndex: 0, primitiveIndex: 0, vertexCount: 4, count: 2, hasNormals: true}
  ]);
  expect(
    ingress.placements.map(({geometryIndex, nodeIndex, nodePath}) => [
      geometryIndex,
      nodeIndex,
      nodePath
    ])
  ).toEqual([
    [0, 1, [0, 1]],
    [0, 2, [0, 2]]
  ]);
  expect(ingress.placements.map(({worldMatrix}) => worldMatrix.slice(12, 15))).toEqual([
    [12, 21, 35],
    [9, 22, 33]
  ]);
  new DataView(source.buffers[0].arrayBuffer).setFloat32(0, 999, true);
  scene.placements[0].worldMatrix[12] = 999;
  scene.placements[0].nodePath.push(999);
  const device = createNullWebGPUDevice();
  const storage = makeMeshIOTestStorage(device);
  try {
    const [mesh] = ingress.upload(storage.graph, [storage.output], storage.resolveBuffer);
    expect(mesh.positions).toBe(storage.output.positions);
    expect(mesh.triangles).toBe(storage.output.triangles);
    const positionBuffer = storage.resolveBuffer(mesh.positions.buffer)!;
    const triangleBuffer = storage.resolveBuffer(mesh.triangles.buffer)!;
    expect(
      Array.from(await readPackedBuffer(positionBuffer, mesh.positions.byteOffset, 'float32', 12))
    ).toEqual(LOCAL_POSITIONS);
    expect(
      Array.from(await readPackedBuffer(triangleBuffer, mesh.triangles.byteOffset, 'uint32', 7))
    ).toEqual([...LOCAL_INDICES, UNWRITTEN_WORD]);
    const positionSources = mesh.vertexSourceRows!;
    expect(
      Array.from(
        await readPackedBuffer(
          storage.resolveBuffer(positionSources.buffer)!,
          positionSources.byteOffset,
          'uint32',
          5
        )
      )
    ).toEqual([0, 1, 2, 3, UNWRITTEN_WORD]);
    const faceSources = mesh.triangleSourceRows!;
    expect(
      Array.from(
        await readPackedBuffer(
          storage.resolveBuffer(faceSources.buffer)!,
          faceSources.byteOffset,
          'uint32',
          3
        )
      )
    ).toEqual([0, 1, UNWRITTEN_WORD]);
    const bytes = await exportGPUIndexedMeshToOBJ(storage.graph, mesh, {
      resolveBuffer: storage.resolveBuffer,
      worldMatrix: ingress.placements[0].worldMatrix
    });
    expect(ingress.placements[0].nodePath).toEqual([0, 1]);
    expect(getOBJRecords(bytes, 'v')).toEqual(
      EXPECTED_WORLD[0].positions.map(row => 'v ' + row.join(' '))
    );
    expect(getOBJRecords(bytes, 'f')).toEqual(['f 3//3 4//4 1//1', 'f 3//3 1//1 2//2']);
    const reflected = await exportGPUIndexedMeshToOBJ(storage.graph, mesh, {
      resolveBuffer: storage.resolveBuffer,
      worldMatrix: ingress.placements[1].worldMatrix
    });
    expect(getOBJRecords(reflected, 'v')).toEqual(
      EXPECTED_WORLD[1].positions.map(row => 'v ' + row.join(' '))
    );
    expect(getOBJRecords(reflected, 'f')).toEqual(['f 3//3 1//1 4//4', 'f 3//3 2//2 1//1']);
    for (const [placement, written] of [bytes, reflected].entries()) {
      const normals = getOBJRecords(written, 'vn');
      expect(normals).toHaveLength(4);
      for (const [vertex, record] of normals.entries()) {
        const components = record.slice(3).split(' ').map(Number);
        expect(components).toHaveLength(3);
        for (let axis = 0; axis < 3; axis++) {
          expect(components[axis]).toBeCloseTo(
            EXPECTED_WORLD[placement].vertexNormals[vertex][axis],
            7
          );
        }
      }
    }
  } finally {
    storage.destroy();
    device.destroy();
  }
});

it('turns an unindexed triangle list into sequential indexed faces', async () => {
  const table = makeMeshArrowTable({POSITION: {size: 3, value: TRIANGLE_POSITIONS}}, TRIANGLE_LIST);
  const ingress = new MeshArrowIngress(sceneWithTable(table));
  expect(ingress.geometries[0]).toMatchObject({vertexCount: 3, count: 1, hasNormals: false});
  const device = createNullWebGPUDevice();
  const storage = makeMeshIOTestStorage(device, {normals: false});
  try {
    const [mesh] = ingress.upload(storage.graph, [storage.output], storage.resolveBuffer);
    const bytes = await exportGPUIndexedMeshToOBJ(storage.graph, mesh, storage);
    expect(getOBJRecords(bytes, 'f')).toEqual(['f 1 2 3']);
    expect(getOBJRecords(bytes, 'vn')).toEqual([]);

    // Publish the same vertices with no live triangles. The OBJ writer must not synthesize one.
    for (const view of [mesh.status.count, mesh.status.requiredCount]) {
      storage.resolveBuffer(view.buffer)!.write(Uint32Array.of(0), view.byteOffset);
    }
    const verticesOnly = await exportGPUIndexedMeshToOBJ(storage.graph, mesh, storage);
    expect(getOBJRecords(verticesOnly, 'v')).toEqual(['v 1 0 0', 'v 3 0 2', 'v 3 1 3']);
    expect(getOBJRecords(verticesOnly, 'f')).toEqual([]);
    for (const view of [mesh.status.vertexCount, mesh.status.requiredVertexCount]) {
      storage.resolveBuffer(view.buffer)!.write(Uint32Array.of(0), view.byteOffset);
    }
    const empty = await exportGPUIndexedMeshToOBJ(storage.graph, mesh, storage);
    expect(getOBJRecords(empty, 'v')).toEqual([]);
    expect(getOBJRecords(empty, 'f')).toEqual([]);
  } finally {
    storage.destroy();
    device.destroy();
  }
});

it('refuses unsupported topology, position storage, coordinates and face data during preparation', () => {
  const scene = convertGLTFToMeshArrow(makeSyntheticGLTF());
  const position = {size: 3, value: TRIANGLE_POSITIONS};
  expect(() => new MeshArrowIngress({...scene, placements: null!}, 'mesh-test')).toThrow(
    'mesh-test scene must contain geometries and placements arrays'
  );
  expect(
    () =>
      new MeshArrowIngress(
        sceneWithTable(
          makeMeshArrowTable(
            {POSITION: position},
            {
              topology: 'triangle-strip',
              mode: 5
            }
          )
        ),
        'mesh-test'
      )
  ).toThrow('mesh-test geometries[0].table.topology must be triangle-list');
  expect(
    () =>
      new MeshArrowIngress(
        sceneWithTable(
          makeMeshArrowTable(
            {
              POSITION: {...position, value: Float64Array.from(position.value)}
            },
            TRIANGLE_LIST
          )
        ),
        'mesh-test'
      )
  ).toThrow('mesh-test geometries[0].table.POSITION must be FixedSizeList<Float32, 3>');
  expect(
    () =>
      new MeshArrowIngress(
        sceneWithTable(
          makeMeshArrowTable(
            {
              POSITION: {size: 3, value: Float32Array.of(1, NaN, 0, 3, 0, 2, 3, 1, 3)}
            },
            TRIANGLE_LIST
          )
        ),
        'mesh-test'
      )
  ).toThrow('mesh-test geometries[0].table.POSITION[0][1] must be finite float32');
  expect(
    () =>
      new MeshArrowIngress(
        sceneWithTable(
          makeMeshArrowTable(
            {
              POSITION: {size: 3, value: position.value.slice(0, 6)}
            },
            TRIANGLE_LIST
          )
        ),
        'mesh-test'
      )
  ).toThrow(
    'mesh-test geometries[0].table.POSITION for unindexed topology.length must be divisible by 3'
  );
  expect(
    () =>
      new MeshArrowIngress(
        sceneWithTable(
          makeMeshArrowTable(
            {POSITION: position},
            {
              ...TRIANGLE_LIST,
              indices: {size: 1, value: Uint32Array.of(0, 1, 2, 0)}
            }
          )
        ),
        'mesh-test'
      )
  ).toThrow('mesh-test geometries[0].table.indices.length must be divisible by 3');
  expect(
    () =>
      new MeshArrowIngress(
        sceneWithTable(
          makeMeshArrowTable(
            {POSITION: position},
            {
              ...TRIANGLE_LIST,
              indices: {size: 1, value: Uint32Array.of(0, 1, 3)}
            }
          )
        ),
        'mesh-test'
      )
  ).toThrow('mesh-test geometries[0].table.indices[2] must be a nonnull vertex row in [0, 3)');
});

it('refuses out-of-range placements and nonaffine matrices while retaining zero-scale placements', () => {
  const scene = convertGLTFToMeshArrow(makeSyntheticGLTF());
  const placement = scene.placements[0];
  const change = (geometryIndex: number) => ({
    ...scene,
    placements: [{...placement, geometryIndex}]
  });
  expect(() => new MeshArrowIngress(change(1), 'mesh-test')).toThrow(
    'mesh-test placements[0].geometryIndex must be an integer in [0, 0]'
  );
  placement.worldMatrix[3] = 1;
  expect(() => new MeshArrowIngress(scene, 'mesh-test')).toThrow(
    'mesh-test placements[0].worldMatrix must be a finite affine matrix'
  );
  placement.worldMatrix[3] = 0;
  placement.worldMatrix[1] = 0;
  expect(new MeshArrowIngress(scene, 'mesh-test').placements[0].worldMatrix[1]).toBe(0);
});

it('preflights the caller capacities, normal layout, resolved buffers and overlapping destinations', async () => {
  const ingress = new MeshArrowIngress(convertGLTFToMeshArrow(makeSyntheticGLTF()), 'mesh-test');
  const device = createNullWebGPUDevice();
  const storage = makeMeshIOTestStorage(device);
  const {graph, output, resolveBuffer} = storage;
  try {
    expect(() => ingress.upload(graph, [], resolveBuffer)).toThrow(
      'mesh-test outputs.length must equal the geometry count (1)'
    );
    const shortPositions = graph.createDataView(output.positions.buffer, {
      format: 'float32x3',
      length: 3,
      byteOffset: output.positions.byteOffset
    });
    expect(() =>
      ingress.upload(
        graph,
        [
          {
            ...output,
            positions: shortPositions,
            normals: undefined,
            vertexSourceRows: undefined
          }
        ],
        resolveBuffer
      )
    ).toThrow('mesh-test outputs[0].positions.length must be at least vertexCount (4)');
    expect(() => ingress.upload(graph, [{...output, normals: undefined}], resolveBuffer)).toThrow(
      'mesh-test outputs[0].normals must be supplied exactly when the primitive has NORMAL'
    );
    expect(() => ingress.upload(graph, [output], () => undefined)).toThrow(
      'mesh-test outputs[0].positions must resolve to a caller-owned imported buffer'
    );
    const shortFaces = graph.createDataView(output.triangles.buffer, {
      format: 'uint32x3',
      length: 1,
      byteOffset: output.triangles.byteOffset
    });
    expect(() =>
      ingress.upload(
        graph,
        [
          {
            ...output,
            triangles: shortFaces,
            triangleSourceRows: undefined
          }
        ],
        resolveBuffer
      )
    ).toThrow('mesh-test outputs[0].triangles.length must be at least count (2)');
    const overlap = {...output, status: {...output.status, complete: output.status.overflow}};
    expect(() => ingress.upload(graph, [overlap], resolveBuffer)).toThrow(
      'mesh-test outputs[0].status.complete must not overlap outputs[0].status.overflow'
    );
    const invalidCount = storage.makeView('previous-invalid-count', 'uint32', 1);
    const invalidCountBuffer = resolveBuffer(invalidCount.buffer)!;
    invalidCountBuffer.write(Uint32Array.of(37), invalidCount.byteOffset);
    const extraStatus = {...output, status: {...output.status, invalidCount}};
    expect(() => ingress.upload(graph, [extraStatus], resolveBuffer)).toThrow(
      'mesh-test outputs[0].status.invalidCount is unsupported'
    );
    expect(
      (
        await readPackedBuffer(
          resolveBuffer(output.positions.buffer)!,
          output.positions.byteOffset,
          'uint32',
          1
        )
      )[0]
    ).toBe(UNWRITTEN_WORD);
    expect(
      (await readPackedBuffer(invalidCountBuffer, invalidCount.byteOffset, 'uint32', 1))[0]
    ).toBe(37);
    const {complete} = output.status;
    expect(
      (await readPackedBuffer(resolveBuffer(complete.buffer)!, complete.byteOffset, 'uint32', 1))[0]
    ).toBe(UNWRITTEN_WORD);
  } finally {
    storage.destroy();
    device.destroy();
  }
});

it('refuses a sparse output array before writing the first of two primitives', async () => {
  const source = makeSyntheticGLTF();
  const primitives = source.json.meshes![0].primitives;
  primitives.push({...primitives[0]});
  const ingress = new MeshArrowIngress(convertGLTFToMeshArrow(source), 'mesh-test');
  expect(ingress.geometries).toHaveLength(2);
  const device = createNullWebGPUDevice();
  const storage = makeMeshIOTestStorage(device);
  const {graph, output, resolveBuffer} = storage;
  try {
    const outputs = new Array<GPUIndexedMeshPort>(2);
    outputs[0] = output;
    expect(() => ingress.upload(graph, outputs, resolveBuffer)).toThrow(
      'mesh-test outputs[1] must be a mesh port'
    );
    const positions = output.positions;
    expect(
      Array.from(
        await readPackedBuffer(resolveBuffer(positions.buffer)!, positions.byteOffset, 'uint32', 12)
      )
    ).toEqual(Array(12).fill(UNWRITTEN_WORD));
  } finally {
    storage.destroy();
    device.destroy();
  }
});

it('preserves the previous complete upload when a later destination has been destroyed', async () => {
  const source = makeSyntheticGLTF();
  const ingress = new MeshArrowIngress(convertGLTFToMeshArrow(source), 'mesh-test');
  const device = createNullWebGPUDevice();
  const storage = makeMeshIOTestStorage(device);
  const {graph, output, resolveBuffer} = storage;
  try {
    ingress.upload(graph, [output], resolveBuffer);
    const {
      positions,
      triangles,
      status: {complete}
    } = output;
    const statusBuffer = resolveBuffer(complete.buffer)!;
    expect((await readPackedBuffer(statusBuffer, complete.byteOffset, 'uint32', 1))[0]).toBe(1);

    new DataView(source.buffers[0].arrayBuffer).setFloat32(0, 99, true);
    const replacement = new MeshArrowIngress(convertGLTFToMeshArrow(source), 'mesh-test');
    resolveBuffer(triangles.buffer)!.destroy();
    expect(() => replacement.upload(graph, [output], resolveBuffer)).toThrow(
      'mesh-test outputs[0].triangles buffer must be live'
    );
    expect(
      Array.from(
        await readPackedBuffer(
          resolveBuffer(positions.buffer)!,
          positions.byteOffset,
          'float32',
          12
        )
      )
    ).toEqual(LOCAL_POSITIONS);
    expect((await readPackedBuffer(statusBuffer, complete.byteOffset, 'uint32', 1))[0]).toBe(1);
  } finally {
    storage.destroy();
    device.destroy();
  }
});

it('rejects incomplete submissions and indices into stale capacity before calling the writer', async () => {
  const ingress = new MeshArrowIngress(convertGLTFToMeshArrow(makeSyntheticGLTF()), 'mesh-test');
  const device = createNullWebGPUDevice();
  const storage = makeMeshIOTestStorage(device);
  try {
    const [mesh] = ingress.upload(storage.graph, [storage.output], storage.resolveBuffer);
    const complete = mesh.status.complete;
    const statusBuffer = storage.resolveBuffer(complete.buffer)!;
    await expect(
      exportGPUIndexedMeshToOBJ(storage.graph, mesh, {
        resolveBuffer: storage.resolveBuffer,
        worldMatrix: [1, 2, 3]
      })
    ).rejects.toThrow('mesh-test outputs[0] worldMatrix must contain 16 column-major values');
    const singular = [...ingress.placements[0].worldMatrix];
    singular[1] = 0;
    await expect(
      exportGPUIndexedMeshToOBJ(storage.graph, mesh, {
        resolveBuffer: storage.resolveBuffer,
        worldMatrix: singular
      })
    ).rejects.toThrow(
      'mesh-test outputs[0] worldMatrix linear part must have a finite determinant'
    );
    statusBuffer.write(Uint32Array.of(0), complete.byteOffset);
    await expect(exportGPUIndexedMeshToOBJ(storage.graph, mesh, storage)).rejects.toThrow(
      'mesh-test outputs[0] status.complete must be 1 for OBJ export'
    );
    const overflow = mesh.status.overflow;
    statusBuffer.write(Uint32Array.of(1), overflow.byteOffset);
    await expect(exportGPUIndexedMeshToOBJ(storage.graph, mesh, storage)).rejects.toThrow(
      'mesh-test outputs[0] status.overflow must be 0 for OBJ export'
    );
    statusBuffer.write(Uint32Array.of(0), overflow.byteOffset);
    statusBuffer.write(Uint32Array.of(1), complete.byteOffset);
    storage
      .resolveBuffer(mesh.triangles.buffer)!
      .write(Uint32Array.of(4), mesh.triangles.byteOffset);
    await expect(exportGPUIndexedMeshToOBJ(storage.graph, mesh, storage)).rejects.toThrow(
      'mesh-test outputs[0] triangles live indices must be in [0, 4)'
    );
  } finally {
    storage.destroy();
    device.destroy();
  }
});

it('applies the scaled determinant limit when baking meshes without normals', async () => {
  const table = makeMeshArrowTable(
    {
      POSITION: {size: 3, value: TRIANGLE_POSITIONS}
    },
    TRIANGLE_LIST
  );
  const ingress = new MeshArrowIngress(sceneWithTable(table), 'mesh-test');
  const device = createNullWebGPUDevice();
  const storage = makeMeshIOTestStorage(device, {normals: false});
  try {
    const [mesh] = ingress.upload(storage.graph, [storage.output], storage.resolveBuffer);
    const delta = 2 ** -27;
    const cancellation = [1, 1 - delta, 0, 0, 1 + delta, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const belowLimit = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, Number.EPSILON, 0, 0, 0, 0, 1];
    for (const worldMatrix of [cancellation, belowLimit]) {
      await expect(
        exportGPUIndexedMeshToOBJ(storage.graph, mesh, {
          resolveBuffer: storage.resolveBuffer,
          worldMatrix
        })
      ).rejects.toThrow('|det(A)| / maxAbsCoefficient^3 >= 16 * Number.EPSILON');
    }
    const atLimit = [...belowLimit];
    atLimit[10] = 16 * Number.EPSILON;
    const bytes = await exportGPUIndexedMeshToOBJ(storage.graph, mesh, {
      resolveBuffer: storage.resolveBuffer,
      worldMatrix: atLimit
    });
    expect(getOBJRecords(bytes, 'f')).toEqual(['f 1 2 3']);
  } finally {
    storage.destroy();
    device.destroy();
  }
});

const oraclePython = process.env['LUMA_MESH_IO_ORACLE_PYTHON'];

it.runIf(Boolean(oraclePython))(
  'round-trips both OBJ placements against an independent trimesh read',
  async () => {
    const source = makeSyntheticGLTF();
    const ingress = new MeshArrowIngress(convertGLTFToMeshArrow(source));
    const device = createNullWebGPUDevice();
    const storage = makeMeshIOTestStorage(device);
    try {
      const meshes = ingress.upload(storage.graph, [storage.output], storage.resolveBuffer);
      expect(ingress.placements).toHaveLength(2);
      const objects: string[] = [];
      for (const placement of ingress.placements) {
        const bytes = await exportGPUIndexedMeshToOBJ(
          storage.graph,
          meshes[placement.geometryIndex],
          {
            resolveBuffer: storage.resolveBuffer,
            worldMatrix: placement.worldMatrix
          }
        );
        objects.push(new TextDecoder().decode(bytes));
      }
      const python = `
import base64
import io
import json
import sys

import numpy as np
import trimesh

payload = json.load(sys.stdin)
scene = trimesh.load_scene(
    io.BytesIO(json.dumps(payload["gltf"]).encode()), file_type="gltf",
    resolver={"quad.bin": base64.b64decode(payload["binary"])}, process=False, skip_materials=True,
)
assert len(scene.geometry) == 1
assert len(scene.graph.nodes_geometry) == 2
assert len(payload["objects"]) == 2
placements = zip(("rotated", "reflected"), payload["objects"], payload["expected"], strict=True)
for name, text, expected in placements:
    transform, shared_geometry = scene.graph.get(name)
    reference = scene.geometry[shared_geometry]
    positions = trimesh.transform_points(reference.vertices, transform)
    faces = reference.faces if np.linalg.det(transform[:3, :3]) > 0 else reference.faces[:, [0, 2, 1]]
    mesh = trimesh.load_mesh(io.BytesIO(text.encode()), file_type="obj", process=False, maintain_order=True)
    np.testing.assert_array_equal(positions, expected["positions"])
    np.testing.assert_array_equal(mesh.vertices, positions)
    np.testing.assert_array_equal(mesh.faces, faces)
    np.testing.assert_array_equal(mesh.faces, expected["faces"])
    np.testing.assert_array_equal(mesh.bounds, expected["bounds"])
    np.testing.assert_allclose(mesh.face_normals, [expected["faceNormal"]] * 2, atol=1e-12)
    np.testing.assert_allclose(mesh.vertex_normals, expected["vertexNormals"], atol=1e-7)
`;
      const result = spawnSync(oraclePython!, ['-c', python], {
        input: JSON.stringify({
          gltf: {...source.json, buffers: [{byteLength: 108, uri: 'quad.bin'}]},
          binary: NodeBuffer.from(source.buffers[0].arrayBuffer).toString('base64'),
          objects,
          expected: EXPECTED_WORLD
        }),
        encoding: 'utf8',
        timeout: 30_000
      });
      if (result.error) throw result.error;
      expect(result.status, result.stderr).toBe(0);
    } finally {
      storage.destroy();
      device.destroy();
    }
  },
  40_000
);
