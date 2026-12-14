// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUIndexedMesh,
  type GPUIndexedMeshStatus,
  type GPUIndexedMeshStatusValues
} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import {
  getGPUIndexedMeshDifferentialInputs,
  getGPUIndexedMeshVoxelizationInputs,
  getGPULabelSurfaceNetsMesh,
  getGPUVolumeIsosurfaceMesh
} from '../../../src/gpu-spatial-analysis/indexed-mesh-handoffs/index';
import {GPUMeshDifferentialOperators} from '../../../src/gpu-spatial-analysis/mesh-differential/gpu-mesh-differential-operators';
import {getMeshDifferentialEntryCapacity} from '../../../src/gpu-spatial-analysis/mesh-differential/mesh-differential-parameters';
import {GPULabelSurfaceNets} from '../../../src/raster-analysis/label-surface-nets/gpu-label-surface-nets';
import {GPUVolumeIsosurface} from '../../../src/raster-analysis/volume-isosurface/gpu-volume-isosurface';
import {
  getGPUVolumeIsosurfaceParameterValues,
  type GPUVolumeIsosurfaceGrid
} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-parameters';
import {GPUVolumeVoxelization} from '../../../src/raster-analysis/voxelization/gpu-volume-voxelization';
import {getGPUVolumeVoxelizationParameterValues} from '../../../src/raster-analysis/voxelization/voxelization-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeLabelScanCarryCase} from '../../gpu-raster/label-surface-nets/label-surface-nets-oracle';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  EMPTY_MESH_STATUS,
  getTetrahedronDensityOnCPU,
  getTetrahedronMassOnCPU,
  MESH_FRAME,
  TETRAHEDRON_POSITIONS,
  TETRAHEDRON_STATUS,
  TETRAHEDRON_TRIANGLES,
  VOXEL_DIMENSIONS,
  VOXEL_SIZE
} from './indexed-mesh-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type BufferView<Format extends GraphDataView['format']> = {
  buffer: Buffer;
  view: GraphDataView<Format>;
};

const STATUS_NAMES = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete'
] as const satisfies readonly (keyof GPUIndexedMeshStatus)[];
type GeometryStatusName = (typeof STATUS_NAMES)[number];
const VOXEL_OPTIONS = {mode: 'solid', candidateCapacity: 64} as const;

function getStatusStorage(fixture: Fixture, snapshot?: GPUIndexedMeshStatusValues) {
  return Object.fromEntries(
    STATUS_NAMES.map(name => [
      name,
      fixture.view('uint32', Uint32Array.of(snapshot?.[name] ?? 99), 16)
    ])
  ) as Record<GeometryStatusName, BufferView<'uint32'>>;
}

function getStatusViews(storage: ReturnType<typeof getStatusStorage>): GPUIndexedMeshStatus {
  return Object.fromEntries(
    STATUS_NAMES.map(name => [name, storage[name].view])
  ) as GPUIndexedMeshStatus;
}

async function readMeshStatus(
  mesh: GPUIndexedMesh,
  storage: Readonly<Record<string, BufferView<'uint32'>>>
): Promise<GPUIndexedMeshStatusValues> {
  const storageByHandle = new Map(
    Object.values(storage).map(({buffer, view}) => [view.buffer, buffer])
  );
  const words = await Promise.all(
    Object.entries(mesh.status).flatMap(([name, view]) =>
      view === undefined
        ? []
        : [
            readIntegers(storageByHandle.get(view.buffer)!, view.byteOffset).then(
              ([word]) => [name, word] as const
            )
          ]
    )
  );
  return Object.fromEntries(words) as GPUIndexedMeshStatusValues;
}

function createTriangles(fixture: Fixture, indices: Uint32Array): BufferView<'uint32x3'> {
  const {buffer, view} = fixture.view('uint32', indices, 28);
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {
      format: 'uint32x3',
      byteOffset: view.byteOffset,
      length: indices.length / 3
    })
  };
}

function importBorrowed<Format extends GraphDataView['format']>(
  graph: GPUCommandGraph,
  id: string,
  {buffer, view}: BufferView<Format>
): GraphDataView<Format> {
  return graph.createDataView(
    graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer),
    {format: view.format, length: view.length, byteOffset: view.byteOffset}
  );
}

function addVolumeIsosurface(
  fixture: Fixture,
  grid: GPUVolumeIsosurfaceGrid,
  samples: Float32Array
) {
  const positions = fixture.view('float32x3', new Float32Array(3 * 12).fill(-1), 20);
  const triangles = createTriangles(fixture, new Uint32Array(3 * 16).fill(0xffffffff));
  const normals = fixture.view('float32x3', new Float32Array(3 * 12), 24);
  const sourceCellRows = fixture.view('uint32', new Uint32Array(16), 12);
  const statusStorage = getStatusStorage(fixture);
  const parameters = fixture.view('float32', getGPUVolumeIsosurfaceParameterValues(grid), 16);
  const output = {
    positions: positions.view,
    triangles: triangles.view,
    normals: normals.view,
    sourceCellRows: sourceCellRows.view,
    status: getStatusViews(statusStorage)
  };
  fixture.graph.add(
    new GPUVolumeIsosurface({
      grid,
      values: fixture.view('float32', samples).view,
      parameters: parameters.view,
      output
    })
  );
  const mesh = getGPUVolumeIsosurfaceMesh('producer-mesh', output, MESH_FRAME);
  return {
    parameters,
    readStatus: () => readMeshStatus(mesh, statusStorage),
    importTo(graph: GPUCommandGraph) {
      return getGPUVolumeIsosurfaceMesh(
        'consumer-mesh',
        {
          positions: importBorrowed(graph, 'positions', positions),
          triangles: importBorrowed(graph, 'triangles', triangles),
          normals: importBorrowed(graph, 'normals', normals),
          sourceCellRows: importBorrowed(graph, 'source-cells', sourceCellRows),
          status: Object.fromEntries(
            STATUS_NAMES.map(name => [
              name,
              importBorrowed(graph, `status-${name}`, statusStorage[name])
            ])
          ) as GPUIndexedMeshStatus
        },
        MESH_FRAME
      );
    }
  };
}

function addDifferential(
  fixture: Fixture,
  mesh: GPUIndexedMesh,
  status: GPUIndexedMeshStatusValues
) {
  const inputs = getGPUIndexedMeshDifferentialInputs(fixture.graph, mesh, status, MESH_FRAME);
  const capacity = getMeshDifferentialEntryCapacity(
    inputs.positions.length,
    inputs.triangles.length
  );
  const mass = fixture.view('float32', new Float32Array(inputs.positions.length).fill(-1));
  const complete = fixture.view('uint32', Uint32Array.of(99));
  const invalidCount = fixture.view('uint32', Uint32Array.of(99));
  const code = fixture.view('uint32', Uint32Array.of(99));
  const rowOffsets = fixture.view('uint32', new Uint32Array(inputs.positions.length + 1));
  fixture.graph.add(
    new GPUMeshDifferentialOperators({
      ...inputs,
      output: {
        laplacian: {
          rowOffsets: rowOffsets.view,
          columnIndices: fixture.view('uint32', new Uint32Array(capacity)).view,
          values: fixture.view('float32', new Float32Array(capacity)).view
        },
        mass: mass.view,
        status: {complete: complete.view, invalidCount: invalidCount.view, code: code.view}
      }
    })
  );
  return {mass, complete, invalidCount, code, rowOffsets};
}

function addVoxelization(
  fixture: Fixture,
  id: string,
  mesh: GPUIndexedMesh,
  status: GPUIndexedMeshStatusValues
) {
  const {input, spatialContext} = getGPUIndexedMeshVoxelizationInputs(
    fixture.graph,
    mesh,
    status,
    MESH_FRAME,
    VOXEL_OPTIONS
  );
  const placement = getGPUVolumeVoxelizationParameterValues({
    origin: [0, 0, 0],
    voxelSize: VOXEL_SIZE
  });
  const occupancy = fixture.view('uint32', Uint32Array.of(0xffffffff));
  const density = fixture.view('uint32', new Uint32Array(27).fill(99));
  const complete = fixture.view('uint32', Uint32Array.of(99));
  const invalidCount = fixture.view('uint32', Uint32Array.of(99));
  const candidateOverflow = fixture.view('uint32', Uint32Array.of(99));
  fixture.graph.add(
    new GPUVolumeVoxelization({
      id,
      spatialContext,
      input,
      grid: {dimensions: VOXEL_DIMENSIONS, parameters: fixture.view('float32', placement).view},
      output: {
        occupancy: occupancy.view,
        density: density.view,
        status: {
          complete: complete.view,
          candidateOverflow: candidateOverflow.view,
          invalidCount: invalidCount.view
        }
      }
    })
  );
  return {occupancy, density, complete, invalidCount, candidateOverflow};
}

async function expectMass(
  differential: ReturnType<typeof addDifferential>,
  expected: readonly number[]
): Promise<void> {
  const values = await readFloats(differential.mass.buffer);
  expect(values).toHaveLength(expected.length);
  for (const [row, value] of values.entries()) {
    expect(Number.isFinite(value) && Math.abs(value - expected[row]) <= 2e-6).toBe(true);
  }
  expect(await readIntegers(differential.complete.buffer)).toEqual([1]);
  expect(await readIntegers(differential.invalidCount.buffer)).toEqual([0]);
  expect(await readIntegers(differential.code.buffer)).toEqual([0]);
}

it('consumes only the live tetrahedron and voxelizes an empty mesh with the same padded buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // Padding is a second, valid, disjoint tetrahedron that would fill voxel 13 if consumed.
    const positions = fixture.view(
      'float32x3',
      Float32Array.of(...TETRAHEDRON_POSITIONS, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2),
      20
    );
    const triangles = createTriangles(
      fixture,
      Uint32Array.of(...TETRAHEDRON_TRIANGLES, ...TETRAHEDRON_TRIANGLES.map(vertex => vertex + 4))
    );
    const padded = {frame: MESH_FRAME, positions: positions.view, triangles: triangles.view};
    const mesh = new GPUIndexedMesh('tetrahedron', {
      ...padded,
      status: getStatusViews(getStatusStorage(fixture, TETRAHEDRON_STATUS))
    });
    const emptyMesh = new GPUIndexedMesh('empty', {
      ...padded,
      status: getStatusViews(getStatusStorage(fixture, EMPTY_MESH_STATUS))
    });
    const differential = addDifferential(fixture, mesh, TETRAHEDRON_STATUS);
    const solid = addVoxelization(fixture, 'solid', mesh, TETRAHEDRON_STATUS);
    const empty = addVoxelization(fixture, 'empty-solid', emptyMesh, EMPTY_MESH_STATUS);
    await fixture.run();

    await expectMass(differential, getTetrahedronMassOnCPU());
    expect(await readIntegers(differential.rowOffsets.buffer)).toEqual([0, 4, 8, 12, 16]);
    expect(await readIntegers(solid.density.buffer)).toEqual(getTetrahedronDensityOnCPU());
    expect(await readIntegers(solid.occupancy.buffer)).toEqual([523]);
    expect(await readIntegers(empty.density.buffer)).toEqual(new Array(27).fill(0));
    expect(await readIntegers(empty.occupancy.buffer)).toEqual([0]);
    for (const result of [solid, empty]) {
      expect(await readIntegers(result.complete.buffer)).toEqual([1]);
      expect(await readIntegers(result.invalidCount.buffer)).toEqual([0]);
      expect(await readIntegers(result.candidateOverflow.buffer)).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('feeds the counts of a submitted isosurface into differential assembly without copying geometry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const producer = makeSpatialFixture(device);
  const consumer = makeSpatialFixture(device);
  try {
    // All six edges incident on the center sample cross exactly at their midpoints. The
    // eight incident cubes each have one face of the resulting radius-1/2 octahedron.
    const samples = new Float32Array(27).fill(1);
    samples[13] = -1;
    const isosurface = addVolumeIsosurface(
      producer,
      {
        nx: 3,
        ny: 3,
        nz: 3,
        origin: [0, 0, 0],
        spacing: [1, 1, 1]
      },
      samples
    );
    await producer.run();
    const status = await isosurface.readStatus();
    expect(status).toEqual({
      count: 8,
      requiredCount: 8,
      vertexCount: 6,
      requiredVertexCount: 6,
      overflow: 0,
      complete: 1
    });

    const differential = addDifferential(consumer, isosurface.importTo(consumer.graph), status);
    await consumer.run();
    // Four incident equilateral faces of area sqrt(3)/8, with a third assigned to each vertex.
    await expectMass(differential, new Array(6).fill(Math.sqrt(3) / 6));
  } finally {
    consumer.destroy();
    producer.destroy();
  }
});

it('refuses reuse of a compiled empty voxelizer when a fresh isosurface certificate is invalid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const producer = makeSpatialFixture(device);
  const consumer = makeSpatialFixture(device);
  try {
    const grid = {nx: 2, ny: 2, nz: 2, origin: [0, 0, 0], spacing: [1, 1, 1]} as const;
    const isosurface = addVolumeIsosurface(producer, grid, new Float32Array(8).fill(1));
    const mesh = isosurface.importTo(consumer.graph);
    await producer.run();
    const valid = await isosurface.readStatus();
    expect(valid).toEqual(EMPTY_MESH_STATUS);
    const result = addVoxelization(consumer, 'replayed-empty', mesh, valid);
    await consumer.run();
    expect(await readIntegers(result.complete.buffer)).toEqual([1]);

    const {buffer, view} = isosurface.parameters;
    buffer.write(Float32Array.of(0, 0, 0, 0, 1, 1, 0), view.byteOffset);
    await producer.run();
    const invalid = await isosurface.readStatus();
    expect(invalid).toEqual({...EMPTY_MESH_STATUS, complete: 0});
    expect(() =>
      getGPUIndexedMeshVoxelizationInputs(consumer.graph, mesh, invalid, MESH_FRAME, VOXEL_OPTIONS)
    ).toThrow('consumer-mesh status.complete must be 1');

    buffer.write(getGPUVolumeIsosurfaceParameterValues(grid), view.byteOffset);
    await producer.run();
    const restored = await isosurface.readStatus();
    expect(restored).toEqual(EMPTY_MESH_STATUS);
    const {input} = getGPUIndexedMeshVoxelizationInputs(
      consumer.graph,
      mesh,
      restored,
      MESH_FRAME,
      VOXEL_OPTIONS
    );
    expect([input.positions.length, input.indices?.length]).toEqual([0, 0]);
    result.complete.buffer.write(Uint32Array.of(99));
    await consumer.run();
    expect(await readIntegers(result.complete.buffer)).toEqual([1]);
    expect(await readIntegers(result.occupancy.buffer)).toEqual([0]);
  } finally {
    consumer.destroy();
    producer.destroy();
  }
});

it('preserves the label producer’s exhausted smoothing status and requires opt-in from both consumers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const volume = makeLabelScanCarryCase();
    const positionCapacity = 20;
    const triangleCapacity = 30;
    const positions = fixture.view('float32x3', new Float32Array(3 * positionCapacity));
    const triangles = createTriangles(fixture, new Uint32Array(3 * triangleCapacity));
    const labelWords = fixture.view('uint32', new Uint32Array(2 * triangleCapacity));
    const labelPairs = fixture.graph.createDataView(labelWords.view.buffer, {
      format: 'uint32x2',
      length: triangleCapacity
    });
    const smoothingStorage = {
      iterationCount: fixture.view('uint32', Uint32Array.of(99), 24),
      converged: fixture.view('uint32', Uint32Array.of(99), 20),
      iterationLimitReached: fixture.view('uint32', Uint32Array.of(99), 28)
    };
    const statusStorage = getStatusStorage(fixture);
    const output = {
      positions: positions.view,
      triangles: triangles.view,
      labelPairs,
      sourceCellRows: fixture.view('uint32', new Uint32Array(triangleCapacity)).view,
      status: {
        ...getStatusViews(statusStorage),
        iterationCount: smoothingStorage.iterationCount.view,
        converged: smoothingStorage.converged.view,
        iterationLimitReached: smoothingStorage.iterationLimitReached.view
      }
    };
    fixture.graph.add(
      new GPULabelSurfaceNets({
        grid: volume.grid,
        labels: fixture.view('uint32', volume.labels).view,
        maximumIterations: 1,
        output
      })
    );
    const frame = {...MESH_FRAME, units: ['sample-index', 'sample-index', 'sample-index']} as const;
    const mesh = getGPULabelSurfaceNetsMesh('label-smoothing', output, frame);
    await fixture.run();
    const status = await readMeshStatus(mesh, {...statusStorage, ...smoothingStorage});
    expect(status).toEqual({
      vertexCount: 8,
      requiredVertexCount: 8,
      count: 12,
      requiredCount: 12,
      overflow: 0,
      complete: 1,
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1
    });
    expect(mesh.getLiveViews(fixture.graph, status).status).toEqual(status);
    expect(() => getGPUIndexedMeshDifferentialInputs(fixture.graph, mesh, status, frame)).toThrow(
      'label-smoothing status.iterationLimitReached must be 0'
    );
    expect(() =>
      getGPUIndexedMeshVoxelizationInputs(fixture.graph, mesh, status, frame, VOXEL_OPTIONS)
    ).toThrow('label-smoothing status.iterationLimitReached must be 0');
    const optIn = {allowBudgetLimitedSmoothing: true};
    expect(
      getGPUIndexedMeshDifferentialInputs(fixture.graph, mesh, status, frame, optIn).positions
        .length
    ).toBe(8);
    expect(
      getGPUIndexedMeshVoxelizationInputs(fixture.graph, mesh, status, frame, {
        ...VOXEL_OPTIONS,
        ...optIn
      }).input.indices?.length
    ).toBe(12);
  } finally {
    fixture.destroy();
  }
});
