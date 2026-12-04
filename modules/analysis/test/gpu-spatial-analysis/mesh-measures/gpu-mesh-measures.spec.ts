// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {GPUIndexedMeshStatus} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import {GPUMeshMeasures} from '../../../src/gpu-spatial-analysis/mesh-measures/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {INPUT_STATUS_NAMES, makeMeshMeasuresOutput} from './mesh-measures-fixture';
import {
  COLLINEAR_TRIANGLE_ROTATIONS,
  DAMAGED_TETRAHEDRON,
  getMeshStatus,
  makeUnderflowVolumeShells,
  makeWideIndexShells,
  measureMeshReference,
  MESH_FRAME,
  MIXED_WINDING_TETRAHEDRON,
  NEAR_COLLINEAR_TRIANGLE,
  NEEDLE_TRIANGLE_ROTATIONS,
  OPEN_SHEET,
  PADDED_TETRAHEDRON,
  REVERSED_TETRAHEDRON,
  TETRAHEDRON,
  TETRAHEDRON_WITH_Y_VOLUME_TERM,
  TETRAHEDRON_WITH_Z_VOLUME_TERM,
  THREE_FACE_EDGE,
  TINY_TRIANGLE,
  TRANSLATED_TETRAHEDRON,
  UNWELDED_SHEET,
  WIDELY_SEPARATED_UNIT_TETRAHEDRA,
  type MeshScene
} from './mesh-measures-reference';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;
type WordStorage = ReturnType<SpatialFixture['view']>;
type VolumeResult = {
  signedVolume: number;
  validity: number;
  converged: number;
  iterationLimitReached: number;
  unresolvedCount: number;
};

function makeCase(fixture: SpatialFixture, scene: MeshScene, shareGeometryBuffer = false) {
  const positions = fixture.view('float32x3', new Float32Array(scene.positions.flat()), 20);
  const triangleWords = new Uint32Array(scene.triangles.flat());
  // Allocate a complete backing row even for an empty logical view.
  const indices = fixture.view(
    'uint32',
    triangleWords.length ? triangleWords : new Uint32Array(3),
    28
  );
  const triangles = fixture.graph.createDataView(indices.view.buffer, {
    format: 'uint32x3',
    byteOffset: indices.view.byteOffset,
    length: scene.triangles.length
  });
  const status = getMeshStatus(scene);
  const statusNames =
    status.iterationLimitReached === undefined
      ? INPUT_STATUS_NAMES
      : ([...INPUT_STATUS_NAMES, 'iterationCount', 'converged', 'iterationLimitReached'] as const);
  const statusStorage = new Map(
    statusNames.map(name => [name, fixture.view('uint32', Uint32Array.of(status[name] ?? 0), 16)])
  );
  const destinations = new Map<string, WordStorage>();
  const sharedGeometry = shareGeometryBuffer
    ? fixture.view('float32', new Float32Array(65).fill(99))
    : undefined;
  const output = makeMeshMeasuresOutput((name, format, length) => {
    const wordCount = format === 'float32x3' ? length * 3 : length;
    const data = format === 'uint32' ? new Uint32Array(wordCount) : new Float32Array(wordCount);
    const destination =
      sharedGeometry && (name === 'area' || name === 'signed-volume')
        ? {
            buffer: sharedGeometry.buffer,
            view: fixture.graph.createDataView(sharedGeometry.view.buffer, {
              format,
              length,
              byteOffset: name === 'area' ? 0 : 256
            })
          }
        : fixture.view(format, data.fill(99), 12);
    destinations.set(name, destination);
    return destination.view;
  });
  fixture.graph.add(
    new GPUMeshMeasures({
      mesh: {
        frame: MESH_FRAME,
        positions: positions.view,
        triangles,
        status: Object.fromEntries(
          [...statusStorage].map(([name, storage]) => [name, storage.view])
        ) as GPUIndexedMeshStatus
      },
      output
    })
  );
  async function getWords(
    name: string,
    read: (buffer: Buffer, offset: number) => Promise<number[]>
  ) {
    const {buffer, view} = destinations.get(name)!;
    return (await read(buffer, view.byteOffset)).slice(0, (view.length * view.rowByteLength) / 4);
  }
  async function expectResult(current: MeshScene, volumeOverride: Partial<VolumeResult> = {}) {
    const expected = measureMeshReference(current);
    const volume = {
      signedVolume: expected.signedVolume,
      validity: expected.validity,
      converged: expected.validity,
      iterationLimitReached: 0,
      unresolvedCount: 0,
      ...volumeOverride
    };
    const floats = [
      ['area', [expected.area]],
      ['minimum', expected.minimum],
      ['maximum', expected.maximum],
      ['signed-volume', [volume.signedVolume]]
    ] as const;
    const integers = [
      ['boundary-edge-count', expected.boundaryEdgeCount],
      ['non-manifold-edge-count', expected.nonManifoldEdgeCount],
      ['inconsistent-winding-edge-count', expected.inconsistentWindingEdgeCount],
      ['validity', volume.validity],
      ['complete', expected.complete],
      ['input-incomplete', expected.inputIncomplete],
      ['invalid-count', expected.invalidCount],
      ['converged', volume.converged],
      ['iteration-limit-reached', volume.iterationLimitReached],
      ['unresolved-count', volume.unresolvedCount]
    ] as const;
    await Promise.all([
      ...floats.map(async ([name, wanted]) => {
        const actual = await getWords(name, readFloats);
        expect(actual, name).toHaveLength(wanted.length);
        wanted.forEach((value, index) => {
          if (Number.isNaN(value)) expect(actual[index], name).toBeNaN();
          else if (name === 'minimum' || name === 'maximum')
            expect(actual[index], name).toBe(value);
          else if (name === 'area' && value === 0) expect(actual[index], name).toBe(0);
          else {
            // Relative error 3e-6, with a signed-volume absolute floor near cancellation.
            const scale = name === 'area' ? Math.abs(value) : Math.max(1, Math.abs(value));
            expect(Number.isFinite(actual[index]), name).toBe(true);
            expect(Math.abs(actual[index] - value), name).toBeLessThanOrEqual(3e-6 * scale);
          }
        });
      }),
      ...integers.map(async ([name, wanted]) =>
        expect(await getWords(name, readIntegers), name).toEqual([wanted])
      )
    ]);
  }
  return {expectResult, statusStorage, sharedGeometry};
}

it.each([
  ['outward tetrahedron', TETRAHEDRON],
  ['inward tetrahedron', REVERSED_TETRAHEDRON],
  ['closed surface with a flipped face', MIXED_WINDING_TETRAHEDRON],
  ['open sheet', OPEN_SHEET],
  ['three faces sharing one edge', THREE_FACE_EDGE],
  ['unused vertex and face capacity', PADDED_TETRAHEDRON],
  ['projected-coordinate translation', TRANSLATED_TETRAHEDRON],
  ['five distinct invalid faces', DAMAGED_TETRAHEDRON],
  ['coincident coordinates at disjoint vertex IDs', UNWELDED_SHEET],
  ['tiny normal without length underflow', TINY_TRIANGLE],
  ['one-ULP perturbation of collinear coordinates', NEAR_COLLINEAR_TRIANGLE],
  ['widely separated unit tetrahedra', WIDELY_SEPARATED_UNIT_TETRAHEDRA],
  ['sloping face anchored at its Y-axis vertex', TETRAHEDRON_WITH_Y_VOLUME_TERM],
  ['sloping face anchored at its Z-axis vertex', TETRAHEDRON_WITH_Z_VOLUME_TERM],
  ['zero capacities', {positions: [], triangles: []} satisfies MeshScene],
  [
    'zero vertex capacity with a live triangle',
    {positions: [], triangles: [[0, 1, 2]]} satisfies MeshScene
  ],
  ['cross-workgroup ordering with 17-bit index keys', makeWideIndexShells()]
] as const)('measures %s against projected flux and an incidence map', async (_name, scene) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const result = makeCase(fixture, scene);
    await fixture.run();
    await result.expectResult(scene);
  } finally {
    fixture.destroy();
  }
});

it.each([
  ...NEEDLE_TRIANGLE_ROTATIONS.map((scene, rotation) => ({name: 'needle', scene, rotation})),
  ...COLLINEAR_TRIANGLE_ROTATIONS.map((scene, rotation) => ({name: 'collinear', scene, rotation}))
])('classifies the $name triangle in cyclic order $rotation', async ({scene}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const result = makeCase(fixture, scene);
    await fixture.run();
    await result.expectResult(scene);
  } finally {
    fixture.destroy();
  }
});

it('withholds tiny face terms even when their exact total is normal in float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeUnderflowVolumeShells();
    const expected = measureMeshReference(scene);
    expect(expected.signedVolume / 2 ** -120).toBeCloseTo(1, 13);
    const result = makeCase(fixture, scene);
    await fixture.run();
    await result.expectResult(scene, {
      signedVolume: NaN,
      validity: 0,
      converged: 1,
      unresolvedCount: 384
    });
  } finally {
    fixture.destroy();
  }
});

it('encodes disjoint geometry subviews of one imported handle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const result = makeCase(fixture, TETRAHEDRON, true);
    await fixture.run();
    await result.expectResult(TETRAHEDRON);
    const words = await readFloats(result.sharedGeometry!.buffer);
    expect(words.slice(1, 64)).toEqual(new Array<number>(63).fill(99));
  } finally {
    fixture.destroy();
  }
});

it('replays loss, malformed counts, empty live prefixes and recovery on one compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const initial = {
    ...PADDED_TETRAHEDRON,
    status: {
      ...PADDED_TETRAHEDRON.status,
      iterationCount: 2,
      converged: 1,
      iterationLimitReached: 0
    }
  };
  try {
    const result = makeCase(fixture, initial);
    for (const status of [
      {},
      {complete: 0},
      {overflow: 1},
      {requiredCount: 5},
      {requiredVertexCount: 6},
      {converged: 0, iterationLimitReached: 1},
      {vertexCount: 99, count: 99},
      {vertexCount: 0, count: 0},
      {}
    ]) {
      const scene = {...initial, status: {...initial.status, ...status}};
      const words = getMeshStatus(scene);
      for (const [name, {buffer, view}] of result.statusStorage) {
        buffer.write(Uint32Array.of(words[name] ?? 0), view.byteOffset);
      }
      await fixture.run();
      await result.expectResult(scene);
    }
  } finally {
    fixture.destroy();
  }
});
