// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getGPUVolumeIsosurfaceMesh} from '../../../src/gpu-spatial-analysis/indexed-mesh-handoffs/index';
import type {
  GPUIndexedMeshStatus,
  GPUIndexedMeshStatusValues
} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import {
  GPUMeshSimplification,
  MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS,
  MESH_SIMPLIFICATION_STATUS_FIELDS,
  type GPUMeshSimplificationStatus
} from '../../../src/gpu-spatial-analysis/mesh-simplification/gpu-mesh-simplification';
import {getGPUMeshSimplificationParameterValues} from '../../../src/gpu-spatial-analysis/mesh-simplification/mesh-simplification-parameters';
import {GPUVolumeIsosurface} from '../../../src/raster-analysis/volume-isosurface/gpu-volume-isosurface';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  BOW_TIE,
  CONDITIONING_PATCH,
  DOUBLE_PATCH,
  FOLDED_PATCH,
  INVERSION_PATCH,
  isOrientedManifold,
  MESH_FRAME,
  NON_MANIFOLD_EDGE,
  PATCH_AT_INVALID_NEIGHBOR,
  PATCH_WITH_BOW_TIE,
  PLANAR_FAN,
  PLANAR_PATCH,
  referenceRound,
  REVERSED_DOUBLE_PATCH,
  ROTATED_CONDITIONING_PATCH,
  sampledSurfaceDeviation,
  TETRAHEDRON,
  TILTED_FOLD,
  type Mesh
} from './mesh-simplification-reference';

const MISSING = 0xffffffff;
const UNTOUCHED = 17;

function rowsOfThree(words: readonly number[]): [number, number, number][] {
  return Array.from({length: words.length / 3}, (_, row) => [
    words[3 * row],
    words[3 * row + 1],
    words[3 * row + 2]
  ]);
}

async function makeFixture(
  inputMesh: Mesh,
  maximumError: number,
  options: {extractIsosurface?: boolean; packStatus?: boolean} = {}
) {
  const {extractIsosurface, packStatus} = options;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const vertexCapacity = extractIsosurface ? 12 : inputMesh.positions.length + 2;
  const triangleCapacity = extractIsosurface ? 16 : inputMesh.triangles.length + 2;
  const triangleValues = new Uint32Array(3 * triangleCapacity).fill(MISSING);
  triangleValues.set(inputMesh.triangles.flat());
  const positionValues = new Float32Array(3 * vertexCapacity).fill(NaN);
  positionValues.set(inputMesh.positions.flat());

  function triangleView(values: Uint32Array, offset: number) {
    const backing = fixture.view('uint32', values, offset);
    return {
      ...backing,
      view: fixture.graph.createDataView(backing.view.buffer, {
        format: 'uint32x3',
        length: values.length / 3,
        byteOffset: offset
      })
    };
  }

  const positionsIn = fixture.view('float32x3', positionValues, 20);
  const trianglesIn = triangleView(triangleValues, 28);
  const statusSnapshot: GPUIndexedMeshStatusValues = {
    complete: 1,
    overflow: 0,
    vertexCount: inputMesh.positions.length,
    requiredVertexCount: inputMesh.positions.length,
    count: inputMesh.triangles.length,
    requiredCount: inputMesh.triangles.length
  };
  const inputStatus = Object.fromEntries(
    MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS.map(name => [
      name,
      fixture.view('uint32', Uint32Array.of(statusSnapshot[name]), 12)
    ])
  );
  const parameters = fixture.view(
    'float32',
    getGPUMeshSimplificationParameterValues(maximumError),
    32
  );
  const positions = fixture.view(
    'float32x3',
    new Float32Array(3 * (vertexCapacity + 1)).fill(UNTOUCHED),
    16
  );
  const triangles = triangleView(new Uint32Array(3 * (triangleCapacity + 1)).fill(UNTOUCHED), 20);
  const vertexSourceRows = fixture.view(
    'uint32',
    new Uint32Array(vertexCapacity + 1).fill(UNTOUCHED),
    12
  );
  const triangleSourceRows = fixture.view(
    'uint32',
    new Uint32Array(triangleCapacity + 1).fill(UNTOUCHED),
    28
  );
  const remap = fixture.view('uint32', new Uint32Array(vertexCapacity).fill(UNTOUCHED), 16);
  const displacement = fixture.view('float32', Float32Array.of(UNTOUCHED), 24);
  const outputStatus = Object.fromEntries(
    MESH_SIMPLIFICATION_STATUS_FIELDS.map(name => [
      name,
      fixture.view('uint32', Uint32Array.of(UNTOUCHED), 20)
    ])
  );
  if (packStatus) {
    const packed = fixture.view('uint32', Uint32Array.of(UNTOUCHED, UNTOUCHED));
    for (const [name, offset] of [
      ['complete', 0],
      ['collapseCount', 4]
    ] as const) {
      outputStatus[name] = {
        buffer: packed.buffer,
        view: fixture.graph.createDataView(packed.view.buffer, {
          format: 'uint32',
          byteOffset: offset,
          length: 1
        })
      };
    }
  }
  const inputViews = {
    positions: positionsIn.view,
    triangles: trianglesIn.view,
    status: Object.fromEntries(
      Object.entries(inputStatus).map(([name, {view}]) => [name, view])
    ) as GPUIndexedMeshStatus
  };
  let meshPort = {...inputViews, frame: MESH_FRAME};
  if (extractIsosurface) {
    const samples = new Float32Array(27).fill(1);
    samples[13] = -1;
    const extractionOutput = {
      ...inputViews,
      normals: fixture.view('float32x3', new Float32Array(3 * vertexCapacity)).view,
      sourceCellRows: fixture.view('uint32', new Uint32Array(triangleCapacity)).view
    };
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid: {nx: 3, ny: 3, nz: 3, origin: [0, 0, 0], spacing: [1, 1, 1]},
        values: fixture.view('float32', samples).view,
        output: extractionOutput
      })
    );
    meshPort = getGPUVolumeIsosurfaceMesh('isosurface-port', extractionOutput, MESH_FRAME);
  }
  const contributor = new GPUMeshSimplification({
    input: meshPort,
    parameters: parameters.view,
    output: {
      positions: positions.view,
      triangles: triangles.view,
      remap: remap.view,
      vertexSourceRows: vertexSourceRows.view,
      triangleSourceRows: triangleSourceRows.view,
      maximumDisplacement: displacement.view,
      status: Object.fromEntries(
        Object.entries(outputStatus).map(([name, {view}]) => [name, view])
      ) as GPUMeshSimplificationStatus
    }
  });
  fixture.graph.add(contributor);

  async function readResult() {
    await fixture.run();
    const status = Object.fromEntries(
      await Promise.all(
        MESH_SIMPLIFICATION_STATUS_FIELDS.map(async name => {
          const {buffer, view} = outputStatus[name];
          return [name, (await readIntegers(buffer, view.byteOffset))[0]] as const;
        })
      )
    ) as Record<keyof GPUMeshSimplificationStatus, number>;
    const [
      allPositions,
      allTriangles,
      allVertexSources,
      allTriangleSources,
      remapWords,
      maximumDisplacement
    ] = await Promise.all([
      readFloats(positions.buffer, positions.view.byteOffset),
      readIntegers(triangles.buffer, triangles.view.byteOffset),
      readIntegers(vertexSourceRows.buffer, vertexSourceRows.view.byteOffset),
      readIntegers(triangleSourceRows.buffer, triangleSourceRows.view.byteOffset),
      readIntegers(remap.buffer, remap.view.byteOffset),
      readFloats(displacement.buffer, displacement.view.byteOffset).then(words => words[0])
    ]);
    const mesh: Mesh = {
      positions: rowsOfThree(allPositions.slice(0, 3 * status.vertexCount)),
      triangles: rowsOfThree(allTriangles.slice(0, 3 * status.count))
    };
    return {
      status,
      mesh,
      remap: remapWords,
      maximumDisplacement,
      vertexSourceRows: allVertexSources.slice(0, status.vertexCount),
      triangleSourceRows: allTriangleSources.slice(0, status.count),
      allPositions,
      allTriangles,
      allVertexSources,
      allTriangleSources
    };
  }

  return {
    contributor,
    fixture,
    readResult,
    positionsIn,
    trianglesIn,
    inputStatus,
    parameters,
    vertexCapacity,
    triangleCapacity
  };
}

it.each([
  ['planar patch', PLANAR_PATCH, 1.1],
  ['folded patch', FOLDED_PATCH, 1.1],
  ['planar center fan', PLANAR_FAN, 1.5],
  ['tilted asymmetric fold', TILTED_FOLD, 5.2],
  ['two unequal independent neighborhoods', DOUBLE_PATCH, 2.1],
  ['two unequal independent neighborhoods in reverse order', REVERSED_DOUBLE_PATCH, 2.1],
  ['sub-floor moved triangle', CONDITIONING_PATCH, 0.0002],
  ['sub-floor moved triangle with rotated corners', ROTATED_CONDITIONING_PATCH, 0.0002],
  ['inverting midpoint', INVERSION_PATCH, 1.1],
  ['tetrahedron with duplicate surviving faces', TETRAHEDRON, 2]
] as const)('matches the exhaustive single-edge oracle on the %s', async (_name, mesh, maximumError) => {
  const test = await makeFixture(mesh, maximumError, {packStatus: mesh === TILTED_FOLD});
  try {
    const actual = await test.readResult();
    const expected = referenceRound(mesh, maximumError);
    expect(actual.status).toMatchObject({
      complete: 1,
      overflow: 0,
      candidateOverflow: 0,
      invalidCount: 0,
      inputIncomplete: 0,
      approximation: Number(expected.selected.length > 0),
      collapseCount: expected.selected.length,
      count: expected.triangles.length,
      requiredCount: expected.triangles.length,
      vertexCount: expected.positions.length,
      requiredVertexCount: expected.positions.length
    });
    expect(actual.mesh.positions).toEqual(expected.positions);
    expect(actual.mesh.triangles).toEqual(expected.triangles);
    expect(actual.remap).toEqual([...expected.remap, MISSING, MISSING]);
    expect(actual.vertexSourceRows).toEqual(expected.vertexSourceRows);
    expect(actual.triangleSourceRows).toEqual(expected.triangleSourceRows);
    expect(actual.allPositions.slice(3 * expected.positions.length)).toEqual(
      new Array(3 * (test.vertexCapacity + 1 - expected.positions.length)).fill(UNTOUCHED)
    );
    expect(actual.allTriangles.slice(3 * expected.triangles.length)).toEqual(
      new Array(3 * (test.triangleCapacity + 1 - expected.triangles.length)).fill(UNTOUCHED)
    );
    expect(actual.allVertexSources.slice(expected.positions.length)).toEqual(
      new Array(test.vertexCapacity + 1 - expected.positions.length).fill(UNTOUCHED)
    );
    expect(actual.allTriangleSources.slice(expected.triangles.length)).toEqual(
      new Array(test.triangleCapacity + 1 - expected.triangles.length).fill(UNTOUCHED)
    );
    expect(isOrientedManifold(actual.mesh)).toBe(true);
    expect(Number.isFinite(actual.maximumDisplacement)).toBe(true);
    expect(actual.maximumDisplacement).toBeGreaterThanOrEqual(expected.displacement);
    expect(actual.maximumDisplacement).toBeLessThanOrEqual(maximumError);
    if (mesh === DOUBLE_PATCH || mesh === REVERSED_DOUBLE_PATCH) {
      expect(actual.maximumDisplacement).toBeCloseTo(2 * 1.00001, 5);
    }
    if (mesh === TILTED_FOLD) {
      expect(actual.remap.slice(0, 5)).toEqual([0, 1, 2, 3, 3]);
      expect(actual.mesh.positions[3]).toEqual([-3.5, 2.625, 10]);
    }
    expect(sampledSurfaceDeviation(mesh, actual.mesh)).toBeLessThanOrEqual(
      actual.maximumDisplacement + 1e-12
    );
    const live = test.contributor.mesh.getLiveViews(test.fixture.graph, actual.status);
    expect(live.triangles.length).toBe(expected.triangles.length);
    expect(live.positions.length).toBe(expected.positions.length);
    const repeat = await test.readResult();
    expect(repeat).toEqual(actual);
  } finally {
    test.fixture.destroy();
  }
});

it('replays error, source validity and empty live counts without stale mesh certification', async () => {
  const test = await makeFixture(PLANAR_PATCH, 1.1);
  try {
    const initial = await test.readResult();
    expect(initial.status.collapseCount).toBe(1);
    // A zero quadric cost cannot bypass a positive geometric displacement. The packed limit is
    // exactly one, below the outward-rounded bound of the midpoint even though its exact move is one.
    test.parameters.buffer.write(Float32Array.of(1), test.parameters.view.byteOffset);
    const stopped = await test.readResult();
    expect(stopped.status).toMatchObject({
      complete: 1,
      errorLimitReached: 1,
      collapseCount: 0,
      count: 2
    });
    expect(stopped.mesh).toEqual(PLANAR_PATCH);
    expect(stopped.maximumDisplacement).toBe(0);

    test.parameters.buffer.write(
      getGPUMeshSimplificationParameterValues(1.00002),
      test.parameters.view.byteOffset
    );
    const admitted = await test.readResult();
    expect(admitted.status).toMatchObject({
      complete: 1,
      errorLimitReached: 0,
      collapseCount: 1,
      count: 1
    });
    expect(admitted.maximumDisplacement).toBeGreaterThan(1);
    expect(admitted.maximumDisplacement).toBeLessThan(1.00002);

    test.parameters.buffer.write(Float32Array.of(NaN), test.parameters.view.byteOffset);
    const invalidParameter = await test.readResult();
    expect(invalidParameter.status).toMatchObject({
      complete: 0,
      inputIncomplete: 0,
      invalidCount: 0,
      count: 0
    });
    expect(invalidParameter.maximumDisplacement).toBeNaN();

    test.parameters.buffer.write(
      getGPUMeshSimplificationParameterValues(1.1),
      test.parameters.view.byteOffset
    );
    const complete = test.inputStatus['complete'];
    complete.buffer.write(Uint32Array.of(0), complete.view.byteOffset);
    const withheld = await test.readResult();
    expect(withheld.status).toMatchObject({
      complete: 0,
      inputIncomplete: 1,
      count: 0,
      vertexCount: 0,
      errorLimitReached: 0
    });
    expect(withheld.maximumDisplacement).toBeNaN();
    expect(withheld.remap).toEqual(new Array(test.vertexCapacity).fill(MISSING));
    expect(withheld.allTriangles).toEqual(admitted.allTriangles);
    complete.buffer.write(Uint32Array.of(1), complete.view.byteOffset);

    test.trianglesIn.buffer.write(
      Uint32Array.of(0, 1, test.vertexCapacity - 1),
      test.trianglesIn.view.byteOffset
    );
    const badIndex = await test.readResult();
    expect(badIndex.status).toMatchObject({
      complete: 0,
      invalidCount: 1,
      inputIncomplete: 0,
      count: 0
    });
    test.trianglesIn.buffer.write(
      Uint32Array.from(PLANAR_PATCH.triangles.flat()),
      test.trianglesIn.view.byteOffset
    );

    for (const field of ['vertexCount', 'requiredVertexCount', 'count', 'requiredCount'] as const) {
      const {buffer, view} = test.inputStatus[field];
      buffer.write(Uint32Array.of(0), view.byteOffset);
    }
    const empty = await test.readResult();
    expect(empty.status).toMatchObject({
      complete: 1,
      inputIncomplete: 0,
      invalidCount: 0,
      vertexCount: 0,
      count: 0
    });
    expect(empty.maximumDisplacement).toBe(0);
    expect(empty.remap).toEqual(new Array(test.vertexCapacity).fill(MISSING));
  } finally {
    test.fixture.destroy();
  }
});

it('keeps malformed links intact and collapses an independent valid component', async () => {
  for (const [mesh, invalidCount] of [
    [NON_MANIFOLD_EDGE, 2],
    [BOW_TIE, 1],
    [PATCH_AT_INVALID_NEIGHBOR, 1]
  ] as const) {
    const test = await makeFixture(mesh, 1.1);
    try {
      const actual = await test.readResult();
      expect(actual.status).toMatchObject({
        complete: 0,
        overflow: 0,
        candidateOverflow: 0,
        invalidCount,
        collapseCount: 0,
        count: mesh.triangles.length,
        vertexCount: mesh.positions.length
      });
      expect(actual.maximumDisplacement).toBe(0);
      expect(actual.mesh).toEqual(mesh);
      expect(actual.remap).toEqual([...mesh.positions.map((_, row) => row), MISSING, MISSING]);
    } finally {
      test.fixture.destroy();
    }
  }

  const test = await makeFixture(PATCH_WITH_BOW_TIE, 1.1);
  try {
    const actual = await test.readResult();
    const accepted = referenceRound(PLANAR_PATCH, 1.1);
    expect(actual.status).toMatchObject({
      complete: 0,
      overflow: 0,
      candidateOverflow: 0,
      invalidCount: 1,
      inputIncomplete: 0,
      approximation: 1,
      collapseCount: 1,
      count: 3,
      requiredCount: 3,
      vertexCount: 9,
      requiredVertexCount: 9
    });
    expect(actual.vertexSourceRows).toEqual([0, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(actual.triangleSourceRows).toEqual([1, 2, 3]);
    expect(actual.mesh.positions).toEqual([
      ...accepted.positions,
      ...PATCH_WITH_BOW_TIE.positions.slice(PLANAR_PATCH.positions.length)
    ]);
    expect(actual.mesh.triangles).toEqual([...accepted.triangles, [3, 4, 5], [3, 7, 8]]);
    expect(actual.remap).toEqual([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, MISSING, MISSING]);
    expect(actual.maximumDisplacement).toBeCloseTo(1.00001, 5);
    expect(sampledSurfaceDeviation(PATCH_WITH_BOW_TIE, actual.mesh)).toBeLessThan(
      actual.maximumDisplacement
    );
  } finally {
    test.fixture.destroy();
  }
});

it('withholds a mesh whose incidence scratch capacity was exceeded', async () => {
  const spokeCount = 33;
  const overfull: Mesh = {
    positions: [
      [0, 0, 0],
      ...Array.from({length: spokeCount}, (_, row): [number, number, number] => {
        const angle = (2 * Math.PI * row) / spokeCount;
        return [Math.cos(angle), Math.sin(angle), 0];
      })
    ],
    triangles: Array.from({length: spokeCount}, (_, row) => [
      0,
      row + 1,
      ((row + 1) % spokeCount) + 1
    ])
  };
  const test = await makeFixture(overfull, 1.1);
  try {
    const actual = await test.readResult();
    expect(actual.status).toMatchObject({
      complete: 0,
      overflow: 0,
      candidateOverflow: 1,
      invalidCount: 0,
      collapseCount: 0,
      count: 0,
      vertexCount: 0
    });
    expect(actual.maximumDisplacement).toBeNaN();
    expect(actual.remap).toEqual(new Array(test.vertexCapacity).fill(MISSING));
  } finally {
    test.fixture.destroy();
  }
});

it('connects a volume isosurface port to a new live mesh in the same command graph', async () => {
  // Leave the input capacities filled with sentinels before extraction. With one negative
  // center sample, the known shape is an octahedron with six vertices and eight faces.
  const test = await makeFixture({positions: [], triangles: []}, 0.4, {extractIsosurface: true});
  try {
    const result = await test.readResult();
    expect(result.status).toMatchObject({
      complete: 1,
      inputIncomplete: 0,
      invalidCount: 0,
      vertexCount: 5,
      count: 6,
      collapseCount: 1
    });
    const positions = rowsOfThree(
      (await readFloats(test.positionsIn.buffer, test.positionsIn.view.byteOffset)).slice(0, 18)
    );
    const triangles = rowsOfThree(
      (await readIntegers(test.trianglesIn.buffer, test.trianglesIn.view.byteOffset)).slice(0, 24)
    );
    expect(isOrientedManifold({positions, triangles})).toBe(true);
    expect(isOrientedManifold(result.mesh)).toBe(true);
    expect(result.maximumDisplacement).toBeGreaterThanOrEqual(Math.sqrt(2) / 4);
    expect(result.maximumDisplacement).toBeLessThanOrEqual(0.4);
    expect(sampledSurfaceDeviation({positions, triangles}, result.mesh)).toBeLessThanOrEqual(
      result.maximumDisplacement
    );
    const live = test.contributor.mesh.getLiveViews(test.fixture.graph, result.status);
    expect(live.positions.length).toBe(5);
    expect(live.triangles.length).toBe(6);
  } finally {
    test.fixture.destroy();
  }
});
