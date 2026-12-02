// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it, onTestFinished} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTerrainAdaptiveMesh,
  GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH,
  getGPUTerrainAdaptiveMeshParameterValues,
  type GPUTerrainAdaptiveMeshStatus
} from '../../../src/gpu-terrain/terrain-adaptive-mesh';
import {
  TERRAIN_ADAPTIVE_MESH_STATUS_WORDS,
  TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX
} from '../../../src/gpu-terrain/terrain-adaptive-mesh/terrain-adaptive-mesh-parameters';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  ACCUMULATING_TERRAIN,
  CROSS_WORKGROUP_DIAMOND_SIDE,
  CROSS_WORKGROUP_DIAMOND_TERRAIN,
  DYADIC_CANCELLATION_TERRAIN,
  MIXED_DEPTH_TERRAIN,
  MIXED_DEPTH_TRIANGLE_ROWS,
  computeTerrainMeshReference,
  getTerrainMeshMaximumSampleError,
  getTerrainTriangleKeys,
  hasTerrainMeshConformingEdges,
  terrainErrorWithinTolerance,
  type TerrainTriangleRows
} from './terrain-adaptive-mesh-oracle';

const UNWRITTEN_WORD = 0xdeadbeef;
const UNWRITTEN_COORDINATE = -123.5;
const NO_DATA = -9999;

function createMesh(
  device: Device,
  grid: GPURasterMetadata,
  initialHeights: Float32Array,
  vertexCapacity = grid.width ** 2,
  triangleCapacity = 2 * (grid.width - 1) ** 2
) {
  const graph = new GPUCommandGraph(device, {id: 'terrain-adaptive-mesh-test'});
  const cleanup: (() => void)[] = [];
  onTestFinished(() => {
    for (const release of cleanup.reverse()) release();
  });
  function makeView<Format extends 'uint32' | 'float32' | 'float32x3' | 'uint32x3'>(
    name: string,
    format: Format,
    length: number,
    prefix = 0
  ) {
    const components = format.endsWith('x3') ? 3 : 1;
    // Empty geometry views have a nonzero prefix and begin at the end of that buffer.
    const buffer = createOutputBuffer(device, length * components + prefix);
    cleanup.push(() => buffer.destroy());
    if (format.startsWith('float'))
      buffer.write(new Float32Array(buffer.byteLength / 4).fill(UNWRITTEN_COORDINATE));
    else buffer.write(new Uint32Array(buffer.byteLength / 4).fill(UNWRITTEN_WORD));
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      prefix,
      view: graph.createDataView(handle, {format, length, byteOffset: prefix * 4})
    };
  }
  const heights = makeView('heights', 'float32', initialHeights.length);
  const flags = makeView('elevation-validity', 'uint32', initialHeights.length);
  const vertices = makeView('vertices', 'float32x3', vertexCapacity, 3);
  const sources = makeView('vertex-source-rows', 'uint32', vertexCapacity, 1);
  const triangles = makeView('triangles', 'uint32x3', triangleCapacity, 3);
  const statusFields = TERRAIN_ADAPTIVE_MESH_STATUS_WORDS.map(
    name => [name, makeView(`status-${name}`, 'uint32', 1)] as const
  );
  const status = Object.fromEntries(
    statusFields.map(([name, {view}]) => [name, view])
  ) as GPUTerrainAdaptiveMeshStatus;
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH,
    values: getGPUTerrainAdaptiveMeshParameterValues(grid, 0)
  });
  cleanup.push(() => parameters.destroy());
  heights.buffer.write(initialHeights);
  flags.buffer.write(new Uint32Array(initialHeights.length).fill(1));
  graph.add(
    new GPUTerrainAdaptiveMesh({
      grid,
      elevation: makeGPURasterBand(heights.view, grid, {
        validity: flags.view,
        noDataValue: NO_DATA
      }),
      parameters: parameters.importToGraph(graph),
      output: {
        vertices: vertices.view,
        vertexSourceRows: sources.view,
        triangles: triangles.view,
        status
      }
    })
  );
  const compiled = graph.compile();
  cleanup.push(() => compiled.destroy());
  return {
    heights: heights.buffer,
    flags: flags.buffer,
    async run(maximumError: number, changeParameters?: (values: Float32Array) => void) {
      const values = getGPUTerrainAdaptiveMeshParameterValues(grid, maximumError);
      changeParameters?.(values);
      parameters.write(values);
      submitGraph(device, compiled, undefined);
      const [positionWords, triangleWords, sourceWords, ...statusWords] = await Promise.all([
        readFloat32(vertices.buffer),
        readUint32(triangles.buffer),
        readUint32(sources.buffer),
        ...statusFields.map(([, {buffer}]) => readUint32(buffer, 1))
      ]);
      expect(positionWords.slice(0, vertices.prefix)).toEqual(
        Array(vertices.prefix).fill(UNWRITTEN_COORDINATE)
      );
      expect(triangleWords.slice(0, triangles.prefix)).toEqual(
        Array(triangles.prefix).fill(UNWRITTEN_WORD)
      );
      expect(sourceWords.slice(0, sources.prefix)).toEqual(
        Array(sources.prefix).fill(UNWRITTEN_WORD)
      );
      return {
        vertices: positionWords.slice(vertices.prefix),
        triangles: triangleWords.slice(triangles.prefix),
        sourceRows: sourceWords.slice(sources.prefix),
        status: Object.fromEntries(
          statusWords.map(([word], index) => [TERRAIN_ADAPTIVE_MESH_STATUS_WORDS[index], word])
        ) as Record<keyof GPUTerrainAdaptiveMeshStatus, number>
      };
    }
  };
}

type MeshResult = Awaited<ReturnType<ReturnType<typeof createMesh>['run']>>;

function checkMesh(
  result: MeshResult,
  heights: Float32Array,
  grid: GPURasterMetadata,
  maxError: number,
  allowConservativeRefinement = false
) {
  const {status, vertices, triangles, sourceRows} = result;
  const side = grid.width;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const reference = computeTerrainMeshReference(heights, side, maxError);
  expect(status.count).toBeLessThanOrEqual(triangles.length / 3);
  expect(status.vertexCount).toBeLessThanOrEqual(sourceRows.length);
  const triangleRows: TerrainTriangleRows[] = [];
  for (let triangle = 0; triangle < status.count; triangle++) {
    const [first, second, third] = triangles.slice(3 * triangle, 3 * triangle + 3);
    for (const index of [first, second, third]) expect(index).toBeLessThan(status.vertexCount);
    const [firstX, firstY] = vertices.slice(3 * first, 3 * first + 2);
    const [secondX, secondY] = vertices.slice(3 * second, 3 * second + 2);
    const [thirdX, thirdY] = vertices.slice(3 * third, 3 * third + 2);
    expect(
      (secondX - firstX) * (thirdY - firstY) - (secondY - firstY) * (thirdX - firstX)
    ).toBeGreaterThan(0);
    triangleRows.push([sourceRows[first], sourceRows[second], sourceRows[third]]);
  }
  const sampleRows = [...new Set(triangleRows.flat())].sort((first, second) => first - second);
  if (allowConservativeRefinement) {
    expect(triangleRows.length).toBeGreaterThanOrEqual(reference.length);
  } else {
    const flip = columnX * rowY - rowX * columnY < 0;
    expect(triangleRows).toEqual(
      flip ? reference.map(([first, second, apex]) => [first, apex, second]) : reference
    );
  }
  expect(status).toEqual({
    count: triangleRows.length,
    requiredCount: triangleRows.length,
    vertexCount: sampleRows.length,
    requiredVertexCount: sampleRows.length,
    overflow: 0,
    complete: 1,
    validity: 1,
    invalidCount: 0,
    approximation: Number(triangleRows.length < 2 * (side - 1) ** 2),
    iterationCount: 2 * Math.log2(side - 1)
  });
  expect(sourceRows.slice(0, status.vertexCount)).toEqual(sampleRows);
  const sampleOffset = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  for (const [vertex, sampleRow] of sampleRows.entries()) {
    const column = (sampleRow % side) + sampleOffset;
    const row = Math.floor(sampleRow / side) + sampleOffset;
    expect(vertices.slice(3 * vertex, 3 * vertex + 3)).toEqual([
      Math.fround(columnX * column + rowX * row + originX),
      Math.fround(columnY * column + rowY * row + originY),
      heights[sampleRow]
    ]);
  }
  expect(
    terrainErrorWithinTolerance(
      getTerrainMeshMaximumSampleError(heights, side, triangleRows),
      maxError
    )
  ).toBe(true);
  expect(hasTerrainMeshConformingEdges(side, triangleRows)).toBe(true);
  return triangleRows;
}

it('enforces accumulated sample error, applies the complete area affine, and refreshes status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {
    ...makeGPURasterMetadata({width: 5, height: 5}),
    affine: [2, 1, 20, 0.5, -3, 100] as const
  };
  const fixture = createMesh(device, grid, ACCUMULATING_TERRAIN);
  const initiallyInvalid = await fixture.run(2, values => {
    values[TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX] = -1;
  });
  expect(initiallyInvalid.status.validity).toBe(0);
  expect(initiallyInvalid.status.iterationCount).toBe(0);
  expect(initiallyInvalid.triangles.every(word => word === UNWRITTEN_WORD)).toBe(true);
  const first = await fixture.run(2);
  checkMesh(first, ACCUMULATING_TERRAIN, grid, 2);
  expect(first.vertices.slice(3 * first.status.vertexCount)).toEqual(
    Array(3 * (25 - first.status.vertexCount)).fill(UNWRITTEN_COORDINATE)
  );
  expect(first.triangles.slice(3 * first.status.count)).toEqual(
    Array(3 * (32 - first.status.count)).fill(UNWRITTEN_WORD)
  );
  const coarse = await fixture.run(16);
  checkMesh(coarse, ACCUMULATING_TERRAIN, grid, 16);
  expect(coarse.status.count).toBe(2);
  const invalidHeights = ACCUMULATING_TERRAIN.slice();
  invalidHeights[3] = NaN;
  invalidHeights[4] = NO_DATA;
  invalidHeights[6] = -Infinity;
  const invalidFlags = new Uint32Array(25).fill(2);
  invalidFlags[6] = 0;
  invalidFlags[12] = 0;
  fixture.heights.write(invalidHeights);
  fixture.flags.write(invalidFlags);
  const refused = await fixture.run(2);
  expect(refused.status).toEqual({
    count: 0,
    requiredCount: 0,
    vertexCount: 0,
    requiredVertexCount: 0,
    overflow: 0,
    complete: 0,
    validity: 0,
    approximation: 0,
    invalidCount: 4,
    iterationCount: 0
  });
  expect(refused.vertices).toEqual(coarse.vertices);
  expect(refused.triangles).toEqual(coarse.triangles);
  fixture.heights.write(ACCUMULATING_TERRAIN);
  fixture.flags.write(new Uint32Array(25).fill(2));
  const badTolerance = await fixture.run(2, values => {
    values[TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX] = Infinity;
  });
  expect(badTolerance.status).toEqual({...refused.status, invalidCount: 0});
  const badAffine = await fixture.run(2, values => {
    new Uint32Array(values.buffer)[0] ^= 1;
  });
  expect(badAffine.status).toEqual(badTolerance.status);
  const recovered = await fixture.run(2);
  checkMesh(recovered, ACCUMULATING_TERRAIN, grid, 2);
  expect(recovered).toEqual(first);
});

it('extracts a mixed-depth mesh across multi-workgroup scans and preserves point-pixel coordinates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {
    ...makeGPURasterMetadata({width: 17, height: 17, rowDirection: 'north'}),
    pixelInterpretation: 'point' as const
  };
  const heights = Float32Array.from({length: 289}, (_, index) => {
    const column = index % 17;
    const row = Math.floor(index / 17);
    return column + 2 * row + (column < 7 && row >= 5 ? ((column * 11 + row * 7) % 13) - 6 : 0);
  });
  const fixture = createMesh(device, grid, heights);
  const result = await fixture.run(2.5);
  checkMesh(result, heights, grid, 2.5);
  expect(result.status.count).toBeGreaterThan(2);
  expect(result.status.count).toBeLessThan(512);
});

it('reports exact requirements under either capacity limit without writing a dangling triangle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 3, height: 3});
  const heights = Float32Array.of(0, 0, 0, 0, 4, 0, 0, 0, 0);
  const clippedTriangles = createMesh(device, grid, heights, 5, 1);
  const clippedVertices = createMesh(device, grid, heights, 3, 8);
  const emptyVerticesAndTriangles = createMesh(device, grid, heights, 0, 0);
  const emptyTriangles = createMesh(device, grid, heights, 5, 0);
  const first = await clippedTriangles.run(0);
  const second = await clippedVertices.run(0);
  const third = await emptyVerticesAndTriangles.run(0);
  const fourth = await emptyTriangles.run(0);
  const expected = {
    count: 1,
    requiredCount: 4,
    vertexCount: 5,
    requiredVertexCount: 5,
    overflow: 1,
    complete: 0,
    validity: 1,
    approximation: 1,
    invalidCount: 0,
    iterationCount: 2
  };
  expect(first.status).toEqual(expected);
  expect(
    first.triangles
      .slice(0, 3)
      .map(index => first.sourceRows[index])
      .sort((left, right) => left - right)
  ).toEqual([0, 4, 6]);
  expect(second.status).toEqual({...expected, count: 0, vertexCount: 3});
  expect(second.sourceRows).toEqual([0, 2, 4]);
  expect(second.triangles.every(word => word === UNWRITTEN_WORD)).toBe(true);
  expect(third.status).toEqual({...expected, count: 0, vertexCount: 0});
  expect(third.triangles).toEqual([]);
  expect(third.vertices).toEqual([]);
  expect(third.sourceRows).toEqual([]);
  expect(fourth.status).toEqual({...expected, count: 0});
  expect(fourth.triangles).toEqual([]);
  expect(fourth.sourceRows).toEqual([0, 2, 4, 6, 8]);
});

it('publishes breadth-first leaves and clips partway through a deeper level', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 3,
    height: 3,
    pixelInterpretation: 'point',
    affine: [1, 0, 0, 0, 1, 0]
  };
  const full = await createMesh(device, grid, MIXED_DEPTH_TERRAIN).run(0);
  expect(checkMesh(full, MIXED_DEPTH_TERRAIN, grid, 0)).toEqual(MIXED_DEPTH_TRIANGLE_ROWS);

  const capacity = 4;
  const clipped = await createMesh(device, grid, MIXED_DEPTH_TERRAIN, 9, capacity).run(0);
  expect(clipped.status).toEqual({...full.status, count: capacity, overflow: 1, complete: 0});
  const retainedRows = Array.from(clipped.triangles, index => clipped.sourceRows[index]);
  expect(retainedRows).toEqual(MIXED_DEPTH_TRIANGLE_ROWS.slice(0, capacity).flat());
});

it('keeps subnormal heights, treats a larger-than-float32 error as a forced split, and accepts a 2×2 grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 3, height: 3});
  const smallest = 2 ** -149;
  const largest = 3.4028234663852886e38;
  const tiny = new Float32Array(9);
  tiny[4] = smallest;
  const extreme = new Float32Array(9).fill(-largest);
  extreme[4] = largest;
  const fixture = createMesh(device, grid, tiny);
  const minimumGrid = makeGPURasterMetadata({width: 2, height: 2});
  const minimumHeights = Float32Array.of(2, 3, 5, 7);
  const minimumFixture = createMesh(device, minimumGrid, minimumHeights);
  checkMesh(await fixture.run(0), tiny, grid, 0);
  checkMesh(await fixture.run(smallest), tiny, grid, smallest);
  fixture.heights.write(extreme);
  checkMesh(await fixture.run(largest), extreme, grid, largest);
  const slope = Float32Array.of(-4, -3, -2, -2, -1, 0, 0, 1, 2);
  fixture.heights.write(slope);
  const planar = await fixture.run(0);
  checkMesh(planar, slope, grid, 0);
  expect(planar.status.count).toBe(2);
  checkMesh(await minimumFixture.run(0), minimumHeights, minimumGrid, 0);
});

it('refuses collapsed XY at a large affine translation and certifies representable winding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const heights = new Float32Array(4);
  const collapsed = {
    width: 2,
    height: 2,
    pixelInterpretation: 'point',
    affine: [0.25, 0, 16777216, 0, 1, 0]
  } as const;
  const rejected = await createMesh(device, collapsed, heights).run(0);
  expect(rejected.status).toEqual({
    count: 0,
    requiredCount: 0,
    vertexCount: 0,
    requiredVertexCount: 0,
    overflow: 0,
    complete: 0,
    validity: 0,
    approximation: 0,
    invalidCount: 0,
    iterationCount: 0
  });
  expect(rejected.vertices).toEqual(Array(12).fill(UNWRITTEN_COORDINATE));
  expect(rejected.triangles).toEqual(Array(6).fill(UNWRITTEN_WORD));
  expect(rejected.sourceRows).toEqual(Array(4).fill(UNWRITTEN_WORD));
  const representable = {...collapsed, affine: [2, 0, 16777216, 0, 1, 0] as const};
  checkMesh(await createMesh(device, representable, heights).run(0), heights, representable, 0);

  const translated = {...collapsed, affine: [16777217, 0, -16777216, 0, 1, 0] as const};
  const translatedMesh = await createMesh(device, translated, heights).run(0);
  checkMesh(translatedMesh, heights, translated, 0);
  expect(translatedMesh.vertices).toEqual([-16777216, 0, 0, 1, 0, 0, -16777216, 1, 0, 1, 1, 0]);

  // The end columns are distinct while the middle column rounds onto one of them.
  // The coarse roots are usable; splitting at the peak publishes a degenerate face without the check.
  const adaptiveGrid = {
    ...collapsed,
    width: 3,
    height: 3,
    affine: [1, 0, 16777216, 0, 1, 0] as const
  };
  const peak = Float32Array.of(0, 0, 0, 0, 4, 0, 0, 0, 0);
  const fixture = createMesh(device, adaptiveGrid, peak);
  const coarse = await fixture.run(4);
  checkMesh(coarse, peak, adaptiveGrid, 4);
  const refused = await fixture.run(0);
  expect(refused.status).toEqual({...rejected.status, iterationCount: 2});
  expect(refused.vertices).toEqual(coarse.vertices);
  expect(refused.triangles).toEqual(coarse.triangles);
  expect(refused.sourceRows).toEqual(coarse.sourceRows);
  expect(await fixture.run(4)).toEqual(coarse);
});

it('splits the dyadic cancellation case and permits further conservative refinement with an exact bound', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 3, height: 3});
  const fixture = createMesh(device, grid, DYADIC_CANCELLATION_TERRAIN);
  const zeroTolerance = await fixture.run(0);
  checkMesh(zeroTolerance, DYADIC_CANCELLATION_TERRAIN, grid, 0);
  expect(zeroTolerance.status.count).toBe(6);
  const tolerance = 2 ** -80;
  expect(computeTerrainMeshReference(DYADIC_CANCELLATION_TERRAIN, 3, tolerance)).toHaveLength(2);
  const refined = await fixture.run(tolerance);
  checkMesh(refined, DYADIC_CANCELLATION_TERRAIN, grid, tolerance, true);
  expect(refined.status.count).toBeGreaterThan(2);
});

it('propagates unequal diamond bounds across workgroups and restores the exact mesh after replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const side = CROSS_WORKGROUP_DIAMOND_SIDE;
  const heights = CROSS_WORKGROUP_DIAMOND_TERRAIN;
  const grid = makeGPURasterMetadata({width: side, height: side});
  const fixture = createMesh(device, grid, heights);
  // Level eight places the opposing triangles in lanes 85 and 426 of the 512-invocation pass.
  const first = await fixture.run(0);
  const keys = getTerrainTriangleKeys(checkMesh(first, heights, grid, 0));
  expect(keys).toContain('0,2,34');
  expect(keys).toContain('2,34,68');
  const flat = new Float32Array(side ** 2);
  fixture.heights.write(flat);
  const plane = await fixture.run(0);
  checkMesh(plane, flat, grid, 0);
  expect(plane.status.count).toBe(2);
  fixture.heights.write(heights);
  const replay = await fixture.run(0);
  checkMesh(replay, heights, grid, 0);
  expect(replay).toEqual(first);
});
