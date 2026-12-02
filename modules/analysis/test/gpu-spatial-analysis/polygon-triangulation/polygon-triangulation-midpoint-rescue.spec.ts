// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {addGPUCommandNodes, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getPolygonTriangulationIndexCount} from '../../../src/analysis-core/polygon-triangulation/gpu-polygon-triangulation';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createMidpointCaseRings,
  getMidpointCasePasses
} from './polygon-triangulation-midpoint-case';
import {packOperationPolygons} from './polygon-triangulation-operation-cases';
import {getTilingDefect, getTriangleAreaSum} from './polygon-triangulation-search-cases';

it('tiles case 2192 on WebGPU through the default route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'polygon-triangulation-midpoint-rescue'});
  const rings = createMidpointCaseRings();
  const input = packOperationPolygons([rings]);
  const vertexCount = input.positions.length / 2;
  const indexCapacity = getPolygonTriangulationIndexCount(vertexCount, rings.length, 1);
  const buffers = {
    positions: createInputBuffer(device, input.positions),
    featureOffsets: createInputBuffer(device, input.featureOffsets),
    polygonOffsets: createInputBuffer(device, input.polygonOffsets),
    ringOffsets: createInputBuffer(device, input.ringOffsets),
    indices: createOutputBuffer(device, indexCapacity),
    valid: createOutputBuffer(device, 1),
    trianglesWritten: createOutputBuffer(device, 1)
  };
  try {
    const view = (name: keyof typeof buffers, length: number) =>
      importGraphBuffer(graph, name, buffers[name], 'uint32', length);
    const {firstPass, fallbackPass} = getMidpointCasePasses(graph, {
      positions: importGraphBuffer(graph, 'positions', buffers.positions, 'float32x2', vertexCount),
      featureOffsets: view('featureOffsets', input.featureOffsets.length),
      polygonOffsets: view('polygonOffsets', input.polygonOffsets.length),
      ringOffsets: view('ringOffsets', input.ringOffsets.length),
      output: {
        indices: view('indices', indexCapacity),
        valid: view('valid', 1),
        triangleCount: view('trianglesWritten', 1)
      }
    });
    // The graph-owned routing word is storage-only, so the first-pass route (0) is asserted by the
    // Node replay; on the device the whole default route must publish the valid tiling.
    addGPUCommandNodes(graph, [...firstPass, ...fallbackPass]);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const [valid] = await readUint32(buffers.valid);
      const [trianglesWritten] = await readUint32(buffers.trianglesWritten);
      expect(valid).toBe(1);
      expect(trianglesWritten).toBe(30);
      const indices = await readUint32(buffers.indices, 3 * trianglesWritten);
      const triangles = Array.from({length: trianglesWritten}, (_, index) =>
        indices.slice(3 * index, 3 * index + 3)
      );
      expect(getTriangleAreaSum(rings, triangles, 1 / 32)).toBe(65 / 128);
      expect(getTilingDefect(rings, triangles, true)).toBeUndefined();
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of Object.values(buffers)) {
      buffer.destroy();
    }
  }
}, 120_000);
