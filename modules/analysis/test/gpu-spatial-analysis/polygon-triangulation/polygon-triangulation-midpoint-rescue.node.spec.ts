// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import earcut from 'earcut';
import {expect, it, vi} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {getPolygonTriangulationIndexCount} from '../../../src/analysis-core/polygon-triangulation/gpu-polygon-triangulation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {createCPUGraphMemory} from '../segment-intersection/wgsl-graph-executor';
import {executeGeometryNodesOnCPU} from './geometry-cpu-executor';
import {
  createMidpointCaseRings,
  getMidpointCasePasses
} from './polygon-triangulation-midpoint-case';
import {packOperationPolygons} from './polygon-triangulation-operation-cases';
import {
  getTilingDefect,
  getTriangleAreaSum,
  type SearchPoint
} from './polygon-triangulation-search-cases';

useCPUExecutorTestHooks();

function triangulateWithDefaultRoute(graph: GPUCommandGraph, rings: SearchPoint[][]) {
  const input = packOperationPolygons([rings]);
  const vertexCount = input.positions.length / 2;
  const inputs = {
    positions: createTransientView(graph, 'positions', 'float32x2', vertexCount),
    featureOffsets: createTransientView(graph, 'features', 'uint32', input.featureOffsets.length),
    polygonOffsets: createTransientView(graph, 'polygons', 'uint32', input.polygonOffsets.length),
    ringOffsets: createTransientView(graph, 'rings', 'uint32', input.ringOffsets.length)
  };
  const output = {
    indices: createTransientView(
      graph,
      'indices',
      'uint32',
      getPolygonTriangulationIndexCount(vertexCount, rings.length, 1)
    ),
    valid: createTransientView(graph, 'valid', 'uint32', 1),
    triangleCount: createTransientView(graph, 'count', 'uint32', 1)
  };
  const memory = createCPUGraphMemory();
  for (const name of Object.keys(inputs) as (keyof typeof inputs)[])
    memory.write(inputs[name], input[name]);
  const {firstPass, fallbackPass, routing} = getMidpointCasePasses(graph, {...inputs, output});
  executeGeometryNodesOnCPU(firstPass, memory);
  const firstRoute = memory.readUint32(routing)[0];
  executeGeometryNodesOnCPU(fallbackPass, memory);
  const indices = memory.readUint32(output.indices);
  const count = memory.readUint32(output.triangleCount)[0];
  const triangles = Array.from({length: count}, (_, index) =>
    Array.from(indices.slice(3 * index, 3 * index + 3))
  );
  return {firstRoute, valid: memory.readUint32(output.valid)[0], triangles};
}

function interpretMidpointCase(rings: SearchPoint[][]) {
  const device = createNullWebGPUDevice();
  // wgsl_reflect does not read or write function-local array<bool> lanes. Use integer flags for
  // the interpreter so the shared orientation fallback executes its original integer arithmetic.
  const parse = WgslParser.prototype.parse;
  const parser = vi.spyOn(WgslParser.prototype, 'parse').mockImplementation(function (
    this: WgslParser,
    source
  ) {
    if (typeof source !== 'string') return parse.call(this, source);
    return parse.call(
      this,
      source
        .replaceAll('array<bool, 6>', 'array<u32, 6>')
        .replaceAll('present[term] = true;', 'present[term] = 1u;')
        .replaceAll('!present[term]', 'present[term] == 0u')
        .replaceAll(
          '((xBits[term] ^ yBits[term]) >> 31u) == 1u;',
          '(xBits[term] ^ yBits[term]) >> 31u;'
        )
        .replaceAll('if (negatives[term])', 'if (negatives[term] != 0u)')
    );
  });
  try {
    return triangulateWithDefaultRoute(new GPUCommandGraph(device), rings);
  } finally {
    parser.mockRestore();
    device.destroy();
  }
}

it('tiles the midpoint-sensitive sliver in the first Earcut pass', () => {
  const rings = createMidpointCaseRings();
  const input = packOperationPolygons([rings]);
  const referenceIndices = earcut(
    Array.from(input.positions),
    Array.from(input.ringOffsets.slice(1, -1))
  );
  const referenceTriangles = Array.from({length: referenceIndices.length / 3}, (_, index) =>
    referenceIndices.slice(3 * index, 3 * index + 3)
  );
  expect(getTilingDefect(rings, referenceTriangles, true)).toBeUndefined();
  expect(getTriangleAreaSum(rings, referenceTriangles, 1 / 32)).toBe(65 / 128);

  const projected = interpretMidpointCase(rings);
  // The exact midpoint of diagonal 11 → 18 sees one ray crossing. Rounding it to float32
  // moves it onto a vertex height and changes the parity to four crossings.
  expect(projected.firstRoute).toBe(0);
  expect(projected.valid).toBe(1);
  expect(projected.triangles).toHaveLength(30);
  expect(getTilingDefect(rings, projected.triangles, true)).toBeUndefined();
  expect(getTriangleAreaSum(rings, projected.triangles, 1 / 32)).toBe(65 / 128);
});

it('tiles case 2192 when adding the projected x coordinates would overflow float32', () => {
  const scale = 2 ** 109;
  const rings = createMidpointCaseRings().map(ring =>
    ring.map(([x, y]): SearchPoint => [x * scale, y])
  );
  const xCoordinates = rings.flat().map(([x]) => x);
  expect(xCoordinates.every(x => Math.fround(x) === x && Number.isFinite(x))).toBe(true);
  expect(Math.fround(2 * Math.min(...xCoordinates))).toBe(Number.POSITIVE_INFINITY);

  const projected = interpretMidpointCase(rings);
  expect(projected.firstRoute).toBe(0);
  expect(projected.valid).toBe(1);
  expect(projected.triangles).toHaveLength(30);
  expect(getTilingDefect(rings, projected.triangles, true)).toBeUndefined();
  expect(getTriangleAreaSum(rings, projected.triangles, 1 / 32)).toBe((65 / 128) * scale);
});
