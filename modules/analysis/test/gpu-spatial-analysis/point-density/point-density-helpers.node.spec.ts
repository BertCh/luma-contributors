// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createGPUPointDensityGaussianKernel,
  createGPUPointDensityGaussianKernel1D,
  getGPUPointDensityHexagonCell,
  getGPUPointDensityHexagonCenter,
  getGPUPointDensityHexagonGridSize,
  GPU_POINT_DENSITY_HEXAGON_WGSL
} from '../../../src/gpu-spatial-analysis/point-density/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {createSeededPoints, findNearestHexagon} from './point-density-oracle';

it('getGPUPointDensityHexagonCell matches the brute-force nearest center', () => {
  const radius = 1.3;
  const points = createSeededPoints(11, 500, [-10, -10, 10, 10]);
  for (let index = 0; index < points.length / 2; index++) {
    const [x, y] = [points[index * 2], points[index * 2 + 1]];
    const nearest = findNearestHexagon(x, y, -10, -10, radius, 12, 12);
    if (nearest.secondNearest - nearest.nearest < 1e-3 * radius) {
      continue;
    }
    expect(getGPUPointDensityHexagonCell(x, y, -10, -10, radius)).toEqual(nearest.cell);
  }
});

it('getGPUPointDensityHexagonCenter round-trips through the cell function', () => {
  for (let row = -3; row <= 3; row++) {
    for (let column = -3; column <= 3; column++) {
      const [x, y] = getGPUPointDensityHexagonCenter(column, row, 2, -1, 0.7);
      expect(getGPUPointDensityHexagonCell(x, y, 2, -1, 0.7)).toEqual([column, row]);
    }
  }
});

it('getGPUPointDensityHexagonGridSize covers the bounds', () => {
  expect(getGPUPointDensityHexagonGridSize([0, 0, 6, 6], 1)).toEqual([5, 5]);
  for (const radius of [0.7, 1]) {
    const [columns, rows] = getGPUPointDensityHexagonGridSize([0, 0, 6, 6], radius);
    const points = createSeededPoints(3, 1000, [0, 0, 6, 6]);
    for (let index = 0; index < points.length / 2; index++) {
      const [column, row] = getGPUPointDensityHexagonCell(
        points[index * 2],
        points[index * 2 + 1],
        0,
        0,
        radius
      );
      expect(column >= 0 && column < columns && row >= 0 && row < rows).toBe(true);
    }
  }
  for (const radius of [0, -1, Number.NaN]) {
    expect(() => getGPUPointDensityHexagonGridSize([0, 0, 1, 1], radius)).toThrow();
  }
  expect(() => getGPUPointDensityHexagonGridSize([1, 0, 0, 1], 1)).toThrow();
});

it.each([
  {x: 0, column: 0},
  {x: 2 ** -30, column: 0},
  {x: -(2 ** -30), column: -1},
  {x: -0.25, column: -1},
  {x: 2.5, column: 1}
])('the exported WGSL hexagon helper assigns x=$x to column $column', ({x, column}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const position = createTransientView(graph, 'position', 'float32x2', 1);
    const cell = createTransientView(graph, 'cell', 'uint32', 2);
    const node = createWGSLKernelNode(graph, {
      id: 'hexagon-cell-helper',
      operation: 'GPUPointDensity',
      invocationCount: 1,
      bindings: [
        {name: 'position', view: position, type: 'f32', access: 'read'},
        {name: 'cell', view: cell, type: 'u32', access: 'read_write'}
      ],
      declarations: GPU_POINT_DENSITY_HEXAGON_WGSL,
      body: `let assigned = getPointDensityHexagonCell(
        position[positionOffset], position[positionOffset + 1u], 0.0, 0.0, 1.0);
      cell[cellOffset] = bitcast<u32>(assigned.x);
      cell[cellOffset + 1u] = bitcast<u32>(assigned.y);`
    });
    const memory = createCPUGraphMemory();
    memory.write(position, Float32Array.of(x, 1.625));
    executeCommandNodesOnCPU([node], memory);
    expect(memory.readUint32(cell)).toEqual(Uint32Array.of(column, 1));
    expect(getGPUPointDensityHexagonCell(x, 1.625, 0, 0, 1)).toEqual([column, 1]);
  } finally {
    device.destroy();
  }
});

it('createGPUPointDensityGaussianKernel returns a normalized symmetric kernel', () => {
  const kernel = createGPUPointDensityGaussianKernel(2);
  expect(kernel.length).toBe(25);
  expect(kernel.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 6);
  expect(kernel[0]).toBeCloseTo(kernel[24], 7);
  expect(Math.max(...kernel)).toBe(kernel[12]);
  expect(Array.from(createGPUPointDensityGaussianKernel(0))).toEqual([1]);
  for (const radius of [1.5, -1, 33]) {
    expect(() => createGPUPointDensityGaussianKernel(radius)).toThrow();
  }
  expect(() => createGPUPointDensityGaussianKernel(1, 0)).toThrow();
});

it.each([
  {dimension: 1, createKernel: createGPUPointDensityGaussianKernel1D},
  {dimension: 2, createKernel: createGPUPointDensityGaussianKernel}
])('the $dimension-dimensional Gaussian kernel becomes an impulse when its denominator underflows', ({
  dimension,
  createKernel
}) => {
  expect(createKernel(0, 1e-200)).toEqual(Float32Array.of(1));
  const expected = new Float32Array(3 ** dimension);
  expected[(expected.length - 1) / 2] = 1;
  expect(createKernel(1, 1e-200)).toEqual(expected);
});

it.each([
  {dimension: 1, createKernel: createGPUPointDensityGaussianKernel1D},
  {dimension: 2, createKernel: createGPUPointDensityGaussianKernel}
])('the $dimension-dimensional Gaussian kernel preserves ordinary float32 words', ({
  dimension,
  createKernel
}) => {
  const radius = 2;
  const size = 2 * radius + 1;
  for (const sigma of [undefined, 0.75, 3]) {
    const resolvedSigma = sigma ?? Math.max(radius / 2, 0.5);
    const weights = Float64Array.from({length: size ** dimension}, (_, index) => {
      const columnOffset = (index % size) - radius;
      const rowOffset = dimension === 2 ? Math.floor(index / size) - radius : 0;
      return Math.exp(
        -(columnOffset * columnOffset + rowOffset * rowOffset) / (2 * resolvedSigma * resolvedSigma)
      );
    });
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    const expected = Float32Array.from(weights, weight => weight / total);
    expect(new Uint32Array(createKernel(radius, sigma).buffer)).toEqual(
      new Uint32Array(expected.buffer)
    );
  }
});
