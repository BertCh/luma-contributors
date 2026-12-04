// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {ComputePipeline} from '@luma.gl/core';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUKernelDensity} from '../../../src/gpu-spatial-analysis/point-density/gpu-kernel-density';
import {GPUPointDensity} from '../../../src/gpu-spatial-analysis/point-density/gpu-point-density';
import {
  createNullWebGPUDevice,
  createInputBuffer,
  createOutputBuffer,
  createVectorView,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {makeExtentGrid} from '../spatial-interpolation/extent-grid';
import {
  computeExactDensityReference,
  computeRectangularDensityReference,
  EXACT_DENSITY_MASK,
  RECTANGULAR_ORDINARY_BOUNDS,
  RECTANGULAR_WIDE_BOUNDS,
  RECTANGULAR_WIDE_GRID_SIZE
} from './density-chunks-reference';

it('the monolithic KDE reference distinguishes coincident, zero-weight and excluded rows', () => {
  const result = computeExactDensityReference(EXACT_DENSITY_MASK);
  expect(result.included).toEqual([1, 1, 1, 1, 0, 1, 0, 0, 0]);
  expect(result.invalidCount).toBe(4);
  expect(result.weightSum).toBe(10);
  // Row zero of a north-up grid sees weights 2 and 3 at its first center and 3/4 of
  // weight 4 in both first cells. The strict support edge contributes zero.
  expect(result.values).toEqual([
    16 / (Math.PI * 10),
    6 / (Math.PI * 10),
    0,
    0,
    0,
    2 / (Math.PI * 10),
    0,
    0
  ]);
});

it('the wide key histogram resolves samples on both sides of exact internal edges', () => {
  expect(computeRectangularDensityReference(RECTANGULAR_WIDE_BOUNDS)).toEqual({
    keys: [0, 1, 2, 2, 6, 7, 7, 7, 0xffffffff, 0xffffffff],
    counts: [1, 1, 2, 0, 0, 0, 1, 3],
    sums: [1, 2, 12, 0, 0, 0, 16, 96]
  });
});

it('the exact planner uses per-chunk bindings and keeps Gaussian auto packed', () => {
  const deviceLimits = {maxBufferSize: 256, maxStorageBufferBindingSize: 256};
  const shape = {pointCount: 90, gridSize: [4, 2], indexGridSize: [4, 2]} as const;
  expect(GPUKernelDensity.getExecutionPlan(shape, deviceLimits).feasible).toBe(false);
  const chunks = [31, 0, 29, 30];
  const chunkedShape = {...shape, positionChunkLengths: chunks, maskChunkLengths: chunks};
  expect(GPUKernelDensity.getExecutionPlan(chunkedShape, deviceLimits).feasible).toBe(true);
  expect(
    GPUKernelDensity.getExecutionPlan(
      {...chunkedShape, positionChunkLengths: [33, 0, 27, 30]},
      deviceLimits
    ).constraints.find(constraint => constraint.name === 'positions-0')
  ).toMatchObject({received: 264, satisfied: false});
  expect(
    GPUKernelDensity.getExecutionPlan(
      {...chunkedShape, method: 'auto'},
      deviceLimits
    ).constraints.find(constraint => constraint.name === 'packed-auto')
  ).toMatchObject({satisfied: false});
  const singleton = {
    pointCount: 4,
    gridSize: [1, 1],
    indexGridSize: [1, 1],
    method: 'auto'
  } as const;
  const autoLimits = {maxBufferSize: 4096, maxStorageBufferBindingSize: 4096};
  expect(GPUKernelDensity.getExecutionPlan(singleton, autoLimits).feasible).toBe(true);
  expect(
    GPUKernelDensity.getExecutionPlan(
      {...singleton, positionChunkLengths: [4]},
      autoLimits
    ).constraints.find(constraint => constraint.name === 'packed-auto')
  ).toMatchObject({received: 1, satisfied: false});
  expect(
    GPUKernelDensity.getExecutionPlan(
      {...chunkedShape, maskChunkLengths: [31, 0, 30, 29]},
      deviceLimits
    ).constraints.find(constraint => constraint.name === 'mask-topology')
  ).toMatchObject({satisfied: false});
});

it.each([
  'exact',
  'binned'
] as const)('%s KDE planning and construction agree on packed and singleton-vector inputs', method => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const packedPositions = createTransientView(graph, 'packed-positions', 'float32x2', 4);
    const packedWeights = createTransientView(graph, 'packed-weights', 'float32', 4);
    const packedMask = createTransientView(graph, 'packed-mask', 'uint32', 4);
    const positionVector = createVectorView('position-vector', 'float32x2', [packedPositions]);
    const weightVector = createVectorView('weight-vector', 'float32', [packedWeights]);
    const maskVector = createVectorView('mask-vector', 'uint32', [packedMask]);
    const props = {
      method,
      positions: packedPositions,
      parameters: createTransientView(graph, 'parameters', 'float32', 9),
      grid: makeExtentGrid(1, 1, [0, 0, 1, 1]),
      indexGridSize: [1, 1] as const,
      indexBounds: [0, 0, 1, 1] as const,
      output: {values: createTransientView(graph, 'output', 'float32', 1)}
    };
    const shape = {method, pointCount: 4, gridSize: [1, 1], indexGridSize: [1, 1]} as const;

    const weightPlan = GPUKernelDensity.getExecutionPlan(
      {...shape, weightChunkLengths: [4]},
      device.limits
    );
    expect(weightPlan.feasible).toBe(false);
    expect(
      weightPlan.constraints.find(constraint => constraint.name === 'weight-topology')
    ).toMatchObject({received: 1, satisfied: false});
    expect(() => new GPUKernelDensity({...props, weights: weightVector})).toThrow(
      /^kernel-density weights must match the source topology/
    );

    const maskPlan = GPUKernelDensity.getExecutionPlan(
      {...shape, maskChunkLengths: [4]},
      device.limits
    );
    expect(maskPlan.feasible).toBe(false);
    expect(
      maskPlan.constraints.find(constraint => constraint.name === 'mask-topology')
    ).toMatchObject({received: 1, satisfied: false});
    expect(() => new GPUKernelDensity({...props, mask: maskVector})).toThrow(
      /^kernel-density mask must match the source topology/
    );

    expect(GPUKernelDensity.getExecutionPlan(shape, device.limits).feasible).toBe(true);
    expect(
      () => new GPUKernelDensity({...props, weights: packedWeights, mask: packedMask})
    ).not.toThrow();
    expect(
      GPUKernelDensity.getExecutionPlan(
        {...shape, positionChunkLengths: [4], weightChunkLengths: [4], maskChunkLengths: [4]},
        device.limits
      ).feasible
    ).toBe(true);
    expect(
      () =>
        new GPUKernelDensity({
          ...props,
          positions: positionVector,
          weights: weightVector,
          mask: maskVector
        })
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('chunked exact validates the mask and command budget, then checks binding prefixes before allocation', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const chunks = [31, 0, 29, 30].map((length, index) =>
    createTransientView(graph, `position-${index}`, 'float32x2', length)
  );
  const prefixedBuffer = createTransientView(graph, 'prefix-source', 'float32x2', 33).buffer;
  const prefixedChunk = graph.createDataView(prefixedBuffer, {
    format: 'float32x2',
    length: 31,
    byteOffset: 12
  });
  const props = {
    positions: createVectorView('positions', 'float32x2', chunks),
    parameters: createTransientView(graph, 'parameters', 'float32', 9),
    grid: makeExtentGrid(4, 2, [0, 0, 4, 2]),
    indexBounds: [0, 0, 4, 2] as const,
    indexGridSize: [4, 2] as const,
    output: {values: createTransientView(graph, 'output', 'float32', 8)}
  };
  try {
    const mask = createTransientView(graph, 'packed-mask', 'uint32', 90);
    expect(
      () => new GPUKernelDensity({...props, method: 'auto', positions: chunks[0]})
    ).not.toThrow();
    expect(
      () =>
        new GPUKernelDensity({
          ...props,
          method: 'auto',
          positions: createVectorView('singleton', 'float32x2', [chunks[0]])
        })
    ).toThrow(/^kernel-density positions must be one packed view/);
    expect(() => new GPUKernelDensity({...props, mask})).toThrow(
      /^kernel-density mask must match the source topology/
    );
    expect(() => new GPUKernelDensity({...props, mask: props.positions as never})).toThrow(
      /^kernel-density mask.*uint32/
    );
    const tooMany = createVectorView('too-many', 'float32x2', Array(253).fill(chunks[0]));
    expect(() => new GPUKernelDensity({...props, positions: tooMany})).toThrow(
      /^kernel-density estimated command node count must be at most 32768/
    );
    const badBinding = new GPUKernelDensity({
      ...props,
      positions: createVectorView('prefixed', 'float32x2', [prefixedChunk, ...chunks.slice(1)])
    });
    device.limits.maxStorageBufferBindingSize = 256;
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    try {
      expect(() => badBinding.getCommandNodes(graph)).toThrow(
        /^kernel-density positions chunk 0.*260/
      );
      expect(allocate).not.toHaveBeenCalled();
      const density = new GPUKernelDensity(props);
      const nodes = density.getCommandNodes(graph);
      const gathers = nodes.filter(node => /exact-chunk-\d+-gather$/.test(node.id));
      expect(gathers.map(node => node.id)).toEqual([
        'kernel-density-exact-chunk-0-gather',
        'kernel-density-exact-chunk-2-gather',
        'kernel-density-exact-chunk-3-gather'
      ]);
      let previous = 'kernel-density-chunk-totals-clear';
      for (const gather of gathers) {
        const prefix = gather.id.slice(0, -'gather'.length);
        const build = nodes.filter(node => node !== gather && node.id.startsWith(prefix));
        expect(build.some(node => node.id.startsWith(`${prefix}index-`))).toBe(true);
        expect(build.some(node => node.id.startsWith(`${prefix}cell-row-order-`))).toBe(true);
        expect(build.every(node => node.dependsOn?.includes(previous))).toBe(true);
        previous = gather.id;
      }
      expect(
        allocate.mock.calls.filter(([options]) => options.id.endsWith('-chunk-totals'))
      ).toHaveLength(1);
      expect(allocate.mock.calls.every(([options]) => options.byteLength <= 256)).toBe(true);
      expect(nodes.length).toBeLessThanOrEqual(density.estimatedCommandNodeCount!);
      const gatherShaders = getGPUCommandNodeKernelSources(gathers);
      expect(gatherShaders).toHaveLength(3);
      for (const shader of gatherShaders) {
        expect(() => new WgslReflect(shader.source)).not.toThrow();
        expect(getStorageBindingCount(shader.source)).toBeLessThanOrEqual(8);
      }
    } finally {
      allocate.mockRestore();
    }
  } finally {
    device.destroy();
  }
});

it('ordinary resident atomic density budgets shared chunk boundaries once', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const rowCount = 1850;
  const layout = Array<number>(rowCount).fill(1);
  const boundsBuffer = createInputBuffer(device, Float32Array.of(0, 0, 1, 1));
  try {
    const gridSize = [1, 1] as const;
    const plan = GPUPointDensity.getExecutionPlan(
      {
        pointCount: rowCount,
        gridSize,
        boundsView: true,
        weighted: true,
        statistic: 'sum',
        sumAccumulation: 'atomic',
        positionChunkLengths: layout,
        weightChunkLengths: layout
      },
      device.limits
    );
    expect(plan.feasible).toBe(true);
    expect(plan.constraints.find(constraint => constraint.name === 'command-budget')).toMatchObject(
      {received: 31963, satisfied: true}
    );
    const uneven = GPUPointDensity.getExecutionPlan(
      {
        pointCount: 6,
        gridSize,
        boundsView: true,
        weighted: true,
        statistic: 'sum',
        sumAccumulation: 'atomic',
        positionChunkLengths: [2, 0, 4],
        weightChunkLengths: [3, 3]
      },
      device.limits
    );
    // The position and weight endpoints at 2, 3, and 6 define three spans.
    expect(
      uneven.constraints.find(constraint => constraint.name === 'command-budget')
    ).toMatchObject({received: 556, satisfied: true});
    const position = createTransientView(graph, 'position', 'float32x2', 1);
    const weight = createTransientView(graph, 'weight', 'float32', 1);
    const density = new GPUPointDensity({
      gridSize,
      statistic: 'sum',
      sumAccumulation: 'atomic',
      bounds: importGraphBuffer(graph, 'bounds', boundsBuffer, 'float32x4'),
      positions: createVectorView(
        'positions',
        'float32x2',
        layout.map(() => position)
      ),
      weights: createVectorView(
        'weights',
        'float32',
        layout.map(() => weight)
      ),
      output: {values: createTransientView(graph, 'value', 'float32', 1)}
    });
    expect(density.estimatedCommandNodeCount).toBe(31963);
  } finally {
    boundsBuffer.destroy();
    device.destroy();
  }
});

it('compiled exact indexes and radix scratch reuse physical buffers across chunks', () => {
  const device = createNullWebGPUDevice();
  const rowsPerChunk = 512;
  const positionBuffer = createInputBuffer(device, new Float32Array(2 * rowsPerChunk));
  const parameterBuffer = createInputBuffer(device, new Float32Array(9));
  const outputBuffer = createOutputBuffer(device, 4);
  const pipelines = vi.spyOn(device, 'createComputePipeline').mockImplementation(
    props =>
      Object.assign(Object.create(ComputePipeline.prototype), {
        id: props.id,
        hash: '',
        destroy: () => {}
      }) as ComputePipeline
  );
  try {
    const [single, multiple] = [1, 4].map(chunkCount => {
      const graph = new GPUCommandGraph(device);
      const positions = importGraphBuffer(graph, 'positions', positionBuffer, 'float32x2');
      graph.add(
        new GPUKernelDensity({
          positions: createVectorView(
            'position-chunks',
            'float32x2',
            Array(chunkCount).fill(positions)
          ),
          parameters: importGraphBuffer(graph, 'parameters', parameterBuffer, 'float32'),
          grid: makeExtentGrid(2, 2, [0, 0, 2, 2]),
          indexGridSize: [64, 64],
          indexBounds: [0, 0, 2, 2],
          edgeCorrection: 'none',
          output: {values: importGraphBuffer(graph, 'output', outputBuffer, 'float32')}
        })
      );
      const compiled = graph.compile();
      try {
        return compiled.stats;
      } finally {
        compiled.destroy();
      }
    });
    // Source and output buffers are imported. The only additional long-lived transient
    // allocations are the three corrected-weight columns. Index and sort handles multiply
    // logically, but their physical allocation count must stay within that allowance.
    expect(
      multiple.logicalTransientBufferCount - single.logicalTransientBufferCount
    ).toBeGreaterThan(3);
    expect(
      multiple.physicalTransientBufferCount - single.physicalTransientBufferCount
    ).toBeLessThanOrEqual(3);
    expect(multiple.reusedTransientBytes).toBeGreaterThan(single.reusedTransientBytes);
  } finally {
    pipelines.mockRestore();
    positionBuffer.destroy();
    parameterBuffer.destroy();
    outputBuffer.destroy();
    device.destroy();
  }
});

it('the exact planner treats overflowing squared support as an invalid frame', () => {
  const deviceLimits = {maxBufferSize: 4096, maxStorageBufferBindingSize: 4096};
  const shape = {
    pointCount: 1,
    gridSize: [1, 1],
    indexGridSize: [1, 1],
    kernel: 'epanechnikov'
  } as const;
  expect(
    GPUKernelDensity.getExecutionPlan({...shape, bandwidth: 2 ** 62}, deviceLimits).feasible
  ).toBe(true);
  expect(
    GPUKernelDensity.getExecutionPlan(
      {...shape, bandwidth: 2 ** 65},
      deviceLimits
    ).constraints.find(constraint => constraint.name === 'frame-validity')
  ).toMatchObject({satisfied: false});
});

it('only wide literal grids replace the published aggregation nodes at graph declaration', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = {
      gridSize: RECTANGULAR_WIDE_GRID_SIZE,
      positions: createTransientView(graph, 'positions', 'float32x2', 8),
      weights: createTransientView(graph, 'weights', 'float32', 8),
      statistic: 'sum',
      sumAccumulation: 'atomic',
      output: {values: createTransientView(graph, 'output', 'float32', 8)}
    } as const;
    const ordinary = new GPUPointDensity({
      ...props,
      id: 'ordinary',
      bounds: RECTANGULAR_ORDINARY_BOUNDS
    });
    const wide = new GPUPointDensity({...props, id: 'wide', bounds: RECTANGULAR_WIDE_BOUNDS});
    const ordinaryIds = ordinary.getCommandNodes(graph).map(node => node.id);
    const wideNodes = wide.getCommandNodes(graph);
    expect(ordinaryIds.some(id => id.startsWith('ordinary-counts'))).toBe(true);
    expect(ordinaryIds.some(id => id.includes('grid-keys'))).toBe(false);
    expect(wideNodes.some(node => node.id.startsWith('wide-count-grid-keys'))).toBe(true);
    expect(wideNodes.some(node => node.id.startsWith('wide-sum-grid-keys'))).toBe(true);
    expect(wideNodes.some(node => node.id.startsWith('wide-counts'))).toBe(false);
    expect(wideNodes.length).toBeLessThanOrEqual(wide.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});
