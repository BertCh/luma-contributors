// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUAdaptiveBandwidthKernelDensity,
  getGPUAdaptiveBandwidthKernelDensityParameterValues
} from '../../../src/gpu-spatial-analysis/point-density/gpu-adaptive-bandwidth-kernel-density';
import {
  createNullWebGPUDevice,
  createVectorView,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {makeExtentGrid} from '../spatial-interpolation/extent-grid';
import {
  ADAPTIVE_CHUNK_SCENE,
  computeAdaptiveGaussianReference
} from './adaptive-density-chunks-reference';
import {getDensityReservedWords} from './density-wgsl-reserved-words';

it('the Gaussian oracle includes coincident cross-chunk points and uses one weighted geometric mean', () => {
  const result = computeAdaptiveGaussianReference(ADAPTIVE_CHUNK_SCENE);
  const gaussianPeak = 1 / (2 * Math.PI);
  const nearby = Math.exp(-1);
  const coincidentPilot = (5 + nearby) * gaussianPeak;
  const nearbyPilot = (1 + 5 * nearby) * gaussianPeak;
  const isolatedPilot = 4 * gaussianPeak;
  expect(result.weightSum).toBe(10);
  expect(result.pilotDensities[0]).toBeCloseTo(coincidentPilot, 14);
  expect(result.pilotDensities[1]).toBeCloseTo(nearbyPilot, 14);
  expect(result.pilotDensities[2]).toBeCloseTo(coincidentPilot, 14);
  expect(result.pilotDensities[4]).toBeCloseTo(isolatedPilot, 14);
  for (const row of [3, 5, 6, 7, 8]) {
    expect(result.pilotDensities[row]).toBe(0);
    expect(result.pointBandwidths[row]).toBe(0);
  }
  const mean = Math.exp(
    (5 * Math.log(coincidentPilot) + Math.log(nearbyPilot) + 4 * Math.log(isolatedPilot)) / 10
  );
  const coincidentBandwidth = Math.sqrt(mean / coincidentPilot);
  const nearbyBandwidth = ADAPTIVE_CHUNK_SCENE.factorLimit;
  expect(result.pointBandwidths[0]).toBeCloseTo(coincidentBandwidth, 14);
  expect(result.pointBandwidths[1]).toBe(nearbyBandwidth);
  expect(result.pointBandwidths[4]).toBeCloseTo(Math.sqrt(mean / isolatedPilot), 14);
  const firstCell =
    (gaussianPeak / 10) *
    (5 / coincidentBandwidth ** 2 + Math.exp(-1 / nearbyBandwidth ** 2) / nearbyBandwidth ** 2);
  expect(result.values[0]).toBeCloseTo(firstCell, 14);
});

it('the packer preserves the packed bandwidth domain and the chunked oracle zeroes invalid diagnostics', () => {
  const grid = makeExtentGrid(1, 1, [0, 0, 1, 1]);
  for (const bandwidth of [2 ** -80, 2 ** -63 * (1 - 2 ** -26), 2 ** -60, 2 ** 58]) {
    expect(getGPUAdaptiveBandwidthKernelDensityParameterValues({bandwidth}, grid)[4]).toBe(
      Math.fround(bandwidth)
    );
  }
  for (const bandwidth of [2 ** -150, Infinity]) {
    expect(() => getGPUAdaptiveBandwidthKernelDensityParameterValues({bandwidth}, grid)).toThrow(
      /^getGPUKernelDensityParameterValues bandwidth must be positive and finite in float32/
    );
  }
  for (const frame of [
    {bandwidth: 2 ** -80, sensitivity: 0.5},
    {bandwidth: 1, sensitivity: 2}
  ]) {
    const output = computeAdaptiveGaussianReference({...ADAPTIVE_CHUNK_SCENE, ...frame});
    expect(output.values.every(Number.isNaN)).toBe(true);
    expect(output.pilotDensities).toEqual(Array(9).fill(0));
    expect(output.pointBandwidths).toEqual(Array(9).fill(0));
    expect(output.weightSum).toBe(10);
  }
});

it('declares identical scratch with or without interleaved empty chunks', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const first = createTransientView(graph, 'first', 'float32x2', 1);
    const second = createTransientView(graph, 'second', 'float32x2', 2);
    const empty = createTransientView(graph, 'empty', 'float32x2', 0);
    const emptyChunks = Array.from({length: 5000}, () => empty);
    const props = {
      parameters: createTransientView(graph, 'parameters', 'float32', 10),
      grid: makeExtentGrid(1, 1, [0, 0, 1, 1]),
      indexGridSize: [1, 1] as const,
      indexBounds: [0, 0, 1, 1] as const,
      output: {values: createTransientView(graph, 'values', 'float32', 1)}
    };
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    try {
      const describeScratch = (id: string, positions: (typeof first)[]) => {
        const density = new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          id,
          positions: createVectorView(`${id}-positions`, 'float32x2', positions)
        });
        allocate.mockClear();
        const nodes = density.getCommandNodes(graph);
        return {
          nodeCount: nodes.length,
          estimate: density.estimatedCommandNodeCount,
          allocationSizes: allocate.mock.calls.map(([descriptor]) => descriptor.byteLength)
        };
      };
      const compact = describeScratch('compact', [first, second]);
      expect(compact.allocationSizes.length).toBeGreaterThan(0);
      expect(
        describeScratch('with-empty', [...emptyChunks, first, ...emptyChunks, second])
      ).toEqual(compact);
    } finally {
      allocate.mockRestore();
    }
  } finally {
    device.destroy();
  }
});

it('rejects fractional grid dimensions for packed, singleton and multiple chunks', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const first = createTransientView(graph, 'first', 'float32x2', 1);
    const second = createTransientView(graph, 'second', 'float32x2', 1);
    const packed = createTransientView(graph, 'packed', 'float32x2', 2);
    const props = {
      id: 'bad-grid',
      parameters: createTransientView(graph, 'parameters', 'float32', 10),
      grid: {...makeExtentGrid(1, 2, [0, 0, 1, 1]), width: 1.5},
      indexGridSize: [1, 1] as const,
      indexBounds: [0, 0, 1, 1] as const,
      output: {values: createTransientView(graph, 'values', 'float32', 3)}
    };
    for (const positions of [
      packed,
      createVectorView('singleton', 'float32x2', [packed]),
      createVectorView('multiple', 'float32x2', [first, second])
    ]) {
      expect(() => new GPUAdaptiveBandwidthKernelDensity({...props, positions})).toThrow(
        /^bad-grid grid dimensions must be positive integers/
      );
    }
  } finally {
    device.destroy();
  }
});

it('rejects a foreign empty chunk in any input and an undersized stage before allocating scratch', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const foreignGraph = new GPUCommandGraph(device);
    const first = createTransientView(graph, 'first', 'float32x2', 1);
    const second = createTransientView(graph, 'second', 'float32x2', 1);
    const emptyPositions = createTransientView(graph, 'empty-positions', 'float32x2', 0);
    const weight = createTransientView(graph, 'weight', 'float32', 1);
    const maskRow = createTransientView(graph, 'mask', 'uint32', 1);
    const foreignPositions = createTransientView(foreignGraph, 'empty-positions', 'float32x2', 0);
    const foreignWeights = createTransientView(foreignGraph, 'empty-weights', 'float32', 0);
    const foreignMask = createTransientView(foreignGraph, 'empty-mask', 'uint32', 0);
    const props = {
      id: 'declaration-check',
      parameters: createTransientView(graph, 'parameters', 'float32', 10),
      grid: makeExtentGrid(1, 1, [0, 0, 1, 1]),
      indexGridSize: [1, 1] as const,
      indexBounds: [0, 0, 1, 1] as const,
      output: {values: createTransientView(graph, 'values', 'float32', 1)}
    };
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    try {
      const localPositions = createVectorView('with-empty', 'float32x2', [first, emptyPositions]);
      const invalid = [
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: createVectorView('foreign-position', 'float32x2', [first, foreignPositions])
        }),
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: createVectorView('foreign-middle', 'float32x2', [
            first,
            foreignPositions,
            second
          ])
        }),
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: localPositions,
          weights: createVectorView('foreign-weights', 'float32', [weight, foreignWeights])
        }),
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: localPositions,
          mask: createVectorView('foreign-mask', 'uint32', [maskRow, foreignMask])
        })
      ];
      for (const density of invalid) {
        expect(() => density.getCommandNodes(graph)).toThrow(
          /^declaration-check views must belong to the target graph/
        );
      }
      const density = new GPUAdaptiveBandwidthKernelDensity({
        ...props,
        positions: createVectorView('two', 'float32x2', [first, second])
      });
      device.limits.maxStorageBuffersPerShaderStage = 7;
      expect(() => density.getCommandNodes(graph)).toThrow(
        /^declaration-check chunked pilot requires maxStorageBuffersPerShaderStage >= 8/
      );
      expect(allocate).not.toHaveBeenCalled();
      device.limits.maxStorageBuffersPerShaderStage = 8;
      expect(density.getCommandNodes(graph).length).toBeGreaterThan(0);
    } finally {
      allocate.mockRestore();
    }
  } finally {
    device.destroy();
  }
});

it('adaptive density validates aligned packed or ordered vector inputs once', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const first = createTransientView(graph, 'first', 'float32x2', 2);
    const second = createTransientView(graph, 'second', 'float32x2', 1);
    const positions = createVectorView('positions', 'float32x2', [first, second]);
    const weightChunks = [
      createTransientView(graph, 'weights-first', 'float32', 2),
      createTransientView(graph, 'weights-second', 'float32', 1)
    ];
    const maskChunks = [
      createTransientView(graph, 'mask-first', 'uint32', 2),
      createTransientView(graph, 'mask-second', 'uint32', 1)
    ];
    const weights = createVectorView('weights', 'float32', weightChunks);
    const mask = createVectorView('mask', 'uint32', maskChunks);
    const props = {
      id: 'adaptive-check',
      positions,
      weights,
      mask,
      parameters: createTransientView(graph, 'parameters', 'float32', 10),
      grid: makeExtentGrid(1, 1, [0, 0, 1, 1]),
      indexGridSize: [2, 2] as const,
      indexBounds: [0, 0, 1, 1] as const,
      output: {values: createTransientView(graph, 'values', 'float32', 1)}
    };
    expect(() => new GPUAdaptiveBandwidthKernelDensity(props)).not.toThrow();
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          indexGridSize: [2, 2, 1] as never
        })
    ).toThrow(/^adaptive-check indexGridSize must contain exactly two dimensions/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          grid: {...props.grid, width: 0}
        })
    ).toThrow(/^adaptive-check grid dimensions must be positive integers/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          weights: weightChunks[0]
        })
    ).toThrow(/^adaptive-check weights length must equal positions length/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          weights: createVectorView('reordered-weights', 'float32', [...weightChunks].reverse())
        })
    ).toThrow(/^adaptive-check weights must match the source topology/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          mask: createVectorView('reordered-mask', 'uint32', [...maskChunks].reverse())
        })
    ).toThrow(/^adaptive-check mask must match the source topology/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: weights as never
        })
    ).toThrow(/^adaptive-check positions\[0\] must be packed, uint32-aligned float32x2/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          weights: mask as never
        })
    ).toThrow(/^adaptive-check weights\[0\] must be packed, uint32-aligned float32/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          mask: weights as never
        })
    ).toThrow(/^adaptive-check mask\[0\] must be packed, uint32-aligned uint32/);

    const singleton = {
      ...props,
      positions: createVectorView('single-position-chunk', 'float32x2', [first]),
      weights: createVectorView('single-weight-chunk', 'float32', [weightChunks[0]]),
      mask: createVectorView('single-mask-chunk', 'uint32', [maskChunks[0]])
    };
    expect(() => new GPUAdaptiveBandwidthKernelDensity(singleton)).not.toThrow();
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...singleton,
          weights: weightChunks[0]
        })
    ).toThrow(/^adaptive-check weights must match the source topology/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...singleton,
          mask: maskChunks[0]
        })
    ).toThrow(/^adaptive-check mask must match the source topology/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: createVectorView('empty', 'float32x2', [])
        })
    ).toThrow(/^adaptive-check positions length must be an integer in \[1, 4294967295\]/);
    // Modify metadata only to exercise index limits without allocating large test buffers.
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: createVectorView('too-large', 'float32x2', [{...first, length: 2 ** 31 + 1}]),
          weights: undefined,
          mask: undefined
        })
    ).toThrow(/^adaptive-check positions\[0\]\.length must be an integer in \[0, 2147483648\]/);
    const largest = {...first, length: 2 ** 31};
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: createVectorView('too-many-rows', 'float32x2', [largest, largest]),
          weights: undefined,
          mask: undefined
        })
    ).toThrow(/^adaptive-check positions length must be an integer in \[1, 4294967295\]/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: {...positions, length: 4},
          weights: undefined,
          mask: undefined
        })
    ).toThrow(/^adaptive-check positions length must equal the sum of its ordered chunk lengths/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          positions: createVectorView('too-many', 'float32x2', Array(100).fill(second)),
          weights: undefined,
          mask: undefined
        })
    ).toThrow(/^adaptive-check estimated command node count must be at most 32768/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          output: {...props.output, pilotDensities: weightChunks[0]}
        })
    ).toThrow(/^adaptive-check output\.pilotDensities must hold one row per point/);
    expect(
      () =>
        new GPUAdaptiveBandwidthKernelDensity({
          ...props,
          output: {
            ...props.output,
            values: graph.createDataView(maskChunks[0].buffer, {
              format: 'float32',
              length: 1
            })
          }
        })
    ).toThrow(
      /^adaptive-check outputs must not share buffers with inputs: outputs\[0\] conflicts with mask/
    );
  } finally {
    device.destroy();
  }
});

it('adaptive chunk preflight checks aligned ranges before scratch and budgets every ordered pilot pair', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const chunks = [24, 0, 20, 20, 6].map((length, index) =>
      createTransientView(graph, `positions-${index}`, 'float32x2', length)
    );
    const prefixed = graph.createDataView(
      createTransientView(graph, 'prefixed', 'float32', 65).buffer,
      {format: 'float32x2', length: 24, byteOffset: 68}
    );
    const props = {
      id: 'bounded',
      positions: createVectorView('positions', 'float32x2', chunks),
      parameters: createTransientView(graph, 'parameters', 'float32', 10),
      grid: makeExtentGrid(4, 2, ADAPTIVE_CHUNK_SCENE.bounds),
      indexGridSize: [4, 2] as const,
      indexBounds: ADAPTIVE_CHUNK_SCENE.bounds,
      output: {
        values: createTransientView(graph, 'values', 'float32', 8),
        // This packed destination exceeds a storage binding. Subviews end at rows 24, 44, 64,
        // and 70 with the last binding starting at the 256-byte alignment boundary.
        pilotDensities: createTransientView(graph, 'pilot', 'float32', 71)
      }
    };
    device.limits.maxStorageBufferBindingSize = 256;
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    try {
      const rejected = new GPUAdaptiveBandwidthKernelDensity({
        ...props,
        positions: createVectorView('prefixed-positions', 'float32x2', [
          prefixed,
          ...chunks.slice(1)
        ])
      });
      expect(() => rejected.getCommandNodes(graph)).toThrow(/^bounded positions\[0\] chunk 0.*260/);
      expect(allocate).not.toHaveBeenCalled();
      const density = new GPUAdaptiveBandwidthKernelDensity(props);
      const nodes = density.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(density.estimatedCommandNodeCount!);
      for (const reduction of ['weight-sum', 'log-sum']) {
        expect(
          nodes.filter(node => node.id.endsWith(`-${reduction}-finalize`)).map(node => node.id)
        ).toEqual([`bounded-internal-${reduction}-finalize`]);
        expect(nodes.some(node => node.id === `bounded-internal-${reduction}-merge-level-0`)).toBe(
          true
        );
      }
      expect(allocate.mock.calls.every(([options]) => options.byteLength <= 256)).toBe(true);
      const pilotNodes = nodes.filter(node => node.id.includes('-pilot-for-'));
      expect(pilotNodes).toHaveLength(16);
      expect(
        pilotNodes.some(node => node.id.endsWith('-chunk-4-pilot-for-bounded-internal-chunk-0'))
      ).toBe(true);
      expect(
        pilotNodes.some(node => node.id.endsWith('-chunk-0-pilot-for-bounded-internal-chunk-4'))
      ).toBe(true);
      expect(pilotNodes.every(node => !node.id.includes('-chunk-1'))).toBe(true);
      const nextIndex = nodes.find(node =>
        node.id.startsWith('bounded-internal-chunk-2-pilot-index')
      );
      expect(nextIndex?.dependsOn).toContain(pilotNodes[3].id);
      const shaders = getGPUCommandNodeKernelSources(pilotNodes);
      expect(shaders).toHaveLength(16);
      for (const {id, source} of shaders) {
        expect(getDensityReservedWords(source), id).toEqual([]);
        expect(() => new WgslReflect(source), id).not.toThrow();
        expect(getStorageBindingCount(source), id).toBe(8);
      }
    } finally {
      allocate.mockRestore();
    }
  } finally {
    device.destroy();
  }
});
