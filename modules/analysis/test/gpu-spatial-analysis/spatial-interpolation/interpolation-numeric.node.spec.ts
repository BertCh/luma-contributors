// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {getStorageTopKNodeRecord} from '../../../src/analysis-core/kernels/storage-backed-top-k';
import {GPUFocalStatistics} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-focal-statistics';
import {GPUInverseDistanceWeighting} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-inverse-distance-weighting';
import {
  getGPUFocalStatisticsParameterValues,
  type GPUFocalStatisticsSettings
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/spatial-interpolation-parameters';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  type RecordedGPUKernelSource
} from '../../../src/testing/gpu-contributor-test-utils';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {makeExtentGrid} from './extent-grid';
import {computeFocalStatisticsOnCPU} from './spatial-interpolation-oracle';

function executeKernel(
  kernel: RecordedGPUKernelSource,
  source: string,
  namedBindings: Record<string, Float32Array | Uint32Array>
): void {
  const bindings = Object.fromEntries(
    Array.from(source.matchAll(/@binding\((\d+)\) var<[^>]+> (\w+):/g), ([, slot, name]) => {
      expect(namedBindings[name], name).toBeDefined();
      return [slot, namedBindings[name]];
    })
  );
  // Remove phony assignments and spell out all three workgroup dimensions for wgsl_reflect.
  const executable = source
    .replace(/^\s*_ = [^;]+;$/gm, '')
    .replace(/@workgroup_size\((\d+)\)/g, '@workgroup_size($1, 1, 1)');
  new WgslExec(new WgslParser().parse(executable)).dispatchWorkgroups(
    kernel.entryPoint,
    1,
    {0: bindings},
    {constants: kernel.constants}
  );
}

function runFocalStatistics(
  values: Float32Array,
  width: number,
  maximumRadius: number,
  settings: GPUFocalStatisticsSettings
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const cellCount = values.length;
    const raster = createTransientView(graph, 'raster', 'float32', cellCount);
    const parameters = createTransientView(graph, 'parameters', 'float32', 4);
    const output = {
      sum: createTransientView(graph, 'sum', 'float32', cellCount),
      mean: createTransientView(graph, 'mean', 'float32', cellCount),
      standardDeviation: createTransientView(graph, 'deviation', 'float32', cellCount),
      counts: createTransientView(graph, 'count', 'uint32', cellCount)
    };
    const focal = new GPUFocalStatistics({
      grid: makeGPURasterMetadata({width, height: cellCount / width}),
      values: raster,
      parameters,
      maximumRadius,
      output
    });
    const memory = createCPUGraphMemory();
    memory.write(raster, values);
    memory.write(parameters, getGPUFocalStatisticsParameterValues(settings));
    executeCommandNodesOnCPU(focal.getCommandNodes(graph), memory);
    return {
      sum: memory.readFloat32(output.sum),
      mean: memory.readFloat32(output.mean),
      deviation: memory.readFloat32(output.standardDeviation),
      count: memory.readUint32(output.counts)
    };
  } finally {
    device.destroy();
  }
}

function runInverseDistanceWeighting(
  neighborCount: number,
  distances: readonly number[],
  values: readonly number[],
  radius: number,
  taper: 'none' | 'modified-shepard' = 'none',
  power = 2
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const grid = makeExtentGrid(1, 1, [-1, -1, 1, 1]);
    const contributor = new GPUInverseDistanceWeighting({
      grid,
      indexGridSize: [1, 1],
      indexBounds: [-5, -5, 5, 5],
      maximumNeighborCount: neighborCount,
      positions: createTransientView(graph, 'positions', 'float32x2', distances.length),
      values: createTransientView(graph, 'values', 'float32', distances.length),
      parameters: createTransientView(graph, 'parameters', 'float32', 9),
      output: {
        values: createTransientView(graph, 'prediction', 'float32', 1),
        counts: createTransientView(graph, 'count', 'uint32', 1)
      }
    });
    const gather = contributor
      .getCommandNodes(graph)
      .find(node => node.id === `${contributor.id}-gather-0`)!;
    const [kernel] = getGPUCommandNodeKernelSources([gather]);
    const {settings} = getStorageTopKNodeRecord(gather)!;
    // wgsl_reflect needs word-sized struct flags and scalar vector comparisons.
    const source = kernel.source
      .replace('isEmpty: bool', 'isEmpty: u32')
      .replace(/(WeightAccumulator\([^)]*), true\)/, '$1, 1u)')
      .replace('if ((*accumulator).isEmpty)', 'if ((*accumulator).isEmpty == 1u)')
      .replace('(*accumulator).isEmpty = false', '(*accumulator).isEmpty = 0u')
      .replace('!accumulator.isEmpty', 'accumulator.isEmpty == 0u')
      .replace(
        'all(queryMax >= DOMAIN_MIN)',
        '(queryMax.x >= DOMAIN_MIN.x && queryMax.y >= DOMAIN_MIN.y)'
      )
      .replace(
        'all(queryMin <= DOMAIN_MAX)',
        '(queryMin.x <= DOMAIN_MAX.x && queryMin.y <= DOMAIN_MAX.y)'
      );
    const prediction = new Float32Array(1);
    const count = new Uint32Array(1);
    executeKernel(kernel, source, {
      positions: Float32Array.from(
        distances.flatMap((distance, row) => [row === 0 ? -distance : distance, 0])
      ),
      sampleValues: Float32Array.from(values),
      params: contributor.getParameterValues(
        {searchRadius: radius, neighborCount, taper, power},
        grid
      ),
      cellOffsets: Uint32Array.of(0, distances.length),
      sortedIds: Uint32Array.from(distances.keys()),
      valuesOut: prediction,
      countsOut: count,
      selectionSettings: settings
    });
    expect(count[0]).toBe(distances.length);
    return prediction;
  } finally {
    device.destroy();
  }
}

function getWords(values: Float32Array): number[] {
  return Array.from(new Uint32Array(values.buffer));
}

it('clamps circular focal membership and loop bounds to the same radius', () => {
  const values = new Float32Array(9).fill(1);
  const settings = {radius: 2, shape: 'circle'} as const;
  const actual = runFocalStatistics(values, 3, 1, settings);
  const oracle = computeFocalStatisticsOnCPU({
    ...settings,
    values,
    width: 3,
    height: 3,
    maximumRadius: 1,
    minimumCount: 1,
    propagateCenterNoData: false
  });
  expect.soft([actual.count[4], actual.sum[4]]).toEqual([5, 5]);
  expect([oracle.count[4], oracle.sum[4]]).toEqual([5, 5]);
});

it('keeps fractional circular membership and empty negative or NaN focal windows', () => {
  const values = new Float32Array(9).fill(1);
  expect(runFocalStatistics(values, 3, 2, {radius: 1.5, shape: 'circle'}).count[4]).toBe(9);
  for (const radius of [-1, NaN]) {
    const result = runFocalStatistics(values, 3, 1, {radius, shape: 'circle'});
    expect(Array.from(result.count)).toEqual(Array(9).fill(0));
    expect(Array.from(result.mean).every(Number.isNaN)).toBe(true);
  }
});

it.each([
  {values: [-(2 ** 65), 2 ** 65], expectedMean: 0, expectedDeviation: 2 ** 65},
  {values: [2 ** 127, 2 ** 127], expectedMean: 2 ** 127, expectedDeviation: 0},
  {values: [2 ** -81, 2 ** -80], expectedMean: 3 * 2 ** -82, expectedDeviation: 2 ** -82},
  {values: [0, 3 * 2 ** -74], expectedMean: 3 * 2 ** -75, expectedDeviation: 3 * 2 ** -75}
])('keeps focal mean and population deviation finite for $values', ({
  values,
  expectedMean,
  expectedDeviation
}) => {
  const result = runFocalStatistics(Float32Array.from(values), 2, 1, {radius: 1});
  expect.soft(Array.from(result.mean)).toEqual([expectedMean, expectedMean]);
  expect(Array.from(result.deviation)).toEqual([expectedDeviation, expectedDeviation]);
});

it('preserves pre-fix focal moment words for ordinary input', () => {
  const result = runFocalStatistics(Float32Array.of(0.25, -3.75, 4.5), 3, 1, {radius: 1});
  expect(getWords(result.sum)).toEqual([0xc0600000, 0x3f800000, 0x3f400000]);
  expect(getWords(result.mean)).toEqual([0xbfe00000, 0x3eaaaaab, 0x3ec00000]);
  expect(getWords(result.deviation)).toEqual([0x40000000, 0x4057968d, 0x40840000]);
});

it('restores the focal sum after extreme samples cancel', () => {
  const large = 2 ** 127;
  const result = runFocalStatistics(Float32Array.of(large, large, -large), 3, 1, {radius: 1});
  expect(result.sum[1]).toBe(large);
  expect(result.mean[1]).toBe(Math.fround(large / 3));
  expect(result.deviation[1] / large).toBeCloseTo(Math.sqrt(8 / 9), 6);
});

it.each([
  2, 4
])('retains a small focal residual at index %i across overflow and cancellation', residualIndex => {
  const large = 2 ** 127;
  const small = 2 ** -80;
  const values = [large, large, -large, -large];
  values.splice(residualIndex, 0, small);
  const result = runFocalStatistics(Float32Array.from(values), 5, 2, {
    radius: 2
  });
  expect(result.count[2]).toBe(5);
  expect.soft(result.sum[2]).toBe(small);
  expect(result.mean[2]).toBe(Math.fround(small / 5));
});

it('replays focal additions beyond the finite endpoint even when float32 rounds down', () => {
  const large = 2 ** 127;
  const maximumFinite = 2 * large - 2 ** 104;
  const residual = 2 ** 102;
  expect(Math.fround(maximumFinite + residual)).toBe(maximumFinite);
  const overflow = runFocalStatistics(
    Float32Array.of(maximumFinite, residual, -maximumFinite),
    3,
    1,
    {
      radius: 1
    }
  );
  expect([overflow.count[1], overflow.sum[1], overflow.mean[1]]).toEqual([
    3,
    residual,
    Math.fround(residual / 3)
  ]);

  // The running sum hits the finite endpoint exactly, so the ordinary fold loses the 1.
  const endpoint = runFocalStatistics(
    Float32Array.of(large, 1, large - 2 ** 104, -maximumFinite),
    4,
    2,
    {radius: 2}
  );
  expect([endpoint.count[1], endpoint.sum[1], endpoint.mean[1]]).toEqual([4, 0, 0]);
});

it.each([
  0, 2
])('keeps large equal and mixed-sign IDW values finite with neighborCount %i', limit => {
  const large = 2 ** 127;
  expect(runInverseDistanceWeighting(limit, [1, 1], [large, large], 2)[0]).toBe(large);
  expect(runInverseDistanceWeighting(limit, [1, 1], [-large, large], 2)[0]).toBe(0);
  // A nearer sample can raise the maximum log weight during the radius scan.
  expect(runInverseDistanceWeighting(limit, [2, 1], [large, -large], 2)[0]).toBe(
    Math.fround(-0.6 * large)
  );
  expect(runInverseDistanceWeighting(limit, [1, 1], [2 ** 95, 2 ** 96], 2)[0]).toBe(3 * 2 ** 94);
});

it.each([0, 2])('keeps the modified Shepard taper finite with neighborCount %i', limit => {
  expect(runInverseDistanceWeighting(limit, [4, 4], [7, 7], 2 ** 127, 'modified-shepard')[0]).toBe(
    7
  );
});

it.each([0, 2])('preserves pre-fix IDW words for ordinary input with neighborCount %i', limit => {
  expect([
    getWords(runInverseDistanceWeighting(limit, [2, 1], [3.25, -8.5], 3)),
    getWords(runInverseDistanceWeighting(limit, [2, 1], [3.25, -8.5], 3, 'modified-shepard'))
  ]).toEqual([[0xc0c4cccd], [0xc0f9e1e2]]);
});

it('keeps the unscaled focal sum and mean when large values cancel', () => {
  const large = 2 ** 127;
  const small = 2 ** -80;
  const result = runFocalStatistics(Float32Array.of(large, -large, small), 3, 1, {radius: 1});
  expect.soft(result.sum[1]).toBe(small);
  expect(result.mean[1]).toBe(Math.fround(small / 3));
});

it.each([0, 2])('preserves the dominant IDW value at power 256 with neighborCount %i', limit => {
  const small = 2 ** -120;
  const large = 2 ** 100;
  expect
    .soft(runInverseDistanceWeighting(limit, [1, 2], [small, large], 3, 'none', 256)[0])
    .toBe(small);
  expect(runInverseDistanceWeighting(limit, [2, 1], [large, small], 3, 'none', 256)[0]).toBe(small);
});

it('restores the IDW numerator units when a nearer sample replaces an overflowing sum', () => {
  const small = 2 ** -120;
  const large = 2 ** 127;
  expect(runInverseDistanceWeighting(0, [2, 2, 1], [large, large, small], 3, 'none', 256)[0]).toBe(
    small
  );
});
