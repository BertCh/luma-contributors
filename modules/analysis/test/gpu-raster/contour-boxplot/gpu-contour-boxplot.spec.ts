// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUContourBoxplotParameterValues,
  GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH,
  GPUContourBoxplot,
  type GPUContourBoxplotParameters
} from '../../../src/raster-analysis/contour-boxplot/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  calibrationBoundaryScene,
  computeContourBoxplot,
  contourGrid,
  contourOutput,
  type ContourScene,
  epsilonBoundaryScene,
  nestedScene,
  topologyScene
} from './contour-boxplot-oracle';

function createTestGraph(
  device: Device,
  scene: ContourScene,
  settings: GPUContourBoxplotParameters,
  maximumIterations = 16,
  configureMembers?: (members: GPURasterBufferBand<'float32'>[]) => void
) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const cellCount = scene.width * scene.height;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) => {
    const buffer = createOutputBuffer(device, length);
    const result = importGraphBuffer(
      graph,
      `contour-boxplot-test-view-${buffers.size}`,
      buffer,
      format,
      length
    );
    buffers.set(result, buffer);
    return result;
  };
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'contour-boxplot-test-parameters',
    format: 'float32',
    length: GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH,
    values: getGPUContourBoxplotParameterValues(settings)
  });
  try {
    const members = scene.members.map(({values, validity, ...metadata}, index) => {
      const valuesView = view('float32', cellCount);
      buffers.get(valuesView)!.write(values);
      const validityView = validity && view('uint32', cellCount);
      if (validity && validityView) buffers.get(validityView)!.write(validity);
      return {
        ...metadata,
        id: `member-${index}`,
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: valuesView},
        validity: validityView
      };
    });
    const output = contourOutput(view, members.length, cellCount);
    configureMembers?.(members);
    graph.add(
      new GPUContourBoxplot({
        grid: contourGrid(scene.width, scene.height),
        members,
        parameters: parameterBuffer.importToGraph(graph),
        maximumIterations,
        output
      })
    );
    const compiled = graph.compile();
    const read = (source: GraphDataView) => {
      const buffer = buffers.get(source)!;
      return source.format === 'float32' ? readFloat32(buffer) : readUint32(buffer);
    };
    const readScalar = async (source: GraphDataView<'uint32'>) => (await read(source))[0];
    return {
      writeMember(member: number, values: Float32Array) {
        buffers.get(members[member].storage.values)!.write(values);
      },
      writeValidity(member: number, values: Uint32Array) {
        buffers.get(members[member].validity!)!.write(values);
      },
      writeParameters(values: Float32Array) {
        parameterBuffer.write(values);
      },
      async run() {
        submitGraph(device, compiled);
        const [
          depth,
          rank,
          outliers,
          medianMember,
          median,
          centralLower,
          centralUpper,
          nonOutlierLower,
          nonOutlierUpper,
          validity,
          componentCounts,
          holeCounts,
          topologyValidity,
          validCount,
          complete,
          converged,
          iterationCount,
          iterationLimitReached
        ] = await Promise.all([
          read(output.depth),
          read(output.rank),
          read(output.outliers),
          readScalar(output.medianMember),
          read(output.median),
          read(output.centralLower),
          read(output.centralUpper),
          read(output.nonOutlierLower),
          read(output.nonOutlierUpper),
          read(output.validity),
          read(output.topology.componentCounts),
          read(output.topology.holeCounts),
          read(output.topology.validity),
          readScalar(output.status.validCount),
          readScalar(output.status.complete),
          readScalar(output.status.converged),
          readScalar(output.status.iterationCount),
          readScalar(output.status.iterationLimitReached)
        ]);
        return {
          depth,
          rank,
          outliers,
          medianMember,
          median,
          centralLower,
          centralUpper,
          nonOutlierLower,
          nonOutlierUpper,
          validity,
          componentCounts,
          holeCounts,
          topologyValidity,
          validCount,
          complete,
          converged,
          iterationCount,
          iterationLimitReached
        };
      },
      destroy() {
        compiled.destroy();
        parameterBuffer.destroy();
        for (const buffer of buffers.values()) buffer.destroy();
      }
    };
  } catch (error) {
    parameterBuffer.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
    throw error;
  }
}

type GPUResult = Awaited<ReturnType<ReturnType<typeof createTestGraph>['run']>>;
type CPUResult = ReturnType<typeof computeContourBoxplot>;

function expectBoxplot(actual: GPUResult, expected: CPUResult) {
  expect(actual.depth).toHaveLength(expected.depth.length);
  for (const [index, value] of expected.depth.entries()) {
    if (Number.isNaN(value)) {
      expect(actual.depth[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual.depth[index])).toBe(true);
      // The matrix products count exact integers. Division rounds the normalized depth to f32.
      expect(Math.abs(actual.depth[index] - value)).toBeLessThanOrEqual(1e-7);
    }
  }
  for (const field of [
    'rank',
    'outliers',
    'medianMember',
    'median',
    'centralLower',
    'centralUpper',
    'nonOutlierLower',
    'nonOutlierUpper',
    'validity',
    'validCount'
  ] as const) {
    expect(actual[field], field).toEqual(expected[field]);
  }
}

function expectComplete(actual: GPUResult, expected: CPUResult, maximumIterations = 16) {
  expectBoxplot(actual, expected);
  expect(actual.componentCounts).toEqual(expected.componentCounts);
  expect(actual.holeCounts).toEqual(expected.holeCounts);
  const hasDomain = Number(expected.validCount > 0);
  expect(actual.topologyValidity).toEqual(expected.depth.map(() => hasDomain));
  expect(actual.complete).toBe(hasDomain);
  expect(actual.converged).toBe(hasDomain);
  expect(actual.iterationLimitReached).toBe(0);
  if (hasDomain) {
    expect(actual.iterationCount).toBeGreaterThanOrEqual(1);
    expect(actual.iterationCount).toBeLessThanOrEqual(maximumIterations);
  } else {
    expect(actual.iterationCount).toBe(1);
  }
}

it('GPUContourBoxplot recovers nested depth, stable ties and distinct central and outer bands', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = nestedScene();
  const settings = {isovalue: 0};
  const testGraph = createTestGraph(device, scene, settings);
  try {
    const result = await testGraph.run();
    expectComplete(result, computeContourBoxplot(scene, settings));
    expect(result.rank).toEqual([4, 2, 0, 1, 3, 5]);
    expect(result.centralLower[2]).toBe(1);
    expect(result.nonOutlierLower[2]).toBe(0);
    expect(result.centralUpper[4]).toBe(0);
    expect(result.nonOutlierUpper[4]).toBe(1);
    expect(result.nonOutlierUpper[5]).toBe(0);
  } finally {
    testGraph.destroy();
  }
});

it('GPUContourBoxplot keeps all three rows and compares against the exact packed epsilon', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = epsilonBoundaryScene();
  const settings = {isovalue: 0, epsilon: Float32Array.of(0.1)[0]};
  const testGraph = createTestGraph(device, scene, settings, 16, members => {
    const first = members[0];
    const storage = first.storage;
    Object.defineProperty(first, 'storage', {
      get() {
        members.pop();
        return storage;
      }
    });
  });
  try {
    const result = await testGraph.run();
    expectComplete(result, computeContourBoxplot(scene, settings));
    expect(result.depth).toEqual([1, 1, 1]);
    expect(result.outliers).toEqual([0, 0, 0]);
    expect(result.medianMember).toBe(0);
  } finally {
    testGraph.destroy();
  }
});

it('GPUContourBoxplot classifies the unit residual at the binary32 calibration boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = calibrationBoundaryScene();
  const testGraph = createTestGraph(device, scene, {isovalue: 0});
  try {
    const above = await testGraph.run();
    expectComplete(above, computeContourBoxplot(scene, {isovalue: 0}));
    expect(above.median).toEqual([1]);
    expect(above.componentCounts).toEqual([1, 1, 1]);
    const settings = {isovalue: 1};
    testGraph.writeParameters(getGPUContourBoxplotParameterValues(settings));
    const equal = await testGraph.run();
    expectComplete(equal, computeContourBoxplot(scene, settings));
    expect(equal.median).toEqual([0]);
    expect(equal.componentCounts).toEqual([0, 0, 0]);
  } finally {
    testGraph.destroy();
  }
});

it('GPUContourBoxplot compares epsilon strictly and reloads the isovalue and invalid settings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 6,
    height: 1,
    members: [
      {values: Float32Array.of(1, 1, 1, 1, 0, 0)},
      {values: Float32Array.of(1, 1, 1, 0, 1, 0)},
      {values: Float32Array.of(1, 1, 1, 0, 0, 1)}
    ]
  };
  const testGraph = createTestGraph(device, scene, {isovalue: 0});
  try {
    for (const settings of [
      {isovalue: 0, epsilon: 0.25},
      {isovalue: 0, epsilon: 0.5},
      {isovalue: 1, epsilon: 0},
      {isovalue: NaN, epsilon: 0},
      {isovalue: 0, epsilon: 0}
    ]) {
      // Write the raw invalid settings too, to exercise a replay that bypasses the host packer.
      testGraph.writeParameters(Float32Array.of(settings.isovalue, settings.epsilon));
      expectComplete(await testGraph.run(), computeContourBoxplot(scene, settings));
    }
    // The candidate now misses one of four intersection cells and has no outside-union cells.
    scene.members[1].values.set(scene.members[0].values);
    scene.members[2].values.set([1, 1, 1, 0, 0, 0]);
    testGraph.writeMember(1, scene.members[1].values);
    testGraph.writeMember(2, scene.members[2].values);
    for (const epsilon of [0.25, 0.5]) {
      const settings = {isovalue: 0, epsilon};
      testGraph.writeParameters(getGPUContourBoxplotParameterValues(settings));
      expectComplete(await testGraph.run(), computeContourBoxplot(scene, settings));
    }
  } finally {
    testGraph.destroy();
  }
});

it('GPUContourBoxplot compares four-connected components and eight-connected holes on common support', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = topologyScene();
  const settings = {isovalue: 0};
  const testGraph = createTestGraph(device, scene, settings);
  try {
    const baseline = await testGraph.run();
    expectComplete(baseline, computeContourBoxplot(scene, settings));
    expect(baseline.holeCounts).toEqual([1, 0, 0, 1]);

    const validity = scene.members[3].validity!;
    validity[2 + 2 * scene.width] = 0;
    testGraph.writeValidity(3, validity);
    const reopened = await testGraph.run();
    expectComplete(reopened, computeContourBoxplot(scene, settings));
    expect(reopened.holeCounts).toEqual([0, 0, 0, 0]);

    validity.fill(0);
    testGraph.writeValidity(3, validity);
    expectComplete(await testGraph.run(), computeContourBoxplot(scene, settings));
  } finally {
    testGraph.destroy();
  }
});

it('GPUContourBoxplot publishes the depth and partial topology when the round budget is exhausted', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 2,
    height: 2,
    members: Array.from({length: 3}, () => ({values: Float32Array.of(0, 1, 1, 1)}))
  };
  const settings = {isovalue: 0};
  const testGraph = createTestGraph(device, scene, settings, 1);
  try {
    const result = await testGraph.run();
    expectBoxplot(result, computeContourBoxplot(scene, settings));
    expect(result.topologyValidity).toEqual([0, 0, 0]);
    expect(result.iterationCount).toBe(1);
    expect(result.iterationLimitReached).toBe(1);
    expect(result.converged).toBe(0);
    expect(result.complete).toBe(0);
    for (const count of result.componentCounts) expect([1, 2]).toContain(count);
    expect(result.holeCounts).toEqual([0, 0, 0]);
  } finally {
    testGraph.destroy();
  }
});

it('GPUContourBoxplot reports each member certification and the maximum executed rounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 2,
    height: 1,
    members: [
      {values: Float32Array.of(0, 1)},
      {values: Float32Array.of(1, 1)},
      {values: Float32Array.of(1, 0)}
    ]
  };
  const settings = {isovalue: 0};
  const expected = computeContourBoxplot(scene, settings);
  for (const maximumIterations of [1, 2]) {
    const testGraph = createTestGraph(device, scene, settings, maximumIterations);
    try {
      const result = await testGraph.run();
      expectBoxplot(result, expected);
      expect(result.componentCounts).toEqual([1, 1, 1]);
      expect(result.holeCounts).toEqual([0, 0, 0]);
      if (maximumIterations === 1) {
        expect(result.topologyValidity).toEqual([1, 0, 1]);
        expect(result.complete).toBe(0);
        expect(result.converged).toBe(0);
        expect(result.iterationLimitReached).toBe(1);
        expect(result.iterationCount).toBe(1);
      } else {
        expectComplete(result, expected, maximumIterations);
        expect(result.topologyValidity).toEqual([1, 1, 1]);
        expect(result.iterationCount).toBe(2);
      }
    } finally {
      testGraph.destroy();
    }
  }
});
