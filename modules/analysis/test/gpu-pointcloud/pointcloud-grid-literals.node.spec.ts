// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {
  GPUPointCloudSurfaces,
  getGPUPointCloudGridParameterValues
} from '@luma-contributors/analysis/pointcloud-analysis';
import {createPointCloudGridIndex} from '../../src/pointcloud-analysis/operations/pointcloud-grid-index';
import {GPUPointCloudICP} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-icp';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {useCPUExecutorTestHooks} from '../gpu-spatial-analysis/segment-intersection/cpu-executor-test-hooks';

useCPUExecutorTestHooks();

it.each([2, 3])('packs the same %s origin coordinates that it validates', length => {
  const origin: [number, number] | [number, number, number] = length === 2 ? [0, 2] : [0, 2, 3];
  let originReads = 0;
  let coordinateReads = 0;
  Object.defineProperty(origin, 0, {get: () => (coordinateReads++ === 0 ? 0 : NaN)});
  const settings = {
    get origin() {
      originReads++;
      return origin;
    },
    cellSize: 0.5
  };
  expect(getGPUPointCloudGridParameterValues(settings)).toEqual(
    Float32Array.of(0, 2, length === 2 ? 0 : 3, 0.5)
  );
  expect([originReads, coordinateReads]).toEqual([1, 1]);
});

it('packs the same cell size that it validates', () => {
  let reads = 0;
  expect(
    getGPUPointCloudGridParameterValues({
      origin: [0, 0],
      get cellSize() {
        return reads++ === 0 ? 0.5 : NaN;
      }
    })
  ).toEqual(Float32Array.of(0, 0, 0, 0.5));
  expect(reads).toBe(1);
});

it('S4: large finite float32 grid coordinates generate float literals in keys and ICP search windows', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const raster of [false, true]) {
      const graph = new GPUCommandGraph(device);
      const positions = createTransientView(graph, 'positions', 'float32x3', 3);
      const grid = {origin: [1e19, -1e19, 0] as const, dimensions: [2, 2, 2] as const, cellSize: 1};
      const {nodes} = createPointCloudGridIndex(graph, 'literal-grid', positions, grid, raster);
      const keys = getGPUCommandNodeKernelSources(nodes).find(
        kernel => kernel.id === 'literal-grid-keys'
      )!;
      expect(keys.source).toContain(
        raster
          ? 'vec2f(9999999980506448000.0,-9999999980506448000.0)'
          : 'vec3f(9999999980506448000.0,-9999999980506448000.0,0.0)'
      );
    }
    const graph = new GPUCommandGraph(device);
    const view = <Format extends 'float32' | 'float32x3' | 'uint32'>(
      id: string,
      format: Format,
      length: number
    ) => createTransientView(graph, id, format, length);
    const contributor = new GPUPointCloudICP({
      source: view('source', 'float32x3', 3),
      target: view('target', 'float32x3', 3),
      maximumDistance: 1,
      maximumIterations: 1,
      targetGrid: {origin: [1e19, -1e19, 0], dimensions: [2, 2, 2], cellSize: 1},
      output: {
        transform: view('transform', 'float32', 16),
        history: view('history', 'float32x3', 1),
        inlierMask: view('mask', 'uint32', 3),
        status: view('status', 'uint32', 1)
      }
    });
    const matches = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph)).filter(
      kernel => kernel.id.includes('-match-')
    );
    expect(matches).toHaveLength(2);
    for (const kernel of matches)
      expect(kernel.source).toContain(
        'getPointCloudGridWindowCoordinate(position,vec3f(9999999980506448000.0,-9999999980506448000.0,0.0),1.0,'
      );
  } finally {
    device.destroy();
  }
});

it('rejects malformed ICP search grid tuples at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      source: createTransientView(graph, 'source', 'float32x3', 3),
      target: createTransientView(graph, 'target', 'float32x3', 3),
      maximumDistance: 1,
      maximumIterations: 1,
      output: {
        transform: createTransientView(graph, 'transform', 'float32', 16),
        history: createTransientView(graph, 'history', 'float32x3', 1),
        inlierMask: createTransientView(graph, 'mask', 'uint32', 3),
        status: createTransientView(graph, 'status', 'uint32', 1)
      }
    };
    for (const [field, malformed] of [
      ['dimensions', [8, 8]],
      ['origin', [0, 0]],
      ['dimensions', [8, , 8]],
      ['origin', [0, , 0]],
      ['dimensions', [8, 8, 8, 8]],
      ['origin', [0, 0, 0, 0]]
    ] as const) {
      const targetGrid = {
        origin: [0, 0, 0],
        dimensions: [8, 8, 8],
        cellSize: 1,
        [field]: malformed
      };
      expect(
        () =>
          new GPUPointCloudICP({...props, targetGrid} as unknown as ConstructorParameters<
            typeof GPUPointCloudICP
          >[0])
      ).toThrow(`gpu-pointcloud-icp targetGrid.${field} must hold exactly three populated entries`);
    }
    expect(() =>
      getGPUPointCloudGridParameterValues({origin: [0, , 0], cellSize: 1} as unknown as Parameters<
        typeof getGPUPointCloudGridParameterValues
      >[0])
    ).toThrow('gpu-pointcloud-grid origin must hold two or three populated coordinates');
    expect(getGPUPointCloudGridParameterValues({origin: [0, 1], cellSize: 1})).toEqual(
      new Float32Array([0, 1, 0, 1])
    );
  } finally {
    device.destroy();
  }
});

it('rasterizes the signed finite elevation endpoints and excludes infinities and NaN', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    const endpointWords = [0x7f7fffff, 0x7f7ffffe, 0xff7fffff, 0xff7ffffe];
    const nonfiniteWords = [0x7f800000, 0xff800000, 0x7fc00000];
    const specialWords = [...endpointWords, ...nonfiniteWords];
    const ordinaryElevations = Array.from({length: 16}, (_, index) => {
      const lower = Math.fround((index - 8) * 1.2345 * 2 ** (4 * index - 32));
      return [lower, Math.fround(lower + 2 ** (4 * index - 33))];
    });
    const width = specialWords.length + ordinaryElevations.length;
    const positionRows = specialWords.map((word, index) => [
      index + 0.5,
      0.5,
      new Float32Array(new Uint32Array([word]).buffer)[0]
    ]);
    const classifications = specialWords.map(() => 2);
    for (const [index, [ground, upper]] of ordinaryElevations.entries()) {
      const x = specialWords.length + index + 0.5;
      positionRows.push([x, 0.5, ground], [x, 0.5, upper]);
      classifications.push(2, 1);
    }
    const positions = createTransientView(graph, 'positions', 'float32x3', positionRows.length);
    const classes = createTransientView(graph, 'classes', 'uint32', positionRows.length);
    const output = {
      terrain: createTransientView(graph, 'terrain', 'float32', width),
      surface: createTransientView(graph, 'surface', 'float32', width),
      canopy: createTransientView(graph, 'canopy', 'float32', width),
      coverage: createTransientView(graph, 'coverage', 'uint32', width)
    };
    memory.write(positions, new Float32Array(positionRows.flat()));
    memory.write(classes, new Uint32Array(classifications));
    executeCommandNodesOnCPU(
      new GPUPointCloudSurfaces({
        positions,
        classifications: classes,
        grid: {origin: [0, 0], cellSize: 1, width, height: 1},
        output
      }).getCommandNodes(graph),
      memory
    );
    const excluded = nonfiniteWords.map(() => 0);
    const toWords = (values: number[]) => [...new Uint32Array(new Float32Array(values).buffer)];
    const oldLimit = Math.fround(3.402823e38);
    const oldTerrain = ordinaryElevations.map(([ground]) => Math.min(oldLimit, ground));
    const oldSurface = ordinaryElevations.map(([ground, upper]) =>
      Math.max(-oldLimit, ground, upper)
    );
    const oldCanopy = oldSurface.map((surface, index) => surface - oldTerrain[index]);
    expect([...memory.readUint32(output.terrain)]).toEqual([
      ...endpointWords,
      ...excluded,
      ...toWords(oldTerrain)
    ]);
    expect([...memory.readUint32(output.surface)]).toEqual([
      ...endpointWords,
      ...excluded,
      ...toWords(oldSurface)
    ]);
    expect([...memory.readUint32(output.canopy)]).toEqual([
      ...specialWords.map(() => 0),
      ...toWords(oldCanopy)
    ]);
    expect([...memory.readUint32(output.coverage)]).toEqual([
      ...endpointWords.map(() => 3),
      ...excluded,
      ...ordinaryElevations.map(() => 3)
    ]);
  } finally {
    device.destroy();
  }
});
