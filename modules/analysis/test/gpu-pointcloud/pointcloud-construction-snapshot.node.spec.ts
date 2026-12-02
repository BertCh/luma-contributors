// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getGPUPointCloudICPParameterValues,
  GPUPointCloudChange,
  GPUPointCloudICP,
  GPUPointCloudNormalScale,
  GPUPointCloudSMRF
} from '@luma-contributors/analysis/pointcloud-analysis';
import {expect, it} from 'vitest';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../utils/gpu-contributor-test-utils';

function withGraph<Result>(run: (graph: GPUCommandGraph) => Result): Result {
  const device = createNullWebGPUDevice();
  try {
    return run(new GPUCommandGraph(device));
  } finally {
    device.destroy();
  }
}

function makeSearchGrid() {
  const origin: [number, number, number] = [-3, -3, -3];
  const dimensions: [number, number, number] = [6, 6, 6];
  let originReads = 0;
  const grid = {
    get origin() {
      originReads++;
      return origin;
    },
    dimensions,
    cellSize: 1
  };
  const mutate = () => {
    origin[0] = 100;
    dimensions[0] = 100;
    grid.cellSize = 100;
  };
  return {grid, mutate, getOriginReads: () => originReads};
}

function makeICPProps(graph: GPUCommandGraph) {
  return {
    source: createTransientView(graph, 'source', 'float32x3', 4),
    target: createTransientView(graph, 'target', 'float32x3', 4),
    maximumDistance: 1,
    maximumIterations: 1,
    output: {
      transform: createTransientView(graph, 'transform', 'float32', 16),
      history: createTransientView(graph, 'history', 'float32x3', 1),
      inlierMask: createTransientView(graph, 'inliers', 'uint32', 4),
      status: createTransientView(graph, 'status', 'uint32', 1)
    }
  };
}

it('rejects missing translation entries in an otherwise rigid matrix in both ICP entry points', () => {
  withGraph(graph => {
    const initialTransform = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    for (const index of [12, 13, 14]) delete initialTransform[index];
    const props = {...makeICPProps(graph), initialTransform};
    const error = /^gpu-pointcloud-icp initialTransform must hold 16 finite float32 numbers/;
    expect(() => new GPUPointCloudICP(props)).toThrow(error);
    expect(() => getGPUPointCloudICPParameterValues(props)).toThrow(error);
  });
});

it.each([
  false,
  true
])('ICP snapshots the initial matrix and grid with local origin=%s', useOrigin => {
  const lower = (mutate: boolean) =>
    withGraph(graph => {
      const {grid, mutate: mutateGrid, getOriginReads} = makeSearchGrid();
      const origin: [number, number, number] = [2, 3, 4];
      const initialTransform = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1];
      const expectedAbsolute = [...initialTransform];
      const props = {
        ...makeICPProps(graph),
        targetGrid: grid,
        origin: useOrigin ? origin : undefined,
        initialTransform
      };
      const history = props.output.history;
      const contributor = new GPUPointCloudICP(props);
      const localTransform = useOrigin
        ? [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 5, 7, 1]
        : expectedAbsolute;
      if (mutate) {
        initialTransform[0] = 2;
        origin[0] = 100;
        mutateGrid();
        props.maximumDistance = 5;
        props.output.history = createTransientView(graph, 'replacement-history', 'float32x3', 1);
      }
      expect(contributor.props.source).toBe(props.source);
      expect(contributor.props.output.history).toBe(history);
      expect(contributor.getAbsoluteTransform(localTransform)).toEqual(expectedAbsolute);
      const sources = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
      expect(getOriginReads()).toBe(1);
      return sources;
    });
  expect(lower(true)).toEqual(lower(false));
});

it('normal-scale snapshots radii and the grid while retaining borrowed parameters', () => {
  const lower = (mutate: boolean) =>
    withGraph(graph => {
      const {grid, mutate: mutateGrid, getOriginReads} = makeSearchGrid();
      const positions = createTransientView(graph, 'positions', 'float32x3', 4);
      const parameters = createTransientView(graph, 'parameters', 'float32', 5);
      const radii = [1, 2];
      const output = {
        normals: createTransientView(graph, 'normals', 'float32x3', 4),
        normalScales: createTransientView(graph, 'normal-scales', 'float32', 4),
        normalVariances: createTransientView(graph, 'normal-variances', 'float32', 4),
        status: createTransientView(graph, 'status', 'uint32', 4)
      };
      const contributor = new GPUPointCloudNormalScale({
        positions,
        parameters,
        radii,
        grid,
        capacity: 3,
        output
      });
      if (mutate) {
        radii.length = 0;
        mutateGrid();
      }
      expect(contributor.props.parameters).toBe(parameters);
      const sources = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
      expect(getOriginReads()).toBe(1);
      return sources;
    });
  expect(lower(true)).toEqual(lower(false));
});

it('change snapshots grid and covariance settings while retaining the alignment view', () => {
  const lower = (mutate: boolean) =>
    withGraph(graph => {
      const {grid, mutate: mutateGrid, getOriginReads} = makeSearchGrid();
      const transform = createTransientView(graph, 'transform', 'float32', 16);
      const alignment = {transform};
      const samplingCovariance = {
        referenceVariance: 1,
        comparisonVariance: 0.25,
        correlationLength: 1
      };
      const registrationCovariance: [number, number, number, number, number, number] = [
        1, 0, 0, 1, 0, 1
      ];
      const contributor = new GPUPointCloudChange({
        reference: createTransientView(graph, 'reference', 'float32x3', 3),
        comparison: createTransientView(graph, 'comparison', 'float32x3', 3),
        cores: createTransientView(graph, 'cores', 'float32x3', 1),
        normals: createTransientView(graph, 'normals', 'float32x3', 1),
        radius: 1,
        halfDepth: 2,
        alignment,
        samplingCovariance,
        registrationCovariance,
        grid,
        output: {
          changes: createTransientView(graph, 'changes', 'float32x3', 1),
          roughness: createTransientView(graph, 'roughness', 'float32x3', 1),
          counts: createTransientView(graph, 'counts', 'uint32', 2),
          status: createTransientView(graph, 'status', 'uint32', 1)
        }
      });
      if (mutate) {
        mutateGrid();
        alignment.transform = createTransientView(graph, 'replacement-transform', 'float32', 16);
        samplingCovariance.correlationLength = Infinity;
        samplingCovariance.referenceVariance = 100;
        registrationCovariance[5] = 100;
      }
      expect(contributor.props.alignment).toEqual({transform});
      expect(
        contributor.props.alignment !== 'already-aligned' && contributor.props.alignment.transform
      ).toBe(transform);
      const sources = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
      expect(getOriginReads()).toBe(1);
      return sources;
    });
  expect(lower(true)).toEqual(lower(false));
});

it('SMRF snapshots the raster grid before validating and lowering', () => {
  const lower = (mutate: boolean) =>
    withGraph(graph => {
      const origin: [number, number] = [-1, -1];
      let originReads = 0;
      const grid = {
        get origin() {
          originReads++;
          return origin;
        },
        width: 3,
        height: 3,
        cellSize: 1,
        rowDirection: 'south' as 'north' | 'south'
      };
      const status = createTransientView(graph, 'status', 'uint32', 4);
      let currentStatus = status;
      let statusReads = 0;
      const output = {
        groundSurface: createTransientView(graph, 'ground-surface', 'float32', 9),
        groundMask: createTransientView(graph, 'ground-mask', 'uint32', 4),
        outputClassifications: createTransientView(graph, 'output-classifications', 'uint32', 4),
        get status() {
          statusReads++;
          return currentStatus;
        }
      };
      const contributor = new GPUPointCloudSMRF({
        positions: createTransientView(graph, 'positions', 'float32x3', 4),
        classifications: createTransientView(graph, 'classifications', 'uint32', 4),
        grid,
        window: 1,
        output
      });
      if (mutate) {
        origin[0] = 100;
        grid.rowDirection = 'north';
        grid.width = 100;
        grid.cellSize = 100;
        currentStatus = createTransientView(graph, 'replacement-status', 'uint32', 4);
      }
      expect(contributor.props.output.status).toBe(status);
      const sources = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
      expect(originReads).toBe(1);
      expect(statusReads).toBe(1);
      return sources;
    });
  expect(lower(true)).toEqual(lower(false));
});
