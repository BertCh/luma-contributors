// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getPointCloudKernelNodes} from '../../src/pointcloud-analysis/operations/pointcloud-kernel-nodes';
import {
  POINT_CLOUD_NORM_COMPARISON_WGSL,
  POINT_CLOUD_NORM_FP64_MODULE
} from '../../src/pointcloud-analysis/operations/pointcloud-norm-comparison-wgsl';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

type Candidate = {point: readonly [number, number, number]; key: number};

function compareWithSuppliedKeys(pairs: readonly (readonly [Candidate, Candidate])[]): number[] {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const points = createTransientView(graph, 'points', 'float32x3', pairs.length * 2);
    const keys = createTransientView(graph, 'keys', 'uint32', pairs.length * 2);
    const result = createTransientView(graph, 'result', 'float32', pairs.length);
    const memory = createCPUGraphMemory();
    const candidates = pairs.flat();
    memory.write(points, Float32Array.from(candidates.flatMap(candidate => candidate.point)));
    memory.write(keys, Uint32Array.from(candidates.map(candidate => candidate.key)));
    executeCommandNodesOnCPU(
      getPointCloudKernelNodes(graph, {
        id: 'norm-key-comparison',
        length: pairs.length,
        inputs: {points, keys},
        outputs: {result},
        modules: [POINT_CLOUD_NORM_FP64_MODULE],
        declarations: POINT_CLOUD_NORM_COMPARISON_WGSL,
        body: `let first = index * 2u;
let second = first + 1u;
let firstKey = bitcast<f32>(readKeys(first));
let secondKey = bitcast<f32>(readKeys(second));
if (pointCloudNormKeysSeparated(firstKey, secondKey)) {
  writeResult(index, select(1.0, -1.0, firstKey < secondKey));
} else {
  writeResult(index, f32(comparePointCloudNorms(readPoints(first), vec3f(0.0), readPoints(second), vec3f(0.0))));
}`
      }),
      memory
    );
    return Array.from(memory.readFloat32(result));
  } finally {
    device.destroy();
  }
}

const NORMAL_SQUARE_ROOT = 2 ** -63;

it('rejects an outside point even if flushing its smaller squares leaves a normal key', () => {
  const point: Candidate = {
    point: [NORMAL_SQUARE_ROOT, 0.75 * NORMAL_SQUARE_ROOT, 0.75 * NORMAL_SQUARE_ROOT],
    key: 0x00800000
  };
  const radius: Candidate = {point: [1.25 * NORMAL_SQUARE_ROOT, 0, 0], key: 0x00c80000};
  expect(compareWithSuppliedKeys([[point, radius]])).toEqual([1]);
});

it('keeps ordering transitive when normal keys omit different subnormal products', () => {
  const first: Candidate = {
    point: [NORMAL_SQUARE_ROOT, 0.75 * NORMAL_SQUARE_ROOT, 0.75 * NORMAL_SQUARE_ROOT],
    key: 0x00800000
  };
  const second: Candidate = {
    point: [NORMAL_SQUARE_ROOT * (1 + 20 * 2 ** -23), 0.75 * NORMAL_SQUARE_ROOT, 0],
    key: 0x00800028
  };
  const third: Candidate = {
    point: [NORMAL_SQUARE_ROOT * (1 + 40 * 2 ** -23), 0, 0],
    key: 0x00800050
  };
  expect(
    compareWithSuppliedKeys([
      [first, second],
      [second, third],
      [first, third]
    ])
  ).toEqual([1, 1, 1]);
});
