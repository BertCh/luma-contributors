// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUPointCloudICP,
  type GPUPointCloudICPProps
} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-icp';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {
  evaluateGeneralizedICP,
  evaluateSquaredMahalanobis,
  makeCovarianceRotationFixture,
  makePose,
  makeTranslationFixture
} from './generalized-icp-oracle';

function makeProps(sourceCount = 6, targetCount = 6) {
  const device = createNullWebGPUDevice();
  const covarianceByteLength = Math.max(sourceCount, targetCount) * 6 * 4;
  // The two count-limit cases only create logical graph views, never physical buffers.
  if (covarianceByteLength > device.limits.maxBufferSize) {
    Object.defineProperty(device.limits, 'maxBufferSize', {value: covarianceByteLength});
  }
  const graph = new GPUCommandGraph(device);
  const props: GPUPointCloudICPProps = {
    metric: 'generalized',
    source: createTransientView(graph, 'source', 'float32x3', sourceCount),
    target: createTransientView(graph, 'target', 'float32x3', targetCount),
    sourceCovariance: createTransientView(graph, 'source-covariance', 'float32', sourceCount * 6),
    targetCovariance: createTransientView(graph, 'target-covariance', 'float32', targetCount * 6),
    maximumDistance: 2,
    maximumIterations: 2,
    output: {
      transform: createTransientView(graph, 'transform', 'float32', 16),
      history: createTransientView(graph, 'history', 'float32x3', 2),
      inlierMask: createTransientView(graph, 'mask', 'uint32', sourceCount),
      status: createTransientView(graph, 'status', 'uint32', 1)
    }
  };
  return {device, graph, props};
}

it('checks graph ownership even for a covariance view the empty-target route never binds', () => {
  const {device, graph, props} = makeProps(6, 0);
  try {
    const otherGraph = new GPUCommandGraph(device);
    const backing = createTransientView(otherGraph, 'foreign-covariance-storage', 'float32', 4);
    const targetCovariance = otherGraph.createDataView(backing.buffer, {
      format: 'float32',
      byteOffset: 16,
      length: 0
    });
    const contributor = new GPUPointCloudICP({...props, targetCovariance});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'gpu-pointcloud-icp views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('checks each generalized covariance port, shape and packing at construction', () => {
  const {device, graph, props} = makeProps();
  try {
    for (const port of ['sourceCovariance', 'targetCovariance'] as const) {
      const wrongType = createTransientView(graph, `${port}-wrong-type`, 'uint32', 36);
      const short = createTransientView(graph, `${port}-short`, 'float32', 35);
      const storage = createTransientView(graph, `${port}-strided-storage`, 'float32', 72);
      const strided = graph.createDataView(storage.buffer, {
        format: 'float32',
        length: 36,
        byteStride: 8
      });
      expect(() => new GPUPointCloudICP({...props, [port]: undefined})).toThrow(
        `gpu-pointcloud-icp ${port} must be a data graph view of float32`
      );
      expect(
        () =>
          new GPUPointCloudICP({
            ...props,
            [port]: wrongType as unknown as GraphDataView<'float32'>
          })
      ).toThrow(`gpu-pointcloud-icp ${port} must have format float32`);
      expect(() => new GPUPointCloudICP({...props, [port]: short})).toThrow(
        `gpu-pointcloud-icp ${port} must have 36 rows`
      );
      expect(() => new GPUPointCloudICP({...props, [port]: strided})).toThrow(
        new RegExp(`gpu-pointcloud-icp ${port}.*packed`)
      );
      const alias = graph.createDataView(props[port]!.buffer, {format: 'float32', length: 16});
      expect(
        () => new GPUPointCloudICP({...props, output: {...props.output, transform: alias}})
      ).toThrow(new RegExp(`gpu-pointcloud-icp .*transform.*${port}`));
    }
  } finally {
    device.destroy();
  }
});

it('refuses covariance inputs on legacy metrics and unsupported initializers/objectives', () => {
  const {device, props} = makeProps();
  try {
    expect(() => new GPUPointCloudICP({...props, metric: 'point-to-point'})).toThrow(
      "gpu-pointcloud-icp sourceCovariance and targetCovariance require metric 'generalized'"
    );
    expect(() => new GPUPointCloudICP({...props, globalAlignment: true})).toThrow(
      "gpu-pointcloud-icp globalAlignment must be false or omitted for metric 'generalized'"
    );
    expect(() => new GPUPointCloudICP({...props, overlapRatio: 0.8})).toThrow(
      "gpu-pointcloud-icp overlapRatio requires metric 'point-to-point'"
    );
  } finally {
    device.destroy();
  }
});

it.each([
  ['source', 16_777_217, 1, 16_777_216],
  ['target', 1, 715_827_873, 715_827_872]
] as const)('validates the generalized %s count limit with logical views', (cloud, source, target, limit) => {
  const {device, props} = makeProps(source, target);
  try {
    expect(() => new GPUPointCloudICP(props)).toThrow(
      `gpu-pointcloud-icp ${cloud}.length for generalized ICP must be at most ${limit}`
    );
  } finally {
    device.destroy();
  }
});

it('gates every data-dependent round and keeps the pair fit within eight storage bindings', () => {
  const {device, graph, props} = makeProps(257, 6);
  try {
    const parameters = createTransientView(graph, 'parameters', 'float32', 22);
    recordWGSLKernelNodes(graph);
    const contributor = new GPUPointCloudICP({
      ...props,
      parameters,
      targetGrid: {origin: [-4, -4, -4], cellSize: 2, dimensions: [4, 4, 4]}
    });
    props.metric = 'point-to-point';
    props.sourceCovariance = undefined;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernel = (id: string) => getWGSLKernelNodeRecord(graph, `gpu-pointcloud-icp-${id}`)!;
    const validation = kernel('check-source-covariance');
    expect(validation.indirect).toBe(false);
    expect(validation.source).toContain('atomicStore');
    expect(validation.invocationCount).toBe(257);
    expect(kernel('check-target-covariance').invocationCount).toBe(6);
    const match = kernel('generalized-match-0');
    expect(match.source).toContain('readSortedIndices(slot)');
    expect(match.bindings.length).toBeLessThanOrEqual(8);
    const pair = kernel('generalized-pair-0');
    expect(pair.source).toContain('rotation * sourceMatrix * transpose(rotation)');
    const rangeCheck = pair.source.indexOf('any(abs(residual) > vec3f(0x1p+63f))');
    expect(rangeCheck).toBeGreaterThanOrEqual(0);
    expect(rangeCheck).toBeLessThan(pair.source.indexOf('dot(residual, residual)'));
    expect(pair.bindings).toHaveLength(8);
    expect(pair.bindings.find(binding => binding.name === 'sourceCovariance')?.view.length).toBe(
      257 * 6
    );
    expect(pair.indirect).toBe(true);
    expect(kernel('generalized-pair-final').indirect).toBe(false);
    const solve = kernel('generalized-solve-0');
    expect(solve.source).toContain('fn getNaN() -> f32');
    expect(solve.source).toContain('select(getNaN(), residual');
    expect(solve.source).not.toMatch(/bitcast<f32>\(0x7fc00000u\)/);
    expect(kernel('generalized-moments-0').invocationCount).toBe(2);
    expect(kernel('generalized-merge-0-1').invocationCount).toBe(1);
    for (const phase of ['match-0', 'pair-0', 'moments-0', 'merge-0-1', 'solve-0']) {
      const node = nodes.find(work => work.id === `gpu-pointcloud-icp-generalized-${phase}`);
      expect(node).toMatchObject({type: 'compute', condition: {source: 'gpu', mode: 'indirect'}});
    }
    for (const phase of ['pair-final', 'freeze-history']) {
      const node = nodes.find(work => work.id === `gpu-pointcloud-icp-generalized-${phase}`);
      expect(node).toMatchObject({type: 'compute'});
      if (node?.type === 'compute') expect(node.condition).toBeUndefined();
    }
  } finally {
    device.destroy();
  }
});

it('the finite-difference covariance derivative is nonzero at the pose-only stationary point', () => {
  const values = makeCovarianceRotationFixture();
  const angle = 1e-5;
  const plus = evaluateGeneralizedICP(values, makePose(angle));
  const minus = evaluateGeneralizedICP(values, makePose(-angle));
  // C'_xx = -2 and u_x = ±1/4 on the two residual-bearing rows. Their position
  // derivatives are orthogonal to u and each contributes -u_x² C'_xx = 1/8.
  expect((plus.objective - minus.objective) / (2 * angle)).toBeCloseTo(0.25, 7);
  expect(minus.objective).toBeLessThan(evaluateGeneralizedICP(values, makePose()).objective);
});

it('preflights the whitened-pair storage independently of input covariance size', () => {
  const {device, graph, props} = makeProps(30, 6);
  try {
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 1024});
    const contributor = new GPUPointCloudICP(props);
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^gpu-pointcloud-icp generalized ICP whitened pairs .*1024/
    );
  } finally {
    device.destroy();
  }
});

it('the CPU objective rotates the source covariance and retains signed cross terms', () => {
  // At +90 degrees source diag(1,4,2) becomes diag(4,1,2).
  // Adding the target gives [[5,-1,0],[-1,3,0],[0,0,3]]. With d = (1,2,0)
  // the numerator is 3 + 4 + 20 and the determinant of the XY block is 14.
  expect(
    evaluateSquaredMahalanobis(
      [1, 2, 0],
      [1, 0, 0, 4, 0, 2],
      [1, -1, 0, 2, 0, 1],
      makePose(Math.PI / 2)
    )
  ).toBeCloseTo(27 / 14, 12);
});

it('the CPU objective distinguishes the inverse-covariance optimum from the ordinary mean', () => {
  const values = makeTranslationFixture(true);
  const result = evaluateGeneralizedICP(values, makePose(0, [2 / 35, 0, 0]));
  expect(result.mask).toEqual([1, 1, 1, 1, 1, 1]);
  // Four residuals are (0.1 - 2/35); two are (-0.8 - 2/35) with precision 1/10.
  expect(result.objective).toBeCloseTo(
    4 * (0.1 - 2 / 35) ** 2 + (2 / 10) * (-0.8 - 2 / 35) ** 2,
    12
  );
  expect(result.objective).toBeLessThan(
    evaluateGeneralizedICP(values, makePose(0, [-0.2, 0, 0])).objective
  );
});
