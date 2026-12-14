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
import {getPointCloudICPCoarseNodes} from '../../src/pointcloud-analysis/operations/pointcloud-icp-coarse';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {
  type CloudPoint,
  findOracleFourPointPose,
  getFourPointFixtureTarget,
  getOracleTrimmedPairs,
  GLOBAL_POSE,
  GLOBAL_SOURCE,
  IDENTITY_POSE,
  TRIM_CHECKPOINT_SOURCE,
  TRIMMED_POSE,
  TRIMMED_SOURCE,
  TRIMMED_TARGET
} from './pointcloud-icp-overlap-oracle';

function makeProps(sourceCount = 6, targetCount = 6) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const approximation = createTransientView(graph, 'approximation', 'uint32', 1);
  const props: GPUPointCloudICPProps = {
    source: createTransientView(graph, 'source', 'float32x3', sourceCount),
    target: createTransientView(graph, 'target', 'float32x3', targetCount),
    maximumDistance: 6,
    maximumIterations: 2,
    output: {
      transform: createTransientView(graph, 'transform', 'float32', 16),
      history: createTransientView(graph, 'history', 'float32x3', 2),
      inlierMask: createTransientView(graph, 'mask', 'uint32', sourceCount),
      status: createTransientView(graph, 'status', 'uint32', 1)
    }
  };
  return {device, graph, props, approximation};
}

it('rejects unsupported overlap ratios and objectives at construction', () => {
  const {device, props} = makeProps();
  try {
    for (const overlapRatio of [0, -0.25, 1.001, NaN, Infinity]) {
      expect(() => new GPUPointCloudICP({...props, overlapRatio})).toThrow(
        'gpu-pointcloud-icp overlapRatio must be in (0, 1]'
      );
    }
    expect(
      () => new GPUPointCloudICP({...props, metric: 'point-to-plane', overlapRatio: 0.5})
    ).toThrow("gpu-pointcloud-icp overlapRatio requires metric 'point-to-point'");
    expect(
      () => new GPUPointCloudICP({...props, robust: {method: 'huber', scale: 2}, overlapRatio: 0.5})
    ).toThrow('gpu-pointcloud-icp overlapRatio requires robust to be omitted');
  } finally {
    device.destroy();
  }
});

it('refuses a trimmed source above the exact float32 history count limit', () => {
  // Only logical views are declared here. No GPU storage is created or bound.
  const {device, props} = makeProps(16_777_217, 1);
  try {
    expect(() => new GPUPointCloudICP({...props, overlapRatio: 0.5})).toThrow(
      'gpu-pointcloud-icp source.length for overlapRatio must be at most 16777216'
    );
  } finally {
    device.destroy();
  }
});

it('requires a writable one-row uint32 approximation status for global alignment', () => {
  const {device, graph, props, approximation} = makeProps();
  const withAlignment = (view: GraphDataView<'uint32'>) => ({
    ...props,
    globalAlignment: true,
    output: {...props.output, globalAlignment: {status: {approximation: view}}}
  });
  try {
    expect(
      () => new GPUPointCloudICP({...props, globalAlignment: 1 as unknown as boolean})
    ).toThrow('gpu-pointcloud-icp globalAlignment must be a boolean');
    expect(() => new GPUPointCloudICP({...props, globalAlignment: true})).toThrow(
      'gpu-pointcloud-icp output.globalAlignment.status.approximation must be a data graph view of uint32'
    );
    const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 1);
    expect(
      () => new GPUPointCloudICP(withAlignment(wrongFormat as unknown as GraphDataView<'uint32'>))
    ).toThrow(/^gpu-pointcloud-icp output\.globalAlignment\.status\.approximation.*uint32/);
    const wrongLength = createTransientView(graph, 'wrong-length', 'uint32', 2);
    expect(() => new GPUPointCloudICP(withAlignment(wrongLength))).toThrow(
      'gpu-pointcloud-icp output.globalAlignment.status.approximation must have 1 rows'
    );
    expect(() => new GPUPointCloudICP(withAlignment(props.output.status))).toThrow(
      /^gpu-pointcloud-icp .*status.*approximation/
    );
    const unsupported = {
      ...props.output,
      globalAlignment: {status: {approximation, complete: props.output.status}}
    };
    expect(
      () => new GPUPointCloudICP({...props, globalAlignment: true, output: unsupported})
    ).toThrow('gpu-pointcloud-icp output.globalAlignment.status.complete has no writer');
  } finally {
    device.destroy();
  }
});

it('rejects malformed global containers and reads a missing status getter once', () => {
  const {device, props, approximation} = makeProps();
  type AlignmentOutput = NonNullable<GPUPointCloudICPProps['output']['globalAlignment']>;
  const withAlignment = (globalAlignment: unknown) => ({
    ...props,
    globalAlignment: true,
    output: {...props.output, globalAlignment: globalAlignment as AlignmentOutput}
  });
  try {
    expect(() => new GPUPointCloudICP(withAlignment(true))).toThrow(
      'gpu-pointcloud-icp output.globalAlignment must be a status container object'
    );
    expect(() => new GPUPointCloudICP(withAlignment({status: true}))).toThrow(
      'gpu-pointcloud-icp output.globalAlignment.status must be a status object'
    );
    let statusReads = 0;
    const input = withAlignment({
      get status() {
        statusReads++;
        return statusReads === 1 ? undefined : {approximation};
      }
    });
    expect(() => new GPUPointCloudICP(input)).toThrow(
      'gpu-pointcloud-icp output.globalAlignment.status.approximation must be a data graph view of uint32'
    );
    expect(statusReads).toBe(1);
  } finally {
    device.destroy();
  }
});

it('the oracle trims by squared error before fitting and preserves equal-key row order', () => {
  expect(getOracleTrimmedPairs(TRIMMED_SOURCE, TRIMMED_TARGET, IDENTITY_POSE, 6, 0.49)).toEqual({
    mask: [1, 0, 1, 0, 1, 0],
    count: 3,
    requiredCount: 3,
    residual: 1
  });
  expect(getOracleTrimmedPairs(TRIMMED_SOURCE, TRIMMED_TARGET, IDENTITY_POSE, 6, 1).count).toBe(6);
  expect(
    getOracleTrimmedPairs(TRIMMED_SOURCE, TRIMMED_TARGET, TRIMMED_POSE, 6, 0.49).residual
  ).toBe(0);
  expect(
    getOracleTrimmedPairs(GLOBAL_SOURCE, GLOBAL_SOURCE, IDENTITY_POSE, 0.1, 0.75).mask
  ).toEqual([1, 1, 1, 0]);
  expect(
    getOracleTrimmedPairs(TRIMMED_SOURCE, TRIMMED_TARGET.slice(1, 3), IDENTITY_POSE, 6, 0.49)
  ).toMatchObject({count: 2, requiredCount: 3, mask: [1, 0, 1, 0, 0, 0]});
});

it('keeps cutoff geometry in high precision and ranks a rounded residual tie by row', () => {
  const points = GLOBAL_SOURCE.slice(0, 3);
  const target: CloudPoint[] = [
    [1, 2 ** -13, 0],
    [5, 0, 0],
    [0, 6, 0]
  ];
  expect(getOracleTrimmedPairs(points, target, IDENTITY_POSE, 1, 1).mask).toEqual([0, 1, 1]);
  expect(getOracleTrimmedPairs(points, target, IDENTITY_POSE, 2, 0.6).mask).toEqual([1, 0, 1]);
});

it('the trim checkpoint fixtures distinguish rejected and accepted pose updates', () => {
  const points = TRIM_CHECKPOINT_SOURCE;
  const rollbackTarget: CloudPoint[] = points
    .slice(0, 4)
    .map(([first, second], row) => [first, second, row === 3 ? -1 : 0.75]);
  const rejectedPose = IDENTITY_POSE.map((value, index) => (index === 14 ? 0.3125 : value));
  expect(
    getOracleTrimmedPairs(points.slice(0, 4), rollbackTarget, IDENTITY_POSE, 1, 1).mask
  ).toEqual([1, 1, 1, 1]);
  expect(
    getOracleTrimmedPairs(points.slice(0, 4), rollbackTarget, rejectedPose, 1, 1).mask
  ).toEqual([1, 1, 1, 0]);
  const changedPrefix: CloudPoint[] = points.map(([first, second], row) => [
    first,
    second,
    row < 3 ? 0.75 : row === 3 ? -0.25 : 0.875
  ]);
  const acceptedPose = IDENTITY_POSE.map((value, index) => (index === 14 ? 0.5 : value));
  expect(getOracleTrimmedPairs(points, changedPrefix, IDENTITY_POSE, 1, 0.8).mask).toEqual([
    1, 1, 1, 1, 0
  ]);
  expect(getOracleTrimmedPairs(points, changedPrefix, acceptedPose, 1, 0.8).mask).toEqual([
    1, 1, 1, 0, 1
  ]);
});

it('the four-point fixture identifies the pose that neither identity nor centroid alignment can seed', () => {
  const target = getFourPointFixtureTarget();
  const solved = findOracleFourPointPose(GLOBAL_SOURCE, target);
  expect(solved?.map(value => value + 0)).toEqual(GLOBAL_POSE);
  expect(getOracleTrimmedPairs(GLOBAL_SOURCE, target, IDENTITY_POSE, 0.25, 1).count).toBe(0);
  const farthestFromSourceCenter = Math.max(
    ...GLOBAL_SOURCE.map(([first, second, third]) =>
      Math.hypot(first - 1.25, second - 2, third - 0.75)
    )
  );
  const closestToTargetCenter = Math.min(
    ...target.map(([first, second, third]) => Math.hypot(first - 44.4, second + 0.6, third - 2))
  );
  expect(closestToTargetCenter).toBeGreaterThan(farthestFromSourceCenter + 0.25);
  const mirrored: CloudPoint[] = target.map(([first, second, third]) => [-first, second, third]);
  expect(findOracleFourPointPose(GLOBAL_SOURCE, mirrored)).toBeUndefined();
});

it('writes finite padding and replaces stale row IDs when the grid sample shrinks', () => {
  const {device, graph, props} = makeProps(3, 4);
  try {
    recordWGSLKernelNodes(graph);
    const sortedIndices = createTransientView(graph, 'sorted-indices', 'uint32', 4);
    const offsets = createTransientView(graph, 'offsets', 'uint32', 2);
    const nodes = getPointCloudICPCoarseNodes(graph, {
      id: 'indexed-coarse-fixture',
      source: props.source,
      targetPositions: props.target,
      initialState: createTransientView(graph, 'initial-state', 'float32', 17),
      state: createTransientView(graph, 'state', 'float32', 17),
      maximumDistance: '1.0',
      maximumDistanceSquared: '1.0',
      weightExpression: '1.0',
      targetIndex: {sortedIndices, offsets}
    });
    const sample = getWGSLKernelNodeRecord(graph, 'indexed-coarse-fixture-sample')!;
    const sampleNode = nodes.find(node => node.id === sample.id)!;
    const rows = sample.bindings.find(binding => binding.name === 'targetSampleRows')!.view;
    const positions = sample.bindings.find(binding => binding.name === 'targetSamples')!.view;
    const memory = createCPUGraphMemory();
    memory.write(props.target, Float32Array.of(0, 0, 0, 4, 5, 6, 7, 8, 9, 1, 2, 3));
    memory.write(sortedIndices, Uint32Array.of(3, 0, 1, 2));
    memory.write(offsets, Uint32Array.of(0, 2));
    executeCommandNodesOnCPU([sampleNode], memory);
    expect(memory.readUint32(rows)).toEqual(Uint32Array.of(3, 0, 0xffffffff, 0xffffffff));
    expect(memory.readFloat32(positions)).toEqual(
      Float32Array.of(1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    );

    memory.write(offsets, Uint32Array.of(0, 0));
    executeCommandNodesOnCPU([sampleNode], memory);
    expect(memory.readUint32(rows)).toEqual(new Uint32Array(4).fill(0xffffffff));
    expect(memory.readFloat32(positions)).toEqual(new Float32Array(12));
  } finally {
    device.destroy();
  }
});

it('declares bounded coarse dispatches, stable sort and the snapshotted trim prefix', () => {
  const {device, graph, props, approximation} = makeProps(513, 16);
  try {
    recordWGSLKernelNodes(graph);
    const alignment = {status: {approximation}};
    const options = {
      ...props,
      overlapRatio: 0.75,
      globalAlignment: true,
      output: {...props.output, globalAlignment: alignment}
    };
    const contributor = new GPUPointCloudICP(options);
    options.overlapRatio = 0.1;
    alignment.status.approximation = props.output.status;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const gated = nodes.filter(
      node =>
        node.type === 'compute' &&
        /-(match-|moments-|merge-|trim-(0|1|2|rollback)-radix-)/.test(node.id)
    );
    expect(gated.some(node => node.id.includes('-trim-0-radix-'))).toBe(true);
    expect(gated.some(node => node.id.includes('-trim-2-radix-'))).toBe(true);
    expect(gated.some(node => node.id.includes('-trim-rollback-radix-'))).toBe(true);
    expect(gated.every(node => node.condition?.source === 'gpu')).toBe(true);
    const publish = getWGSLKernelNodeRecord(graph, 'gpu-pointcloud-icp-publish');
    expect(publish?.bindings.find(binding => binding.name === 'approximation')?.view).toBe(
      approximation
    );
    const coarse = getWGSLKernelNodeRecord(graph, 'gpu-pointcloud-icp-coarse-score');
    expect(coarse?.invocationCount).toBe(5 + 4 * 16 ** 4);
    expect(coarse?.declarations).toContain('getSymmetricEigen_4');
    expect(coarse?.declarations).toContain('isPointCloudICPPairWithinCutoff');
    const moments = getWGSLKernelNodeRecord(graph, 'gpu-pointcloud-icp-moments-0');
    expect(moments?.invocationCount).toBe(2);
    expect(moments?.declarations).toContain('385u');
    expect(moments?.declarations).toContain('readRankedRows(rank)');
    const checkpoint = getWGSLKernelNodeRecord(graph, 'gpu-pointcloud-icp-trim-checkpoint-2');
    expect(checkpoint?.declarations).toContain('count >= 385.0');
    expect(publish?.bindings.find(binding => binding.name === 'state')?.view).toBe(
      checkpoint?.bindings.find(binding => binding.name === 'acceptedState')?.view
    );
    const frozen = getWGSLKernelNodeRecord(graph, 'gpu-pointcloud-icp-solve-1-chunk-0');
    expect(frozen?.body).toContain('readFrozenHistory(0u)');

    const gateId = 'gpu-pointcloud-icp-trim-gate-1';
    const gate = getWGSLKernelNodeRecord(graph, gateId)!;
    const node = nodes.find(entry => entry.id === gateId)!;
    const dispatch = gate.bindings.find(binding => binding.name === 'dispatch')!.view;
    const progress = gate.bindings.find(binding => binding.name === 'progress')!.view;
    const proposal = gate.bindings.find(binding => binding.name === 'proposal')!.view;
    const memory = createCPUGraphMemory();
    memory.write(progress, Uint32Array.of(1, 0));
    memory.write(proposal, Float32Array.of(...IDENTITY_POSE, 1));
    executeCommandNodesOnCPU([node], memory);
    const armed = memory.readUint32(dispatch).filter((_word, index) => index % 3 === 0);
    expect(armed.length).toBeGreaterThan(20);
    expect(armed.every(groups => groups > 0)).toBe(true);

    memory.write(progress, Uint32Array.of(0, 0));
    memory.write(dispatch, new Uint32Array(3 * armed.length).fill(0xffffffff));
    executeCommandNodesOnCPU([node], memory);
    const disarmed = memory.readUint32(dispatch);
    expect(disarmed.filter((_word, index) => index % 3 === 0)).toEqual(
      new Uint32Array(armed.length)
    );
    expect(disarmed.filter((_word, index) => index % 3 !== 0).every(groups => groups === 1)).toBe(
      true
    );
  } finally {
    device.destroy();
  }
});
