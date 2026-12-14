// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPU_KERNEL_FLOW_SMOOTHING_MAXIMUM_ZONES,
  GPUKernelFlowSmoothing,
  type GPUKernelFlowSmoothingProps
} from '../../../src/gpu-network/flow-aggregation/gpu-kernel-flow-smoothing';
import {MOB10_FLOW_MODELS_AUDIT_CASES} from '../../analysis-core/kernel-audit/cases-mob10-flow-models';
import {
  createKernelAuditContext,
  getDeclaredNodes,
  recordShaderModules
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeFlowSmoothingOracle,
  TILED_FLOW_TEST_ZONE_COUNT
} from './kernel-flow-smoothing-tiled-oracle';

function makeProps(zoneCount: number) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props: GPUKernelFlowSmoothingProps = {
    positions: createTransientView(graph, 'positions', 'float32x2', zoneCount),
    locationWeights: createTransientView(graph, 'location-weights', 'float32', zoneCount),
    flows: {
      kind: 'matrix',
      matrix: createTransientView(graph, 'matrix', 'float32', zoneCount ** 2)
    },
    parameters: createTransientView(graph, 'parameters', 'float32', 4),
    output: {
      smoothed: createTransientView(graph, 'smoothed', 'float32', zoneCount ** 2),
      radii: createTransientView(graph, 'radii', 'float32', zoneCount)
    }
  };
  return {graph, device, props};
}

it('admits the tiled maximum and rejects zones outside the supported range', () => {
  for (const zoneCount of [0, 2048, 2049]) {
    const {graph, props, device} = makeProps(zoneCount);
    try {
      const create = () => new GPUKernelFlowSmoothing(props);
      if (zoneCount === 0) {
        expect(create).toThrow(/kernel-flow-smoothing zoneCount must be an integer in \[1,/);
      } else if (zoneCount === 2048) {
        expect(GPU_KERNEL_FLOW_SMOOTHING_MAXIMUM_ZONES).toBe(zoneCount);
        const contributor = create();
        const nodes = contributor.getCommandNodes(graph);
        expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
        expect(nodes.some(node => node.id.endsWith('mean-tile-1984-destinations-7'))).toBe(true);
      } else {
        expect(create).toThrow('kernel-flow-smoothing zoneCount must be at most 2048');
      }
    } finally {
      device.destroy();
    }
  }
});

it.each([
  [
    'maxStorageBuffersPerShaderStage',
    5,
    'kernel-flow-smoothing flows and output required storage bindings must be at most 5'
  ],
  [
    'maxComputeWorkgroupStorageSize',
    1024,
    'kernel-flow-smoothing zoneCount-derived local sort workgroup storage bytes must be at most 1024'
  ],
  [
    'maxBufferSize',
    65536,
    'kernel-flow-smoothing zoneCount-derived dense buffer byteLength must be at most 65536'
  ],
  [
    'maxComputeWorkgroupSizeX',
    128,
    'kernel-flow-smoothing zoneCount-derived local sort workgroupSize must be at most 128'
  ],
  [
    'maxComputeInvocationsPerWorkgroup',
    128,
    'kernel-flow-smoothing zoneCount-derived local sort workgroupSize must be at most 128'
  ],
  [
    'maxComputeWorkgroupsPerDimension',
    9,
    'kernel-flow-smoothing requires 4105 workgroups, exceeding the 3D dispatch limit (maxComputeWorkgroupsPerDimension 9)'
  ],
  [
    'maxStorageBufferBindingSize',
    16384,
    /kernel-flow-smoothing .*needs 4202500 bytes in one binding \(limit 16384\)/
  ]
] as const)('preflights %s before declaring tiled work', (name, limit, message) => {
  const {graph, props, device} = makeProps(TILED_FLOW_TEST_ZONE_COUNT);
  try {
    const contributor = new GPUKernelFlowSmoothing(props);
    Object.defineProperty(device.limits, name, {value: limit});
    expect(() => contributor.getCommandNodes(graph)).toThrow(message);
  } finally {
    device.destroy();
  }
});

it('selects the reference nodes through 1,024 zones and bounds the tiled pass at both ends', () => {
  const reference = makeProps(1024);
  const tiled = makeProps(TILED_FLOW_TEST_ZONE_COUNT);
  try {
    const referenceNodes = new GPUKernelFlowSmoothing(reference.props).getCommandNodes(
      reference.graph
    );
    const prefix = 'kernel-flow-smoothing';
    expect(referenceNodes.map(node => node.id)).toEqual(
      ['radii', 'kernel', 'rows', 'columns'].map(suffix => `${prefix}-${suffix}`)
    );
    const contributor = new GPUKernelFlowSmoothing(tiled.props);
    const nodes = contributor.getCommandNodes(tiled.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const ids = [
      'radius-tile-0-local-sort-bitonic-local-256',
      'radius-tile-0-merge-1024',
      'radius-tile-0-summaries',
      'radius-tile-0-first-shells',
      'radius-tile-1024-publish',
      'tiled-weight-support',
      'mean-tile-0-origins-0',
      'mean-tile-1024-destinations-4'
    ].map(suffix => `${prefix}-${suffix}`);
    const kernels = getParsedKernelSources(nodes.filter(node => ids.includes(node.id)));
    for (const id of ids) expect(kernels.has(id), id).toBe(true);
    expect(kernels.get(ids[3])).toContain('rank + 1u == rowEnd');
    expect(kernels.get(ids[7])).toContain('FIRST_ORIGIN * ZONE_COUNT + index');
    expect(kernels.get(ids[7])).toContain('if (weight != 0.0)');
    expect(kernels.get(ids[7])).toContain('const MEAN_STATE_WORD_COUNT: u32 = 12u');
    expect(kernels.get(ids[7])).toContain('sum[word] = meanState[stateWord + word]');
    expect(kernels.get(ids[7])).toContain('getFlowMeanBits(&sum, denominator, flags)');
    expect(kernels.constantsById.get(ids[7])).toMatchObject({
      FIRST_ORIGIN: 1024,
      BLOCK: 4,
      BLOCK_COUNT: 5,
      INVOCATION_COUNT: 1025
    });
  } finally {
    reference.device.destroy();
    tiled.device.destroy();
  }
});

it.each([
  {
    name: '1,024-zone reference route, dense matrix, with radii',
    kernelSuffixes: ['radii', 'kernel', 'rows', 'columns']
  },
  {
    name: 'maximum zones, dense matrix, with radii',
    kernelSuffixes: [
      'radius-tile-0-local-sort-bitonic-local-256',
      'radius-tile-1984-publish',
      'kernel',
      'mean-tile-0-origins-0',
      'mean-tile-1984-destinations-7'
    ]
  }
])('records the MOB-10 smoothing kernels for $name', ({name, kernelSuffixes}) => {
  const auditCase = MOB10_FLOW_MODELS_AUDIT_CASES.find(
    entry => entry.exportName === 'GPUKernelFlowSmoothing' && entry.name === name
  );
  if (!auditCase) throw new Error(`missing MOB-10 audit case ${name}`);
  const context = createKernelAuditContext('flow-smoothing-route');
  try {
    auditCase.build(context);
    const expectedIds = new Set(kernelSuffixes.map(suffix => `kernel-flow-smoothing-${suffix}`));
    const nodes = (getDeclaredNodes(context) as {id: string}[]).filter(node =>
      expectedIds.has(node.id)
    );
    const recordedIds = new Set<string>();
    recordShaderModules(nodes, ({nodeId, stage}) => {
      if (stage === 'compute') recordedIds.add(nodeId);
    });
    expect(recordedIds).toEqual(expectedIds);
  } finally {
    context.device.destroy();
  }
});

it('matches hand sums for asymmetric flows, including zeros in the denominator', () => {
  const scene = {
    positions: [0, 0, 1, 0, 4, 0],
    locationWeights: [1, 1, 1],
    neighborhoodSize: 2,
    bandwidthRatio: 0.5,
    flows: [
      [0, 2, 12],
      [2, 1, 3]
    ] as const
  };
  const {radii, smoothed} = computeFlowSmoothingOracle(scene);
  expect(Array.from(radii)).toEqual([1, 1, 3]);
  const edgeWeight = Math.exp(-2);
  const denominator = (1 + edgeWeight) ** 2;
  expect(smoothed[2]).toBeCloseTo(12 / denominator, 12);
  expect(smoothed[6]).toBeCloseTo((3 * edgeWeight) / denominator, 12);
  expect(smoothed[1]).toBe(0);
  expect(Array.from(computeFlowSmoothingOracle({...scene, flows: []}).smoothed)).toEqual(
    Array(9).fill(0)
  );
});

it('uses complete signed boundary shells and falls back to the farthest distance', () => {
  const scene = {
    positions: [0, 0, 1, 0, -1, 0, 5, 0, -8, 0],
    locationWeights: [-2, 4, -4, 5, 1],
    neighborhoodSize: 2,
    bandwidthRatio: 0.5,
    flows: []
  };
  expect(computeFlowSmoothingOracle(scene).radii[0]).toBe(5);
  expect(computeFlowSmoothingOracle({...scene, neighborhoodSize: 10}).radii[0]).toBe(8);
});

it('smooths across distinct zones when a negative center weight fails a zero threshold', () => {
  const scene = {
    positions: [0, 0, 1, 0, 4, 0],
    locationWeights: [-1, 1, 1],
    neighborhoodSize: 0,
    bandwidthRatio: 0.5,
    flows: [[1, 2, 9]] as const
  };
  const {radii, smoothed} = computeFlowSmoothingOracle(scene);
  expect(Array.from(radii)).toEqual([1, 0, 0]);
  const boundaryWeight = Math.exp(-2);
  expect(smoothed[2]).toBeCloseTo((9 * boundaryWeight) / (1 + boundaryWeight), 12);
  // The full total is below p, but a smaller complete shell already qualifies.
  expect(
    computeFlowSmoothingOracle({
      ...scene,
      locationWeights: [1, -3, 1],
      neighborhoodSize: 1
    }).radii[0]
  ).toBe(0);
});

it('rounds coordinates, thresholds and flow values to their float32 storage words', () => {
  const scene = {
    positions: [1, 0, 1 + 1e-8, 0],
    locationWeights: [1, 1],
    neighborhoodSize: 1 + 1e-8,
    bandwidthRatio: 0.5,
    flows: [[0, 0, 4 + 1e-8]] as const
  };
  const {radii, smoothed} = computeFlowSmoothingOracle(scene);
  expect(Array.from(radii)).toEqual([0, 0]);
  expect(Array.from(smoothed)).toEqual([1, 1, 1, 1]);
  expect(Array.from(computeFlowSmoothingOracle({...scene, positions: [0, 0, 1, 0]}).radii)).toEqual(
    [0, 0]
  );
});

it('evaluates nonfinite location weights before comparing a complete shell', () => {
  const scene = {
    positions: [0, 0, 1, 0, 5, 0],
    locationWeights: [NaN, 1, 1],
    neighborhoodSize: 1,
    bandwidthRatio: 0.5,
    flows: []
  };
  expect(Array.from(computeFlowSmoothingOracle(scene).radii)).toEqual([5, 0, 0]);
  expect(computeFlowSmoothingOracle({...scene, locationWeights: [Infinity, 1, 1]}).radii[0]).toBe(
    0
  );
  expect(
    computeFlowSmoothingOracle({...scene, locationWeights: [-Infinity, Infinity, 1]}).radii[0]
  ).toBe(5);
});
