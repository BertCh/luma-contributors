// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes,
  type WGSLKernelNodeRecord
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNetworkCostWeights,
  GPU_NETWORK_COST_WEIGHTS_PARAMETER_LENGTH,
  getGPUNetworkCostWeightsParameterValues
} from '../../../src/gpu-network/network-cost-weights/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

const MAXIMUM_UINT32 = 0xffffffff;
const MINIMUM_POSITIVE_FLOAT32 = 2 ** -149;

function createProps(
  graph: GPUCommandGraph,
  rowCount: number,
  locationCount: number,
  orientation: 'rows' | 'columns' = 'rows'
) {
  return {
    id: 'release-weights',
    costs: createTransientView(graph, 'costs', 'float32', rowCount),
    rowCount,
    columns: createTransientView(graph, 'columns', 'uint32', locationCount),
    orientation,
    costsComplete: createTransientView(graph, 'costs-complete', 'uint32', 1),
    parameters: createTransientView(
      graph,
      'parameters',
      'float32',
      GPU_NETWORK_COST_WEIGHTS_PARAMETER_LENGTH
    ),
    output: {
      offsets: createTransientView(
        graph,
        'offsets',
        'uint32',
        (orientation === 'rows' ? rowCount : locationCount) + 1
      ),
      neighbors: createTransientView(graph, 'neighbors', 'uint32', 1),
      weights: createTransientView(graph, 'weights', 'float32', 1),
      distances: createTransientView(graph, 'distances', 'float32', 1),
      status: {
        overflow: createTransientView(graph, 'overflow', 'uint32', 1),
        requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
        complete: createTransientView(graph, 'complete', 'uint32', 1)
      }
    }
  };
}

function executeKernel(
  record: WGSLKernelNodeRecord,
  storage: Record<string, Uint32Array | Float32Array>,
  workgroups: number,
  constants: Readonly<Record<string, number>> = record.constants,
  source = record.source
) {
  const bindings = Object.fromEntries(
    record.bindings.map((binding, index) => [index, storage[binding.name]])
  );
  new WgslExec(new WgslParser().parse(source.replace(/^\s*_\s*=[^;]*;/gm, ''))).dispatchWorkgroups(
    'main',
    [workgroups, 1, 1],
    {0: bindings},
    {constants}
  );
}

it.each([
  'rows',
  'columns'
] as const)('F2 chooses the prefix scan by the mapped pair bound with %s orientation', orientation => {
  const device = createNullWebGPUDevice();
  try {
    // The first product is exactly 0xffffffff. Both matrices have just one physical column.
    const ordinaryGraph = new GPUCommandGraph(device);
    const ordinary = new GPUNetworkCostWeights(
      createProps(ordinaryGraph, 65535, 65537, orientation)
    );
    const ordinaryIds = ordinary.getCommandNodes(ordinaryGraph).map(node => node.id);
    expect(ordinaryIds).toContain('release-weights-carry');
    expect(ordinaryIds).not.toContain('release-weights-offsets-saturate');

    const largeGraph = new GPUCommandGraph(device);
    const large = new GPUNetworkCostWeights(createProps(largeGraph, 65537, 65536, orientation));
    const largeIds = large.getCommandNodes(largeGraph).map(node => node.id);
    expect(largeIds).not.toContain('release-weights-carry');
    const saturationIndex = largeIds.indexOf('release-weights-offsets-saturate');
    expect(saturationIndex).toBeGreaterThan(0);
    expect(largeIds.slice(saturationIndex + 1)).toEqual([
      'release-weights-fill',
      'release-weights-finalize'
    ]);
  } finally {
    device.destroy();
  }
});

it('F2 publishes a monotonic truncated CSR and preserves the first slot across a uint32 wrap', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    new GPUNetworkCostWeights(createProps(graph, 65537, 65536)).getCommandNodes(graph);
    const saturate = getWGSLKernelNodeRecord(graph, 'release-weights-offsets-saturate')!;
    const fill = getWGSLKernelNodeRecord(graph, 'release-weights-fill')!;
    const finalize = getWGSLKernelNodeRecord(graph, 'release-weights-finalize')!;

    // Fold the first 65,535 equal row counts into one. Supply the inclusive split-word prefix
    // the upstream scan would yield for these synthetic counts, then run the saturation kernel.
    const syntheticCounts = [65535n * 65536n, 65536n, 65536n];
    const low = new Uint32Array(syntheticCounts.length);
    const high = new Uint32Array(syntheticCounts.length);
    let sum = 0n;
    for (const [index, count] of syntheticCounts.entries()) {
      sum += count;
      low[index] = Number(sum & 0xffffffffn);
      high[index] = Number(sum >> 32n);
    }
    expect(low).toEqual(Uint32Array.of(0xffff0000, 0, 65536));
    const offsets = new Uint32Array(4);
    const total = new Uint32Array(1);
    executeKernel(saturate, {low, high, offsets, total}, 1, {...saturate.constants, ROW_COUNT: 3});
    expect(offsets).toEqual(Uint32Array.of(0, 0xffff0000, MAXIMUM_UINT32, 0));
    expect(total).toEqual(Uint32Array.of(MAXIMUM_UINT32));

    // Exercise the generated slot and chunk arithmetic. Supply the inclusive ranks for the
    // all-qualifying fixture directly because the interpreter does not synchronize workgroup lanes.
    const fillSource = fill.source
      .replace('WEIGHTS_ROWS: u32 = 65537u', 'WEIGHTS_ROWS: u32 = 3u')
      .replace('NEIGHBOR_SPACE: u32 = 65536u', 'NEIGHBOR_SPACE: u32 = 258u')
      .replace(/    prefix\[localInvocationIndex\] = select[^\n]*\n[\s\S]*?\n    }\n/, '')
      .replaceAll('prefix[localInvocationIndex]', '(localInvocationIndex + 1u)')
      .replaceAll('prefix[255u]', 'min(256u, NEIGHBOR_SPACE - chunk)');
    const neighbors = Uint32Array.of(99);
    const weights = Float32Array.of(99);
    const distances = Float32Array.of(99);
    executeKernel(
      fill,
      {
        costs: Float32Array.of(1, 2, 3),
        columns: new Uint32Array(258),
        parameters: getGPUNetworkCostWeightsParameterValues({costLimit: 3}),
        offsets,
        neighbors,
        weights,
        distances
      },
      3,
      fill.constants,
      fillSource
    );
    expect(neighbors).toEqual(Uint32Array.of(0));
    expect(weights).toEqual(Float32Array.of(1));
    expect(distances).toEqual(Float32Array.of(1));

    const overflow = new Uint32Array(1);
    const requiredCount = new Uint32Array(1);
    const complete = Uint32Array.of(99);
    executeKernel(
      finalize,
      {
        offsets,
        scanTotal: total,
        overflow,
        requiredCount,
        costsComplete: Uint32Array.of(1),
        complete
      },
      1,
      {...finalize.constants, INVOCATION_COUNT: 4},
      finalize.source.replace('WEIGHTS_ROWS: u32 = 65537u', 'WEIGHTS_ROWS: u32 = 3u')
    );
    expect(offsets).toEqual(Uint32Array.of(0, 1, 1, 1));
    expect(overflow).toEqual(Uint32Array.of(1));
    expect(requiredCount).toEqual(Uint32Array.of(MAXIMUM_UINT32));
    expect(complete).toEqual(Uint32Array.of(0));
  } finally {
    device.destroy();
  }
});

it('M4 rejects unsupported status views before reading or copying the supported views', () => {
  const device = createNullWebGPUDevice();
  try {
    const props = createProps(new GPUCommandGraph(device), 2, 2);
    const status = {
      get overflow(): typeof props.output.status.overflow {
        throw new Error('read overflow before checking the status keys');
      },
      count: props.output.status.requiredCount
    };
    expect(() => new GPUNetworkCostWeights({...props, output: {...props.output, status}})).toThrow(
      /^release-weights output\.status\.count must be a supported field/
    );
    const inheritedCount = Object.assign(
      Object.create({count: props.output.status.requiredCount}),
      {
        overflow: props.output.status.overflow
      }
    );
    expect(
      () => new GPUNetworkCostWeights({...props, output: {...props.output, status: inheritedCount}})
    ).toThrow(/^release-weights output\.status\.count must be a supported field/);

    const inheritedStatus = Object.create({overflow: props.output.status.overflow}) as {
      overflow: typeof props.output.status.overflow;
    };
    const contributor = new GPUNetworkCostWeights({
      ...props,
      costsComplete: undefined,
      output: {...props.output, status: inheritedStatus}
    });
    inheritedStatus.overflow = props.output.status.requiredCount;
    expect(contributor.outputWeights.status?.overflow).toBe(props.output.status.overflow);
  } finally {
    device.destroy();
  }
});

it('checks the count dispatch limit on the weights row axis at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const maximumRows = 16_777_214;
    const oversizedRows = createProps(new GPUCommandGraph(device), 16_777_217, 256);
    expect(() => new GPUNetworkCostWeights(oversizedRows)).toThrow(
      /^release-weights rowCount must be at most 16777214$/
    );
    const oversizedColumns = createProps(
      new GPUCommandGraph(device),
      1,
      maximumRows + 1,
      'columns'
    );
    expect(() => new GPUNetworkCostWeights(oversizedColumns)).toThrow(
      /^release-weights columns\.length must be at most 16777214$/
    );
    const graph = new GPUCommandGraph(device);
    const accepted = new GPUNetworkCostWeights(createProps(graph, maximumRows, 256));
    expect(accepted.getCommandNodes(graph).map(node => node.id)).toContain('release-weights-count');
  } finally {
    device.destroy();
  }
});

it.each([
  2 ** -160,
  2 ** 130,
  Infinity
])('F9 rejects Gaussian cutoffs and power floors that encode outside the float32 domain (%s)', value => {
  expect(() =>
    getGPUNetworkCostWeightsParameterValues({decay: 'gaussian', costLimit: value})
  ).toThrow(/^GPUNetworkCostWeights costLimit must be a finite number/);
  expect(() =>
    getGPUNetworkCostWeightsParameterValues({
      decay: 'power',
      beta: 1,
      costLimit: Infinity,
      minimumCost: value
    })
  ).toThrow(/^GPUNetworkCostWeights minimumCost must be a finite number/);
});

it('F9 accepts the smallest positive float32 for Gaussian cutoffs and power floors', () => {
  const gaussian = getGPUNetworkCostWeightsParameterValues({
    costLimit: MINIMUM_POSITIVE_FLOAT32,
    decay: 'gaussian'
  });
  expect(new Uint32Array(gaussian.buffer)[0]).toBe(1);

  const power = getGPUNetworkCostWeightsParameterValues({
    costLimit: Infinity,
    decay: 'power',
    beta: 1,
    minimumCost: MINIMUM_POSITIVE_FLOAT32
  });
  expect(power[0]).toBe(Infinity);
  expect(new Uint32Array(power.buffer)[3]).toBe(1);
});

it('F9 preserves the packed words of ordinary cost-weight parameters', () => {
  const gaussian = getGPUNetworkCostWeightsParameterValues({costLimit: 0.1, decay: 'gaussian'});
  const power = getGPUNetworkCostWeightsParameterValues({
    costLimit: Infinity,
    decay: 'power',
    beta: 0.3,
    minimumCost: 0.2
  });
  expect(new Uint32Array(gaussian.buffer)).toEqual(
    new Uint32Array(Float32Array.of(0.1, 3, 0, 1).buffer)
  );
  expect(new Uint32Array(power.buffer)).toEqual(
    new Uint32Array(Float32Array.of(Infinity, 2, 0.3, 0.2).buffer)
  );
});
