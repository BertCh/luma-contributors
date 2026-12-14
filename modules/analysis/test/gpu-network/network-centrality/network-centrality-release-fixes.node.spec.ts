// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, type GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {expect, it, type MockInstance, vi} from 'vitest';
import {GPUNetworkCentrality} from '../../../src/gpu-network/network-centrality/gpu-network-centrality';
import {
  createCentralityContinuationGraphs,
  createNetworkCentralityContinuation
} from '../../../src/gpu-network/network-centrality/network-centrality-continuation';
import {CLOSENESS_WORKGROUP_SIZE} from '../../../src/gpu-network/network-centrality/network-centrality-passes';
import {
  getDeclaredNodes,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';

function createContinuationFixture() {
  const device = createNullWebGPUDevice();
  const context = createOracleContext(device);
  const {graph, input, output} = context;
  const props = {
    id: 'centrality-release',
    topology: {
      offsets: input('offsets', 'uint32', [0, 1, 1]),
      neighbors: input('neighbors', 'uint32', [1]),
      weights: input('weights', 'float32', [1])
    },
    pivotNodes: input('pivots', 'uint32', [0]),
    output: {closeness: output('closeness', 'float32')},
    roundsPerStep: 1
  };
  return {device, context, graph, props};
}

function stubComputePipelineCreation(device: ReturnType<typeof createNullWebGPUDevice>) {
  // Leave real graph compilation and teardown in place on the null device.
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cachePipelines: false, _cacheShaders: false}
  });
  vi.spyOn(device, 'createComputePipeline').mockImplementation(
    props =>
      ({id: props.id ?? '', hash: '', destroy() {}}) as ReturnType<
        typeof device.createComputePipeline
      >
  );
}

function recordBufferDisposals(device: ReturnType<typeof createNullWebGPUDevice>) {
  const buffers: {dispose: MockInstance<() => void>}[] = [];
  const createBuffer = device.createBuffer.bind(device);
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    const dispose = vi.spyOn(buffer, 'destroy');
    buffers.push({dispose});
    return buffer;
  });
  return {allocation, buffers};
}

function getContinuationConstructionFailure(
  graph: GPUCommandGraph,
  props: Parameters<typeof createNetworkCentralityContinuation>[1]
) {
  try {
    createNetworkCentralityContinuation(graph, props).destroy();
  } catch (error) {
    if (
      error instanceof AggregateError &&
      'retryCleanup' in error &&
      typeof error.retryCleanup === 'function'
    ) {
      return {error, retryCleanup: error.retryCleanup as () => void};
    }
    throw error;
  }
  throw new Error('expected continuation construction to fail');
}

it('attempts all four graphs and fifteen buffers, and retries only failed disposals', async () => {
  const {device, context, graph, props} = createContinuationFixture();
  stubComputePipelineCreation(device);
  const graphFailure = new Error('injected compiled graph disposal failure');
  const bufferFailure = new Error('injected parameter buffer disposal failure');
  const {buffers} = recordBufferDisposals(device);
  const compileGraph = GPUCommandGraph.prototype.compile;
  const disposals: MockInstance<() => void>[] = [];
  const encode = vi.fn();
  vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementation(function (
    this: GPUCommandGraph
  ) {
    const compiled = compileGraph.call(this);
    disposals.push(vi.spyOn(compiled, 'destroy'));
    vi.spyOn(compiled, 'encode').mockImplementation(encode);
    return compiled;
  });
  let runner: ReturnType<typeof createNetworkCentralityContinuation> | undefined;
  try {
    runner = createNetworkCentralityContinuation(graph, props);
    const activeRunner = runner;
    let batchDuringCleanup: Promise<unknown> | undefined;
    expect(disposals).toHaveLength(4);
    expect(buffers).toHaveLength(15);
    disposals[0].mockImplementationOnce(() => {
      batchDuringCleanup = activeRunner.runBatch().catch((error: unknown) => error);
      activeRunner.destroy();
      throw graphFailure;
    });
    buffers.at(-1)!.dispose.mockImplementationOnce(() => {
      throw bufferFailure;
    });
    expect(() => activeRunner.destroy()).toThrow(
      expect.objectContaining({
        errors: [graphFailure, expect.objectContaining({errors: [bufferFailure]})]
      })
    );
    expect(disposals.map(dispose => dispose.mock.calls.length)).toEqual([1, 1, 1, 1]);
    expect(buffers.map(({dispose}) => dispose.mock.calls.length)).toEqual(Array(15).fill(1));
    expect(await batchDuringCleanup).toEqual(
      expect.objectContaining({message: 'centrality-release runner must be idle and not destroyed'})
    );
    await expect(activeRunner.runBatch()).rejects.toThrow('runner must be idle and not destroyed');
    expect(encode).not.toHaveBeenCalled();
    activeRunner.destroy();
    activeRunner.destroy();
    expect(disposals.map(dispose => dispose.mock.calls.length)).toEqual([2, 1, 1, 1]);
    expect(buffers.map(({dispose}) => dispose.mock.calls.length)).toEqual([
      ...Array(14).fill(1),
      2
    ]);
  } finally {
    vi.restoreAllMocks();
    runner?.destroy();
    context.destroy();
    device.destroy();
  }
});

it('retries cleanup through the thrown error when the third compilation fails', () => {
  const {device, context, graph, props} = createContinuationFixture();
  stubComputePipelineCreation(device);
  const compileFailure = new Error('injected compilation failure');
  const graphFailure = new Error('injected compiled graph disposal failure');
  const retryFailure = new Error('injected compiled graph disposal retry failure');
  const {buffers} = recordBufferDisposals(device);
  const compileGraph = GPUCommandGraph.prototype.compile;
  const disposals: MockInstance<() => void>[] = [];
  vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementation(function (
    this: GPUCommandGraph
  ) {
    if (disposals.length === 2) throw compileFailure;
    const compiled = compileGraph.call(this);
    const dispose = vi.spyOn(compiled, 'destroy');
    disposals.push(dispose);
    if (disposals.length === 1) {
      dispose
        .mockImplementationOnce(() => {
          throw graphFailure;
        })
        .mockImplementationOnce(() => {
          throw retryFailure;
        });
    }
    return compiled;
  });
  try {
    const {error, retryCleanup} = getContinuationConstructionFailure(graph, props);
    expect(error).toEqual(
      expect.objectContaining({cause: compileFailure, errors: [compileFailure, graphFailure]})
    );
    expect(disposals.map(dispose => dispose.mock.calls.length)).toEqual([1, 1]);
    expect(buffers).toHaveLength(15);
    expect(buffers.map(({dispose}) => dispose.mock.calls.length)).toEqual(Array(15).fill(1));
    expect(retryCleanup).toThrow(expect.objectContaining({errors: [retryFailure]}));
    retryCleanup();
    retryCleanup();
    expect(disposals.map(dispose => dispose.mock.calls.length)).toEqual([3, 1]);
    expect(buffers.map(({dispose}) => dispose.mock.calls.length)).toEqual(Array(15).fill(1));
  } finally {
    vi.restoreAllMocks();
    context.destroy();
    device.destroy();
  }
});

it('preserves the allocation error and retries the failed buffer through it', () => {
  const {device, context, graph, props} = createContinuationFixture();
  const allocationFailure = new Error('injected buffer allocation failure');
  const bufferFailure = new Error('injected buffer disposal failure');
  const {allocation, buffers} = recordBufferDisposals(device);
  const allocate = allocation.getMockImplementation()!;
  allocation.mockImplementation(bufferProps => {
    if (buffers.length === 3) {
      buffers[2].dispose.mockImplementationOnce(() => {
        throw bufferFailure;
      });
      throw allocationFailure;
    }
    return allocate(bufferProps);
  });
  try {
    const {error, retryCleanup} = getContinuationConstructionFailure(graph, props);
    expect(error).toEqual(
      expect.objectContaining({
        cause: allocationFailure,
        errors: [allocationFailure, bufferFailure]
      })
    );
    expect(buffers.map(({dispose}) => dispose.mock.calls.length)).toEqual([1, 1, 1]);
    retryCleanup();
    retryCleanup();
    expect(buffers.map(({dispose}) => dispose.mock.calls.length)).toEqual([1, 1, 2]);
  } finally {
    vi.restoreAllMocks();
    context.destroy();
    device.destroy();
  }
});

it('uses the inherited output and status captured before schedule allocation', () => {
  const {device, context, graph, props} = createContinuationFixture();
  const converged = context.output('converged', 'uint32');
  const replacement = context.output('replacement', 'float32', 2);
  const inheritedStatus = Object.create({converged});
  const output = Object.create({...props.output, status: inheritedStatus});
  const inheritedProps = Object.create({...props, output});
  const createBuffer = device.createBuffer.bind(device);
  vi.spyOn(device, 'createBuffer').mockImplementationOnce(bufferProps => {
    output.closeness = replacement;
    inheritedStatus.converged = replacement;
    return createBuffer(bufferProps);
  });
  let schedule: ReturnType<typeof createCentralityContinuationGraphs> | undefined;
  try {
    schedule = createCentralityContinuationGraphs(graph, inheritedProps);
    const publish = schedule.graphs['publish'];
    const nodes = getDeclaredNodes({graph: publish} as KernelAuditContext) as GPUCommandNode[];
    const buffersFor = (nodeId: string) =>
      nodes
        .find(node => node.id === nodeId)
        ?.resources?.flatMap(resource => {
          if ('buffer' in resource && 'buffer' in resource.buffer) {
            return [resource.buffer.buffer.defaultBuffer];
          }
          return [];
        });
    expect(buffersFor('centrality-release-closeness')).toContain(
      props.output.closeness.buffer.defaultBuffer
    );
    expect(buffersFor('centrality-release-converged')).toContain(converged.buffer.defaultBuffer);
    expect(schedule.estimatedCommandNodeCount).toBe(11);
  } finally {
    vi.restoreAllMocks();
    schedule?.destroy();
    context.destroy();
    device.destroy();
  }
});

it('rejects an unsupported continuation status before allocating schedule buffers', () => {
  const {device, context, graph, props} = createContinuationFixture();
  const status = {
    converged: context.output('converged', 'uint32'),
    count: context.output('count', 'uint32')
  };
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    expect(() =>
      createNetworkCentralityContinuation(graph, {...props, output: {...props.output, status}})
    ).toThrow('centrality-release output.status.count has no writer');
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    vi.restoreAllMocks();
    context.destroy();
    device.destroy();
  }
});

type CostSum = {value: number; scaled: boolean};

function reduceCloseness(
  costs: Float32Array,
  add: (left: CostSum, right: CostSum) => CostSum,
  scale = 1
) {
  const partials = Array.from({length: CLOSENESS_WORKGROUP_SIZE}, (_, lane) => {
    let partial = {value: 0, scaled: false};
    for (let node = lane; node < costs.length; node += CLOSENESS_WORKGROUP_SIZE) {
      const cost = costs[node];
      if (Number.isFinite(cost)) partial = add(partial, {value: cost, scaled: false});
    }
    return partial;
  });
  for (let stride = CLOSENESS_WORKGROUP_SIZE / 2; stride > 0; stride >>= 1) {
    for (let lane = 0; lane < stride; lane++) {
      partials[lane] = add(partials[lane], partials[lane + stride]);
    }
  }
  const reached = costs.filter(Number.isFinite).length;
  const total = partials[0];
  return total.value > 0
    ? Math.fround(Math.fround((reached - 1) * (total.scaled ? scale : 1)) / total.value)
    : 0;
}

it('preserves ordinary float32 words and scales before both steps of the shared reduction', () => {
  const {device, context, graph, props} = createContinuationFixture();
  const schedule = createCentralityContinuationGraphs(graph, props);
  const oldAdd = (left: CostSum, right: CostSum) => ({
    value: Math.fround(left.value + right.value),
    scaled: false
  });
  const word = (value: number) => new Uint32Array(Float32Array.of(value).buffer)[0];
  try {
    const sources = [
      getParsedKernelSources(new GPUNetworkCentrality(props).getCommandNodes(graph)).get(
        'centrality-release-batch-0-closeness'
      ),
      getParsedKernelSources(
        getDeclaredNodes({graph: schedule.graphs['publish']} as KernelAuditContext)
      ).get('centrality-release-closeness')
    ];
    for (const source of sources) {
      expect(source).toBeDefined();
      expect(source).toContain(
        'costSum = addClosenessCosts(costSum, ClosenessCostSum(cost, false))'
      );
      expect(source).toContain(
        'costPartial[localInvocationIndex] = addClosenessCosts(costPartial[localInvocationIndex], costPartial[localInvocationIndex + stride])'
      );
      expect(source).toContain('numerator / totalCost.value');
      const readPowerOfTwo = (name: string) =>
        2 ** Number(source!.match(new RegExp(`const ${name}: f32 = 0x1p(-?\\d+)f`))![1]);
      const threshold = readPowerOfTwo('COST_SUM_THRESHOLD');
      const scale = readPowerOfTwo('COST_SUM_SCALE');
      const scaledAdd = (left: CostSum, right: CostSum) => {
        if (!left.scaled && !right.scaled && Math.max(left.value, right.value) <= threshold) {
          return oldAdd(left, right);
        }
        const scaleValue = (sum: CostSum) =>
          sum.scaled ? sum.value : Math.fround(sum.value * scale);
        return {value: Math.fround(scaleValue(left) + scaleValue(right)), scaled: true};
      };
      const ordinary = [
        Float32Array.of(0, 0, Infinity),
        Float32Array.of(0, 0.1, 3, 0.9, Infinity, 7),
        Float32Array.from({length: 1000}, (_, index) =>
          index % 9 === 0 ? Infinity : Math.PI * index ** 2
        )
      ];
      for (const costs of ordinary) {
        expect(word(reduceCloseness(costs, scaledAdd, scale))).toBe(
          word(reduceCloseness(costs, oldAdd))
        );
      }
      for (const spacing of [1, CLOSENESS_WORKGROUP_SIZE]) {
        const costs = new Float32Array(2 + 3 * spacing).fill(Infinity);
        costs[0] = 0;
        for (let edge = 0; edge < 4; edge++) costs[1 + edge * spacing] = 2 ** 126;
        expect(reduceCloseness(costs, oldAdd)).toBe(0);
        expect(reduceCloseness(costs, scaledAdd, scale)).toBe(2 ** -126);
      }
    }
  } finally {
    schedule.destroy();
    context.destroy();
    device.destroy();
  }
});
