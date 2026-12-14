// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core';
import {DynamicBuffer} from '@luma.gl/graph/api';
import {
  GPUCommandGraph,
  createTransientView,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createCentralityContinuationGraphs,
  createNetworkCentralityContinuation,
  createNetworkCentralityIterationBatchPilot,
  runCentralityContinuationPhases
} from '../../../src/gpu-network/network-centrality/network-centrality-continuation';
import {planNetworkCentralitySchedule} from '../../../src/gpu-network/network-centrality/gpu-network-centrality-schedule-step';
import {
  createNullWebGPUDevice,
  createInputBuffer,
  createOutputBuffer,
  getGPUCommandNodeKernelSources,
  getGPUCommandNodePipelineKeys
} from '../../utils/gpu-contributor-test-utils';
import {
  getDeclaredNodes,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  getCentralityIterationReference,
  summarizeIterationCosts
} from './network-centrality-iteration-reference';
import {buildCentralityCSRs} from './network-centrality-oracle';

function build(
  maximumIterations: number,
  roundsPerStep = 7,
  nodeCount = 2051,
  pivotNodes = Uint32Array.of(0)
) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const buffers: ReturnType<typeof createInputBuffer>[] = [];
  let serial = 0;
  const input = (values: Uint32Array | Float32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(
      graph,
      `input-${serial++}`,
      buffer,
      values instanceof Float32Array ? 'float32' : 'uint32'
    );
  };
  const output = (format: 'float32' | 'uint32', length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return importGraphBuffer(graph, `output-${serial++}`, buffer, format, length);
  };
  const {forward, reverse} = buildCentralityCSRs(
    nodeCount,
    Array.from({length: nodeCount - 1}, (_, node) => [node, node + 1, 1])
  );
  const topology = (network: typeof forward) => ({
    offsets: input(network.offsets) as never,
    neighbors: input(network.neighbors) as never,
    weights: input(network.weights) as never
  });
  const props = {
    topology: topology(forward),
    reverseTopology: topology(reverse),
    pivotNodes: input(pivotNodes) as never,
    maximumIterations,
    roundsPerStep,
    localIterations: 1,
    output: {
      betweenness: output('float32', nodeCount) as never,
      edgeBetweenness: output('float32', nodeCount - 1) as never,
      closeness: output('float32', pivotNodes.length) as never,
      harmonicCloseness: output('float32', pivotNodes.length) as never,
      reachedCounts: output('uint32', pivotNodes.length) as never,
      status: {
        converged: output('uint32', 1) as never,
        zeroWeightCycle: output('uint32', 1) as never,
        iterationLimitReached: output('uint32', 1) as never,
        approximation: output('uint32', 1) as never
      }
    }
  };
  return {
    device,
    graph,
    props,
    destroy() {
      for (const buffer of buffers) buffer.destroy();
      device.destroy();
    }
  };
}

const continuationRoutes = [
  {route: 'public', create: createNetworkCentralityContinuation, sigma: '-sigma'},
  {route: 'pilot', create: createNetworkCentralityIterationBatchPilot, sigma: '-sigma-iteration-'}
] as const;

function recordContinuationGraphs(
  device: Device,
  readCount: () => number,
  hooks: {
    encode?: (id: string, encoder: CommandEncoder) => void;
    destroy?: (id: string) => void;
  } = {}
) {
  const createBuffer = device.createBuffer.bind(device);
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(bufferProps => {
    const buffer = createBuffer(bufferProps);
    if (buffer.id.endsWith('-signal') || buffer.id.endsWith('-iteration-active')) {
      vi.spyOn(buffer, 'readAsync').mockImplementation(
        async () => new Uint8Array(Uint32Array.of(readCount()).buffer)
      );
    }
    return buffer;
  });
  const compiledGraphIds: string[] = [];
  const compilation = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementation(function (
    this: GPUCommandGraph
  ) {
    const {id} = this;
    compiledGraphIds.push(id);
    const nodes = getDeclaredNodes({graph: this} as KernelAuditContext) as GPUCommandNode[];
    return {
      stats: {nodeOrder: nodes.map(node => node.id)},
      encode(encoder: CommandEncoder) {
        hooks.encode?.(id, encoder);
      },
      destroy() {
        hooks.destroy?.(id);
      }
    } as unknown as ReturnType<GPUCommandGraph['compile']>;
  });
  return {
    compiledGraphIds,
    restore() {
      compilation.mockRestore();
      allocation.mockRestore();
    }
  };
}

it('validates the iteration batch option before allocating continuation storage', () => {
  const {graph, props, device, destroy} = build(7, 3, 11);
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    expect(() =>
      createCentralityContinuationGraphs(graph, {...props, iterationBatch: 1 as unknown as boolean})
    ).toThrow(/^network-centrality-continuation iterationBatch must be a boolean$/);
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
    destroy();
  }
});

it.each([
  {nodeCount: 256, laneCount: 1, eligible: true},
  {nodeCount: 257, laneCount: 1, eligible: false},
  {nodeCount: 128, laneCount: 2, eligible: true},
  {nodeCount: 130, laneCount: 2, eligible: false}
])('chooses the pilot at $nodeCount nodes and $laneCount lanes', ({
  nodeCount,
  laneCount,
  eligible
}) => {
  const {graph, props, destroy} = build(7, 3, nodeCount, new Uint32Array(laneCount));
  const schedule = createCentralityContinuationGraphs(
    graph,
    {...props, iterationBatch: true},
    true
  );
  try {
    expect(Object.keys(schedule.iterationBatches)).toEqual(eligible ? ['sigma', 'delta'] : []);
    const search = getDeclaredNodes({
      graph: schedule.graphs['search']
    } as KernelAuditContext) as GPUCommandNode[];
    expect(search.find(node => node.id.endsWith('-search-0'))?.condition).toMatchObject({
      source: 'gpu',
      mode: 'indirect',
      buffer: {id: 'network-centrality-continuation-dispatchEven'}
    });
    expect(Boolean(schedule.graphs['sigma'])).toBe(!eligible);
    expect(Boolean(schedule.graphs['delta'])).toBe(!eligible);
  } finally {
    schedule.destroy();
    destroy();
  }
});

it('lowers dependency rounds through the published gate and reuses both exact window lengths', async () => {
  const {graph, props, destroy} = build(7, 3, 11);
  const schedule = createCentralityContinuationGraphs(
    graph,
    {...props, iterationBatch: true},
    true
  );
  const sigma = schedule.iterationBatches.sigma!;
  const acknowledgements = [1, 1, 0, 0, 0];
  const read = vi
    .spyOn(sigma.get(3)!.props.active, 'readAsync')
    .mockImplementation(
      async () => new Uint8Array(Uint32Array.of(acknowledgements.shift()!).buffer)
    );
  const compilations: {nodes: GPUCommandNode[]; nodeCount: number}[] = [];
  const compile = GPUCommandGraph.prototype.compile;
  const compilation = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementation(function (
    this: GPUCommandGraph
  ) {
    const nodes = getDeclaredNodes({graph: this} as KernelAuditContext) as GPUCommandNode[];
    for (const node of nodes) if (node.type === 'compute') node.compile = () => ({encode() {}});
    const compiled = compile.call(this);
    compilations.push({nodes, nodeCount: compiled.stats.nodeOrder.length});
    vi.spyOn(compiled, 'encode').mockImplementation(vi.fn());
    return compiled;
  });
  try {
    for (const [window, maximumIterations] of [3, 3, 1, 1, 3].entries()) {
      const result = await sigma.get(maximumIterations)!.run({
        maximumIterations,
        parameters: undefined
      });
      expect(result).toMatchObject({
        converged: window >= 2,
        budgetExhausted: window < 2,
        batchCount: 1,
        scheduledIterations: maximumIterations,
        compiledNodeCount: 4 * maximumIterations + 2
      });
    }
    expect(read.mock.calls).toEqual(Array.from({length: 5}, () => [0, 4]));
    expect(compilations.map(({nodeCount}) => nodeCount)).toEqual([14, 6]);
    const fixedNodeCount = Object.values(schedule.graphs).reduce(
      (count, fixedGraph) =>
        count + getDeclaredNodes({graph: fixedGraph} as KernelAuditContext).length,
      0
    );
    expect(schedule.estimatedCommandNodeCount).toBe(fixedNodeCount + 2 * (14 + 6));
    const nodes = compilations[0].nodes;
    expect(nodes[0].id).toBe('load-continuation');
    expect(nodes.at(-1)?.id).toBe('store-continuation');
    const visits = nodes.filter(node => /-sigma-\d+$/.test(node.id));
    const visitIds = [0, 1, 2].map(round => `network-centrality-continuation-sigma-${round}`);
    expect(visits.map(node => node.id)).toEqual(visitIds);
    expect(visits.map(node => node.condition)).toEqual(
      visitIds.map(id =>
        expect.objectContaining({source: 'gpu', mode: 'indirect', id: `${id}-gate-active`})
      )
    );
    const boundaryNodes = nodes.filter(node => /-acknowledge-\d+$/.test(node.id));
    expect(boundaryNodes).toHaveLength(3);
    for (const node of boundaryNodes) {
      expect(node.condition).toMatchObject({source: 'gpu', id: `${node.id}-gate-active`});
      expect(node.type === 'compute' && node.kernel?.source).toContain(
        'continuationWord[continuationWordOffset] = count;'
      );
      expect(node.type === 'compute' && node.kernel?.source).toContain(
        'signal[signalOffset + 2u] = boundary & 1u;'
      );
    }
  } finally {
    compilation.mockRestore();
    read.mockRestore();
    schedule.destroy();
    destroy();
  }
});

it('enumerates both shortest predecessors and the incumbent on the short tail window', () => {
  const complete = getCentralityIterationReference(0, 7);
  const exhausted = getCentralityIterationReference(0, 4);
  expect(complete.predecessors[3]).toEqual([1, 2]);
  expect(complete.sigma[5]).toBe(2);
  expect(complete.sigma[3]).toBe(2);
  expect(complete.betweenness[1]).toBe(1.5);
  expect(complete.edgeBetweenness[0]).toBe(1 + 3 / 2);
  expect(complete.converged).toBe(1);
  expect(exhausted.costs[5]).toBe(4);
  expect(exhausted.sigma[5]).toBe(0);
  expect(exhausted.edgeBetweenness[0]).toBe(2);
  expect(complete.edgeBetweenness[2]).toBe(0);
  expect(exhausted.edgeBetweenness[6]).toBe(0);
  expect(exhausted.liveFrontier).toEqual([0]);
  expect(exhausted.iterationLimitReached).toBe(1);
  const cycle = getCentralityIterationReference(8, 7);
  expect(cycle.remaining.slice(8)).toEqual([1, 1, 1]);
  expect(cycle.zeroWeightCycle).toBe(1);
  expect(cycle.iterationLimitReached).toBe(0);
});

it('counts a distinct zero-distance node in outward closeness', () => {
  expect(summarizeIterationCosts([0, 0, 2, Infinity])).toEqual({
    closeness: 1,
    harmonicCloseness: 0.5,
    reachedCount: 3
  });
});

it.each(
  continuationRoutes
)('reuses the default 11-node graphs on a second $route submission', async ({route, create}) => {
  const {graph, device, props, destroy} = build(11, 64, 11);
  const recording = recordContinuationGraphs(device, () => 0);
  let runner: ReturnType<typeof createNetworkCentralityContinuation> | undefined;
  try {
    runner = create(graph, {
      ...props,
      maximumIterations: undefined,
      roundsPerStep: undefined,
      iterationBatch: true
    });
    await runner.runBatch();
    const graphIds = recording.compiledGraphIds.splice(0);
    const dependencyIds = graphIds.filter(id => /-(sigma|delta)(-iteration-\d+)?$/.test(id));
    // Both dependency phases initialize once and run a window. The default budget of 11 rounds
    // fits in one window, so the pilot compiles that exact length for each phase.
    const phases = ['sigma', 'delta'];
    const suffix = route === 'pilot' ? '-iteration-11' : '';
    expect(dependencyIds).toEqual([
      ...phases.map(phase => `network-centrality-continuation-initialize-${phase}`),
      ...phases.map(phase => `network-centrality-continuation-${phase}${suffix}`)
    ]);
    await runner.runBatch();
    expect(recording.compiledGraphIds).toEqual([]);
  } finally {
    runner?.destroy();
    recording.restore();
    destroy();
  }
});

it.each(
  continuationRoutes
)('retries a one-shot $route disposal failure after a short window', async ({route, create}) => {
  const {graph, device, props, destroy} = build(4, 3, 11);
  const failure = new Error('injected sigma graph disposal failure');
  const target = `network-centrality-continuation-sigma${route === 'pilot' ? '-iteration-1' : ''}`;
  const destroyed: string[] = [];
  let readIndex = 0;
  const recording = recordContinuationGraphs(device, () => Number(readIndex++ % 2 === 0), {
    destroy(id) {
      destroyed.push(id);
      if (id === target && destroyed.filter(graphId => graphId === target).length === 1) {
        throw failure;
      }
    }
  });
  let runner: ReturnType<typeof createNetworkCentralityContinuation> | undefined;
  try {
    runner = create(graph, {...props, iterationBatch: true});
    await runner.runBatch();
    expect(recording.compiledGraphIds).toContain(target);
    expect(destroyed).toEqual([]);
    recording.compiledGraphIds.length = 0;
    await runner.runBatch();
    expect(recording.compiledGraphIds).toEqual([]);
    expect(() => runner!.destroy()).toThrow(/runner cleanup failed/);
    await expect(runner.runBatch()).rejects.toThrow(/runner must be idle and not destroyed/);
    expect(() => runner!.destroy()).not.toThrow();
    expect(destroyed.filter(id => id === target)).toHaveLength(2);
    expect(destroyed.filter(id => id.endsWith('-publish'))).toHaveLength(1);
  } finally {
    runner?.destroy();
    recording.restore();
    destroy();
  }
});

it.each(
  continuationRoutes
)('recovers from an encoding error inside the $route sigma submission', async ({
  route,
  create,
  sigma
}) => {
  const {graph, device, props, destroy} = build(4, 3, 11);
  const failure = new Error('injected sigma encoding failure');
  const failureCapture: {encoder?: CommandEncoder} = {};
  let fail = true;
  const recording = recordContinuationGraphs(device, () => 0, {
    encode(id, encoder) {
      const target = route === 'pilot' ? `${sigma}3` : sigma;
      if (!id.endsWith(target) || !fail) return;
      failureCapture.encoder = encoder;
      vi.spyOn(encoder, 'finish');
      fail = false;
      throw failure;
    }
  });
  let runner: ReturnType<typeof createNetworkCentralityContinuation> | undefined;
  try {
    runner = create(graph, {...props, iterationBatch: true});
    await expect(runner.runBatch()).rejects.toBe(failure);
    expect(failureCapture.encoder).toBeDefined();
    expect(failureCapture.encoder!.finish).not.toHaveBeenCalled();
    if (route === 'public') {
      expect(failureCapture.encoder!.destroyed).toBe(true);
      expect(recording.compiledGraphIds.some(id => id.includes('-iteration-'))).toBe(false);
    }
    await expect(runner.runBatch()).resolves.toBeUndefined();
  } finally {
    // The harness can reclaim the pilot encoder captured by the injected failure. The
    // production caller has no such handle until upstream fixes GPUIterationBatch.run().
    failureCapture.encoder?.destroy();
    runner?.destroy();
    recording.restore();
    destroy();
  }
});

it('forwards planner reset words to continuation publication without replacing earlier batches', async () => {
  const configuration = build(4, 1);
  // Exercise the real host runner and parameter writes; shader execution is unavailable here.
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockReturnValue({
    encode() {},
    destroy() {}
  } as unknown as ReturnType<GPUCommandGraph['compile']>);
  const writes = vi.spyOn(GPUParameterBuffer.prototype, 'write');
  const runner = createNetworkCentralityContinuation(configuration.graph, configuration.props);
  try {
    for (const step of planNetworkCentralitySchedule({pivotCount: 3, laneCount: 1})) {
      await runner.runBatch(step);
    }
    await runner.runBatch({reset: false});
    await runner.runBatch({reset: true});
    await runner.runBatch();
    const step = {reset: 1 as 0 | 1};
    const pending = runner.runBatch(step);
    step.reset = 0;
    await pending;
    expect(
      writes.mock.calls.filter(([, offset]) => offset === 1).map(([values]) => values[3])
    ).toEqual([1, 0, 0, 0, 1, 1, 1]);
  } finally {
    runner.destroy();
    compile.mockRestore();
    writes.mockRestore();
    configuration.destroy();
  }
});

it('destroys the command encoder when continuation encoding throws', async () => {
  const configuration = build(4, 2, 4);
  const {graph, device, props} = configuration;
  const failure = new Error('injected continuation encode failure');
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockReturnValue({
    encode() {
      throw failure;
    },
    destroy() {}
  } as unknown as ReturnType<GPUCommandGraph['compile']>);
  const encoder = device.createCommandEncoder();
  const createEncoder = vi.spyOn(device, 'createCommandEncoder').mockReturnValueOnce(encoder);
  const destroyEncoder = vi.spyOn(encoder, 'destroy');
  const finish = vi.spyOn(encoder, 'finish');
  const submit = vi.spyOn(device, 'submit');
  let runner: ReturnType<typeof createNetworkCentralityContinuation> | undefined;
  try {
    runner = createNetworkCentralityContinuation(graph, props);
    await expect(runner.runBatch()).rejects.toBe(failure);
    expect(destroyEncoder).toHaveBeenCalledTimes(1);
    expect(finish).not.toHaveBeenCalled();
    expect(submit).not.toHaveBeenCalled();
  } finally {
    runner?.destroy();
    submit.mockRestore();
    finish.mockRestore();
    destroyEncoder.mockRestore();
    if (!encoder.destroyed) encoder.destroy();
    createEncoder.mockRestore();
    compile.mockRestore();
    configuration.destroy();
  }
});

it('continues closeness on a host with a five-command submission budget', async () => {
  const {graph, device, props, destroy} = build(4, 2, 4);
  const commandBudget = 5;
  const events: (string | string[])[] = [];
  type Encoder = ReturnType<typeof device.createCommandEncoder>;
  const pending = new Map<Encoder, string[]>();
  const finished = new Map<ReturnType<Encoder['finish']>, string[]>();
  const signals = [1, 0];
  const read = vi.fn(async (byteOffset: number, byteLength: number) => {
    expect([byteOffset, byteLength]).toEqual([0, 4]);
    events.push('read');
    return new Uint8Array(Uint32Array.of(signals.shift()!).buffer);
  });
  const createBuffer = device.createBuffer.bind(device);
  const buffers = vi.spyOn(device, 'createBuffer').mockImplementation(bufferProps => {
    const buffer = createBuffer(bufferProps);
    if (
      bufferProps &&
      'id' in bufferProps &&
      bufferProps.id === 'network-centrality-continuation-signal'
    ) {
      buffer.readAsync = read;
    }
    return buffer;
  });
  const createEncoder = device.createCommandEncoder.bind(device);
  const encoders = vi.spyOn(device, 'createCommandEncoder').mockImplementation(() => {
    const encoder = createEncoder();
    const commands: string[] = [];
    pending.set(encoder, commands);
    const finish = encoder.finish.bind(encoder);
    vi.spyOn(encoder, 'finish').mockImplementation(() => {
      const commandBuffer = finish();
      finished.set(commandBuffer, commands);
      return commandBuffer;
    });
    vi.spyOn(encoder, 'beginComputePass').mockReturnValue({
      props: {},
      end() {},
      dispatch() {},
      dispatchIndirect() {},
      pushDebugGroup() {},
      popDebugGroup() {}
    } as unknown as ReturnType<typeof encoder.beginComputePass>);
    return encoder;
  });
  const submissions = vi.spyOn(device, 'submit').mockImplementation(commandBuffer => {
    const commands = finished.get(commandBuffer!)!;
    if (commands.length > commandBudget) {
      throw new Error(`submission has ${commands.length} commands, budget is ${commandBudget}`);
    }
    events.push(commands);
  });
  const compile = GPUCommandGraph.prototype.compile;
  const compilation = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementation(function (
    this: GPUCommandGraph
  ) {
    const nodes = getDeclaredNodes({graph: this} as KernelAuditContext) as GPUCommandNode[];
    for (const node of nodes) {
      if (node.type === 'compute') {
        node.compile = () => ({
          encode({commandEncoder, computePass}) {
            computePass.dispatch(1);
            pending.get(commandEncoder)!.push(node.id);
          }
        });
      } else {
        node.compile = () => ({
          encode({commandEncoder}: {commandEncoder: Encoder}) {
            pending.get(commandEncoder)!.push(node.id);
          }
        });
      }
    }
    return compile.call(this);
  });
  let runner: ReturnType<typeof createNetworkCentralityContinuation> | undefined;
  try {
    runner = createNetworkCentralityContinuation(graph, {
      ...props,
      output: {closeness: props.output.closeness}
    });
    await runner.runBatch();
    expect(events.map(event => (typeof event === 'string' ? event : event.length))).toEqual([
      3,
      5,
      'read',
      2,
      5,
      'read',
      2
    ]);
    const carry = events[3];
    const continued = events[4];
    expect(carry).toEqual(expect.arrayContaining(['network-centrality-continuation-carry']));
    expect(continued).toEqual(expect.arrayContaining(['network-centrality-continuation-search-0']));
    expect(read).toHaveBeenCalledTimes(2);
  } finally {
    runner?.destroy();
    compilation.mockRestore();
    submissions.mockRestore();
    encoders.mockRestore();
    buffers.mockRestore();
    destroy();
  }
});

for (const separateHandles of [false, true]) {
  it(`encodes packed continuation fields with ${separateHandles ? 'separate' : 'shared'} caller import handles`, () => {
    const configuration = build(4096, 1);
    const packed = createOutputBuffer(configuration.device, 4352);
    const shared = importGraphBuffer(configuration.graph, 'packed-output', packed, 'uint32');
    let serial = 0;
    const field = <Format extends 'float32' | 'uint32'>(
      format: Format,
      length: number,
      byteOffset: number
    ) => {
      const handle = separateHandles
        ? importGraphBuffer(configuration.graph, `packed-field-${serial++}`, packed, format).buffer
        : shared.buffer;
      return configuration.graph.createDataView(handle, {format, length, byteOffset});
    };
    const output = {
      betweenness: field('float32', 2051, 0),
      edgeBetweenness: field('float32', 2050, 8204),
      closeness: field('float32', 1, 16640),
      harmonicCloseness: field('float32', 1, 16896),
      reachedCounts: field('uint32', 1, 17152),
      status: {
        converged: field('uint32', 1, 17156),
        zeroWeightCycle: field('uint32', 1, 17160),
        iterationLimitReached: field('uint32', 1, 17164),
        approximation: field('uint32', 1, 17168)
      }
    };
    const schedule = createCentralityContinuationGraphs(configuration.graph, {
      ...configuration.props,
      output
    });
    try {
      for (const graph of Object.values(schedule.graphs)) {
        // Keep real resource declarations and luma.gl import resolution. Only GPU execution is
        // replaced: NullDevice has no compute pipeline or pass implementation.
        const nodes = getDeclaredNodes({graph} as KernelAuditContext) as GPUCommandNode[];
        for (const node of nodes) {
          if (node.type === 'compute')
            node.compile = () => ({
              encode({computePass}) {
                computePass.dispatch(1);
              }
            });
          else node.compile = () => ({encode() {}});
        }
        const compiled = graph.compile();
        const encoder = configuration.device.createCommandEncoder();
        const endPass = vi.fn();
        vi.spyOn(encoder, 'beginComputePass').mockReturnValue({
          props: {},
          end: endPass,
          dispatch() {},
          dispatchIndirect() {},
          pushDebugGroup() {},
          popDebugGroup() {}
        } as unknown as ReturnType<typeof encoder.beginComputePass>);
        try {
          expect(() => compiled.encode(encoder, {parameters: undefined})).not.toThrow();
          expect(endPass).toHaveBeenCalled();
          const packedViews = nodes.flatMap(node =>
            (node.resources ?? []).flatMap(resource =>
              'buffer' in resource &&
              'buffer' in resource.buffer &&
              resource.buffer.buffer.defaultBuffer === packed
                ? [resource.buffer]
                : []
            )
          );
          expect(new Set(packedViews.map(view => view.buffer)).size).toBeLessThanOrEqual(1);
          if (graph === schedule.graphs['publish']) {
            // Every independent logical field survives rebinding at its original byte offset.
            expect(new Set(packedViews.map(view => view.byteOffset))).toEqual(
              new Set([0, 8204, 16640, 16896, 17152, 17156, 17160, 17164, 17168])
            );
          }
        } finally {
          compiled.destroy();
          encoder.destroy();
        }
      }
    } finally {
      schedule.destroy();
      packed.destroy();
      configuration.destroy();
    }
  });
}

it('continues search and both dependency phases on a path longer than 1024 hops', async () => {
  const nodeCount = 2051;
  const distances = new Float64Array(nodeCount).fill(Infinity);
  const sigma = new Float64Array(nodeCount);
  const delta = new Float64Array(nodeCount);
  let frontier: number[] = [];
  let steps = 0;
  const completed = await runCentralityContinuationPhases({
    maximumIterations: nodeCount,
    roundsPerStep: 64,
    hasBetweenness: true,
    initialize(phase) {
      frontier = [phase === 'delta' ? nodeCount - 1 : 0];
      if (phase === 'search') distances[0] = 0;
      if (phase === 'sigma') sigma[0] = 1;
    },
    async execute(phase, roundCount, carry) {
      steps++;
      if (steps % 33 === 1) expect(carry).toBe(false);
      for (let round = 0; round < roundCount; round++) {
        const next: number[] = [];
        for (const node of frontier) {
          if (phase === 'search' && node + 1 < nodeCount) {
            distances[node + 1] = distances[node] + 1;
            next.push(node + 1);
          }
          if (phase === 'sigma' && node + 1 < nodeCount) {
            sigma[node + 1] = sigma[node];
            next.push(node + 1);
          }
          if (phase === 'delta' && node > 0) {
            delta[node - 1] = (sigma[node - 1] / sigma[node]) * (1 + delta[node]);
            next.push(node - 1);
          }
        }
        frontier = next;
      }
      return frontier.length;
    }
  });
  expect(completed).toEqual([true, true, true]);
  expect(steps).toBe(3 * Math.ceil(nodeCount / 64));
  for (let node = 0; node < nodeCount; node++) {
    expect(distances[node]).toBe(node);
    expect(sigma[node]).toBe(1);
    expect(delta[node]).toBe(nodeCount - node - 1);
  }
});

it('keeps graph, shader and pipeline counts independent of the total round budget', () => {
  const configurations = [build(64), build(4096)];
  const schedules = configurations.map(configuration =>
    createCentralityContinuationGraphs(configuration.graph, configuration.props)
  );
  try {
    const collect = (index: number) =>
      Object.values(schedules[index].graphs).flatMap(graph =>
        getDeclaredNodes({graph} as KernelAuditContext)
      );
    const first = collect(0),
      long = collect(1);
    expect(long.length).toBe(first.length);
    expect(long.length).toBe(schedules[1].estimatedCommandNodeCount);
    expect(getGPUCommandNodePipelineKeys(long)).toEqual(getGPUCommandNodePipelineKeys(first));
    const unique = new Map(
      getGPUCommandNodeKernelSources(long).map(kernel => [
        kernel.source + JSON.stringify(kernel.constants),
        kernel
      ])
    );
    for (const kernel of unique.values())
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    expect(new Set(getGPUCommandNodeKernelSources(first).map(kernel => kernel.source))).toEqual(
      new Set([...unique.values()].map(kernel => kernel.source))
    );
    for (const phase of ['search', 'sigma', 'delta']) {
      const nodes = getDeclaredNodes({graph: schedules[1].graphs[phase]} as KernelAuditContext);
      expect(
        getGPUCommandNodePipelineKeys(nodes, {idPattern: new RegExp(`-${phase}-\\d+$`)}).size
      ).toBe(1);
    }
  } finally {
    for (const schedule of schedules) schedule.destroy();
    for (const configuration of configurations) configuration.destroy();
  }
});

it('preflights derived persistent bindings before allocating any device buffer', () => {
  const configuration = build(4096);
  Object.defineProperty(configuration.device.limits, 'maxStorageBufferBindingSize', {
    value: 30_000
  });
  const allocate = vi.spyOn(configuration.device, 'createBuffer');
  try {
    expect(() =>
      createCentralityContinuationGraphs(configuration.graph, configuration.props)
    ).toThrow(/adjacency needs/);
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    configuration.destroy();
  }
});

it('retains ownership and shape checks for unused vertex-only geometry in continuation', () => {
  const configuration = build(4096);
  const positions = configuration.graph.createDataView(
    configuration.graph.createTransientBuffer({
      id: 'unused-vertex-geometry',
      byteLength: 2051 * 8,
      usage: Buffer.VERTEX
    }),
    {format: 'float32x2', length: 2051}
  );
  const schedule = createCentralityContinuationGraphs(configuration.graph, {
    ...configuration.props,
    topology: {...configuration.props.topology, nodePositions: positions}
  });
  try {
    expect(Object.keys(schedule.graphs)).toHaveLength(8);
  } finally {
    schedule.destroy();
    configuration.destroy();
  }
});

it('counts optional-output graphs exactly and validates numeric bounds before allocation', () => {
  const configuration = build(4096, 1);
  const {output} = configuration.props;
  try {
    for (const subset of [
      {closeness: output.closeness, status: {approximation: output.status.approximation}},
      {edgeBetweenness: output.edgeBetweenness, status: {converged: output.status.converged}},
      output
    ]) {
      const schedule = createCentralityContinuationGraphs(configuration.graph, {
        ...configuration.props,
        output: subset
      });
      try {
        const count = Object.values(schedule.graphs).reduce(
          (total, graph) => total + getDeclaredNodes({graph} as KernelAuditContext).length,
          0
        );
        expect(count).toBe(schedule.estimatedCommandNodeCount);
      } finally {
        schedule.destroy();
      }
    }
    const allocate = vi.spyOn(configuration.device, 'createBuffer');
    for (const maximumIterations of [0, Infinity, 0xffffffff])
      expect(() =>
        createCentralityContinuationGraphs(configuration.graph, {
          ...configuration.props,
          maximumIterations
        })
      ).toThrow(/maximumIterations/);
    for (const roundsPerStep of [0, NaN, 1024])
      expect(() =>
        createCentralityContinuationGraphs(configuration.graph, {
          ...configuration.props,
          roundsPerStep
        })
      ).toThrow(/roundsPerStep/);
    expect(() =>
      createCentralityContinuationGraphs(configuration.graph, {
        ...configuration.props,
        betweennessScale: Infinity
      })
    ).toThrow(/betweennessScale/);
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    configuration.destroy();
  }
});

it('rejects the closeness invocation overflow before persistent allocation or graph mutation', () => {
  const device = createNullWebGPUDevice(),
    graph = new GPUCommandGraph(device);
  const topology = {
    offsets: createTransientView(graph, 'offsets', 'uint32', 2),
    neighbors: createTransientView(graph, 'neighbors', 'uint32', 0),
    weights: createTransientView(graph, 'weights', 'float32', 0)
  };
  const props = {
    topology,
    reverseTopology: topology,
    pivotNodes: createTransientView(graph, 'pivots', 'uint32', 16_777_216),
    laneCount: 16_777_216,
    output: {closeness: createTransientView(graph, 'closeness', 'float32', 16_777_216)}
  };
  const mutations = [
    vi.spyOn(device, 'createBuffer'),
    vi.spyOn(graph, 'createTransientBuffer'),
    vi.spyOn(graph, 'createDataView'),
    vi.spyOn(graph, 'add')
  ];
  expect(() => createCentralityContinuationGraphs(graph, props)).toThrow(
    /laneCount for closeness outputs must be at most 16777215/
  );
  for (const mutation of mutations) expect(mutation).not.toHaveBeenCalled();
});

for (const failure of ['allocation', 'declaration'] as const) {
  it(`cleans up all owned resources after a continuation ${failure} error`, () => {
    const configuration = build(4096);
    const created: Buffer[] = [];
    const allocate = configuration.device.createBuffer.bind(configuration.device);
    const allocationSpy = vi
      .spyOn(configuration.device, 'createBuffer')
      .mockImplementation(props => {
        if (failure === 'allocation' && created.length === 2)
          throw new Error('injected allocation failure');
        const buffer = allocate(props);
        vi.spyOn(buffer, 'destroy');
        created.push(buffer);
        return buffer;
      });
    const declarationSpy =
      failure === 'declaration'
        ? vi.spyOn(GPUCommandGraph.prototype, 'add').mockImplementation(() => {
            throw new Error('injected declaration failure');
          })
        : undefined;
    try {
      expect(() =>
        createCentralityContinuationGraphs(configuration.graph, configuration.props)
      ).toThrow(/injected .* failure/);
      expect(created.length).toBeGreaterThan(0);
      for (const buffer of created) expect(buffer.destroy).toHaveBeenCalledTimes(1);
    } finally {
      allocationSpy.mockRestore();
      declarationSpy?.mockRestore();
      configuration.destroy();
    }
  });
}

it('checks actual CSR STORAGE usage before persistent allocation', () => {
  const configuration = build(4096);
  const weights = configuration.device.createBuffer({byteLength: 2050 * 4, usage: Buffer.VERTEX});
  const view = importGraphBuffer(configuration.graph, 'vertex-only-weights', weights, 'float32');
  const allocate = vi.spyOn(configuration.device, 'createBuffer');
  try {
    expect(() =>
      createCentralityContinuationGraphs(configuration.graph, {
        ...configuration.props,
        topology: {...configuration.props.topology, weights: view}
      })
    ).toThrow(/usage must include Buffer.STORAGE/);
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    weights.destroy();
    configuration.destroy();
  }
});

it('direct, scheduled and continued centrality reject oversized bindings before transient creation', async () => {
  const {GPUNetworkCentrality} = await import(
    '../../../src/gpu-network/network-centrality/gpu-network-centrality'
  );
  const {GPUNetworkCentralityScheduleStep} = await import(
    '../../../src/gpu-network/network-centrality/gpu-network-centrality-schedule-step'
  );
  const configuration = build(4, 1);
  const reset = createTransientView(configuration.graph, 'schedule-reset', 'uint32', 1);
  Object.defineProperty(configuration.device.limits, 'maxStorageBufferBindingSize', {
    value: 30_000
  });
  const mutations = [
    vi.spyOn(configuration.graph, 'createTransientBuffer'),
    vi.spyOn(configuration.device, 'createBuffer'),
    vi.spyOn(configuration.graph, 'add')
  ];
  try {
    for (const declare of [
      () => new GPUNetworkCentrality(configuration.props).getCommandNodes(configuration.graph),
      () =>
        new GPUNetworkCentralityScheduleStep({...configuration.props, reset}).getCommandNodes(
          configuration.graph
        ),
      () => createCentralityContinuationGraphs(configuration.graph, configuration.props)
    ]) {
      expect(declare).toThrow(/adjacency needs/);
      for (const mutation of mutations) expect(mutation).not.toHaveBeenCalled();
    }
  } finally {
    for (const mutation of mutations) mutation.mockRestore();
    configuration.destroy();
  }
});

it('scheduled publication admits adjacent status scalars while direct co-bound status rejects them', async () => {
  const {GPUNetworkCentrality} = await import(
    '../../../src/gpu-network/network-centrality/gpu-network-centrality'
  );
  const {GPUNetworkCentralityScheduleStep} = await import(
    '../../../src/gpu-network/network-centrality/gpu-network-centrality-schedule-step'
  );
  const configuration = build(4, 1);
  const packed = createOutputBuffer(configuration.device, 4);
  const imported = importGraphBuffer(configuration.graph, 'adjacent-status', packed, 'uint32');
  const status = Object.fromEntries(
    ['converged', 'zeroWeightCycle', 'iterationLimitReached', 'approximation'].map(
      (name, index) => [
        name,
        configuration.graph.createDataView(imported.buffer, {
          format: 'uint32' as const,
          length: 1,
          byteOffset: index * 4
        })
      ]
    )
  );
  const props = {...configuration.props, output: {...configuration.props.output, status}};
  const reset = createTransientView(configuration.graph, 'schedule-reset', 'uint32', 1);
  try {
    expect(() => new GPUNetworkCentrality(props)).toThrow(/overlap/);
    const step = new GPUNetworkCentralityScheduleStep({...props, reset});
    const nodes = step.getCommandNodes(configuration.graph);
    expect(nodes.length).toBe(step.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.includes('-merge-'))).toHaveLength(6);
  } finally {
    packed.destroy();
    configuration.destroy();
  }
});

it('retains a dynamic pivot import and its logical range after growth', () => {
  const configuration = build(4, 1);
  const pivots = new DynamicBuffer(configuration.device, {
    byteLength: 4,
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const handle = configuration.graph.importBuffer(
    {id: 'dynamic-pivots', byteLength: 4, usage: Buffer.STORAGE | Buffer.COPY_DST},
    pivots
  );
  const pivotNodes = configuration.graph.createDataView(handle, {format: 'uint32', length: 1});
  const imports = vi.spyOn(GPUCommandGraph.prototype, 'importBuffer');
  const schedule = createCentralityContinuationGraphs(configuration.graph, {
    ...configuration.props,
    pivotNodes
  });
  try {
    const retained = imports.mock.results
      .filter(result => result.type === 'return')
      .map(result => result.value)
      .filter(handle => handle.defaultBuffer === pivots);
    expect(retained.length).toBeGreaterThan(0);
    pivots.resize({byteLength: 8});
    pivots.write(Uint32Array.of(1));
    expect(
      retained.every(handle => handle.defaultBuffer === pivots && handle.byteLength === 4)
    ).toBe(true);
  } finally {
    schedule.destroy();
    imports.mockRestore();
    pivots.destroy();
    configuration.destroy();
  }
});

it('B5 retains shared logical import capacity with an overallocated offset pivot', () => {
  const configuration = build(4, 1);
  const pivots = new DynamicBuffer(configuration.device, {
    byteLength: 32,
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const handle = configuration.graph.importBuffer(
    {id: 'offset-dynamic-pivots', byteLength: 8, usage: Buffer.STORAGE | Buffer.COPY_DST},
    pivots
  );
  const pivotNodes = configuration.graph.createDataView(handle, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const imports = vi.spyOn(GPUCommandGraph.prototype, 'importBuffer');
  const schedule = createCentralityContinuationGraphs(configuration.graph, {
    ...configuration.props,
    pivotNodes
  });
  try {
    const retained = imports.mock.results
      .filter(result => result.type === 'return')
      .map(result => result.value)
      .filter(handle => handle.defaultBuffer === pivots);
    expect(retained.length).toBeGreaterThan(0);
    expect(retained.map(handle => handle.byteLength)).toEqual(retained.map(() => 8));
    pivots.resize({byteLength: 8});
    pivots.write(Uint32Array.of(1), 4);
    expect(retained.every(handle => handle.byteLength <= pivots.byteLength)).toBe(true);
  } finally {
    schedule.destroy();
    imports.mockRestore();
    pivots.destroy();
    configuration.destroy();
  }
});
