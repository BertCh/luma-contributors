// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {CPUNetworkCirculationOperation} from '../../../../src/gpu-network/network-optimization/network-circulation/cpu-network-circulation-operation';
import {GPUNetworkCirculation} from '../../../../src/gpu-network/network-optimization/network-circulation/gpu-network-circulation';
import {
  GPUNetworkCirculationOperation,
  type NetworkCirculationOperationProps
} from '../../../../src/gpu-network/network-optimization/network-circulation/gpu-network-circulation-operation';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {
  runOperationGraph,
  type OperationGraphInput
} from '../../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {
  decodeCirculationCost,
  DISCONNECTED_CYCLES,
  enumerateCirculations,
  INFEASIBLE,
  NEGATIVE_CYCLE_WITH_TAIL,
  POSITIVE_LOWER_BOUND_REROUTE,
  POSITIVE_OBJECTIVE_CARRY,
  REVERSE_COST_REROUTE,
  REVERSE_FEASIBILITY_REROUTE,
  ZERO_COST_CYCLE,
  type CirculationScene
} from './network-circulation-oracle';

const STATUS_VALUES = {
  complete: 'complete',
  converged: 'converged',
  invalidCount: 'invalidCount',
  iterationCount: 'iterationCount',
  iterationLimitReached: 'iterationLimitReached'
} as const;

async function runCirculation(device: Device, scene: CirculationScene, maximumIterations: number) {
  const inputs: Record<string, OperationGraphInput> = {
    edges: {format: 'uint32x2', values: scene.edges},
    capacities: {format: 'uint32', values: scene.capacities},
    costs: {format: 'sint32', values: scene.costs}
  };
  if (scene.lowerBounds) inputs['lowerBounds'] = {format: 'uint32', values: scene.lowerBounds};
  const props: NetworkCirculationOperationProps = {
    nodeCount: scene.nodeCount,
    edgeCount: scene.capacities.length,
    maximumIterations,
    edges: 'edges',
    capacities: 'capacities',
    costs: 'costs',
    lowerBounds: scene.lowerBounds ? 'lowerBounds' : undefined,
    output: {flow: 'flow', exactCost: 'exactCost', validity: 'validity', status: STATUS_VALUES}
  };
  const outputs = ['flow', 'exactCost', 'validity', ...Object.values(STATUS_VALUES)];
  const gpu = await runOperationGraph(device, {
    inputs,
    operations: [new GPUNetworkCirculationOperation(props)],
    outputs
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    operations: [new CPUNetworkCirculationOperation(props)],
    outputs
  });
  expect(gpu).toEqual(cpu);
  return gpu;
}

it.each([
  ['disconnected cycles and original edge identity', DISCONNECTED_CYCLES, 7, 2],
  ['negative cycle upstream of the last improved vertex', NEGATIVE_CYCLE_WITH_TAIL, 1, 1],
  ['reverse residual arc above a lower bound', REVERSE_COST_REROUTE, 2, 2],
  ['reverse feasibility path after a greedy first augmentation', REVERSE_FEASIBILITY_REROUTE, 2, 2],
  ['neutral cycle left unchanged at zero budget', ZERO_COST_CYCLE, 0, 0]
] as const)('network circulation certifies %s', async (_name, scene, maximumIterations, iterationCount) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const optimum = enumerateCirculations(scene);
  const rows = await runCirculation(device, scene, maximumIterations);
  expect(optimum.solutions).toContainEqual(Array.from(rows['flow']));
  expect(decodeCirculationCost(rows['exactCost'])).toBe(optimum.objective);
  expect(rows['validity']).toEqual(Uint32Array.of(1));
  expect(rows['complete']).toEqual(Uint32Array.of(1));
  expect(rows['converged']).toEqual(Uint32Array.of(1));
  expect(rows['invalidCount']).toEqual(Uint32Array.of(0));
  expect(rows['iterationLimitReached']).toEqual(Uint32Array.of(0));
  expect(rows['iterationCount']).toEqual(Uint32Array.of(iterationCount));
});

it('changes flow on a positive nonfixed lower bound and stops its reverse residual at that bound', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  expect(enumerateCirculations(POSITIVE_LOWER_BOUND_REROUTE)).toEqual({
    objective: 9n,
    solutions: [[3, 1, 2]]
  });
  for (const [maximumIterations, flow, cost, complete] of [
    [1, [3, 3, 0], 21n, 0],
    [2, [3, 1, 2], 9n, 1]
  ] as const) {
    const rows = await runCirculation(device, POSITIVE_LOWER_BOUND_REROUTE, maximumIterations);
    expect(Array.from(rows['flow'])).toEqual(flow);
    expect(decodeCirculationCost(rows['exactCost'])).toBe(cost);
    expect(rows['validity']).toEqual(Uint32Array.of(1));
    expect(rows['complete']).toEqual(Uint32Array.of(complete));
    expect(rows['iterationCount']).toEqual(Uint32Array.of(maximumIterations));
    expect(rows['iterationLimitReached']).toEqual(Uint32Array.of(1 - complete));
  }
});

it('finds a negative self-loop on the last vertex of a sparse reference graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    nodeCount: 128,
    edges: Uint32Array.of(127, 127),
    capacities: Uint32Array.of(1),
    costs: Int32Array.of(-1)
  };
  for (const maximumIterations of [0, 1]) {
    const rows = await runCirculation(device, scene, maximumIterations);
    expect(rows['flow']).toEqual(Uint32Array.of(maximumIterations));
    expect(decodeCirculationCost(rows['exactCost'])).toBe(-BigInt(maximumIterations));
    expect(rows['validity']).toEqual(Uint32Array.of(1));
    expect(rows['complete']).toEqual(Uint32Array.of(maximumIterations));
    expect(rows['iterationLimitReached']).toEqual(Uint32Array.of(1 - maximumIterations));
  }
});

it('distinguishes an imbalanced budget exit, feasible incumbent and proof of infeasibility', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [maximumIterations, flow, cost] of [
    [0, [2, 0, 0, 0], 10n],
    [1, [2, 2, 0, 0], 24n]
  ] as const) {
    const rows = await runCirculation(device, REVERSE_COST_REROUTE, maximumIterations);
    expect(Array.from(rows['flow'])).toEqual(flow);
    expect(decodeCirculationCost(rows['exactCost'])).toBe(cost);
    expect(rows['validity']).toEqual(Uint32Array.of(maximumIterations));
    expect(rows['complete']).toEqual(Uint32Array.of(0));
    expect(rows['iterationCount']).toEqual(Uint32Array.of(maximumIterations));
    expect(rows['iterationLimitReached']).toEqual(Uint32Array.of(1));
  }
  expect(enumerateCirculations(INFEASIBLE).solutions).toHaveLength(0);
  const rows = await runCirculation(device, INFEASIBLE, 1);
  expect(rows['flow']).toEqual(Uint32Array.of(2, 1));
  expect(rows['validity']).toEqual(Uint32Array.of(0));
  expect(rows['complete']).toEqual(Uint32Array.of(1));
  expect(rows['converged']).toEqual(Uint32Array.of(1));
  expect(rows['iterationLimitReached']).toEqual(Uint32Array.of(0));
  expect(rows['invalidCount']).toEqual(Uint32Array.of(0));
});

it('publishes signed exact objective words beyond one uint32 in both directions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const unitCost of [-32767, 32767]) {
    const rows = await runCirculation(
      device,
      {
        nodeCount: 1,
        edges: Uint32Array.of(0, 0),
        capacities: Uint32Array.of(0xffffff),
        costs: Int32Array.of(unitCost),
        lowerBounds: Uint32Array.of(unitCost > 0 ? 0xffffff : 0)
      },
      1
    );
    expect(rows['flow']).toEqual(Uint32Array.of(0xffffff));
    expect(rows['validity']).toEqual(Uint32Array.of(1));
    expect(rows['complete']).toEqual(Uint32Array.of(1));
    expect(decodeCirculationCost(rows['exactCost'])).toBe(0xffffffn * BigInt(unitCost));
  }
  const rows = await runCirculation(
    device,
    {
      nodeCount: 1,
      edges: Uint32Array.of(0, 0, 0, 0),
      capacities: Uint32Array.of(0x800000, 0x7fffff),
      costs: Int32Array.of(32767, -32766),
      lowerBounds: Uint32Array.of(0x800000, 0)
    },
    1
  );
  expect(rows['flow']).toEqual(Uint32Array.of(0x800000, 0x7fffff));
  expect(decodeCirculationCost(rows['exactCost'])).toBe(0x800000n + 32766n);

  const carry = await runCirculation(device, POSITIVE_OBJECTIVE_CARRY, 0);
  expect(carry['flow']).toEqual(Uint32Array.of(131_072, 131_072));
  expect(carry['exactCost']).toEqual(Uint32Array.of(0, 1));
  expect(carry['complete']).toEqual(Uint32Array.of(1));
});

it('replays offset bindings with fresh input, flags, and output guard words', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const scene = REVERSE_COST_REROUTE;
  const guard = 0xdecafbad;
  const buffers: ReturnType<typeof createOutputBuffer>[] = [];
  function createOffsetInput<Format extends 'uint32' | 'uint32x2' | 'sint32'>(
    id: string,
    format: Format,
    words: Uint32Array | Int32Array
  ) {
    const prefixed = new Uint32Array(words.length + 1);
    prefixed[0] = guard;
    prefixed.set(words, 1);
    const buffer = createInputBuffer(device, prefixed);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {
      format,
      byteOffset: 4,
      length: words.length / (format === 'uint32x2' ? 2 : 1)
    });
    return {view, buffer};
  }
  function createOffsetOutput<Format extends 'uint32' | 'uint32x2'>(
    id: string,
    format: Format,
    length: number
  ): {view: GraphDataView<Format>; read: () => Promise<number[]>} {
    const wordCount = length * (format === 'uint32x2' ? 2 : 1);
    const buffer = createOutputBuffer(device, wordCount + 2);
    buffers.push(buffer);
    buffer.write(new Uint32Array(wordCount + 2).fill(guard));
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, byteOffset: 4, length});
    return {
      view,
      async read() {
        const data = await readUint32(buffer);
        expect([data[0], data[wordCount + 1]]).toEqual([guard, guard]);
        return data.slice(1, -1);
      }
    };
  }

  try {
    const edges = createOffsetInput('edges', 'uint32x2', scene.edges);
    const costs = createOffsetInput('costs', 'sint32', scene.costs);
    const capacities = createOffsetInput('capacities', 'uint32', scene.capacities);
    const lowerBounds = createOffsetInput('lower', 'uint32', scene.lowerBounds!);
    const flow = createOffsetOutput('flow', 'uint32', 4);
    const objective = createOffsetOutput('cost-out', 'uint32x2', 1);
    const validity = createOffsetOutput('validity', 'uint32', 1);
    const complete = createOffsetOutput('complete', 'uint32', 1);
    const invalidCount = createOffsetOutput('invalidCount', 'uint32', 1);
    const iterationCount = createOffsetOutput('iterationCount', 'uint32', 1);
    const iterationLimitReached = createOffsetOutput('iterationLimitReached', 'uint32', 1);
    const converged = createOffsetOutput('converged', 'uint32', 1);
    graph.add(
      new GPUNetworkCirculation({
        nodeCount: 3,
        edges: edges.view,
        costs: costs.view,
        capacities: capacities.view,
        lowerBounds: lowerBounds.view,
        maximumIterations: 2,
        output: {
          flow: flow.view,
          exactCost: objective.view,
          validity: validity.view,
          status: {
            complete: complete.view,
            invalidCount: invalidCount.view,
            iterationCount: iterationCount.view,
            iterationLimitReached: iterationLimitReached.view,
            converged: converged.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const [updatedCapacity, updatedCost, expectedFlow, expectedCost, flags] of [
        [scene.capacities, scene.costs, [2, 0, 2, 2], 12n, [1, 1, 0, 2, 0, 1]],
        [Uint32Array.of(2, 0, 2, 1), scene.costs, [2, 0, 1, 1], 11n, [0, 1, 0, 1, 0, 1]],
        [
          scene.capacities,
          Int32Array.of(5, 7, 0, -0x80000000),
          [0, 0, 0, 0],
          0n,
          [0, 0, 1, 0, 0, 0]
        ],
        [scene.capacities, scene.costs, [2, 0, 2, 2], 12n, [1, 1, 0, 2, 0, 1]]
      ] as const) {
        capacities.buffer.write(updatedCapacity, 4);
        costs.buffer.write(updatedCost, 4);
        submitGraph(device, compiled);
        expect(await flow.read()).toEqual(expectedFlow);
        expect(decodeCirculationCost(await objective.read())).toBe(expectedCost);
        const statuses = [
          validity,
          complete,
          invalidCount,
          iterationCount,
          iterationLimitReached,
          converged
        ];
        expect((await Promise.all(statuses.map(status => status.read()))).flat()).toEqual(flags);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});

it('publishes the empty circulation without binding empty edge views', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const scene = {
    nodeCount: 1,
    edges: new Uint32Array(),
    capacities: new Uint32Array(),
    costs: new Int32Array()
  };
  const oracle = enumerateCirculations(scene);
  const rows = await runCirculation(device, scene, 0);
  expect(rows['flow']).toEqual(new Uint32Array());
  expect(rows['validity']).toEqual(Uint32Array.of(1));
  expect(rows['complete']).toEqual(Uint32Array.of(1));
  expect(decodeCirculationCost(rows['exactCost'])).toBe(oracle.objective);

  const graph = new GPUCommandGraph(device);
  const buffers: ReturnType<typeof createOutputBuffer>[] = [];
  function bindOutput<Format extends 'uint32' | 'uint32x2'>(id: string, format: Format) {
    const wordCount = format === 'uint32x2' ? 2 : 1;
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    buffer.write(new Uint32Array(wordCount).fill(0xdecafbad));
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length: 1})};
  }
  try {
    const objective = bindOutput('exact-cost', 'uint32x2');
    const validity = bindOutput('validity', 'uint32');
    const complete = bindOutput('complete', 'uint32');
    const converged = bindOutput('converged', 'uint32');
    const invalidCount = bindOutput('invalid-count', 'uint32');
    const iterationCount = bindOutput('iteration-count', 'uint32');
    const iterationLimitReached = bindOutput('iteration-limit-reached', 'uint32');
    const contributor = new GPUNetworkCirculation({
      nodeCount: 1,
      maximumIterations: 0,
      edges: createTransientView(graph, 'edges', 'uint32x2', 0),
      capacities: createTransientView(graph, 'capacities', 'uint32', 0),
      costs: createTransientView(graph, 'costs', 'sint32', 0),
      output: {
        flow: createTransientView(graph, 'flow', 'uint32', 0),
        exactCost: objective.view,
        validity: validity.view,
        status: {
          complete: complete.view,
          converged: converged.view,
          invalidCount: invalidCount.view,
          iterationCount: iterationCount.view,
          iterationLimitReached: iterationLimitReached.view
        }
      }
    });
    expect(contributor.estimatedCommandNodeCount).toBe(1);
    graph.add(contributor);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readUint32(objective.buffer)).toEqual([0, 0]);
      expect(await readUint32(validity.buffer)).toEqual([1]);
      expect(await readUint32(complete.buffer)).toEqual([1]);
      expect(await readUint32(converged.buffer)).toEqual([1]);
      expect(await readUint32(invalidCount.buffer)).toEqual([0]);
      expect(await readUint32(iterationCount.buffer)).toEqual([0]);
      expect(await readUint32(iterationLimitReached.buffer)).toEqual([0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
