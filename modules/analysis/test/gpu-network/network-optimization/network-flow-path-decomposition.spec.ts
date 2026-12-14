// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {CPUNetworkFlowOperation} from '../../../src/gpu-network/network-optimization/cpu-network-flow-operation';
import {GPUNetworkFlow} from '../../../src/gpu-network/network-optimization/gpu-network-flow';
import {GPUNetworkFlowOperation} from '../../../src/gpu-network/network-optimization/gpu-network-flow-operation';
import {createParallelNetworkFlowPathNodes} from '../../../src/gpu-network/network-optimization/network-flow-path-decomposition';
import {resolveNetworkFlowPathDecomposition} from '../../../src/gpu-network/network-optimization/network-flow-path-decomposition-parameters';
import {createNetworkFlowPathIterationCountNode} from '../../../src/gpu-network/network-optimization/network-flow-paths';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CYCLIC_EDGES,
  CYCLIC_FLOW,
  enumerateFlowPaths,
  LAYERED_EDGES,
  LAYERED_FLOW,
  MERGE_EDGES,
  MERGE_FLOW,
  reconstructFlowFromPaths
} from './network-flow-path-decomposition-oracle';
import {
  getPathDecompositionOperationProps,
  getPathDecompositionOutputs
} from './network-flow-path-decomposition.test-utils';
import {createOptimizationHarness} from './optimization-test-harness';

for (const [name, maximumIterations, maximumSearchDepth, maximumAugmentations, pathCount] of [
  ['zero extraction budget', 0, 3, 8, 0],
  ['one extraction leaves a feasible prefix', 1, 3, 8, 1],
  ['depth is one hop below the first path', 2, 2, 8, 0],
  ['solver budget leaves an incumbent', 2, 3, 1, 1]
] as const) {
  it(`parallel flow decomposition reports ${name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const solverComplete = maximumAugmentations !== 1;
    const flow = solverComplete ? MERGE_FLOW : Uint32Array.of(0, 5, 5, 0, 5, 0, 0);
    const expected = enumerateFlowPaths({
      nodeCount: 5,
      edges: MERGE_EDGES,
      flow,
      source: 0,
      sink: 4,
      value: solverComplete ? 7 : 5,
      pathCapacity: 2,
      maximumIterations,
      maximumSearchDepth,
      solverComplete
    });
    expect(expected.pathCount).toEqual(Uint32Array.of(pathCount));
    expect(expected.pathLimited).toEqual(Uint32Array.of(1));
    expect(expected.pathOverflow).toEqual(Uint32Array.of(0));
    const props = {
      ...getPathDecompositionOperationProps(),
      solver: 'reference' as const,
      maximumAugmentations,
      pathDecomposition: {maximumIterations, maximumSearchDepth}
    };
    for (const Operation of [GPUNetworkFlowOperation, CPUNetworkFlowOperation]) {
      const rows = await runOperationGraph(device, {
        inputs: {
          edges: {format: 'uint32x2', values: MERGE_EDGES},
          capacities: {format: 'uint32', values: MERGE_FLOW},
          parameters: {format: 'uint32', values: Uint32Array.of(0, 4, 7)}
        },
        operations: [new Operation(props)],
        outputs: ['flow', ...Object.keys(expected)]
      });
      expect(rows['flow']).toEqual(flow);
      for (const [port, values] of Object.entries(expected))
        expect(rows[port], port).toEqual(values);
    }
  });
}

it('replays invalid, overflowing, zero and valid inputs with cleared path rows and dispatch gates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const pathCapacity = 1;
  const noFlow = new Uint32Array(MERGE_FLOW.length);
  const directFlow = Uint32Array.of(0, 0, 0, 0, 0, 2, 3);
  const scenes = [
    {capacities: MERGE_FLOW, parameters: Uint32Array.of(99, 4, 7), flow: noFlow, value: 0},
    {capacities: MERGE_FLOW, parameters: Uint32Array.of(0, 4, 7), flow: MERGE_FLOW, value: 7},
    {capacities: MERGE_FLOW, parameters: Uint32Array.of(0, 4, 0), flow: noFlow, value: 0},
    {capacities: directFlow, parameters: Uint32Array.of(0, 4, 5), flow: directFlow, value: 5}
  ];
  const capacities = harness.input('uint32', scenes[0].capacities);
  const parameters = harness.input('uint32', scenes[0].parameters);
  const flow = harness.output('uint32', MERGE_FLOW.length);
  const views = new Map<string, GraphDataView<'uint32'>>();
  const paths = getPathDecompositionOutputs(
    (name, length) => {
      const view = harness.output('uint32', length);
      views.set(name, view);
      return view;
    },
    5,
    pathCapacity
  );
  const maximumSearchDepth = 3;
  const maximumIterations = 4;
  const contributor = new GPUNetworkFlow({
    nodeCount: 5,
    edges: harness.input('uint32x2', MERGE_EDGES),
    capacities,
    parameters,
    pathDecomposition: {maximumSearchDepth, maximumIterations},
    output: {flow, cut: harness.output('uint32', 5), summary: harness.output('uint32', 8), paths}
  });
  const check = (read: (view: GraphDataView) => number[], stage: number) => {
    const scene = scenes[stage];
    const expected = enumerateFlowPaths({
      nodeCount: 5,
      edges: MERGE_EDGES,
      flow: scene.flow,
      source: scene.parameters[0],
      sink: scene.parameters[1],
      value: scene.value,
      pathCapacity,
      maximumIterations,
      maximumSearchDepth,
      solverValid: stage !== 0,
      solverComplete: stage !== 0
    });
    expect(read(flow), `stage ${stage} solved flow`).toEqual(Array.from(scene.flow));
    for (const [port, values] of Object.entries(expected)) {
      expect(read(views.get(port)!), `stage ${stage} ${port}`).toEqual(Array.from(values));
    }
  };
  const finalRead = await harness.run(
    contributor,
    (read, stage) => {
      check(read, stage);
      harness.rewrite(capacities, scenes[stage + 1].capacities);
      harness.rewrite(parameters, scenes[stage + 1].parameters);
    },
    scenes.length
  );
  check(finalRead, scenes.length - 1);
});

it('uses original edge IDs beyond the reference limits, with the full vertex stride', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const nodeCount = 130;
  const edgeCount = 1026;
  const pathCapacity = 1025;
  const edges = new Uint32Array(edgeCount * 2);
  for (let edge = 0; edge < 1023; edge++) {
    edges[2 * edge] = 1;
    edges[2 * edge + 1] = 2;
  }
  edges.set([0, 129, 0, 128, 128, 129], 2 * 1023);
  const capacities = new Uint32Array(edgeCount);
  capacities.set([1, 2, 2], 1023);
  const parameters = Uint32Array.of(0, 129, 3);
  const maximumIterations = 2;
  const maximumSearchDepth = 2;
  const expected = enumerateFlowPaths({
    nodeCount,
    edges,
    flow: capacities,
    source: 0,
    sink: 129,
    value: 3,
    pathCapacity,
    maximumIterations,
    maximumSearchDepth
  });
  expect(expected.pathEdges[0]).toBe(1023);
  expect(expected.pathEdges.slice(nodeCount - 1, nodeCount + 1)).toEqual(
    Uint32Array.of(1024, 1025)
  );
  expect(expected.pathVolumes.slice(0, 3)).toEqual(Uint32Array.of(1, 2, 0));
  const props = {
    ...getPathDecompositionOperationProps(nodeCount, edgeCount, pathCapacity),
    solver: 'parallel' as const,
    maximumAugmentations: 2,
    maximumRelaxationRounds: 5,
    costs: 'costs',
    pathDecomposition: {maximumIterations, maximumSearchDepth}
  };
  const rows = await runOperationGraph(device, {
    inputs: {
      edges: {format: 'uint32x2', values: edges},
      capacities: {format: 'uint32', values: capacities},
      costs: {format: 'uint32', values: new Uint32Array(edgeCount)},
      parameters: {format: 'uint32', values: parameters}
    },
    operations: [new GPUNetworkFlowOperation(props)],
    outputs: ['flow', ...Object.keys(expected)]
  });
  expect(rows['flow']).toEqual(capacities);
  for (const [port, values] of Object.entries(expected)) expect(rows[port], port).toEqual(values);
});

it('reduces every path edge to the bottleneck and conserves layered flow on both routes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const decomposition = {maximumIterations: 3, maximumSearchDepth: 3};
  const expected = enumerateFlowPaths({
    nodeCount: 6,
    edges: LAYERED_EDGES,
    flow: LAYERED_FLOW,
    source: 0,
    sink: 5,
    value: 8,
    pathCapacity: 3,
    ...decomposition
  });
  for (const pathDecomposition of [undefined, decomposition]) {
    for (const Operation of [GPUNetworkFlowOperation, CPUNetworkFlowOperation]) {
      const rows = await runOperationGraph(device, {
        inputs: {
          edges: {format: 'uint32x2', values: LAYERED_EDGES},
          capacities: {format: 'uint32', values: LAYERED_FLOW},
          parameters: {format: 'uint32', values: Uint32Array.of(0, 5, 8)}
        },
        operations: [
          new Operation({
            ...getPathDecompositionOperationProps(6, 7, 3),
            pathDecomposition
          })
        ],
        outputs: ['flow', ...Object.keys(expected)]
      });
      const edges = rows['pathEdges'] as Uint32Array;
      const lengths = rows['pathLengths'] as Uint32Array;
      const volumes = rows['pathVolumes'] as Uint32Array;
      expect(rows['flow']).toEqual(LAYERED_FLOW);
      expect(edges.slice(0, 3)).toEqual(Uint32Array.of(0, 2, 5));
      expect(volumes[0]).toBe(2);
      expect(volumes).toEqual(Uint32Array.of(2, 3, 3));
      expect(reconstructFlowFromPaths(7, edges, lengths, volumes, 5)).toEqual(LAYERED_FLOW);
      const order = pathDecomposition
        ? [
            [1, 4, 5],
            [0, 3, 6]
          ]
        : [
            [0, 3, 6],
            [1, 4, 5]
          ];
      expect(edges.slice(5, 8)).toEqual(Uint32Array.from(order[0]));
      expect(edges.slice(10, 13)).toEqual(Uint32Array.from(order[1]));
      for (const [port, values] of Object.entries(expected)) {
        if (pathDecomposition || port !== 'pathEdges') expect(rows[port], port).toEqual(values);
      }
    }
  }
});

async function runDecompositionOfFixedFlow({
  nodeCount,
  edges,
  flow,
  source,
  sink,
  value,
  pathCapacity,
  maximumIterations,
  maximumSearchDepth
}: Parameters<typeof enumerateFlowPaths>[0]): Promise<Record<string, Uint32Array>> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const schedule = resolveNetworkFlowPathDecomposition(
    'lr25-fixed-flow',
    nodeCount,
    flow.length,
    pathCapacity,
    {maximumIterations, maximumSearchDepth}
  )!;
  const input = {
    nodeCount,
    edges: harness.input('uint32x2', edges),
    parameters: harness.input('uint32', Uint32Array.of(source, sink, value)),
    output: {
      flow: harness.input('uint32', flow),
      summary: harness.input('uint32', Uint32Array.of(1, 1, value, 0, 0, 0, 0, 0))
    }
  };
  const views = new Map<string, GraphDataView<'uint32'>>();
  const paths = getPathDecompositionOutputs(
    (name, length) => {
      const view = harness.output('uint32', length);
      views.set(name, view);
      return view;
    },
    nodeCount,
    pathCapacity
  );
  const read = await harness.run({
    getCommandNodes: graph => [
      ...createParallelNetworkFlowPathNodes(graph, 'lr25-fixed-flow', input, paths, schedule),
      createNetworkFlowPathIterationCountNode(
        graph,
        'lr25-fixed-flow',
        paths.status.requiredCount,
        paths.status.iterationCount
      )
    ]
  });
  return Object.fromEntries([...views].map(([port, view]) => [port, Uint32Array.from(read(view))]));
}

it('extracts net source-to-sink flow and leaves overlapping circulation out of the paths', async () => {
  const input = {
    nodeCount: 4,
    edges: CYCLIC_EDGES,
    flow: CYCLIC_FLOW,
    source: 0,
    sink: 3,
    value: 2,
    pathCapacity: 2,
    maximumIterations: 2,
    maximumSearchDepth: 3
  };
  const expected = enumerateFlowPaths(input);
  expect(expected.pathVolumes).toEqual(Uint32Array.of(2, 0));
  expect(await runDecompositionOfFixedFlow(input)).toEqual(expected);
});

it('publishes all 1,025 competing parallel arcs in ascending order', async () => {
  const pathCount = 1025;
  const edges = new Uint32Array(pathCount * 2);
  for (let edge = 0; edge < pathCount; edge++) edges[2 * edge + 1] = 1;
  const ones = new Uint32Array(pathCount).fill(1);
  const rows = await runDecompositionOfFixedFlow({
    nodeCount: 2,
    edges,
    flow: ones,
    source: 0,
    sink: 1,
    value: pathCount,
    pathCapacity: pathCount,
    maximumIterations: pathCount,
    maximumSearchDepth: 1
  });
  expect(rows['pathCount']).toEqual(Uint32Array.of(pathCount));
  expect(rows['pathRequired']).toEqual(Uint32Array.of(pathCount));
  expect(rows['pathIterations']).toEqual(Uint32Array.of(pathCount));
  expect(rows['pathConverged']).toEqual(Uint32Array.of(1));
  expect(rows['pathLimited']).toEqual(Uint32Array.of(0));
  expect(rows['pathOverflow']).toEqual(Uint32Array.of(0));
  expect(rows['pathInvalid']).toEqual(Uint32Array.of(0));
  expect(rows['pathEdges'][1024]).toBe(1024);
  expect(rows['pathVolumes'][1024]).toBe(1);
  expect(rows['pathEdges']).toEqual(Uint32Array.from({length: pathCount}, (_, edge) => edge));
  expect(rows['pathLengths']).toEqual(ones);
  expect(rows['pathVolumes']).toEqual(ones);
}, 120_000);

for (const [maximumSearchDepth, invalidCount, iterationLimitReached] of [
  [1, 0, 1],
  [2, 1, 0]
] as const) {
  it(`GPU distinguishes an empty frontier from the depth boundary at budget ${maximumSearchDepth}`, async () => {
    const input = {
      nodeCount: 3,
      edges: Uint32Array.of(0, 1),
      flow: Uint32Array.of(1),
      source: 0,
      sink: 2,
      value: 1,
      pathCapacity: 1,
      maximumIterations: 1,
      maximumSearchDepth
    };
    const rows = await runDecompositionOfFixedFlow(input);
    expect(rows['pathInvalid']).toEqual(Uint32Array.of(invalidCount));
    expect(rows['pathLimited']).toEqual(Uint32Array.of(iterationLimitReached));
    expect(rows).toEqual(enumerateFlowPaths(input));
  });
}
