// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView, type GPUCPUVector} from '@luma.gl/graph/gpu-core';
import {expect, it, onTestFinished} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  computeNetworkFlowOnCPU,
  CPUNetworkFlowOperation
} from '../../../src/gpu-network/network-optimization/cpu-network-flow-operation';
import {
  GPUNetworkFlow,
  type GPUNetworkFlowProps
} from '../../../src/gpu-network/network-optimization/gpu-network-flow';
import {GPUNetworkFlowOperation} from '../../../src/gpu-network/network-optimization/gpu-network-flow-operation';
import {computeNetworkFlowPaths} from '../../../src/gpu-network/network-optimization/network-flow-paths';
import {resolveNetworkFlowPathDecomposition} from '../../../src/gpu-network/network-optimization/network-flow-path-decomposition-parameters';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {constructNetworkOperationContributor} from '../../utils/network-operation-test-utils';
import {
  CYCLIC_EDGES,
  CYCLIC_FLOW,
  enumerateFlowPaths,
  LAYERED_EDGES,
  LAYERED_FLOW,
  MERGE_EDGES,
  MERGE_FLOW,
  MISSING_EDGE,
  reconstructFlowFromPaths
} from './network-flow-path-decomposition-oracle';
import {
  getPathDecompositionOperationProps,
  getPathDecompositionOutputs
} from './network-flow-path-decomposition.test-utils';

function createPathGraph(nodeCount = 5, edgeCount = 7, pathCapacity = 2) {
  const device = createNullWebGPUDevice();
  onTestFinished(() => device.destroy());
  const graph = new GPUCommandGraph(device);
  const output = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const props: GPUNetworkFlowProps = {
    id: 'lr25',
    nodeCount,
    edges: createTransientView(graph, 'edges', 'uint32x2', edgeCount),
    capacities: output('capacities', edgeCount),
    parameters: output('parameters', 3),
    pathDecomposition: {},
    output: {
      flow: output('flow', edgeCount),
      cut: output('cut', nodeCount),
      summary: output('summary', 8),
      paths: getPathDecompositionOutputs(output, nodeCount, pathCapacity)
    }
  };
  return {graph, props};
}

it('selects the lowest incoming row at a merge, retaining the legacy FIFO order when omitted', () => {
  const input = {edges: MERGE_EDGES, capacities: MERGE_FLOW, parameters: Uint32Array.of(0, 4, 7)};
  const options = {nodeCount: 5, pathCapacity: 3};
  const expected = enumerateFlowPaths({
    nodeCount: 5,
    edges: MERGE_EDGES,
    flow: MERGE_FLOW,
    source: 0,
    sink: 4,
    value: 7,
    pathCapacity: 3,
    maximumIterations: 2,
    maximumSearchDepth: 3
  });
  expect(expected.pathEdges).toEqual(
    Uint32Array.of(3, 0, 4, MISSING_EDGE, 1, 2, 4, MISSING_EDGE, ...new Array(4).fill(MISSING_EDGE))
  );
  expect(expected.pathVolumes).toEqual(Uint32Array.of(2, 5, 0));
  const solved = computeNetworkFlowOnCPU(input, {
    ...options,
    pathDecomposition: {maximumIterations: 2, maximumSearchDepth: 3}
  });
  expect(solved.flow).toEqual(MERGE_FLOW);
  expect(solved.paths?.edgeRows).toEqual(expected.pathEdges);
  expect(solved.paths?.lengths).toEqual(expected.pathLengths);
  expect(solved.paths?.volumes).toEqual(expected.pathVolumes);
  expect(solved.paths?.status.converged).toEqual(Uint32Array.of(1));
  const reference = computeNetworkFlowOnCPU(input, options);
  expect(reference.paths?.edgeRows.slice(0, 3)).toEqual(Uint32Array.of(1, 2, 4));
  expect(reference.paths?.volumes).toEqual(Uint32Array.of(5, 2, 0));
});

it('subtracts only net flow when overlapping circulation makes the path bottleneck larger', () => {
  const expected = enumerateFlowPaths({
    nodeCount: 4,
    edges: CYCLIC_EDGES,
    flow: CYCLIC_FLOW,
    source: 0,
    sink: 3,
    value: 2,
    pathCapacity: 2,
    maximumIterations: 2,
    maximumSearchDepth: 3
  });
  const schedule = resolveNetworkFlowPathDecomposition('lr25', 4, 6, 2, {});
  const paths = computeNetworkFlowPaths(
    4,
    CYCLIC_EDGES,
    CYCLIC_FLOW,
    Uint32Array.of(0, 3, 2),
    Uint32Array.of(1, 1, 2),
    2,
    schedule
  );
  expect(expected.pathEdges).toEqual(
    Uint32Array.of(0, 1, 2, MISSING_EDGE, MISSING_EDGE, MISSING_EDGE)
  );
  expect(expected.pathVolumes).toEqual(Uint32Array.of(2, 0));
  expect(paths.edgeRows).toEqual(expected.pathEdges);
  expect(paths.volumes).toEqual(expected.pathVolumes);
  expect(paths.status.requiredCount).toEqual(Uint32Array.of(1));
  expect(paths.status.converged).toEqual(Uint32Array.of(1));
});

it('clamps a large CPU extraction budget to one edge through both CPU entry points', async () => {
  const input = {
    edges: Uint32Array.of(0, 1),
    capacities: Uint32Array.of(1),
    parameters: Uint32Array.of(0, 1, 1)
  };
  const props = {
    ...getPathDecompositionOperationProps(2, 1, 1),
    pathDecomposition: {maximumIterations: 32_769}
  };
  const result = computeNetworkFlowOnCPU(input, props);
  expect(result.paths?.edgeRows).toEqual(Uint32Array.of(0));
  expect(result.paths?.volumes).toEqual(Uint32Array.of(1));
  expect(result.paths?.status).toMatchObject({
    requiredCount: Uint32Array.of(1),
    converged: Uint32Array.of(1),
    iterationLimitReached: Uint32Array.of(0)
  });
  const vector = (values: Uint32Array, format: 'uint32' | 'uint32x2'): GPUCPUVector => {
    const length = values.length / (format === 'uint32x2' ? 2 : 1);
    return {format, length, chunks: [{values, length}], pack: () => values};
  };
  const operation = new CPUNetworkFlowOperation(props);
  const rows = await operation.execute({
    inputs: {
      edges: vector(input.edges, 'uint32x2'),
      capacities: vector(input.capacities, 'uint32'),
      parameters: vector(input.parameters, 'uint32')
    }
  });
  expect(rows).toMatchObject({
    pathEdges: Uint32Array.of(0),
    pathVolumes: Uint32Array.of(1),
    pathIterations: Uint32Array.of(1),
    pathConverged: Uint32Array.of(1),
    pathLimited: Uint32Array.of(0)
  });
  expect(() => new GPUNetworkFlowOperation(props)).toThrow(
    /lr25 pathDecomposition.maximumIterations must be an integer in \[0, 32768\]/
  );
});

it('reduces the interior edge bottleneck and reconstructs every edge in the layered flow', () => {
  const input = {
    edges: LAYERED_EDGES,
    capacities: LAYERED_FLOW,
    parameters: Uint32Array.of(0, 5, 8)
  };
  for (const pathDecomposition of [undefined, {maximumIterations: 3, maximumSearchDepth: 3}]) {
    const result = computeNetworkFlowOnCPU(input, {
      nodeCount: 6,
      pathCapacity: 3,
      pathDecomposition
    });
    const {edgeRows, lengths, volumes} = result.paths!;
    expect(edgeRows.slice(0, 3)).toEqual(Uint32Array.of(0, 2, 5));
    expect(volumes[0]).toBe(2);
    expect(volumes).toEqual(Uint32Array.of(2, 3, 3));
    expect(reconstructFlowFromPaths(7, edgeRows, lengths, volumes, 5)).toEqual(LAYERED_FLOW);
  }
});

for (const [maximumSearchDepth, invalidCount, iterationLimitReached] of [
  [1, 0, 1],
  [2, 1, 0]
] as const) {
  it(`reports the defensive frontier exit at depth budget ${maximumSearchDepth}`, () => {
    const edges = Uint32Array.of(0, 1);
    const flow = Uint32Array.of(1);
    const schedule = resolveNetworkFlowPathDecomposition('lr25', 3, 1, 1, {maximumSearchDepth});
    const paths = computeNetworkFlowPaths(
      3,
      edges,
      flow,
      Uint32Array.of(0, 2, 1),
      Uint32Array.of(1, 1, 1),
      1,
      schedule
    );
    const expected = enumerateFlowPaths({
      nodeCount: 3,
      edges,
      flow,
      source: 0,
      sink: 2,
      value: 1,
      pathCapacity: 1,
      maximumIterations: 1,
      maximumSearchDepth
    });
    expect(paths.status).toMatchObject({
      count: Uint32Array.of(0),
      converged: Uint32Array.of(0),
      invalidCount: Uint32Array.of(invalidCount),
      iterationLimitReached: Uint32Array.of(iterationLimitReached)
    });
    expect(expected.pathInvalid).toEqual(Uint32Array.of(invalidCount));
    expect(expected.pathLimited).toEqual(Uint32Array.of(iterationLimitReached));
  });
}

it('separates path iteration and depth refusals from path output shape refusals', () => {
  const {graph, props} = createPathGraph();
  const paths = props.output.paths!;
  const makeFlow = (changes: Partial<GPUNetworkFlowProps>) => () =>
    new GPUNetworkFlow({...props, ...changes});
  expect(makeFlow({output: {...props.output, paths: undefined}})).toThrow(
    /lr25 pathDecomposition requires output.paths/
  );
  expect(makeFlow({pathDecomposition: null as never})).toThrow(
    /lr25 pathDecomposition must be an options object/
  );
  for (const maximumIterations of [-1, 0.5, 32769]) {
    expect(makeFlow({pathDecomposition: {maximumIterations}})).toThrow(
      /lr25 pathDecomposition.maximumIterations must be an integer in \[0, 32768\]/
    );
  }
  for (const maximumSearchDepth of [0, 1.5, 5]) {
    expect(makeFlow({pathDecomposition: {maximumSearchDepth}})).toThrow(
      /lr25 pathDecomposition.maximumSearchDepth must be an integer in \[1, 4\]/
    );
  }
  expect(makeFlow({output: {...props.output, paths: {...paths, edgeRows: paths.lengths}}})).toThrow(
    /lr25 output.paths.edgeRows must hold 8 rows/
  );
  expect(
    makeFlow({
      output: {
        ...props.output,
        paths: {
          ...paths,
          status: {
            ...paths.status,
            iterationCount: createTransientView(graph, 'short-status', 'uint32', 2)
          }
        }
      }
    })
  ).toThrow(/lr25 output.paths.status.iterationCount must hold 1 row/);
  expect(
    makeFlow({
      output: {
        ...props.output,
        paths: {...paths, status: {...paths.status, iterationCount: paths.status.count}}
      }
    })
  ).toThrow(/lr25 output views must use distinct buffers/);
  expect(
    makeFlow({
      output: {
        ...props.output,
        paths: {
          ...paths,
          status: {
            ...paths.status,
            iterationCount: createTransientView(graph, 'float-status', 'float32', 1) as never
          }
        }
      }
    })
  ).toThrow(
    expect.objectContaining({
      id: 'lr25',
      path: 'output.paths.status.iterationCount',
      code: 'VIEW_FORMAT',
      message: expect.stringMatching(/lr25 output.paths.status.iterationCount.*uint32/)
    })
  );
  expect(() => new GPUNetworkFlowOperation(getPathDecompositionOperationProps(5, 7, 0))).toThrow(
    /lr25 pathCapacity must be an integer in \[1, 8388608\]/
  );
  expect(
    () => new GPUNetworkFlowOperation(getPathDecompositionOperationProps(5, 7, 8_388_609))
  ).toThrow(/lr25 pathCapacity must be an integer in \[1, 8388608\]/);
  const large = createPathGraph(128, 100);
  expect(
    () =>
      new GPUNetworkFlow({
        ...large.props,
        pathDecomposition: {maximumIterations: 100, maximumSearchDepth: 127}
      })
  ).toThrow(/lr25 estimated command node count must be at most 32768/);
});

it('admits a shallow schedule of more than 1,024 paths while preserving the reference cap', () => {
  const props = {
    ...getPathDecompositionOperationProps(2, 1025, 1025),
    solver: 'parallel' as const,
    maximumRelaxationRounds: 2,
    pathDecomposition: {maximumIterations: 1025, maximumSearchDepth: 1}
  };
  const operation = new GPUNetworkFlowOperation(props);
  const contributor = constructNetworkOperationContributor(operation, {
    edges: {format: 'uint32x2', length: 1025},
    capacities: {format: 'uint32', length: 1025},
    parameters: {format: 'uint32', length: 3}
  }) as GPUNetworkFlow;
  expect(contributor.estimatedCommandNodeCount).toBeGreaterThan(1025 * 8);
  expect(contributor.estimatedCommandNodeCount).toBeLessThan(32768);
  expect(operation.outputs['pathEdgeRows'].length).toBe(1025);
  expect(() => new GPUNetworkFlowOperation({...props, pathDecomposition: undefined})).toThrow(
    /lr25 edgeCount with output.paths must be an integer in \[0, 1024\]/
  );
});

it('preflights ancestor and indirect argument storage when the extraction budget is positive', () => {
  const {graph, props} = createPathGraph(12, 1, 1);
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 128});
  const contributor = new GPUNetworkFlow(props);
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /lr25 pathDecomposition ancestors needs 144 bytes in one binding \(limit 128\)/
  );
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 192});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /lr25 pathDecomposition indirect arguments needs 240 bytes in one binding \(limit 192\)/
  );
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 128});
  const zeroBudget = new GPUNetworkFlow({...props, pathDecomposition: {maximumIterations: 0}});
  expect(zeroBudget.getCommandNodes(graph)).toHaveLength(5);
});

it('snapshots the budget and emits the estimated GPU-gated passes within eight storage bindings', () => {
  const {graph, props} = createPathGraph();
  const options = {maximumIterations: 2, maximumSearchDepth: 3};
  const contributor = new GPUNetworkFlow({...props, pathDecomposition: options});
  options.maximumIterations = 0;
  options.maximumSearchDepth = 1;
  recordWGSLKernelNodes(graph);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(1 + 4 + 2 * (5 + 3 * 3 + 2 * 2) + 1);
  const records = nodes.slice(1).map(node => getWGSLKernelNodeRecord(graph, node.id)!);
  for (const record of records) {
    expect(findReservedIdentifiers(stripWGSLComments(record.source)), record.id).toEqual([]);
    expect(() => new WgslReflect(record.source), record.id).not.toThrow();
    expect(record.bindings.length, record.id).toBeLessThanOrEqual(8);
  }
  expect(records.filter(record => record.id.endsWith('-propose'))).toHaveLength(6);
  const proposals = records.filter(record => record.id.endsWith('-propose'));
  expect(proposals.every(record => record.indirect && record.invocationCount === 7)).toBe(true);
  expect(proposals.every(record => record.body.includes('atomicMin('))).toBe(true);
  const commits = records.filter(record => record.id.endsWith('-commit-edges'));
  expect(commits).toHaveLength(2);
  expect(commits.every(record => record.indirect && record.invocationCount === 5)).toBe(true);
  for (const [suffix, count] of [
    ['-start', 2],
    ['-control', 4],
    ['-finish-search', 2],
    ['-commit-volume', 2]
  ] as const) {
    const controls = nodes.filter(node => node.id.endsWith(suffix));
    expect(controls).toHaveLength(count);
    for (const command of controls) {
      const record = getWGSLKernelNodeRecord(graph, command.id)!;
      const condition = command.condition;
      expect(record.indirect, command.id).toBe(true);
      expect(record.invocationCount, command.id).toBe(1);
      if (condition?.source === 'gpu' && condition.mode === 'indirect') {
        const writableBuffers = record.bindings
          .filter(binding => binding.access === 'read_write')
          .map(binding => binding.view.buffer);
        expect(writableBuffers, command.id).not.toContain(condition.buffer);
      } else {
        throw new Error(`${command.id} needs a GPU indirect dispatch`);
      }
    }
  }
  const hopConditions = nodes.filter(command => command.id.endsWith('-control'));
  expect(new Set(hopConditions.map(command => command.condition?.id)).size).toBe(4);
  const initialize = records.find(record => record.id.endsWith('-initialize-state'))!;
  expect(initialize.body).toContain('if (state[stateOffset + REMAINING_VALUE] != 0u)');
});
