// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it, vi} from 'vitest';
import {
  computeNetworkCirculationOnCPU,
  CPUNetworkCirculationOperation
} from '../../../../src/gpu-network/network-optimization/network-circulation/cpu-network-circulation-operation';
import {GPUNetworkCirculation} from '../../../../src/gpu-network/network-optimization/network-circulation/gpu-network-circulation';
import {
  GPUNetworkCirculationOperation,
  type NetworkCirculationOperationProps
} from '../../../../src/gpu-network/network-optimization/network-circulation/gpu-network-circulation-operation';
import type {GPUNetworkCirculationProps} from '../../../../src/gpu-network/network-optimization/network-circulation/network-circulation-parameters';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createNullWebGPUDevice} from '../../../utils/gpu-contributor-test-utils';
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
  ZERO_COST_CYCLE
} from './network-circulation-oracle';

const HAND_CHECKED_OPTIMA = [
  {scene: DISCONNECTED_CYCLES, flow: [0, 2, 2, 3, 0], cost: -12n, iterationCount: 2},
  {scene: NEGATIVE_CYCLE_WITH_TAIL, flow: [2, 2, 0, 0, 0], cost: -4n, iterationCount: 1},
  {scene: REVERSE_COST_REROUTE, flow: [2, 0, 2, 2], cost: 12n, iterationCount: 2},
  {scene: REVERSE_FEASIBILITY_REROUTE, flow: [1, 1, 0, 1, 1], cost: 0n, iterationCount: 2}
];

describe('network circulation CPU and exhaustive oracle', () => {
  it.each(HAND_CHECKED_OPTIMA)('conserves and optimizes a hand-checked scene %#', ({
    scene,
    flow,
    cost,
    iterationCount
  }) => {
    expect(enumerateCirculations(scene)).toEqual({objective: cost, solutions: [flow]});
    const result = computeNetworkCirculationOnCPU(scene, {nodeCount: scene.nodeCount});
    expect(Array.from(result.flow)).toEqual(flow);
    expect(decodeCirculationCost(result.exactCost)).toBe(cost);
    expect(result.validity[0]).toBe(1);
    expect(result.status.complete[0]).toBe(1);
    expect(result.status.invalidCount[0]).toBe(0);
    expect(result.status.iterationCount[0]).toBe(iterationCount);
    expect(result.status.iterationLimitReached[0]).toBe(0);
  });

  it('publishes the current flow and distinguishes feasibility from optimality', () => {
    const results = [0, 1, 2].map(maximumIterations =>
      computeNetworkCirculationOnCPU(REVERSE_COST_REROUTE, {nodeCount: 3, maximumIterations})
    );
    expect(results.map(result => Array.from(result.flow))).toEqual([
      [2, 0, 0, 0],
      [2, 2, 0, 0],
      [2, 0, 2, 2]
    ]);
    expect(results.map(result => decodeCirculationCost(result.exactCost))).toEqual([10n, 24n, 12n]);
    expect(results.map(result => result.validity[0])).toEqual([0, 1, 1]);
    expect(results.map(result => result.status.iterationCount[0])).toEqual([0, 1, 2]);
    expect(results.map(result => result.status.complete[0])).toEqual([0, 0, 1]);
    expect(results.map(result => result.status.converged[0])).toEqual([0, 0, 1]);
    expect(results.map(result => result.status.iterationLimitReached[0])).toEqual([1, 1, 0]);
  });

  it('can increase a nonfixed positive-lower-bound edge and cancel only its spare flow', () => {
    const scene = POSITIVE_LOWER_BOUND_REROUTE;
    expect(enumerateCirculations(scene)).toEqual({objective: 9n, solutions: [[3, 1, 2]]});
    for (const [maximumIterations, flow, cost, complete] of [
      [1, [3, 3, 0], 21n, 0],
      [2, [3, 1, 2], 9n, 1]
    ] as const) {
      const result = computeNetworkCirculationOnCPU(scene, {
        nodeCount: scene.nodeCount,
        maximumIterations
      });
      expect(Array.from(result.flow)).toEqual(flow);
      expect(decodeCirculationCost(result.exactCost)).toBe(cost);
      expect(result.validity[0]).toBe(1);
      expect(result.status.complete[0]).toBe(complete);
      expect(result.status.iterationCount[0]).toBe(maximumIterations);
      expect(result.status.iterationLimitReached[0]).toBe(1 - complete);
    }
  });

  it('probes a negative self-loop at zero budget in a graph with many isolated vertices', () => {
    const copyDistances = Float64Array.prototype.set;
    let copiedRows = 0;
    const distanceCopies = vi.spyOn(Float64Array.prototype, 'set').mockImplementation(function (
      this: Float64Array,
      source: ArrayLike<number>,
      offset?: number
    ) {
      copiedRows += source.length;
      // Fail immediately on a full-vertex copy or a second sweep, without a timing threshold.
      expect(copiedRows).toBeLessThanOrEqual(1);
      copyDistances.call(this, source, offset);
    });
    try {
      const result = computeNetworkCirculationOnCPU(
        {
          edges: Uint32Array.of(99_999, 99_999),
          capacities: Uint32Array.of(1),
          costs: Int32Array.of(-1)
        },
        {nodeCount: 100_000, maximumIterations: 0}
      );
      expect(result.flow).toEqual(Uint32Array.of(0));
      expect(result.validity[0]).toBe(1);
      expect(result.status.complete[0]).toBe(0);
      expect(result.status.iterationCount[0]).toBe(0);
      expect(result.status.iterationLimitReached[0]).toBe(1);
    } finally {
      distanceCopies.mockRestore();
    }
  });

  it('packs the carry from two objectives of exactly two to the power of 31', () => {
    const result = computeNetworkCirculationOnCPU(POSITIVE_OBJECTIVE_CARRY, {
      nodeCount: 1,
      maximumIterations: 0
    });
    expect(result.flow).toEqual(Uint32Array.of(131_072, 131_072));
    expect(result.exactCost).toEqual(Uint32Array.of(0, 1));
    expect(result.status.complete[0]).toBe(1);
  });

  it('proves infeasibility after saturating a return and certifies a zero-cost cycle at zero budget', () => {
    expect(enumerateCirculations(INFEASIBLE)).toEqual({objective: undefined, solutions: []});
    const infeasible = computeNetworkCirculationOnCPU(INFEASIBLE, {
      nodeCount: 2,
      maximumIterations: 1
    });
    expect(infeasible.flow).toEqual(Uint32Array.of(2, 1));
    expect(infeasible.validity[0]).toBe(0);
    expect(infeasible.status.complete[0]).toBe(1);
    expect(infeasible.status.converged[0]).toBe(1);
    expect(infeasible.status.iterationCount[0]).toBe(1);
    expect(infeasible.status.invalidCount[0]).toBe(0);
    expect(infeasible.status.iterationLimitReached[0]).toBe(0);
    const optimal = computeNetworkCirculationOnCPU(ZERO_COST_CYCLE, {
      nodeCount: 2,
      maximumIterations: 0
    });
    expect(optimal.flow).toEqual(Uint32Array.of(0, 0));
    expect(optimal.status.complete[0]).toBe(1);
    expect(optimal.status.iterationCount[0]).toBe(0);
  });

  it('rejects misaligned CPU array lengths with named errors', () => {
    const options = {nodeCount: 3, id: 'nw03'};
    for (const [input, expected] of [
      [{edges: Uint32Array.of(0)}, /^nw03 edges must hold two endpoints per edge/],
      [{costs: Int32Array.of(0)}, /^nw03 costs must hold one row per edge/],
      [{lowerBounds: Uint32Array.of(0)}, /^nw03 lowerBounds must hold one row per edge/]
    ] as const) {
      expect(() =>
        computeNetworkCirculationOnCPU({...REVERSE_COST_REROUTE, ...input}, options)
      ).toThrow(expected);
    }
  });

  it('rejects invalid row contents and clears the objective and all flow rows', () => {
    const inputs = {
      edges: Uint32Array.of(0, 0, 0, 0),
      capacities: Uint32Array.of(1, 1),
      costs: Int32Array.of(-1, 1),
      lowerBounds: Uint32Array.of(1, 0)
    };
    for (const changes of [
      {edges: Uint32Array.of(0, 0, 0, 1)},
      {capacities: Uint32Array.of(1, 0xffffff)},
      {costs: Int32Array.of(-1, -0x80000000)},
      {lowerBounds: Uint32Array.of(1, 2)}
    ]) {
      const result = computeNetworkCirculationOnCPU({...inputs, ...changes}, {nodeCount: 1});
      expect(result.flow).toEqual(Uint32Array.of(0, 0));
      expect(result.exactCost).toEqual(Uint32Array.of(0, 0));
      expect(result.validity[0]).toBe(0);
      expect(result.status.complete[0]).toBe(0);
      expect(result.status.invalidCount[0]).toBe(1);
      expect(result.status.iterationCount[0]).toBe(0);
      expect(result.status.iterationLimitReached[0]).toBe(0);
    }
  });
});

describe('GPUNetworkCirculation declaration', () => {
  function withGraph(
    run: (graph: GPUCommandGraph, props: GPUNetworkCirculationProps) => void
  ): void {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const uintRows = (name: string, length: number) =>
        createTransientView(graph, name, 'uint32', length);
      run(graph, {
        id: 'nw03',
        nodeCount: 3,
        maximumIterations: 2,
        edges: createTransientView(graph, 'edges', 'uint32x2', 2),
        capacities: uintRows('capacities', 2),
        costs: createTransientView(graph, 'costs', 'sint32', 2),
        lowerBounds: uintRows('lowerBounds', 2),
        output: {
          flow: uintRows('flow', 2),
          exactCost: createTransientView(graph, 'exactCost', 'uint32x2', 1),
          validity: uintRows('validity', 1),
          status: {complete: uintRows('complete', 1)}
        }
      });
    } finally {
      device.destroy();
    }
  }

  it('refuses counts outside the reference range', () =>
    withGraph((graph, props) => {
      for (const nodeCount of [0, 129, 1.5]) {
        expect(() => new GPUNetworkCirculation({...props, nodeCount})).toThrow(
          /^nw03 nodeCount must be an integer in \[1, 128\]/
        );
      }
      for (const maximumIterations of [-1, 257, 1.5]) {
        expect(() => new GPUNetworkCirculation({...props, maximumIterations})).toThrow(
          /^nw03 maximumIterations must be an integer in \[0, 256\]/
        );
      }
      const edges = createTransientView(graph, 'too-many-edges', 'uint32x2', 1025);
      expect(() => new GPUNetworkCirculation({...props, edges})).toThrow(
        /^nw03 edges rows must be an integer in \[0, 1024\]/
      );
    }));

  it('refuses wrong packed formats and strides', () =>
    withGraph((graph, props) => {
      const stridedCosts = graph.createDataView(
        createTransientView(graph, 'strided', 'sint32', 4).buffer,
        {format: 'sint32', length: 2, byteStride: 8}
      );
      const cases = [
        {...props, edges: props.capacities},
        {...props, costs: props.capacities},
        {...props, costs: stridedCosts},
        {...props, output: {...props.output, exactCost: props.output.validity}},
        {...props, output: {...props.output, status: {complete: props.costs}}}
      ];
      for (const [index, path] of [
        'edges',
        'costs',
        'costs',
        'output.exactCost',
        'output.status.complete'
      ].entries()) {
        expect(() => new GPUNetworkCirculation(cases[index] as GPUNetworkCirculationProps)).toThrow(
          `nw03 ${path} must be packed, uint32-aligned`
        );
      }
    }));

  it('refuses mismatched lengths, unsupported status, and aliases', () =>
    withGraph((graph, props) => {
      const {output} = props;
      const shortUint = createTransientView(graph, 'short', 'uint32', 1);
      const shortCost = createTransientView(graph, 'short-cost', 'sint32', 1);
      const cases: [GPUNetworkCirculationProps, string][] = [
        [{...props, capacities: shortUint}, 'nw03 capacities must hold one row per edge'],
        [{...props, costs: shortCost}, 'nw03 costs must hold one row per edge'],
        [{...props, lowerBounds: shortUint}, 'nw03 lowerBounds must hold one row per edge'],
        [
          {...props, output: {...output, flow: shortUint}},
          'nw03 output.flow must hold one row per edge'
        ],
        [
          {...props, output: {...output, exactCost: props.edges}},
          'nw03 output.exactCost must hold one row'
        ],
        [
          {...props, output: {...output, validity: output.flow}},
          'nw03 output.validity must hold one row'
        ],
        [
          {...props, output: {...output, status: {complete: output.flow}}},
          'nw03 output.status.complete must hold one row'
        ],
        [
          {
            ...props,
            output: {...output, status: Object.assign({complete: shortUint}, {overflow: shortUint})}
          },
          'nw03 output.status.overflow has no writer'
        ],
        [
          {...props, output: {...output, flow: props.capacities}},
          'nw03 outputs must not share buffers with inputs: output.flow conflicts with capacities'
        ],
        [
          {...props, output: {...output, validity: output.status.complete}},
          'nw03 output.status.complete must use a distinct buffer from output.validity'
        ]
      ];
      for (const [candidate, message] of cases) {
        expect(() => new GPUNetworkCirculation(candidate)).toThrow(message);
      }
      expect(
        () =>
          new GPUNetworkCirculation({
            ...props,
            output: {...output, status: {} as typeof output.status}
          })
      ).toThrow('nw03 output.status.complete must be one uint32 row');
      expect(
        () =>
          new GPUNetworkCirculation({
            ...props,
            output: {...output, status: undefined}
          } as unknown as GPUNetworkCirculationProps)
      ).toThrow('nw03 output.status must include complete');
      expect(
        () =>
          new GPUNetworkCirculation({
            ...props,
            output: undefined
          } as unknown as GPUNetworkCirculationProps)
      ).toThrow('nw03 output must include flow, exactCost, validity and status');
    }));

  it('snapshots shape and inherited status and declares only the bounded, gated schedule', () =>
    withGraph((graph, props) => {
      const complete = props.output.status.complete;
      const invalidCount = createTransientView(graph, 'invalid-count', 'uint32', 1);
      const inheritedStatus = Object.create({complete, invalidCount}) as typeof props.output.status;
      props.output.status = inheritedStatus;
      const circulation = new GPUNetworkCirculation(props);
      props.nodeCount = 129;
      props.maximumIterations = 257;
      inheritedStatus.complete = createTransientView(graph, 'other-complete', 'uint32', 1);
      recordWGSLKernelNodes(graph);
      const nodes = circulation.getCommandNodes(graph);
      const records = nodes.map(node => getWGSLKernelNodeRecord(graph, node.id)!);
      expect(nodes).toHaveLength(8);
      expect(circulation.estimatedCommandNodeCount).toBe(nodes.length);
      expect(records.filter(record => record.indirect)).toHaveLength(3);
      expect(records[1].source).toContain('const NODE_COUNT: u32 = 3u;');
      expect(records[1].source).toContain('const MAXIMUM_ITERATIONS: u32 = 2u;');
      expect(records[1].source).toContain('sweep < incidentVertexCount');
      expect(records[1].source).toContain('incidentIndex < incidentVertexCount');
      expect(records[1].source).toContain('var<storage, read> costs: array<i32>;');
      expect(records[1].source).toContain('amount - getLowerBound(edge)');
      expect(records[1].source).toContain(
        'let candidate = distances[getArcTail(arc)] + getArcCost(arc);'
      );
      expect(records.at(-1)?.bindings.find(binding => binding.name === 'complete')?.view).toBe(
        complete
      );
      expect(records.at(-1)?.bindings.find(binding => binding.name === 'invalidCount')?.view).toBe(
        invalidCount
      );
    }));

  it('preflights both early and late binding limits and can retry on the same graph and ID', () =>
    withGraph((graph, props) => {
      Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {value: 5});
      expect(() => graph.add(new GPUNetworkCirculation(props))).toThrow(
        /kernel nw03-initialize binds 6 storage buffers, more than the device limit of 5/
      );
      const status = {
        ...props.output.status,
        converged: createTransientView(graph, 'converged', 'uint32', 1),
        invalidCount: createTransientView(graph, 'invalidCount', 'uint32', 1),
        iterationCount: createTransientView(graph, 'iterationCount', 'uint32', 1),
        iterationLimitReached: createTransientView(graph, 'iterationLimitReached', 'uint32', 1)
      };
      const retry = {...props, lowerBounds: undefined};
      expect(() =>
        graph.add(new GPUNetworkCirculation({...retry, output: {...props.output, status}}))
      ).toThrow(/kernel nw03-status binds 6 storage buffers, more than the device limit of 5/);
      // These caller reservations also show that neither failed attempt registered scratch.
      for (const id of ['nw03-state', 'nw03-dispatch', 'nw03-state-1', 'nw03-dispatch-1']) {
        createTransientView(graph, id, 'uint32', 1);
      }
      recordWGSLKernelNodes(graph);
      expect(() => graph.add(new GPUNetworkCirculation(retry))).not.toThrow();
      const initialize = getWGSLKernelNodeRecord(graph, 'nw03-initialize');
      expect(initialize?.bindings.find(binding => binding.name === 'state')?.view.buffer.id).toBe(
        'nw03-state-2'
      );
      expect(
        initialize?.bindings.find(binding => binding.name === 'dispatch')?.view.buffer.id
      ).toBe('nw03-dispatch-2');
      expect(getWGSLKernelNodeRecord(graph, 'nw03-search-0')?.indirect).toBe(true);
      expect(getWGSLKernelNodeRecord(graph, 'nw03-status')?.bindings).toHaveLength(2);
    }));
});

it('both operation forms preflight logical destinations before accessing graph values', () => {
  const props: NetworkCirculationOperationProps = {
    id: 'nw03',
    nodeCount: 1,
    edgeCount: 1,
    edges: 'edges',
    costs: 'costs',
    capacities: 'capacities',
    output: {
      flow: 'capacities',
      exactCost: 'exactCost',
      validity: 'validity',
      status: {complete: 'complete'}
    }
  };
  for (const Operation of [CPUNetworkCirculationOperation, GPUNetworkCirculationOperation]) {
    expect(() => new Operation(props)).toThrow(/^nw03 outputs.flow must name a graph value/);
  }
});
