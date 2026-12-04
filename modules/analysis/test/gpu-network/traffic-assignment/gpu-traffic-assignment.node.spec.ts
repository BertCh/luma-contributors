// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it, vi} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import * as reachability from '../../../src/gpu-network/network-reachability/cpu-network-reachability-operation';
import {GPUTrafficAssignment} from '../../../src/gpu-network/traffic-assignment/gpu-traffic-assignment';
import {computeTrafficAssignmentOnCPU} from '../../../src/gpu-network/traffic-assignment/cpu-traffic-assignment-operation';
import type {
  GPUTrafficAssignmentProps,
  GPUTrafficAssignmentStatus
} from '../../../src/gpu-network/traffic-assignment/traffic-assignment-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  DIAMOND,
  DIAMOND_VOLUMES,
  enumerateTrafficAssignment,
  NO_EDGES,
  SEARCH_DEADLINE,
  SINGLE_ARC
} from './traffic-assignment-oracle';

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props: GPUTrafficAssignmentProps = {
    id: 'assignment-validation',
    topology: {
      offsets: view('offsets', 'uint32', 6),
      neighbors: view('neighbors', 'uint32', 10),
      weights: view('weights', 'float32', 10)
    },
    originNodes: view('originNodes', 'uint32', 3),
    origins: view('origins', 'uint32', 8),
    destinations: view('destinations', 'uint32', 8),
    flows: view('flows', 'float32', 8),
    maximumIterations: 4,
    maximumTieIterations: 3,
    maximumPathLength: 3,
    output: {
      edgeVolumes: view('volumes', 'float32', 10),
      totalLoadedDemand: view('loaded', 'float32', 1),
      unreachableDemand: view('unreachable', 'float32', 1),
      unresolvedDemand: view('unresolved', 'float32', 1),
      status: {
        complete: view('complete', 'uint32', 1),
        converged: view('converged', 'uint32', 1),
        iterationLimitReached: view('iterationLimitReached', 'uint32', 1),
        invalidCount: view('invalidCount', 'uint32', 1),
        unresolvedCount: view('unresolvedCount', 'uint32', 1),
        numericalOverflow: view('numericalOverflow', 'uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

describe('traffic assignment CPU twin and independent path enumeration', () => {
  it('separates the parallel arcs and loads a whole trip through a zero-cost tie', () => {
    const expected = enumerateTrafficAssignment(DIAMOND);
    expect(Array.from(expected.edgeVolumes)).toEqual(DIAMOND_VOLUMES);
    expect(expected.totalLoadedDemand[0]).toBe(13.25);
    expect(expected.unreachableDemand[0]).toBe(6);
    expect(expected.unresolvedDemand[0]).toBe(0);
    expect(expected.status.complete[0]).toBe(1);
    expect(computeTrafficAssignmentOnCPU(DIAMOND)).toEqual(expected);
  });

  it('suppresses every edge of an overlong trip while loading one-edge and self trips', () => {
    const expected = enumerateTrafficAssignment(DIAMOND, 1);
    expect(Array.from(expected.edgeVolumes)).toEqual([0, 0.5, 0, 0, 0, 0, 0, 0, 0, 4]);
    expect(expected.totalLoadedDemand[0]).toBe(7.5);
    expect(expected.unresolvedDemand[0]).toBe(5.75);
    expect(expected.status.unresolvedCount[0]).toBe(3);
    expect(computeTrafficAssignmentOnCPU(DIAMOND, {maximumPathLength: 1})).toEqual(expected);
  });

  it('keeps a completed non-self route when another search hits its deadline', () => {
    const result = computeTrafficAssignmentOnCPU(SEARCH_DEADLINE, {
      maximumIterations: 2,
      localIterations: 1
    });
    expect(result.edgeVolumes).toEqual(Float32Array.of(2, 0, 0, 0));
    expect(result.totalLoadedDemand[0]).toBe(2);
    expect(result.unreachableDemand[0]).toBe(0);
    expect(result.unresolvedDemand[0]).toBe(5);
    expect(result.status.iterationLimitReached[0]).toBe(1);
    expect(computeTrafficAssignmentOnCPU(SEARCH_DEADLINE)).toEqual(
      enumerateTrafficAssignment(SEARCH_DEADLINE)
    );
  });

  it('finishes every interleaved row for one source before starting the next source search', () => {
    const input = {
      ...SEARCH_DEADLINE,
      originNodes: Uint32Array.of(0, 2, 0),
      origins: Uint32Array.of(0, 1, 2),
      destinations: Uint32Array.of(1, 5, 1),
      flows: Float32Array.of(2, 5, 3)
    };
    const compute = reachability.computeNetworkReachabilityOnCPU;
    const searched: number[] = [];
    const readParents: number[] = [];
    const spy = vi
      .spyOn(reachability, 'computeNetworkReachabilityOnCPU')
      .mockImplementation((routingInput, options) => {
        const source = routingInput.startNodes[0];
        searched.push(source);
        const result = compute(routingInput, options);
        return {
          ...result,
          get predecessorEdges() {
            readParents.push(source);
            expect(searched.at(-1)).toBe(source);
            return result.predecessorEdges;
          }
        };
      });
    try {
      expect(computeTrafficAssignmentOnCPU(input)).toEqual(enumerateTrafficAssignment(input));
      expect(searched).toEqual([0, 2]);
      expect(readParents).toEqual([0, 0, 2, 2, 2]);
    } finally {
      spy.mockRestore();
    }
  });

  it('treats a valid round allowance above the uint32 hop limit as a full CPU search', () => {
    expect(computeTrafficAssignmentOnCPU(SINGLE_ARC, {maximumIterations: 134217728})).toEqual(
      enumerateTrafficAssignment(SINGLE_ARC)
    );
  });

  it('counts invalid rows and keeps valid self and unreachable trips on a zero-edge network', () => {
    const input = {
      ...NO_EDGES,
      origins: Uint32Array.of(0, 0, 0, 0, 1, 0),
      destinations: Uint32Array.of(0, 1, 1, 1, 1, 2),
      flows: Float32Array.of(2, 3, -1, NaN, 4, 5)
    };
    const result = computeTrafficAssignmentOnCPU(input);
    expect(result).toEqual(enumerateTrafficAssignment(input));
    expect(result.status.invalidCount[0]).toBe(4);
    expect(result.status.converged[0]).toBe(1);
    expect(result.status.complete[0]).toBe(0);
  });
});

describe('traffic assignment construction', () => {
  it('checks ownership of empty end slices without requiring binding space for them', () => {
    const {graph, props, view} = createFixture();
    const emptyFlows = graph.createDataView(props.output.totalLoadedDemand.buffer, {
      format: 'float32',
      byteOffset: 4,
      length: 0
    });
    const emptyTable = {
      ...props,
      origins: view('empty-origins', 'uint32', 0),
      destinations: view('empty-destinations', 'uint32', 0),
      flows: emptyFlows
    };
    const otherGraph = new GPUCommandGraph(createNullWebGPUDevice());
    const foreignFlows = createTransientView(otherGraph, 'foreign-flows', 'float32', 0);
    expect(() =>
      new GPUTrafficAssignment({...emptyTable, flows: foreignFlows}).getCommandNodes(graph)
    ).toThrow('assignment-validation views must belong to the target graph');
    expect(() => new GPUTrafficAssignment(emptyTable).getCommandNodes(graph)).not.toThrow();
  });

  it('rejects the routing weights as edge volumes even when the OD table is empty', () => {
    const {props, view} = createFixture();
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          origins: view('empty-origins', 'uint32', 0),
          destinations: view('empty-destinations', 'uint32', 0),
          flows: view('empty-flows', 'float32', 0),
          output: {...props.output, edgeVolumes: props.topology.weights}
        })
    ).toThrow('assignment-validation outputs must not share buffers with inputs');
  });

  it('allows an empty edge-volume end slice beside a co-written demand total', () => {
    const {graph, props, view} = createFixture();
    const edgeVolumes = graph.createDataView(props.output.totalLoadedDemand.buffer, {
      format: 'float32',
      byteOffset: 4,
      length: 0
    });
    const emptyNetwork = {
      ...props,
      topology: {
        ...props.topology,
        neighbors: view('empty-neighbors', 'uint32', 0),
        weights: view('empty-weights', 'float32', 0)
      },
      output: {...props.output, edgeVolumes}
    };
    expect(() => new GPUTrafficAssignment(emptyNetwork).getCommandNodes(graph)).not.toThrow();
  });

  it.each([
    ['maximumIterations', 0, 1, 1024],
    ['maximumTieIterations', 1025, 1, 1024],
    ['localIterations', 1.5, 1, 64],
    ['maximumPathLength', -1, 0, 1024]
  ] as const)('refuses an out-of-range %s', (name, value, minimum, maximum) => {
    const {props} = createFixture();
    expect(() => new GPUTrafficAssignment({...props, [name]: value})).toThrow(
      `assignment-validation ${name} must be an integer in [${minimum}, ${maximum}]`
    );
  });

  it('checks packed topology and OD columns, matching row counts, and required origins', () => {
    const {props, view} = createFixture();
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          topology: {...props.topology, offsets: view('one-offset', 'uint32', 1)}
        })
    ).toThrow('assignment-validation topology.offsets must contain at least two rows');
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          topology: {...props.topology, weights: view('short-weights', 'float32', 9)}
        })
    ).toThrow('assignment-validation topology.weights length must equal topology.neighbors length');
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          origins: props.flows as unknown as GPUTrafficAssignmentProps['origins']
        })
    ).toThrow('assignment-validation origins must be packed, uint32-aligned uint32 GPU data');
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          destinations: view('short-destinations', 'uint32', 7)
        })
    ).toThrow('assignment-validation destinations must have 8 rows');
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          originNodes: view('no-origins', 'uint32', 0)
        })
    ).toThrow('assignment-validation originNodes.length must be an integer in [1, 4294967295]');
  });

  it('checks every destination layout and rejects aliasing and unsupported status', () => {
    const {graph, props, view} = createFixture();
    const {output} = props;
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          output: {...output, edgeVolumes: view('short-volumes', 'float32', 9)}
        })
    ).toThrow('assignment-validation output.edgeVolumes must have 10 rows');
    for (const field of ['totalLoadedDemand', 'unreachableDemand', 'unresolvedDemand'] as const) {
      expect(
        () =>
          new GPUTrafficAssignment({
            ...props,
            output: {...output, [field]: view(`wrong-${field}`, 'float32', 2)}
          })
      ).toThrow(`assignment-validation output.${field} must have 1 rows`);
    }
    for (const field of Object.keys(output.status) as (keyof GPUTrafficAssignmentStatus)[]) {
      expect(
        () =>
          new GPUTrafficAssignment({
            ...props,
            output: {...output, status: {...output.status, [field]: props.originNodes}}
          })
      ).toThrow(`assignment-validation output.status.${field} must have 1 rows`);
    }
    const unsupported = {...output.status, iterationCount: view('unsupported', 'uint32', 1)};
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          output: {...output, status: unsupported}
        })
    ).toThrow(/assignment-validation .*output\.status\.iterationCount/);
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          output: {...output, unresolvedDemand: output.unreachableDemand}
        })
    ).toThrow(/assignment-validation .*overlap/);
    const shareInput = graph.createDataView(props.flows.buffer, {format: 'float32', length: 1});
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          output: {...output, totalLoadedDemand: shareInput}
        })
    ).toThrow('assignment-validation outputs must not share buffers with inputs');
  });

  it('refuses large search graphs and captures budgets and nested outputs', () => {
    const {graph, props, view} = createFixture();
    expect(
      () =>
        new GPUTrafficAssignment({
          ...props,
          originNodes: view('many-origins', 'uint32', 4096)
        })
    ).toThrow(/assignment-validation .*estimated command node count.*32768/);

    const contributor = new GPUTrafficAssignment(props);
    const originalComplete = props.output.status.complete;
    props.maximumPathLength = 1;
    props.maximumIterations = 1024;
    props.output.status.complete = view('new-complete', 'uint32', 1);
    recordWGSLKernelNodes(graph);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const measure = getWGSLKernelNodeRecord(graph, 'assignment-validation-measure');
    expect(measure?.source).toContain('MAXIMUM_PATH_LENGTH: u32 = 3u');
    expect(measure?.source).toContain('SEARCH_STRIDE: u32 = 64u');
    const publish = getWGSLKernelNodeRecord(graph, 'assignment-validation-publish');
    expect(publish?.bindings.find(binding => binding.name === 'complete')?.view).toBe(
      originalComplete
    );
    expect(
      getWGSLKernelNodeRecord(graph, 'assignment-validation-internal-search-0-relax-0')?.indirect
    ).toBe(true);
    for (const pass of ['relax-0', 'predecessors']) {
      const source = getWGSLKernelNodeRecord(
        graph,
        `assignment-validation-internal-search-0-${pass}`
      )?.source;
      // A device returning ordinary IEEE infinity can pass the headless fixture with the old
      // shader. Require the bitwise rejection before the addition on every backend.
      expect(source).toContain('weightBits < 0x7f800000u || (weightBits & 0x7fffffffu) == 0u');
      expect(source).toMatch(
        /!isPassableWeight\(weightBits\)\) \{ continue; \}[\s\S]*sourceCost \+ weight/
      );
    }
  });
});
