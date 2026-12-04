// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it, vi} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNetworkDeltaSteppingRouting} from '../../../../src/gpu-network/network-optimization/delta-stepping-routing/gpu-network-delta-stepping-routing';
import {
  getGPUNetworkDeltaSteppingRoutingParameterValues,
  type GPUNetworkDeltaSteppingRoutingProps
} from '../../../../src/gpu-network/network-optimization/delta-stepping-routing/delta-stepping-routing-parameters';
import {createNullWebGPUDevice} from '../../../utils/gpu-contributor-test-utils';
import {
  CLOSED_EDGES,
  computeDijkstra,
  NO_PREDECESSOR,
  reconstructRoute,
  REOPEN_LIGHT_BUCKET,
  TIED_ROUTES
} from './delta-stepping-routing-oracle';

function setupRouting(nodeCount = 10, edgeCount = 17, batchCount = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const uintView = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const props: GPUNetworkDeltaSteppingRoutingProps = {
    topology: {
      offsets: uintView('offsets', nodeCount + 1),
      neighbors: uintView('neighbors', edgeCount),
      weights: floatView('weights', edgeCount)
    },
    sources: uintView('sources', batchCount),
    parameters: floatView('parameters', 1),
    bucketCount: 4,
    maximumIterations: 2,
    output: {
      costs: floatView('costs', batchCount * nodeCount),
      predecessorEdges: uintView('predecessors', batchCount * nodeCount),
      routingStatus: uintView('status', batchCount),
      status: {
        complete: uintView('complete', 1),
        iterationLimitReached: uintView('iteration-limit-reached', 1),
        candidateOverflow: uintView('candidate-overflow', 1)
      }
    }
  };
  return {graph, props};
}

describe('delta-stepping routing construction', () => {
  it('checks named metadata and limits before declaring commands', () => {
    const {props} = setupRouting();
    for (const [changes, refusal] of [
      [{topology: undefined}, /topology must supply packed CSR views/],
      [
        {topology: {...props.topology, status: {}}},
        /topology.status requires a status-aware handoff/
      ],
      [{topology: {...props.topology, offsets: props.parameters}}, /topology.offsets.*uint32/],
      [
        {topology: {...props.topology, offsets: props.output.status.complete}},
        /topology.offsets.*at least two rows/
      ],
      [{topology: {...props.topology, weights: undefined}}, /topology.weights is required/],
      [{topology: {...props.topology, weights: props.parameters}}, /topology.weights length/],
      [{sources: props.parameters}, /sources.*uint32/],
      [{parameters: props.sources}, /parameters.*float32/],
      [{parameters: props.output.costs}, /parameters must have 1 rows/],
      [{bucketCount: 0}, /bucketCount.*16777216/],
      [{bucketCount: 16777217}, /bucketCount.*16777216/],
      [{maximumIterations: -1}, /maximumIterations.*1024/],
      [{maximumIterations: 1025}, /maximumIterations.*1024/],
      [{output: undefined}, /output must supply costs, predecessorEdges, routingStatus and status/],
      [{output: {...props.output, status: undefined}}, /output.status must supply complete/],
      [{output: {...props.output, status: {}}}, /output.status.complete.*one uint32 row/],
      [
        {
          output: {
            ...props.output,
            status: {...props.output.status, iterationLimitReached: undefined}
          }
        },
        /output.status.iterationLimitReached.*one uint32 row/
      ],
      [
        {output: {...props.output, status: {...props.output.status, candidateOverflow: undefined}}},
        /output.status.candidateOverflow.*one uint32 row/
      ],
      [
        {
          output: {
            ...props.output,
            status: {...props.output.status, approximation: props.output.routingStatus}
          }
        },
        /output.status.approximation has no writer/
      ],
      [
        {output: {...props.output, status: {...props.output.status, complete: props.sources}}},
        /output.status.complete must have 1 rows/
      ],
      [
        {output: {...props.output, status: {...props.output.status, complete: props.parameters}}},
        /output.status.complete.*uint32/
      ],
      [{output: {...props.output, costs: props.output.predecessorEdges}}, /output.costs.*float32/],
      [{output: {...props.output, costs: props.parameters}}, /output.costs must have 30 rows/],
      [
        {output: {...props.output, predecessorEdges: props.output.costs}},
        /output.predecessorEdges.*uint32/
      ],
      [
        {output: {...props.output, predecessorEdges: props.sources}},
        /output.predecessorEdges must have 30 rows/
      ],
      [
        {output: {...props.output, routingStatus: props.parameters}},
        /output.routingStatus.*uint32/
      ],
      [
        {output: {...props.output, routingStatus: props.output.predecessorEdges}},
        /output.routingStatus must have 3 rows/
      ],
      [
        {output: {...props.output, routingStatus: props.sources}},
        /output.routingStatus conflicts with sources/
      ],
      [
        {
          output: {
            ...props.output,
            status: {
              ...props.output.status,
              converged: props.output.status.complete
            }
          }
        },
        /output.status.complete.*output.status.converged|output.status.converged.*output.status.complete/
      ]
    ] as const) {
      const construct = () =>
        new GPUNetworkDeltaSteppingRouting({
          ...props,
          ...changes
        } as GPUNetworkDeltaSteppingRoutingProps);
      expect(construct).toThrow(/^network-delta-stepping-routing /);
      expect(construct).toThrow(refusal);
    }
    const other = setupRouting();
    expect(
      () => new GPUNetworkDeltaSteppingRouting({...props, sources: other.props.sources})
    ).toThrow(/^network-delta-stepping-routing views must belong to the target graph/);
    const contributor = new GPUNetworkDeltaSteppingRouting(props);
    expect(() => contributor.getCommandNodes(other.graph)).toThrow(
      /^network-delta-stepping-routing views must belong to the target graph/
    );
  });

  it('rejects hidden writable status destinations and accepts status metadata', () => {
    const {graph, props} = setupRouting();
    const status = {...props.output.status, label: 'morning'};
    const withStatus = {...props, output: {...props.output, status}};
    expect(() => new GPUNetworkDeltaSteppingRouting(withStatus)).not.toThrow();
    Object.defineProperty(status, 'inputIncomplete', {
      enumerable: false,
      value: createTransientView(graph, 'unsupported-status', 'uint32', 1)
    });
    expect(() => new GPUNetworkDeltaSteppingRouting(withStatus)).toThrow(
      /^network-delta-stepping-routing output.status.inputIncomplete has no writer/
    );
  });

  it('accepts disjoint words across dispatches and rejects overlapping writable ranges', () => {
    const {graph, props} = setupRouting(2, 0, 1);
    const packed = createTransientView(graph, 'packed-status', 'uint32', 3);
    const routingStatus = graph.createDataView(packed.buffer, {format: 'uint32', length: 1});
    const complete = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const output = {...props.output, routingStatus, status: {...props.output.status, complete}};
    expect(() =>
      new GPUNetworkDeltaSteppingRouting({...props, output}).getCommandNodes(graph)
    ).not.toThrow();
    expect(
      () =>
        new GPUNetworkDeltaSteppingRouting({
          ...props,
          output: {...output, status: {...output.status, complete: routingStatus}}
        })
    ).toThrow(/output.routingStatus.*output.status.complete.*logical byte ranges must not overlap/);
    const converged = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 8
    });
    expect(
      () =>
        new GPUNetworkDeltaSteppingRouting({
          ...props,
          output: {...output, status: {...output.status, converged}}
        })
    ).toThrow(
      /output.status.complete.*output.status.converged.*aligned binding byte ranges must not overlap/
    );
  });

  it('checks batch products before attempting allocations for the derived scratch', () => {
    const {graph, props} = setupRouting();
    const construct = (changes: Partial<GPUNetworkDeltaSteppingRoutingProps>) =>
      new GPUNetworkDeltaSteppingRouting({...props, ...changes});
    const sources = createTransientView(graph, 'many-sources', 'uint32', 65536);
    expect(() =>
      construct({
        sources: createTransientView(graph, 'too-many-sources', 'uint32', 65537)
      })
    ).toThrow(/^network-delta-stepping-routing sources.length must be at most 65536/);
    expect(() =>
      construct({
        sources,
        topology: {
          ...props.topology,
          offsets: createTransientView(graph, 'many-offsets', 'uint32', 16385)
        }
      })
    ).toThrow(
      /^network-delta-stepping-routing sources.length times node count must be at most 1073741823/
    );
    expect(() =>
      construct({
        sources,
        topology: {
          ...props.topology,
          neighbors: createTransientView(graph, 'many-neighbors', 'uint32', 32768),
          weights: createTransientView(graph, 'many-weights', 'float32', 32768)
        }
      })
    ).toThrow(
      /^network-delta-stepping-routing sources.length times edge count must be at most 2147483647/
    );
  });

  it('packs only positive normal float32 deltas', () => {
    for (const delta of [0, -1, NaN, Infinity, 2 ** -127, 2 ** 128]) {
      expect(() => getGPUNetworkDeltaSteppingRoutingParameterValues(delta)).toThrow(
        /^network-delta-stepping-routing delta must be a finite number in/
      );
    }
    for (const delta of [2 ** -126, 0.1, 2 ** 128 - 2 ** 104]) {
      expect(getGPUNetworkDeltaSteppingRoutingParameterValues(delta)).toEqual(
        Float32Array.of(delta)
      );
    }
  });

  it('snapshots ports and declares bounded, indirect distance and path work', () => {
    const {graph, props} = setupRouting();
    recordWGSLKernelNodes(graph);
    const contributor = new GPUNetworkDeltaSteppingRouting(props);
    const originalParameters = props.parameters;
    const originalComplete = props.output.status.complete;
    props.maximumIterations = 0;
    props.bucketCount = 1;
    props.parameters = props.output.costs;
    props.output.status.complete = props.sources;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const prefix = 'network-delta-stepping-routing';
    const snapshot = getWGSLKernelNodeRecord(graph, `${prefix}-distance-0-snapshot`);
    expect(snapshot?.source).toContain('const BUCKET_COUNT: u32 = 4u');
    expect(snapshot?.bindings.find(binding => binding.name === 'parameters')?.view).toBe(
      originalParameters
    );
    expect(snapshot?.indirect).toBe(true);
    const minimum = nodes.find(node => node.id === `${prefix}-distance-0-minimum`);
    expect(minimum?.workload?.operation).toBe('GPUSegmentedReduction');
    expect(minimum?.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    const wave = getWGSLKernelNodeRecord(graph, `${prefix}-path-1-wave`);
    expect(wave?.indirect).toBe(true);
    expect(wave?.source).toContain('oldDepth >= depth');
    expect(wave?.source).toContain('atomicMin(&paths[neighborPath + PATH_EDGE], edgeSlot)');
    const finalGate = getWGSLKernelNodeRecord(graph, `${prefix}-check-path-limit-gate`);
    const finalCheck = nodes.find(node => node.id === `${prefix}-check-path-limit`);
    expect(finalGate?.body).toContain('telemetry[telemetryOffset + PATH_ACTIVE] == 0u');
    expect(finalGate?.body).toContain('dispatch[dispatchOffset + 0u] = 0u');
    expect(finalCheck?.condition).toMatchObject({
      source: 'gpu',
      mode: 'indirect',
      buffer: finalGate?.bindings.find(binding => binding.name === 'dispatch')?.view.buffer
    });
    const status = getWGSLKernelNodeRecord(graph, `${prefix}-publish-diagnostics`);
    expect(status?.bindings.find(binding => binding.name === 'complete')?.view).toBe(
      originalComplete
    );
  });

  it('still declares status publication for empty batches and edgeless graphs', () => {
    for (const [edgeCount, batchCount, expectedNodes] of [
      [17, 0, 1],
      [0, 3, 7]
    ]) {
      const {graph, props} = setupRouting(10, edgeCount, batchCount);
      if (batchCount === 0) {
        Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {value: 3});
      }
      const contributor = new GPUNetworkDeltaSteppingRouting(props);
      expect(contributor.getCommandNodes(graph)).toHaveLength(expectedNodes);
    }
  });

  it('can retry on the same graph after refusing too many storage bindings', () => {
    const {graph, props} = setupRouting(2, 1, 1);
    const {device} = graph;
    const id = 'retry-delta';
    const status = {
      ...props.output.status,
      converged: createTransientView(graph, 'converged', 'uint32', 1),
      iterationCount: createTransientView(graph, 'iterations', 'uint32', 1),
      invalidCount: createTransientView(graph, 'invalid', 'uint32', 1)
    };
    const routing = {...props, id, maximumIterations: 0, output: {...props.output, status}};
    const createScratch = vi.spyOn(graph, 'createTransientBuffer');
    try {
      Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {value: 6});
      expect(() => graph.add(new GPUNetworkDeltaSteppingRouting(routing))).toThrow(
        /^retry-delta required storage bindings per shader stage must be at most 6/
      );
      expect(createScratch).not.toHaveBeenCalled();
      expect(() =>
        graph.add(
          new GPUNetworkDeltaSteppingRouting({
            ...routing,
            output: {...routing.output, status: {...status, converged: undefined}}
          })
        )
      ).not.toThrow();
    } finally {
      createScratch.mockRestore();
      device.destroy();
    }
  });

  it('refuses an oversized label binding even when each caller view fits', () => {
    // Declaration-only views. No GPU allocation is made in this test.
    const {graph, props} = setupRouting(8388609, 1, 1);
    const contributor = new GPUNetworkDeltaSteppingRouting(props);
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^network-delta-stepping-routing labels needs 134217744 bytes in one binding/
    );
  });
});

describe('independent Dijkstra oracle', () => {
  it('preserves parallel edge slots and chooses fewest-edge, then smallest-parent tight paths', () => {
    const result = computeDijkstra(TIED_ROUTES, 0);
    expect(result.costs).toEqual([0, 0, 0, 0, 1, 1, 4, 1, 4, Infinity]);
    expect(result.predecessorEdges).toEqual([
      NO_PREDECESSOR,
      1,
      0,
      6,
      2,
      7,
      13,
      4,
      15,
      NO_PREDECESSOR
    ]);
    expect(reconstructRoute(TIED_ROUTES, result.predecessorEdges, 0, 8)).toEqual([2, 13, 15]);
    expect(reconstructRoute(TIED_ROUTES, result.predecessorEdges, 0, 3)).toEqual([1, 6]);
    expect(computeDijkstra(TIED_ROUTES, 9).costs).toEqual([...Array(9).fill(Infinity), 0]);
  });

  it('finds both the revised light label and the heavy route from that label', () => {
    const result = computeDijkstra(REOPEN_LIGHT_BUCKET, 0);
    expect(result.costs).toEqual([0, 1, 0.5, 6, 6, 1]);
    expect(reconstructRoute(REOPEN_LIGHT_BUCKET, result.predecessorEdges, 0, 4)).toEqual([
      1, 4, 2, 5
    ]);
    expect(reconstructRoute(REOPEN_LIGHT_BUCKET, result.predecessorEdges, 0, 5)).toEqual([1, 4, 3]);
  });

  it('skips negative and nonfinite costs while retaining original slots', () => {
    expect(computeDijkstra(CLOSED_EDGES, 0)).toEqual({
      costs: [0, 1, Infinity],
      predecessorEdges: [NO_PREDECESSOR, 0, NO_PREDECESSOR]
    });
    expect(computeDijkstra(CLOSED_EDGES, 2).costs).toEqual([Infinity, Infinity, 0]);
  });
});
