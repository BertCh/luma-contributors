// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import type {GPUNetworkAdjacency} from '../../../src/analysis-core/contracts/network-topology';
import {AnalysisValidationError} from '../../../src/analysis-core/kernels/analysis-validation-error';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNetworkTraversalAdapter,
  type GPUNetworkTraversalAdapterProps
} from '../../../src/gpu-network/graph-traversal-adapter/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateDenseTraversal,
  FRACTIONAL_ADJACENCY,
  MISSING_DESTINATION,
  WEIGHTED_ADJACENCY
} from './network-traversal-adapter-oracle';

function createContext() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  const view = <Format extends 'uint32' | 'float32' | 'sint32'>(format: Format, length: number) =>
    createTransientView(graph, `adapter-view-${nextView++}`, format, length);
  const dense: Extract<GPUNetworkTraversalAdapterProps, {kind: 'dense'}> = {
    id: 'adapter',
    kind: 'dense',
    nodeCount: 2,
    adjacency: view('uint32', 4),
    output: {offsets: view('uint32', 3), neighbors: view('uint32', 4), weights: view('float32', 4)}
  };
  const csr: Extract<GPUNetworkTraversalAdapterProps, {kind: 'csr'}> = {
    id: 'adapter',
    kind: 'csr',
    topology: {
      offsets: view('uint32', 3),
      neighbors: view('uint32', 4),
      weights: view('float32', 4)
    }
  };
  return {device, graph, view, dense, csr};
}

type Context = ReturnType<typeof createContext>;
type Refusal = [string, (context: Context) => void, string, string?];

function expectRefusal(props: GPUNetworkTraversalAdapterProps, message: string, path?: string) {
  const construct = () => new GPUNetworkTraversalAdapter(props);
  if (!path) {
    expect(construct).toThrow(`adapter ${message}`);
    return;
  }
  let failure: unknown;
  try {
    construct();
  } catch (error) {
    failure = error;
  }
  expect(failure).toBeInstanceOf(AnalysisValidationError);
  expect(failure).toMatchObject({
    id: 'adapter',
    contributor: 'GPUNetworkTraversalAdapter',
    code: 'VIEW_FORMAT',
    path,
    message: expect.stringContaining(`adapter ${message}`)
  });
}

describe('GPUNetworkTraversalAdapter construction', () => {
  const denseRefusals: Refusal[] = [
    ['kind', ({dense}) => Reflect.set(dense, 'kind', 'coo'), 'kind must be csr or dense'],
    ['output', ({dense}) => Reflect.deleteProperty(dense, 'output'), 'output must supply offsets'],
    [
      'zero nodes',
      ({dense}) => {
        dense.nodeCount = 0;
      },
      'nodeCount must be an integer in [1, 65535]'
    ],
    [
      'offset overflow',
      ({dense}) => {
        dense.nodeCount = 65_536;
      },
      'nodeCount must be an integer in [1, 65535]'
    ],
    [
      'matrix format',
      ({dense, view}) => {
        dense.adjacency = view('sint32', 4) as unknown as GraphDataView<'uint32'>;
      },
      'adjacency must be packed, uint32-aligned uint32 or float32 GPU data',
      'adjacency'
    ],
    [
      'matrix stride',
      ({dense, graph, view}) => {
        const backing = view('uint32', 7);
        dense.adjacency = graph.createDataView(backing.buffer, {
          format: 'uint32',
          length: 4,
          byteStride: 8
        });
      },
      'adjacency must be packed, uint32-aligned uint32 or float32 GPU data',
      'adjacency'
    ],
    [
      'matrix length',
      ({dense, view}) => {
        dense.adjacency = view('uint32', 3);
      },
      'adjacency must have 4 rows'
    ],
    [
      'offset format',
      ({dense, view}) => {
        dense.output.offsets = view('float32', 3) as unknown as GraphDataView<'uint32'>;
      },
      'output.offsets must be packed, uint32-aligned uint32 GPU data',
      'output.offsets'
    ],
    [
      'offset length',
      ({dense, view}) => {
        dense.output.offsets = view('uint32', 2);
      },
      'output.offsets must have 3 rows'
    ],
    [
      'destination format',
      ({dense, view}) => {
        dense.output.neighbors = view('float32', 4) as unknown as GraphDataView<'uint32'>;
      },
      'output.neighbors must be packed, uint32-aligned uint32 GPU data',
      'output.neighbors'
    ],
    [
      'destination length',
      ({dense, view}) => {
        dense.output.neighbors = view('uint32', 3);
      },
      'output.neighbors must have 4 rows'
    ],
    [
      'weight format',
      ({dense, view}) => {
        dense.output.weights = view('uint32', 4) as unknown as GraphDataView<'float32'>;
      },
      'output.weights must be packed, uint32-aligned float32 GPU data',
      'output.weights'
    ],
    [
      'weight length',
      ({dense, view}) => {
        dense.output.weights = view('float32', 5);
      },
      'output.weights must have 4 rows'
    ],
    [
      'input alias',
      ({dense}) => {
        dense.adjacency = dense.output.neighbors;
      },
      'output.neighbors must use a different buffer from adjacency'
    ],
    [
      'output alias',
      ({dense, graph}) => {
        dense.output.weights = graph.createDataView(dense.output.neighbors.buffer, {
          format: 'float32',
          length: 4
        });
      },
      'output.neighbors chunk 0 and output.weights chunk 0 aligned binding byte ranges must not overlap'
    ]
  ];
  for (const [name, mutate, message, path] of denseRefusals) {
    it(`refuses dense ${name}`, () => {
      const context = createContext();
      mutate(context);
      expectRefusal(context.dense, message, path);
    });
  }

  const csrRefusals: Refusal[] = [
    [
      'missing topology',
      ({csr}) => Reflect.deleteProperty(csr, 'topology'),
      'topology must supply CSR views'
    ],
    [
      'short offsets',
      ({csr, view}) => {
        csr.topology.offsets = view('uint32', 1);
      },
      'topology.offsets must contain at least two rows'
    ],
    [
      'bad destinations',
      ({csr, view}) => {
        csr.topology.neighbors = view('float32', 4) as unknown as GraphDataView<'uint32'>;
      },
      'topology.neighbors must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      'short weights',
      ({csr, view}) => {
        csr.topology.weights = view('float32', 3);
      },
      'topology.weights length must equal topology.neighbors length'
    ],
    [
      'missing weights',
      ({csr}) => {
        delete csr.topology.weights;
      },
      'output.weights is required without topology.weights'
    ],
    [
      'two weight columns',
      ({csr, view}) => {
        csr.output = {weights: view('float32', 4)};
      },
      'output.weights requires topology.weights to be omitted'
    ],
    [
      'bad unit-weight format',
      ({csr, view}) => {
        delete csr.topology.weights;
        csr.output = {weights: view('uint32', 4) as unknown as GraphDataView<'float32'>};
      },
      'output.weights must be packed, uint32-aligned float32 GPU data',
      'output.weights'
    ],
    [
      'short unit weights',
      ({csr, view}) => {
        delete csr.topology.weights;
        csr.output = {weights: view('float32', 3)};
      },
      'output.weights must have 4 rows'
    ],
    [
      'overlapping unit weights',
      ({csr, graph, view}) => {
        delete csr.topology.weights;
        const backing = view('uint32', 5);
        csr.topology.neighbors = graph.createDataView(backing.buffer, {
          format: 'uint32',
          length: 4
        });
        csr.output = {
          weights: graph.createDataView(backing.buffer, {
            format: 'float32',
            length: 4,
            byteOffset: 4
          })
        };
      },
      'topology.neighbors chunk 0 and output.weights chunk 0 logical byte ranges must not overlap'
    ]
  ];
  for (const [name, mutate, message, path] of csrRefusals) {
    it(`refuses CSR ${name}`, () => {
      const context = createContext();
      mutate(context);
      expectRefusal(context.csr, message, path);
    });
  }

  it('rejects the CSR handoff whenever a producer owns a status word', () => {
    const {csr, view} = createContext();
    // Model an untyped handoff or a caller whose base topology type hid the status field.
    const topology: GPUNetworkAdjacency = Object.assign({}, csr.topology, {
      status: {overflow: view('uint32', 1)}
    });
    expect(() => new GPUNetworkTraversalAdapter({...csr, topology})).toThrow(
      'adapter topology.status requires a traversal handoff that preserves producer status'
    );
  });

  it('rejects offsets from another graph before a unit fill can be declared', () => {
    const {csr, graph, device, view} = createContext();
    const otherGraph = new GPUCommandGraph(device);
    csr.topology.offsets = createTransientView(otherGraph, 'foreign-offsets', 'uint32', 3);
    delete csr.topology.weights;
    csr.output = {weights: view('float32', 4)};
    recordWGSLKernelNodes(graph);
    expect(() => graph.add(new GPUNetworkTraversalAdapter(csr))).toThrow(
      'adapter topology views and output.weights must belong to the same graph'
    );
    expect(getWGSLKernelNodeRecord(graph, 'adapter-weights')).toBeUndefined();
  });

  for (const route of ['weighted', 'unit weights', 'empty unit weights'] as const) {
    it(`preflights the target graph for CSR with ${route}`, () => {
      const {csr, device, view} = createContext();
      if (route !== 'weighted') {
        delete csr.topology.weights;
        if (route === 'empty unit weights') csr.topology.neighbors = view('uint32', 0);
        csr.output = {weights: view('float32', csr.topology.neighbors.length)};
      }
      const otherGraph = new GPUCommandGraph(device);
      const adapter = new GPUNetworkTraversalAdapter(csr);
      recordWGSLKernelNodes(otherGraph);
      expect(() => otherGraph.add(adapter)).toThrow(
        'adapter views must belong to the target graph'
      );
      expect(getWGSLKernelNodeRecord(otherGraph, 'adapter-weights')).toBeUndefined();
    });
  }

  it('accepts adjacent logical ranges even when the fill binding has an aligned prefix', () => {
    const {csr, graph, view} = createContext();
    const backing = view('uint32', 11);
    csr.topology = {
      offsets: graph.createDataView(backing.buffer, {format: 'uint32', length: 3}),
      neighbors: graph.createDataView(backing.buffer, {format: 'uint32', length: 4, byteOffset: 12})
    };
    const weights = graph.createDataView(backing.buffer, {
      format: 'float32',
      length: 4,
      byteOffset: 28
    });
    csr.output = {weights};
    const adapter = new GPUNetworkTraversalAdapter(csr);
    expect(adapter.weights).toBe(weights);
    expect(adapter.getCommandNodes(graph)).toHaveLength(1);
  });

  it('borrows CSR columns by identity and declares no conversion nodes', () => {
    const {graph, view, csr} = createContext();
    const adapter = new GPUNetworkTraversalAdapter(csr);
    const {offsets, neighbors, weights} = csr.topology;
    csr.topology.neighbors = view('uint32', 4);
    expect(adapter.offsets).toBe(offsets);
    expect(adapter.neighbors).toBe(neighbors);
    expect(adapter.weights).toBe(weights);
    expect(adapter.getCommandNodes(graph)).toEqual([]);
  });

  it('skips the fill for an empty unweighted CSR', () => {
    const {graph, view, csr} = createContext();
    csr.topology.neighbors = view('uint32', 0);
    delete csr.topology.weights;
    csr.output = {weights: view('float32', 0)};
    expect(new GPUNetworkTraversalAdapter(csr).getCommandNodes(graph)).toEqual([]);
  });

  it('preflights graph ownership before declaring a dense kernel', () => {
    const {dense, device} = createContext();
    const otherGraph = new GPUCommandGraph(device);
    const adapter = new GPUNetworkTraversalAdapter(dense);
    recordWGSLKernelNodes(otherGraph);
    expect(() => adapter.getCommandNodes(otherGraph)).toThrow(
      'adapter views must belong to the target graph'
    );
    expect(getWGSLKernelNodeRecord(otherGraph, 'adapter-convert')).toBeUndefined();
  });

  it('captures a singleton dense shape and emits both its cell and terminal offset', () => {
    const {dense, graph, view} = createContext();
    const adjacency = view('float32', 1);
    const offsets = view('uint32', 2);
    dense.adjacency = adjacency;
    dense.nodeCount = 1;
    dense.output = {offsets, neighbors: view('uint32', 1), weights: view('float32', 1)};
    const adapter = new GPUNetworkTraversalAdapter(dense);
    dense.adjacency = view('uint32', 4);
    dense.nodeCount = 2;
    dense.output.offsets = view('uint32', 3);
    recordWGSLKernelNodes(graph);
    expect(adapter.getCommandNodes(graph)).toHaveLength(1);
    const kernel = getWGSLKernelNodeRecord(graph, 'adapter-convert');
    expect(adapter.offsets).toBe(offsets);
    expect(kernel?.source).toContain('const NODE_COUNT: u32 = 1u;');
    expect(kernel?.invocationCount).toBe(2);
    expect(kernel?.source).toContain('magnitudeBits < INFINITY_BITS');
    expect(kernel?.source).toContain('index <= NODE_COUNT');
  });
});

it('distinguishes shortest cost, fewest hops, directedness and a live zero-cost edge', () => {
  const adjacency = Float32Array.from(WEIGHTED_ADJACENCY.flat());
  const result = evaluateDenseTraversal(adjacency, 4, 0, 2);
  expect(result.costs).toEqual([0, 4, 4, 6]);
  expect(result.hopDistances).toEqual([0, 1, 1, 2]);
  expect(result.offsets).toEqual([0, 4, 8, 12, 16]);
  expect(result.neighbors.slice(0, 8)).toEqual([
    MISSING_DESTINATION,
    1,
    2,
    MISSING_DESTINATION,
    MISSING_DESTINATION,
    MISSING_DESTINATION,
    2,
    MISSING_DESTINATION
  ]);
  expect(Object.is(result.weights[6], -0)).toBe(true);
  expect(result.edgeMask.flatMap((value, slot) => (value ? [slot] : []))).toEqual([
    1, 2, 6, 11, 15
  ]);
  expect(evaluateDenseTraversal(adjacency, 4, 3, 2).costs).toEqual([
    Infinity,
    Infinity,
    Infinity,
    0
  ]);
});

it('rounds the uploaded weight and each intermediate candidate to float32', () => {
  const adjacency = Float32Array.from(FRACTIONAL_ADJACENCY.flat());
  const result = evaluateDenseTraversal(adjacency, 4, 0, 3);
  // At 2^24, the 0.1 has rounded away and the final +1 ties back to the even float32 value.
  expect(result.costs).toEqual([0, 0.10000000149011612, 16_777_216, 16_777_216]);
  expect(Math.fround(adjacency[1] + adjacency[6] + adjacency[11])).toBe(16_777_218);
  expect(result.hopDistances).toEqual([0, 1, 2, 3]);
});
