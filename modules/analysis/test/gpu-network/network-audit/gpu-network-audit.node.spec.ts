// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  GPUNetworkAudit,
  GPU_NETWORK_AUDIT_ISSUE,
  GPU_NETWORK_AUDIT_NONE,
  type GPUNetworkAuditProps
} from '../../../src/gpu-network/network-audit/index';
import {
  AUDIT_EDGE_CLASSIFICATION_DECLARATIONS,
  AUDIT_EDGE_CLASSIFICATION_WGSL,
  getRegisterAuditDegreesWGSL
} from '../../../src/gpu-network/network-audit/network-audit-kernels';
import {
  AUDIT_FIXTURE,
  AUDIT_LITERAL_CASES,
  auditNetworkOnCPU,
  makeAuditStatus
} from './network-audit-oracle';

const ISSUE = GPU_NETWORK_AUDIT_ISSUE;
const NONE = GPU_NETWORK_AUDIT_NONE;

function makeFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let viewIndex = 0;
  const view = (length: number) =>
    createTransientView(graph, `word-${viewIndex++}`, 'uint32', length);
  const network = {
    nodeCount: 5,
    edges: {
      fromNodes: view(4),
      toNodes: view(4),
      lengths: createTransientView(graph, 'lengths', 'float32', 4)
    }
  };
  const props = {
    id: 'audit-validation',
    network,
    maximumIterations: 8,
    edgeGroups: view(4),
    edgeDirections: view(4),
    preservedNodes: view(5),
    output: {
      ids: view(8),
      issueFlags: view(8),
      relatedRows: view(8),
      degrees: createTransientView(graph, 'degrees', 'uint32x3', 8),
      status: makeAuditStatus(() => view(1))
    }
  };
  return {graph, props, network, view};
}

it('enumerates dangles, direction traps, pseudonodes and weak islands on a synthetic road graph', () => {
  const {nodeCount, edges, preserved} = AUDIT_FIXTURE;
  const {rows, invalidCount} = auditNetworkOnCPU(nodeCount, edges, preserved);
  const row = (id: number, issueFlags: number, relatedRow: number, degrees: number[]) => ({
    id,
    issueFlags,
    relatedRow,
    degrees
  });
  expect(invalidCount).toBe(0);
  expect(rows).toEqual([
    row(2, ISSUE.pseudoNode, NONE, [2, 2, 2]),
    row(4, ISSUE.oneWayDeadEnd, NONE, [4, 4, 2]),
    row(5, ISSUE.legalTerminus, NONE, [1, 0, 1]),
    row(6, ISSUE.dangle | ISSUE.oneWayDeadEnd, NONE, [1, 1, 0]),
    row(7, ISSUE.dangle | ISSUE.oneWaySource | ISSUE.island, 7, [1, 0, 1]),
    row(8, ISSUE.dangle | ISSUE.oneWayDeadEnd | ISSUE.island, 7, [1, 1, 0]),
    row(9, ISSUE.island, 9, [0, 0, 0]),
    row(10, ISSUE.island, 10, [2, 2, 2]),
    row(11, ISSUE.dangle | ISSUE.island, 11, [1, 0, 0]),
    row(0, ISSUE.parallelEdge, NONE, [0, 0, 0]),
    row(1, ISSUE.duplicateEdge, 0, [0, 0, 0]),
    row(2, ISSUE.parallelEdge, NONE, [0, 0, 0]),
    row(10, ISSUE.zeroLengthEdge, NONE, [0, 0, 0])
  ]);
});

it('checks orientation, unknown duplicate evidence, and a largest-component tie independently', () => {
  const {rows, unresolvedCount} = auditNetworkOnCPU(5, [
    {nodes: [0, 1], length: 1, directions: 1, equivalence: 0xfffffffe},
    {nodes: [1, 0], length: 1, directions: 2, equivalence: 0xfffffffe},
    {nodes: [1, 0], length: 1, directions: 1, equivalence: 0xfffffffe},
    {nodes: [0, 1], length: 1, directions: 1},
    {nodes: [2, 3], length: 2, directions: 2}
  ]);
  expect(rows.map(({id, issueFlags, relatedRow}) => [id, issueFlags, relatedRow])).toEqual([
    [2, ISSUE.dangle | ISSUE.oneWayDeadEnd | ISSUE.island, 2],
    [3, ISSUE.dangle | ISSUE.oneWaySource | ISSUE.island, 2],
    [4, ISSUE.island, 4],
    [0, ISSUE.parallelEdge | ISSUE.unresolvedEdgeMatch, NONE],
    [1, ISSUE.duplicateEdge, 0],
    [2, ISSUE.parallelEdge, NONE],
    [3, ISSUE.parallelEdge | ISSUE.unresolvedEdgeMatch, NONE]
  ]);
  expect(unresolvedCount).toBe(2);
});

for (const {name, nodeCount, edges, rows, invalidCount, unresolvedCount} of AUDIT_LITERAL_CASES) {
  it(`independently enumerates ${name}`, () => {
    expect(auditNetworkOnCPU(nodeCount, edges)).toEqual({rows, invalidCount, unresolvedCount});
  });
}

it('refuses outputs that alias views of a full noding handoff', () => {
  const {graph, props, network, view} = makeFixture();
  const provenance = view(4);
  const geometryOffsets = view(5);
  const nodePositions = createTransientView(graph, 'node-positions', 'float32x2', 5);
  const csrEdgeIds = view(8);
  const handoff = {
    edges: network.edges,
    topology: {
      offsets: view(6),
      neighbors: view(8),
      weights: createTransientView(graph, 'csr-weights', 'float32', 8),
      edgeIds: csrEdgeIds
    },
    nodes: {positions: nodePositions, status: {count: view(1)}},
    pieces: {
      geometry: {
        kind: 'lines' as const,
        positions: createTransientView(graph, 'piece-positions', 'float32x2', 8),
        lineOffsets: geometryOffsets
      },
      sourceFeatureRows: provenance,
      sourceFeatureIds: view(4),
      sourcePartRows: view(4),
      vertexSourceEdges: view(8),
      status: {count: view(1), overflow: view(1)}
    }
  };
  const output = {
    ...props.output,
    ids: view(4),
    issueFlags: view(4),
    relatedRows: view(4),
    degrees: createTransientView(graph, 'four-output-degrees', 'uint32x3', 4)
  };
  expect(() => new GPUNetworkAudit({...props, network: handoff, output})).not.toThrow();
  for (const input of [
    provenance,
    handoff.pieces.sourceFeatureIds,
    handoff.pieces.sourcePartRows,
    handoff.pieces.vertexSourceEdges,
    geometryOffsets,
    handoff.pieces.geometry.positions,
    nodePositions,
    csrEdgeIds
  ]) {
    const ids =
      input === provenance
        ? provenance
        : graph.createDataView(input.buffer, {format: 'uint32', length: 4});
    expect(
      () =>
        new GPUNetworkAudit({
          ...props,
          network: handoff,
          output: {...output, ids}
        })
    ).toThrow(/^audit-validation outputs must not share buffers with inputs/);
  }
});

it('enforces named input and output layout limits before declaring nodes', () => {
  const {graph, props, network, view} = makeFixture();
  const shortDegrees = createTransientView(graph, 'short-degrees', 'uint32x3', 4);
  const refusals: readonly [GPUNetworkAuditProps, RegExp][] = [
    [
      {...props, network: undefined} as unknown as GPUNetworkAuditProps,
      /^audit-validation network is required/
    ],
    [
      {...props, network: {...network, edges: undefined}} as unknown as GPUNetworkAuditProps,
      /^audit-validation network.edges is required/
    ],
    [
      {...props, output: undefined} as unknown as GPUNetworkAuditProps,
      /^audit-validation output is required/
    ],
    [
      {...props, output: {...props.output, status: undefined}} as unknown as GPUNetworkAuditProps,
      /^audit-validation output.status is required/
    ],
    [{...props, maximumIterations: -1}, /^audit-validation maximumIterations.*256/],
    [{...props, maximumIterations: 257}, /^audit-validation maximumIterations.*256/],
    [
      {...props, network: {...network, nodeCount: 0}},
      /^audit-validation network.nodeCount.*1048576/
    ],
    [
      {...props, network: {...network, nodeCount: 1048577}},
      /^audit-validation network.nodeCount.*1048576/
    ],
    [
      {...props, network: {...network, edges: {...network.edges, fromNodes: view(1048577)}}},
      /^audit-validation network.edges.fromNodes rows.*1048576/
    ],
    [
      {...props, network: {...network, edges: {...network.edges, toNodes: view(3)}}},
      /^audit-validation network.edges.toNodes.*4 rows/
    ],
    [
      {
        ...props,
        network: {
          ...network,
          edges: {...network.edges, lengths: view(4) as unknown as GraphDataView<'float32'>}
        }
      },
      /^audit-validation network.edges.lengths.*float32/
    ],
    [{...props, edgeDirections: view(3)}, /^audit-validation edgeDirections.*4 rows/],
    [{...props, edgeGroups: view(3)}, /^audit-validation edgeGroups.*4 rows/],
    [{...props, preservedNodes: view(4)}, /^audit-validation preservedNodes.*5 rows/],
    [
      {...props, output: {...props.output, ids: view(2097153)}},
      /^audit-validation output.ids rows.*2097152/
    ],
    [
      {...props, output: {...props.output, issueFlags: view(7)}},
      /^audit-validation output.issueFlags.*8 rows/
    ],
    [
      {...props, output: {...props.output, relatedRows: view(7)}},
      /^audit-validation output.relatedRows.*8 rows/
    ],
    [
      {
        ...props,
        output: {...props.output, degrees: view(8) as unknown as GraphDataView<'uint32x3'>}
      },
      /^audit-validation output.degrees.*uint32x3/
    ],
    [
      {...props, output: {...props.output, degrees: shortDegrees}},
      /^audit-validation output.degrees.*8 rows/
    ],
    [
      {...props, output: {...props.output, status: {...props.output.status, count: view(2)}}},
      /^audit-validation output.status.count.*one uint32 row/
    ],
    [
      {...props, output: {...props.output, status: {...props.output.status, converged: view(2)}}},
      /^audit-validation output.status.converged.*1 rows/
    ],
    [
      {
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, approximation: view(1)} as typeof props.output.status
        }
      },
      /^audit-validation output.status.*approximation/
    ],
    [
      {...props, output: {...props.output, issueFlags: props.output.ids}},
      /^audit-validation .*output.issueFlags/
    ],
    [
      {
        ...props,
        output: {
          ...props.output,
          ids: props.edgeDirections,
          issueFlags: view(4),
          relatedRows: view(4),
          degrees: shortDegrees
        }
      },
      /^audit-validation outputs must not share buffers with inputs/
    ]
  ];
  for (const [input, message] of refusals) {
    expect(() => new GPUNetworkAudit(input)).toThrow(message);
  }
});

it('snapshots construction inputs, emits gated upstream rounds and bounds storage bindings and node count', () => {
  const {graph, props, network, view} = makeFixture();
  const originalToNodes = network.edges.toNodes;
  const originalDirections = props.edgeDirections;
  const originalDegrees = props.output.degrees;
  const originalCount = props.output.status.count;
  const audit = new GPUNetworkAudit(props);
  props.maximumIterations = 0;
  props.edgeDirections = view(3);
  props.output.status.count = view(2);
  props.output.degrees = createTransientView(graph, 'different-degrees', 'uint32x3', 1);
  network.nodeCount = 1;
  network.edges.toNodes = view(0);
  const nodes = audit.getCommandNodes(graph);
  for (const [variant, original, replacement] of [
    ['prepare-edges', originalToNodes, network.edges.toNodes],
    ['prepare-edges', originalDirections, props.edgeDirections],
    ['scatter-issue-rows', originalDegrees, props.output.degrees],
    ['publish-counts', originalCount, props.output.status.count]
  ] as const) {
    const resources =
      nodes.find(node => node.id === `audit-validation-${variant}`)?.resources ?? [];
    const bindings = resources.flatMap(resource => ('buffer' in resource ? [resource.buffer] : []));
    expect(bindings).toContain(original);
    expect(bindings).not.toContain(replacement);
  }
  expect(audit.maximumIterations).toBe(8);
  expect(nodes.length).toBeLessThanOrEqual(audit.estimatedCommandNodeCount);
  expect(nodes.filter(node => node.id.includes('-weak-components-iteration-'))).toHaveLength(24);
  expect(
    nodes
      .filter(node => node.id.includes('-weak-components-iteration-'))
      .every(node => node.type === 'compute' && Boolean(node.condition))
  ).toBe(true);
  expect(
    nodes.every(
      node =>
        (node.resources ?? []).filter(
          resource => 'buffer' in resource && resource.usage !== 'indirect'
        ).length <= 8
    )
  ).toBe(true);
  expect(AUDIT_EDGE_CLASSIFICATION_DECLARATIONS).toContain('lowerBoundPairKeys(');
  expect(AUDIT_EDGE_CLASSIFICATION_WGSL).toContain(
    'lowerBoundEquivalenceKeys(first, after, equivalence)'
  );
  expect(getRegisterAuditDegreesWGSL(true)).toContain('atomicXor');
  expect(getRegisterAuditDegreesWGSL(false)).not.toContain('frameOffset');
});

it('preflights caller view graph ownership and derived scratch limits', () => {
  const {props} = makeFixture();
  const audit = new GPUNetworkAudit(props);
  expect(() => audit.getCommandNodes(makeFixture().graph)).toThrow(/^audit-validation .*graph/);

  const smallBindingGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const word = (name: string) => createTransientView(smallBindingGraph, name, 'uint32', 1);
  const limitedAudit = new GPUNetworkAudit({
    ...props,
    network: {
      nodeCount: 64,
      edges: {
        fromNodes: createTransientView(smallBindingGraph, 'empty-first', 'uint32', 0),
        toNodes: createTransientView(smallBindingGraph, 'empty-second', 'uint32', 0),
        lengths: createTransientView(smallBindingGraph, 'empty-lengths', 'float32', 0)
      }
    },
    edgeGroups: undefined,
    edgeDirections: undefined,
    preservedNodes: undefined,
    output: {
      ids: word('ids'),
      issueFlags: word('issues'),
      relatedRows: word('related'),
      degrees: createTransientView(smallBindingGraph, 'short-degrees', 'uint32x3', 1),
      status: makeAuditStatus(word)
    }
  });
  Object.defineProperty(smallBindingGraph.device.limits, 'maxStorageBufferBindingSize', {
    value: 512
  });
  expect(() => limitedAudit.getCommandNodes(smallBindingGraph)).toThrow(
    /^audit-validation node degree scratch.*512/
  );
});

it('binds only the first row of noding status views and rejects empty inputs', () => {
  const {graph, props, network, view} = makeFixture();
  const count = view(2);
  const overflowBacking = view(3);
  const overflow = graph.createDataView(overflowBacking.buffer, {
    format: 'uint32',
    byteOffset: 4,
    length: 2
  });
  const uncertainCount = view(1);
  const noded = {
    ...props,
    network: {
      edges: network.edges,
      topology: {
        offsets: createTransientView(graph, 'offsets', 'uint32', 6),
        neighbors: createTransientView(graph, 'neighbors', 'uint32', 8),
        weights: createTransientView(graph, 'weights', 'float32', 8)
      },
      nodes: {status: {count}},
      pieces: {status: {count: view(1), overflow: view(1)}},
      status: {overflow, uncertainCount}
    }
  };
  const nodes = new GPUNetworkAudit(noded).getCommandNodes(graph);
  for (const [variant, source] of [
    ['initialize-frame', count],
    ['inherit-noding-loss', overflow]
  ] as const) {
    const resources =
      nodes.find(node => node.id === `audit-validation-${variant}`)?.resources ?? [];
    const prefix = resources
      .flatMap(resource => ('buffer' in resource ? [resource.buffer] : []))
      .find(binding => 'byteOffset' in binding && binding.buffer === source.buffer);
    expect(prefix).toMatchObject({byteOffset: source.byteOffset, length: 1});
  }
  expect(
    () =>
      new GPUNetworkAudit({
        ...noded,
        network: {...noded.network, status: {overflow, uncertainCount: view(0)}}
      })
  ).toThrow(/^audit-validation network.status.uncertainCount.*at least one uint32 row/);
  expect(
    () =>
      new GPUNetworkAudit({
        ...noded,
        network: {...noded.network, status: {overflow, uncertainCount, complete: view(2)}}
      })
  ).toThrow(/^audit-validation network.status.complete.*1 rows/);
});
