// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUNodedNetworkTopologyPort} from '../../analysis-core/contracts/network-topology';
import {validateGPUNetworkTopology} from '../../analysis-core/contracts/network-topology';
import type {
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  COMPONENT_WORKGROUP_SIZE,
  getWeakComponentForestNodeCount
} from '../../analysis-core/kernels/weak-component-forest';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUNetworkNodingEdges,
  GPUNetworkNodingOutput
} from '../network-noding/gpu-network-noding';
import {
  getSubView,
  validateNetworkOutputsDisjointFromInputs,
  validateNetworkViewBindings,
  validateNetworkWritableViews
} from '../network-view-utils';
import {getNetworkAuditNodes} from './network-audit-nodes';
import {
  GPU_NETWORK_AUDIT_DEFAULT_ITERATIONS,
  GPU_NETWORK_AUDIT_MAXIMUM_EDGE_COUNT,
  GPU_NETWORK_AUDIT_MAXIMUM_ITERATIONS,
  GPU_NETWORK_AUDIT_MAXIMUM_NODE_COUNT,
  NETWORK_AUDIT_FIXED_NODE_ALLOWANCE,
  NETWORK_AUDIT_OPERATION,
  NETWORK_AUDIT_SCAN_REDUCTION_NODE_ALLOWANCE,
  NETWORK_AUDIT_SORT_NODE_ALLOWANCE
} from './network-audit-parameters';

type WordView = GraphDataView<'uint32'>;

type NodedAuditNetwork = GPUNodedNetworkTopologyPort & {
  edges: GPUNetworkNodingEdges;
  topology: Pick<GPUNetworkNodingOutput['topology'], 'edgeIds'>;
  nodes: Partial<Pick<GPUNetworkNodingOutput['nodes'], 'positions'>> & {
    status: GPUCompletenessStatusPort;
  };
  pieces: Partial<Omit<GPUNetworkNodingOutput['pieces'], 'status'>> & {
    status: GPUCompletenessStatusPort;
  };
  status?: GPUCompletenessStatusPort;
};

/** Physical source edges aligned to node rows, or the live output of GPUNetworkNoding. */
export type GPUNetworkAuditNetwork =
  | {nodeCount: number; edges: GPUNetworkNodingEdges}
  | NodedAuditNetwork;

/** Caller-owned compact issue table. Node rows precede edge rows, with ascending source rows. */
export type GPUNetworkAuditOutput = Pick<GPUCompactOutput, 'ids'> & {
  /** One mask of GPU_NETWORK_AUDIT_ISSUE bits per issue row. */
  issueFlags: WordView;
  /** Duplicate's lowest equivalent edge row, island's lowest node row, or 0xffffffff. */
  relatedRows: WordView;
  /** Packed [physical degree, in-degree, out-degree] for node issues; zero for edge issues. */
  degrees: GraphDataView<'uint32x3'>;
  status: {
    /** Number of issue rows written, clamped to output.ids.length. */
    count: GPUStatusScalar;
    /** Number of issue rows classified before output truncation. */
    requiredCount: GPUStatusScalar;
    /** One when the output did not hold all classified issue rows. */
    overflow: GPUStatusScalar;
    /** One when every classification completed without input loss, output loss or unresolved matches. */
    complete: GPUStatusScalar;
    /** One when weak components reached a fixed point. */
    converged: GPUStatusScalar;
    /** Actual number of weak-component iterations. */
    iterationCount: GPUStatusScalar;
    /** One when weak-component classification exhausted its budget. */
    iterationLimitReached: GPUStatusScalar;
    /** Number of live edge rows rejected for invalid endpoints, lengths or direction bits. */
    invalidCount: GPUStatusScalar;
    /** One when the noding handoff lost data or lacks evidence of completeness. */
    inputIncomplete: GPUStatusScalar;
    /** Number of representative edge rows with unresolved endpoint matches. */
    unresolvedCount?: GPUStatusScalar;
  };
};

export type GPUNetworkAuditProps = {
  id?: string;
  network: GPUNetworkAuditNetwork;
  /** One bitmask per edge: 1 is fromNodes to toNodes, 2 is reverse, 3 is both, 0 is closed. Default 3. */
  edgeDirections?: WordView;
  /**
   * Optional exact geometry and attribute equivalence keys, one per edge. Equal known keys,
   * unordered endpoints and normalized directions identify redundant records. Use 0xffffffff
   * for unknown equivalence, including a self-loop whose oriented geometry is ambiguous.
   */
  edgeGroups?: WordView;
  /** One nonzero flag per intentionally retained node, such as a cul-de-sac or a chain boundary. */
  preservedNodes?: WordView;
  /** Weak-component iteration budget, 0–256 (default 32). Zero skips nontrivial component solving. */
  maximumIterations?: number;
  output: GPUNetworkAuditOutput;
};

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'invalidCount',
  'inputIncomplete',
  'unresolvedCount'
] as const;

type NodingInput = {
  nodeCount: WordView;
  requiredNodeCount?: WordView;
  nodesComplete?: WordView;
  edgeCount: WordView;
  requiredEdgeCount?: WordView;
  piecesComplete?: WordView;
  edgeOverflow: WordView;
  candidateOverflow?: WordView;
  vertexCount?: WordView;
  requiredVertexCount?: WordView;
  overflow?: WordView;
  uncertainCount?: WordView;
  complete?: WordView;
};

const NODING_STATUS_FIELDS = [
  ['nodeCount', 'network.nodes.status.count'],
  ['requiredNodeCount', 'network.nodes.status.requiredCount'],
  ['nodesComplete', 'network.nodes.status.complete'],
  ['edgeCount', 'network.pieces.status.count'],
  ['requiredEdgeCount', 'network.pieces.status.requiredCount'],
  ['piecesComplete', 'network.pieces.status.complete'],
  ['edgeOverflow', 'network.pieces.status.overflow'],
  ['candidateOverflow', 'network.pieces.status.candidateOverflow'],
  ['vertexCount', 'network.pieces.status.vertexCount'],
  ['requiredVertexCount', 'network.pieces.status.requiredVertexCount'],
  ['overflow', 'network.status.overflow'],
  ['uncertainCount', 'network.status.uncertainCount'],
  ['complete', 'network.status.complete']
] as const satisfies readonly (readonly [keyof NodingInput, string])[];

export type NetworkAuditPlan = {
  id: string;
  nodeCount: number;
  edgeCount: number;
  maximumIterations: number;
  edges: GPUNetworkNodingEdges;
  noding?: NodingInput;
  edgeDirections?: WordView;
  edgeGroups?: WordView;
  preservedNodes?: WordView;
  output: GPUNetworkAuditOutput;
};

/**
 * Reports topology issues against original node and physical edge rows.
 *
 * Physical degree includes valid closed links, counting one representative per confirmed
 * duplicate group. A loop contributes two physical incidences. Directed degrees and weak
 * connectivity use open links. A degree-two node is a pseudo-node candidate when its two
 * distinct neighbors connect through compatible open directions. A preserved degree-one
 * node is a legal terminus and suppresses its dangle and direction-only hints. An island is
 * a node outside the largest routing component (lowest root breaks a tie), or a node with
 * no open incident arcs. On budget exhaustion, the latter alone certifies an island.
 *
 * Compile-time: ID, capacities, view shapes, which optional views are present, and
 * maximumIterations. Per-frame: every input view's contents. Lengths are supplied
 * geometric lengths; the audit reads no coordinates. No source views are written.
 */
export class GPUNetworkAudit implements GPUCommandNodeProducer {
  readonly id: string;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: NetworkAuditPlan;
  private readonly views: readonly GraphDataView[];

  constructor(inputProps: GPUNetworkAuditProps) {
    const {network, output, ...props} = captureConstructionFields(inputProps, [
      'id',
      'network',
      'edgeDirections',
      'edgeGroups',
      'preservedNodes',
      'maximumIterations',
      'output'
    ]);
    const id = props.id ?? 'network-audit';
    const identity = {id, contributor: NETWORK_AUDIT_OPERATION};
    this.id = id;
    validateRequirement(id, Boolean(network), 'network is required');
    validateRequirement(id, Boolean(output), 'output is required');
    const {status, ...columns} = captureConstructionFields(output, [
      'ids',
      'issueFlags',
      'relatedRows',
      'degrees',
      'status'
    ]);
    validateRequirement(id, Boolean(status), 'output.status is required');
    const capturedOutput = {
      ...columns,
      status: captureWritableStatusFields(id, status, STATUS_FIELDS)
    };
    const capturedNetwork =
      'topology' in network
        ? captureConstructionFields(network, ['edges', 'topology', 'nodes', 'pieces', 'status'])
        : captureConstructionFields(network, ['edges', 'nodeCount']);
    validateRequirement(id, Boolean(capturedNetwork.edges), 'network.edges is required');
    const edges = captureConstructionFields(capturedNetwork.edges, [
      'fromNodes',
      'toNodes',
      'lengths'
    ]);
    const nodedTopology =
      'topology' in capturedNetwork && capturedNetwork.topology
        ? captureConstructionFields(capturedNetwork.topology, [
            'offsets',
            'neighbors',
            'weights',
            'nodePositions',
            'edgeIds'
          ])
        : undefined;
    const nodeCount =
      'topology' in capturedNetwork
        ? validateGPUNetworkTopology(id, nodedTopology ?? capturedNetwork.topology).nodeCount
        : capturedNetwork.nodeCount;
    const noded =
      'topology' in capturedNetwork ? captureNodingInput(id, capturedNetwork) : undefined;
    const noding = noded?.status;

    validateSinglePackedView(edges.fromNodes, ['uint32'], identity, 'network.edges.fromNodes');
    const edgeCount = edges.fromNodes.length;
    validateCapacity(
      id,
      'network.edges.fromNodes rows',
      edgeCount,
      0,
      GPU_NETWORK_AUDIT_MAXIMUM_EDGE_COUNT
    );
    validateCapacity(
      id,
      'network.nodeCount',
      nodeCount,
      edgeCount === 0 ? 0 : 1,
      GPU_NETWORK_AUDIT_MAXIMUM_NODE_COUNT
    );
    validateSinglePackedView(edges.toNodes, ['uint32'], identity, 'network.edges.toNodes');
    validateSinglePackedView(edges.lengths, ['float32'], identity, 'network.edges.lengths');
    validateViewLength(id, 'network.edges.toNodes', edges.toNodes, edgeCount);
    validateViewLength(id, 'network.edges.lengths', edges.lengths, edgeCount);

    for (const [name, view, expectedLength] of [
      ['edgeDirections', props.edgeDirections, edgeCount],
      ['edgeGroups', props.edgeGroups, edgeCount],
      ['preservedNodes', props.preservedNodes, nodeCount]
    ] as const) {
      if (view === undefined) continue;
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, expectedLength);
    }
    for (const [name, path] of NODING_STATUS_FIELDS) {
      const view = noding?.[name];
      if (view === undefined) continue;
      validateSinglePackedView(view, ['uint32'], identity, path);
      if (name === 'complete' || name === 'nodesComplete' || name === 'piecesComplete') {
        validateViewLength(id, path, view, 1);
      } else {
        validateRequirement(id, view.length > 0, `${path} must contain at least one uint32 row`);
      }
    }

    validateCompactOutput(identity, capturedOutput);
    const capacity = columns.ids.length;
    validateCapacity(
      id,
      'output.ids rows',
      capacity,
      0,
      GPU_NETWORK_AUDIT_MAXIMUM_NODE_COUNT + GPU_NETWORK_AUDIT_MAXIMUM_EDGE_COUNT
    );
    validateSinglePackedView(columns.issueFlags, ['uint32'], identity, 'output.issueFlags');
    validateSinglePackedView(columns.relatedRows, ['uint32'], identity, 'output.relatedRows');
    validateSinglePackedView(columns.degrees, ['uint32x3'], identity, 'output.degrees');
    validateViewLength(id, 'output.issueFlags', columns.issueFlags, capacity);
    validateViewLength(id, 'output.relatedRows', columns.relatedRows, capacity);
    validateViewLength(id, 'output.degrees', columns.degrees, capacity);
    for (const name of STATUS_FIELDS) {
      const view = capturedOutput.status[name];
      if (name === 'unresolvedCount' && view === undefined) continue;
      validateRequirement(
        id,
        view !== undefined,
        `output.status.${name} must contain one uint32 row`
      );
      validateSinglePackedView(view, ['uint32'], identity, `output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }

    const inputs = [
      ...Object.values(edges),
      props.edgeDirections,
      props.edgeGroups,
      props.preservedNodes
    ];
    const sourceTopologyViews = [
      nodedTopology?.offsets,
      nodedTopology?.neighbors,
      nodedTopology?.weights,
      nodedTopology?.nodePositions,
      nodedTopology?.edgeIds,
      ...(noded?.sourceViews ?? [])
    ];
    const outputs = [
      ...Object.values(columns),
      ...Object.values(capturedOutput.status).filter(view => view !== undefined)
    ];
    validateNetworkWritableViews(id, capturedOutput);
    validateNetworkOutputsDisjointFromInputs(id, outputs, [
      ...inputs,
      ...Object.values(noding ?? {}),
      ...sourceTopologyViews
    ]);

    const maximumIterations = props.maximumIterations ?? GPU_NETWORK_AUDIT_DEFAULT_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_NETWORK_AUDIT_MAXIMUM_ITERATIONS
    );
    this.maximumIterations = maximumIterations;
    this.estimatedCommandNodeCount =
      NETWORK_AUDIT_FIXED_NODE_ALLOWANCE +
      NETWORK_AUDIT_SCAN_REDUCTION_NODE_ALLOWANCE +
      (edgeCount > 0 ? (props.edgeGroups ? 4 : 3) * NETWORK_AUDIT_SORT_NODE_ALLOWANCE : 0) +
      (edgeCount > 0 && maximumIterations > 0
        ? getWeakComponentForestNodeCount(nodeCount, maximumIterations)
        : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.plan = {
      ...props,
      id,
      nodeCount,
      edgeCount,
      maximumIterations,
      edges,
      noding,
      output: capturedOutput
    };
    this.views = [...inputs.filter(view => view !== undefined), ...outputs];
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {nodeCount, edgeCount, maximumIterations} = this.plan;
    const noding = this.plan.noding && {...this.plan.noding};
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...this.views,
      ...Object.values(noding ?? {})
    ]);
    for (const [name, byteLength] of [
      ['edge records scratch', Math.max(1, edgeCount) * 16],
      ['node degree scratch', Math.max(1, nodeCount) * 16],
      ['issue records scratch', Math.max(1, nodeCount + edgeCount) * 8],
      ['adjacency offsets scratch', (nodeCount + 1) * 4]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        name,
        byteLength,
        'reduce batch size or output capacity'
      );
    }
    // Noding and line splitting publish these scalars in row zero of nonempty views.
    if (noding) {
      for (const [name] of NODING_STATUS_FIELDS) {
        const view = noding[name];
        if (view && view.length > 1) noding[name] = getSubView(graph, view, 0, 1);
      }
    }
    const boundViews = [...this.views, ...Object.values(noding ?? {})];
    validateNetworkViewBindings(
      this.id,
      graph,
      boundViews.filter(view => view && view.length > 0)
    );
    let solverWorkgroupCount = 0;
    if (edgeCount > 0 && maximumIterations > 0) {
      const {layout} = preflightWGSLKernelNode(graph, {
        id: this.id,
        operation: NETWORK_AUDIT_OPERATION,
        workgroupSize: COMPONENT_WORKGROUP_SIZE,
        invocationCount: nodeCount,
        bindings: []
      });
      solverWorkgroupCount = layout.x * layout.y * layout.z;
    }
    return getNetworkAuditNodes(graph, {...this.plan, noding}, solverWorkgroupCount);
  }
}

function captureNodingInput(id: string, network: Omit<NodedAuditNetwork, 'topology' | 'edges'>) {
  validateRequirement(id, Boolean(network.nodes), 'network.nodes is required');
  validateRequirement(id, Boolean(network.pieces), 'network.pieces is required');
  const nodePorts = captureConstructionFields(network.nodes, ['positions', 'status']);
  const piecePorts = captureConstructionFields(network.pieces, [
    'geometry',
    'sourceFeatureRows',
    'sourceFeatureIds',
    'sourcePartRows',
    'vertexSourceEdges',
    'status'
  ]);
  const nodeStatus = nodePorts.status;
  const pieceStatus = piecePorts.status;
  const buildStatus = network.status;
  validateRequirement(id, Boolean(nodeStatus), 'network.nodes.status is required');
  validateRequirement(id, Boolean(pieceStatus), 'network.pieces.status is required');
  const nodes = captureConstructionFields(nodeStatus, ['count', 'requiredCount', 'complete']);
  const pieces = captureConstructionFields(pieceStatus, [
    'count',
    'requiredCount',
    'complete',
    'overflow',
    'candidateOverflow',
    'vertexCount',
    'requiredVertexCount'
  ]);
  const build =
    buildStatus &&
    captureConstructionFields(buildStatus, ['overflow', 'uncertainCount', 'complete']);
  validateRequirement(
    id,
    Boolean(nodes.count),
    'network.nodes.status.count must contain one uint32 row'
  );
  validateRequirement(
    id,
    Boolean(pieces.count),
    'network.pieces.status.count must contain one uint32 row'
  );
  validateRequirement(
    id,
    Boolean(pieces.overflow),
    'network.pieces.status.overflow must contain one uint32 row'
  );
  const status: NodingInput = {
    nodeCount: nodes.count,
    requiredNodeCount: nodes.requiredCount,
    nodesComplete: nodes.complete,
    edgeCount: pieces.count,
    requiredEdgeCount: pieces.requiredCount,
    piecesComplete: pieces.complete,
    edgeOverflow: pieces.overflow,
    candidateOverflow: pieces.candidateOverflow,
    vertexCount: pieces.vertexCount,
    requiredVertexCount: pieces.requiredVertexCount,
    overflow: build?.overflow,
    uncertainCount: build?.uncertainCount,
    complete: build?.complete
  };
  const geometry =
    piecePorts.geometry &&
    captureConstructionFields(piecePorts.geometry, ['positions', 'lineOffsets', 'featureOffsets']);
  const sourceViews = [
    nodePorts.positions,
    piecePorts.sourceFeatureRows,
    piecePorts.sourceFeatureIds,
    piecePorts.sourcePartRows,
    piecePorts.vertexSourceEdges,
    geometry?.positions,
    geometry?.lineOffsets,
    geometry?.featureOffsets
  ];
  return {status, sourceViews};
}
