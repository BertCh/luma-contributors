// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateNetworkViewBindings, getNetworkPhysicalBuffer} from '../network-view-utils';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createFillNode,
  createPublishNode,
  createWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCompactOutput,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUNetworkTopologyViews,
  validateGPUNetworkTopology,
  type GPUNetworkTopology
} from '../../analysis-core/contracts/network-topology';
import {
  createPathCheckTotalsNode,
  createPathSuppressUnrepresentableNode,
  createPathEdgeLengthsNode,
  createPathMeasureNode,
  createPathStatusNode,
  createPathResolveEdgesNode,
  createPathTotalsNode,
  createPathWriteLinksNode,
  createPathWriteNodesNode,
  createPathMapEdgeIdsNode
} from './network-path-extraction-passes';

/** Largest accepted compile-time `maximumPathLength`. */
export const GPU_NETWORK_PATH_MAXIMUM_LENGTH = 65536;

/** Edge slot value when no CSR edge matches a predecessor link. */
export const GPU_NETWORK_PATH_NO_EDGE = 0xffffffff;

const DEFAULT_MAXIMUM_PATH_LENGTH = 1024;
const OPERATION = 'GPUNetworkPathExtraction';

/**
 * Optional edge extraction of {@link GPUNetworkPathExtractionProps}.
 *
 * Compile-time: the presence of this object, its view lengths, and `output` capacity. Per-frame:
 * the topology contents and `edgeIds`.
 */
export type GPUNetworkPathExtractionEdges = {
  /** The network that produced `costs`; `offsets` has `nodeCount + 1` rows. */
  topology: GPUNetworkTopology;
  /** Optional stable edge IDs aligned with `topology.neighbors`; output is `edgeIds[edge]` instead of the CSR index. */
  edgeIds?: GraphDataView<'uint32'>;
  /**
   * Concatenated edge lists in target-row order. A path with `n` nodes contributes
   * `max(n - 1, 0)` edges ordered source to target. Slots with no matching CSR edge hold
   * {@link GPU_NETWORK_PATH_NO_EDGE}. Optional `status.candidateOverflow` reports walk truncation.
   * `status.overflow` reports an edge-list capacity shortfall or a required node total above
   * 4,294,967,295 rows. The latter suppresses both lists and sets optional `status.unrepresentable`.
   */
  output: NetworkPathExtractionCompactOutput & {
    /** Optional CSR row indices, independent of the caller identities in ids; same capacity. */
    edgeRows?: GraphDataView<'uint32'>;
    /** Optional `targets.length + 1` rows: unclamped start of each path in `ids`, then the total. */
    lineOffsets?: GraphDataView<'uint32'>;
  };
};

/** Views written by {@link GPUNetworkPathExtraction}. */
export type NetworkPathExtractionCompactOutput = GPUCompactOutput & {
  status: GPUCompactOutput['status'] & {
    /** 1 when required offsets cannot fit uint32. Counts/offsets are suppressed; split the target batch. */
    unrepresentable?: GraphDataView<'uint32'>;
  };
};

export type GPUNetworkPathExtractionOutput = NetworkPathExtractionCompactOutput & {
  /** Optional node row indices for positional gathers; ids always contains caller identities. Same capacity as ids. */
  nodeRows?: GraphDataView<'uint32'>;
  /** Optional `targets.length + 1` rows: unclamped start of each path in `ids`, then the total. */
  lineOffsets?: GraphDataView<'uint32'>;
  /** Optional per-target `costs[target]` when found, `+Infinity` otherwise. */
  pathCosts?: GraphDataView<'float32'>;
  /** Optional per-target flag: 1 when a complete path was found, otherwise 0. */
  pathFound?: GraphDataView<'uint32'>;
};

/**
 * Properties for {@link GPUNetworkPathExtraction}.
 *
 * Compile-time: node count, target capacity, a numeric `targetCount`, `maximumPathLength`, output
 * capacities, and which optional views exist. Per-frame: the contents of `predecessors`, `costs`,
 * `targets`, a `targetCount` view, `nodeIds`, and the edge topology.
 */
export type GPUNetworkPathExtractionProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'network-path-extraction'`. */
  id?: string;
  /** Per-node predecessor or `GPU_NETWORK_REACHABILITY_NONE`; its length defines the node count. Per-frame contents. */
  predecessors: GraphDataView<'uint32'>;
  /** Authoritative CSR slots; invalid endpoint provenance resolves to NONE. */
  predecessorEdges?: GraphDataView<'uint32'>;
  /** Per-node shortest-path cost, `+Infinity` when unreached, with one row per node. Per-frame contents. */
  costs: GraphDataView<'float32'>;
  /** Target node indices. Capacity is compile-time, contents are per-frame. May have zero rows. */
  targets: GraphDataView<'uint32'>;
  /**
   * Optional active target count; rows at or after it are inactive. A number is a compile-time
   * constant in `[0, targets.length]`; a one-row view is read per frame. Defaults to every row.
   */
  targetCount?: number | GraphDataView<'uint32'>;
  /**
   * Optional one-row flag read from the search that wrote `predecessors`: 1 when that search
   * converged, for example `GPUNetworkReachabilityOutput.status.converged`. A chain ending at
   * `GPU_NETWORK_REACHABILITY_NONE` is a start only when that search finished; when this flag is 0
   * such an ending may be a node the truncated search never linked, so no target is reported found
   * (empty paths, `pathFound` 0, `pathCosts` `+Infinity`) instead of a partial path that looks
   * complete (review B-24). It is an input, so it is not under `output.status`.
   */
  predecessorsComplete?: GraphDataView<'uint32'>;
  /** Compile-time bound on nodes per path, 1 to 65536. Defaults to 1024. */
  maximumPathLength?: number;
  /** Optional stable node IDs with one row per node; output IDs are `nodeIds[node]` instead of `node`. */
  nodeIds?: GraphDataView<'uint32'>;
  /**
   * Concatenated node paths in target-row order, each ordered start to target. `count` is
   * clamped to `ids.length`; `overflow` reports final capacity. Optional `candidateOverflow`
   * reports a walk truncated by `maximumPathLength`, which growing the output cannot recover.
   */
  output: GPUNetworkPathExtractionOutput;
  /** Optional edge extraction. Requires the topology that produced `costs`. */
  edges?: GPUNetworkPathExtractionEdges;
};

function snapshotNetworkPathExtractionProps(props: GPUNetworkPathExtractionProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'predecessors',
    'predecessorEdges',
    'costs',
    'targets',
    'targetCount',
    'predecessorsComplete',
    'maximumPathLength',
    'nodeIds',
    'output',
    'edges'
  ]);
  const output = captureConstructionFields(snapshot.output, [
    'ids',
    'nodeRows',
    'status',
    'lineOffsets',
    'pathCosts',
    'pathFound'
  ]);
  const edges =
    snapshot.edges && captureConstructionFields(snapshot.edges, ['topology', 'edgeIds', 'output']);
  const edgeOutput =
    edges && captureConstructionFields(edges.output, ['ids', 'edgeRows', 'status', 'lineOffsets']);
  const statusFields = [
    'count',
    'overflow',
    'requiredCount',
    'candidateOverflow',
    'unrepresentable'
  ] as const;
  return Object.freeze({
    ...snapshot,
    output: Object.freeze({
      ...output,
      status: captureConstructionFields(output.status, statusFields)
    }),
    edges:
      edges && edgeOutput
        ? Object.freeze({
            ...edges,
            topology: captureConstructionFields(edges.topology, [
              'offsets',
              'neighbors',
              'weights',
              'nodePositions'
            ]),
            output: Object.freeze({
              ...edgeOutput,
              status: captureConstructionFields(edgeOutput.status, statusFields)
            })
          })
        : undefined
  });
}

/**
 * Extracts ordered source-to-target node and edge lists from a shortest-path predecessor array
 * on the GPU, ready for a path layer or highlight.
 *
 * Each active target walks its predecessor chain, bounded by `maximumPathLength`, so cycles and
 * garbage predecessors terminate: such a target reports not found, and a too-long walk also sets
 * candidateOverflow when requested. A found target that is itself a root yields a one-node path. Target rows that
 * are out of range, unreached (non-finite cost) or inactive yield empty paths. Path lengths are
 * prefix-summed with `GPUScan` so lists are packed in target-row order and written in parallel.
 * Supply predecessorEdges for authoritative edge provenance. Edges-only inference is deprecated.
 * Edges link each predecessor to its successor using the smallest CSR edge whose weight explains
 * the cost difference exactly in f32, falling back to the smallest edge with the right neighbor.
 * Batches whose activeTargetUpperBound × min(nodeCount, maximumPathLength) exceeds 4294967295
 * use checked totals. Unrepresentable batches publish zero counts/offsets, overflow=1 (walk-loss candidateOverflow remains independent)
 * and optional status.unrepresentable=1; split targets into smaller batches.
 * Every encoding rewrites every output.
 *
 * Non-goals: k-shortest paths, path geometry, and computing the predecessors themselves, which
 * belong to `GPUNetworkReachability`.
 */
export class GPUNetworkPathExtraction implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: ReturnType<typeof snapshotNetworkPathExtractionProps>;
  /** Resolved compile-time walk bound. */
  readonly maximumPathLength: number;

  /**
   * @throws If a view has the wrong format or length, `maximumPathLength` or a numeric
   * `targetCount` is out of range, or an output shares a buffer with an input or another output.
   */
  constructor(originalProps: GPUNetworkPathExtractionProps) {
    const props = snapshotNetworkPathExtractionProps(originalProps);
    this.id = props.id ?? 'network-path-extraction';
    this.props = props;
    this.maximumPathLength = props.maximumPathLength ?? DEFAULT_MAXIMUM_PATH_LENGTH;
    const {id} = this;
    const {edges, output} = props;
    for (const [name, view] of [
      ['predecessors', props.predecessors],
      ['predecessorEdges', props.predecessorEdges],
      ['targets', props.targets],
      ['targetCount', typeof props.targetCount === 'object' ? props.targetCount : undefined],
      ['predecessorsComplete', props.predecessorsComplete],
      ['nodeIds', props.nodeIds],
      ['output.lineOffsets', output.lineOffsets],
      ['output.nodeRows', output.nodeRows],
      ['output.pathFound', output.pathFound],
      ['edges.edgeIds', edges?.edgeIds],
      ['edges.output.lineOffsets', edges?.output.lineOffsets],
      ['edges.output.edgeRows', edges?.output.edgeRows],
      ['output.status.unrepresentable', output.status.unrepresentable],
      ['edges.output.status.unrepresentable', edges?.output.status.unrepresentable]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      }
    }
    for (const [name, view] of [
      ['costs', props.costs],
      ['output.pathCosts', output.pathCosts]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['float32'], `${id} ${name}`);
      }
    }
    const nodeCount = props.predecessors.length;
    const targetCapacity = props.targets.length;
    if (props.predecessorEdges)
      validateViewLength(id, 'predecessorEdges', props.predecessorEdges, nodeCount);
    if (nodeCount < 1) {
      throw new Error(`${id} predecessors must contain at least one node`);
    }
    if (props.costs.length !== nodeCount) {
      throw new Error(`${id} costs length must equal predecessors length`);
    }
    if (props.nodeIds && props.nodeIds.length !== nodeCount) {
      throw new Error(`${id} nodeIds length must equal the node count`);
    }
    if (typeof props.targetCount === 'number') {
      validateCapacity(id, 'targetCount', props.targetCount, 0, targetCapacity);
    } else if (props.targetCount && props.targetCount.length !== 1) {
      throw new Error(`${id} targetCount must contain exactly one row`);
    }
    if (props.predecessorsComplete && props.predecessorsComplete.length !== 1) {
      throw new Error(`${id} predecessorsComplete must contain exactly one row`);
    }
    for (const [name, view] of [
      ['output.pathCosts', output.pathCosts],
      ['output.pathFound', output.pathFound]
    ] as const) {
      if (view && view.length !== targetCapacity) {
        throw new Error(`${id} ${name} length must equal targets length`);
      }
    }
    for (const [name, view] of [
      ['output.lineOffsets', output.lineOffsets],
      ['edges.output.lineOffsets', edges?.output.lineOffsets]
    ] as const) {
      if (view && view.length !== targetCapacity + 1) {
        throw new Error(`${id} ${name} must contain one more row than targets`);
      }
    }
    if (edges) {
      const edgeShape = validateGPUNetworkTopology(`${id} edges`, edges.topology, {weights: true});
      if (edgeShape.nodeCount !== nodeCount) {
        throw new Error(`${id} edges.topology must contain one node per predecessors row`);
      }
      if (edges.edgeIds && edges.edgeIds.length !== edgeShape.edgeCount) {
        throw new Error(`${id} edges.edgeIds length must equal topology.neighbors length`);
      }
      validateCompactOutput(`${id} edges`, edges.output);
    }
    validateCapacity(
      id,
      'maximumPathLength',
      this.maximumPathLength,
      1,
      GPU_NETWORK_PATH_MAXIMUM_LENGTH
    );
    validateCompactOutput(id, output);
    for (const view of [output.status.unrepresentable, edges?.output.status.unrepresentable])
      if (view) validateViewLength(id, 'status.unrepresentable', view, 1);
    if (output.nodeRows)
      validateViewLength(id, 'output.nodeRows', output.nodeRows, output.ids.length);
    if (edges?.output.edgeRows)
      validateViewLength(
        id,
        'edges.output.edgeRows',
        edges.output.edgeRows,
        edges.output.ids.length
      );
    const outputs = [
      output.ids,
      output.nodeRows,
      output.status.count,
      output.status.overflow,
      output.status.candidateOverflow,
      output.status.unrepresentable,
      output.status.requiredCount,
      output.lineOffsets,
      output.pathCosts,
      output.pathFound,
      edges?.output.ids,
      edges?.output.edgeRows,
      edges?.output.status.count,
      edges?.output.status.overflow,
      edges?.output.status.candidateOverflow,
      edges?.output.status.unrepresentable,
      edges?.output.status.requiredCount,
      edges?.output.lineOffsets
    ]
      .filter(view => view !== undefined)
      .map(getNetworkPhysicalBuffer);
    const inputs = [
      props.predecessors,
      props.predecessorEdges,
      props.costs,
      props.targets,
      typeof props.targetCount === 'object' ? props.targetCount : undefined,
      props.predecessorsComplete,
      props.nodeIds,
      ...(edges ? getGPUNetworkTopologyViews(edges.topology) : []),
      edges?.edgeIds
    ]
      .filter(view => view !== undefined)
      .map(getNetworkPhysicalBuffer);
    if (
      new Set(outputs).size !== outputs.length ||
      outputs.some(buffer => inputs.includes(buffer))
    ) {
      throw new Error(`${id} outputs must use separate buffers from each other and from inputs`);
    }
  }

  /** Returns clear, measure, scan, total, write, and publish nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, maximumPathLength} = this;
    const {edges, output} = props;
    validateNetworkViewBindings(id, graph, getViews(props), {
      totals: 4,
      status: props.targets.length > 0 ? 12 : 0,
      // Scan hierarchy buffers have at most one word per target.
      targetColumns: props.targets.length * 4,
      linkColumns: edges && props.targets.length > 0 ? edges.output.ids.length * 4 : 0
    });
    const nodeCount = props.predecessors.length;
    const targetCapacity = props.targets.length;
    const nodeTotal = createTransientView(graph, `${id}-node-total`, 'uint32', 1);
    const edgeTotal = edges
      ? createTransientView(graph, `${id}-edge-total`, 'uint32', 1)
      : undefined;
    const nodes: GPUCommandNode<Parameters>[] = [];

    if (targetCapacity === 0) {
      for (const view of [output.status.unrepresentable, edges?.output.status.unrepresentable])
        if (view)
          nodes.push(
            createFillNode(graph, {
              id: `${id}-empty-representability-${nodes.length}`,
              operation: OPERATION,
              view,
              type: 'u32',
              value: '0u'
            })
          );
      nodes.push(
        createPathTotalsNode<Parameters>(graph, {
          id: `${id}-totals`,
          targetCapacity,
          nodes: {total: nodeTotal, pathOffsets: output.lineOffsets},
          edges:
            edges && edgeTotal
              ? {total: edgeTotal, pathOffsets: edges.output.lineOffsets}
              : undefined
        }),
        createPublishNode<Parameters>(graph, {
          id: `${id}-publish`,
          operation: OPERATION,
          requiredCount: nodeTotal,
          output: output
        })
      );
      if (edges && edgeTotal) {
        nodes.push(
          createPublishNode<Parameters>(graph, {
            id: `${id}-edge-publish`,
            operation: OPERATION,
            requiredCount: edgeTotal,
            output: edges.output
          })
        );
      }
      return nodes;
    }

    // Word 0 reports walk truncation through candidateOverflow. Word 1 records search convergence
    // (assumed if no view is supplied), which lets a NONE predecessor identify a source. Word 2
    // reports an unrepresentable node total, suppressing both lists and setting overflow.
    const status = createTransientView(graph, `${id}-status`, 'uint32', 3);
    const unrepresentable = graph.createDataView(status.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: status.byteOffset + 8
    });
    const nodeLengths = createTransientView(graph, `${id}-node-lengths`, 'uint32', targetCapacity);
    const nodeStarts = createTransientView(graph, `${id}-node-starts`, 'uint32', targetCapacity);
    nodes.push(
      createPathStatusNode<Parameters>(graph, {
        id: `${id}-clear`,
        status,
        converged: props.predecessorsComplete
      }),
      createPathMeasureNode<Parameters>(graph, {
        id: `${id}-measure`,
        nodeCount,
        maxPathLength: maximumPathLength,
        predecessors: props.predecessors,
        costs: props.costs,
        targets: props.targets,
        targetCount: props.targetCount,
        nodeLengths,
        status,
        pathFound: output.pathFound,
        pathCosts: output.pathCosts
      }),
      ...new GPUScan({
        id: `${id}-node-scan`,
        input: nodeLengths,
        output: nodeStarts
      }).getCommandNodes(graph)
    );
    let edgeLengths: GraphDataView<'uint32'> | undefined;
    let edgeStarts: GraphDataView<'uint32'> | undefined;
    if (edges) {
      edgeLengths = createTransientView(graph, `${id}-edge-lengths`, 'uint32', targetCapacity);
      edgeStarts = createTransientView(graph, `${id}-edge-starts`, 'uint32', targetCapacity);
      nodes.push(
        createPathEdgeLengthsNode<Parameters>(graph, {
          id: `${id}-edge-lengths`,
          nodeLengths,
          edgeLengths
        }),
        ...new GPUScan({
          id: `${id}-edge-scan`,
          input: edgeLengths,
          output: edgeStarts
        }).getCommandNodes(graph)
      );
    }
    const activeTargetUpperBound =
      typeof props.targetCount === 'number' ? props.targetCount : targetCapacity;
    const requiresCheckedTotals =
      activeTargetUpperBound * Math.min(nodeCount, maximumPathLength) > 0xffffffff;
    if (requiresCheckedTotals) {
      nodes.push(
        createPathCheckTotalsNode(graph, {
          id: `${id}-check-totals`,
          starts: nodeStarts,
          lengths: nodeLengths,
          status
        })
      );
      nodes.push(
        createPathSuppressUnrepresentableNode(graph, {
          id: `${id}-suppress-unrepresentable`,
          starts: nodeStarts,
          lengths: nodeLengths,
          edgeStarts,
          edgeLengths,
          status,
          pathFound: output.pathFound,
          pathCosts: output.pathCosts
        })
      );
    }
    for (const view of [output.status.unrepresentable, edges?.output.status.unrepresentable])
      if (view)
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-representability-${nodes.length}`,
            operation: OPERATION,
            variant: 'representability',
            bindings: [
              {name: 'status', view: status, type: 'u32', access: 'read'},
              {name: 'output', view, type: 'u32', access: 'read_write'}
            ],
            invocationCount: 1,
            body: 'output[outputOffset] = status[statusOffset + 2u];'
          })
        );
    nodes.push(
      createPathTotalsNode<Parameters>(graph, {
        id: `${id}-totals`,
        targetCapacity,
        nodes: {
          lengths: nodeLengths,
          starts: nodeStarts,
          total: nodeTotal,
          pathOffsets: output.lineOffsets
        },
        edges:
          edges && edgeTotal
            ? {
                lengths: edgeLengths,
                starts: edgeStarts,
                total: edgeTotal,
                pathOffsets: edges.output.lineOffsets
              }
            : undefined
      })
    );
    if (output.ids.length > 0) {
      nodes.push(
        createPathWriteNodesNode<Parameters>(graph, {
          id: `${id}-write-nodes`,
          capacity: output.ids.length,
          predecessors: props.predecessors,
          targets: props.targets,
          nodeLengths,
          nodeStarts,
          nodeIds: props.nodeIds,
          ids: output.ids,
          nodeRows: output.nodeRows
        })
      );
    }
    nodes.push(
      createPublishNode<Parameters>(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        requiredCount: nodeTotal,
        output: output,
        overflowSources: requiresCheckedTotals ? [unrepresentable] : [],
        candidateOverflowSources: output.status.candidateOverflow ? [status] : []
      })
    );
    if (edges && edgeTotal && edgeStarts) {
      const edgeCapacity = edges.output.ids.length;
      if (edgeCapacity > 0) {
        const linkTails = createTransientView(graph, `${id}-link-tails`, 'uint32', edgeCapacity);
        const linkHeads = createTransientView(graph, `${id}-link-heads`, 'uint32', edgeCapacity);
        nodes.push(
          createFillNode<Parameters>(graph, {
            id: `${id}-link-clear`,
            operation: OPERATION,
            view: linkTails,
            type: 'u32',
            value: '0xffffffffu'
          }),
          createPathWriteLinksNode<Parameters>(graph, {
            id: `${id}-write-links`,
            capacity: edgeCapacity,
            predecessors: props.predecessors,
            targets: props.targets,
            nodeLengths,
            edgeStarts,
            linkTails,
            linkHeads
          }),
          createPathResolveEdgesNode<Parameters>(graph, {
            id: `${id}-write-edges`,
            nodeCount,
            edgeCount: edges.topology.neighbors.length,
            linkTails,
            linkHeads,
            costs: props.costs,
            predecessorEdges: props.predecessorEdges,
            offsets: edges.topology.offsets,
            neighbors: edges.topology.neighbors,
            weights: edges.topology.weights,
            edgeIds: edges.output.edgeRows ? undefined : edges.edgeIds,
            ids: edges.output.edgeRows ?? edges.output.ids
          })
        );
        if (edges.output.edgeRows)
          nodes.push(
            createPathMapEdgeIdsNode(graph, {
              id: `${id}-map-edge-ids`,
              rows: edges.output.edgeRows,
              edgeIds: edges.edgeIds,
              ids: edges.output.ids
            })
          );
      }
      nodes.push(
        createPublishNode<Parameters>(graph, {
          id: `${id}-edge-publish`,
          operation: OPERATION,
          requiredCount: edgeTotal,
          output: edges.output,
          overflowSources: requiresCheckedTotals ? [unrepresentable] : [],
          candidateOverflowSources: edges.output.status.candidateOverflow ? [status] : []
        })
      );
    }
    return nodes;
  }
}

/** Returns every view referenced by the props. */
function getViews(props: GPUNetworkPathExtractionProps): (GraphDataView | undefined)[] {
  const {edges, output} = props;
  return [
    props.predecessors,
    props.predecessorEdges,
    props.costs,
    props.targets,
    typeof props.targetCount === 'object' ? props.targetCount : undefined,
    props.predecessorsComplete,
    props.nodeIds,
    output.ids,
    output.nodeRows,
    output.status.count,
    output.status.overflow,
    output.status.candidateOverflow,
    output.status.unrepresentable,
    output.status.requiredCount,
    output.lineOffsets,
    output.pathCosts,
    output.pathFound,
    ...(edges ? getGPUNetworkTopologyViews(edges.topology) : []),
    edges?.edgeIds,
    edges?.output.ids,
    edges?.output.edgeRows,
    edges?.output.status.count,
    edges?.output.status.overflow,
    edges?.output.status.candidateOverflow,
    edges?.output.status.unrepresentable,
    edges?.output.status.requiredCount,
    edges?.output.lineOffsets
  ];
}

export {decodeGPUNetworkPathExtractionOutput} from './network-path-readback';
export type {
  NetworkPathReadbackWords,
  NetworkPathReadbackInput,
  NetworkPathReadbackPath
} from './network-path-readback';
