// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateNetworkViewBindings,
  validateNetworkOutputsDisjointFromInputs,
  validateNetworkWritableViews,
  getNetworkViews
} from '../network-view-utils';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUFlowAggregation,
  validateFlowAggregationBindings,
  type GPUFlowAggregationOutput
} from './gpu-flow-aggregation';
import {GPU_FLOW_AGGREGATION_MAXIMUM_PACKED_ZONE_COUNT} from './flow-aggregation-pairs';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  validateWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';

const OPERATION = 'GPUMapMatchedEdgeVolumes';

type MatchedEdgeTransitions = Omit<
  GPUFlowAggregationOutput,
  'status' | 'zoneOutWeights' | 'zoneInWeights'
> & {
  status: GPUFlowAggregationOutput['status'] & {
    /** Required one-row union of traversal loss and pair-table loss. */
    candidateOverflow: GraphDataView<'uint32'>;
  };
};

/** The `output.traversedEdges` of `GPUMapMatching`, as read by {@link GPUMapMatchedEdgeVolumes}. */
export type GPUMapMatchedEdgeVolumesTraversedEdges = {
  /** `trackCount * traversedEdgeCapacity` CSR edge rows, `0xffffffff` between sub-tracks. */
  edges: GraphDataView<'uint32'>;
  /** Entries each track needs; entries past the capacity were not stored. */
  counts: GraphDataView<'uint32'>;
} & (
  | {
      /** Forward the matching producer's candidate loss word; counts also detect list truncation. */
      status: {candidateOverflow: GraphDataView<'uint32'>; overflow?: GraphDataView<'uint32'>};
      completeness?: never;
    }
  | {
      /** Caller assertion for fixed external sequences, never for an unchecked matching output. */
      completeness: 'known-complete';
      status?: never;
    }
);

/**
 * Properties for {@link GPUMapMatchedEdgeVolumes}.
 *
 * Compile-time: `trackCount`, `traversedEdgeCapacity`, `edgeCount`, `transitionPairCapacity`,
 * `maximumProbeCount` and which outputs exist. Per-frame: the contents of `traversedEdges`.
 */
export type GPUMapMatchedEdgeVolumesProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'map-matched-edge-volumes'`. */
  id?: string;
  /** Traversed-route output of `GPUMapMatching` (its `traversedEdgeCapacity` must be `traversedEdgeCapacity`). */
  traversedEdges: GPUMapMatchedEdgeVolumesTraversedEdges;
  /** Number of tracks of the matching. */
  trackCount: number;
  /** Edge rows reserved per track: `GPUMapMatchingProps.traversedEdgeCapacity`. */
  traversedEdgeCapacity: number;
  /** Number of network edges (CSR rows). Entries at or above it are ignored. */
  edgeCount: number;
  /**
   * Hash table slots of the transition aggregation, a power of two: the most distinct
   * `(edge, next edge)` pairs retained. Required with `output.transitions`.
   */
  transitionPairCapacity?: number;
  /**
   * Forwarded to the transition aggregation's `GPUHashIndex`. Defaults to `transitionPairCapacity`,
   * lowered so that `rows * maximumProbeCount` stays below 2^32.
   */
  maximumProbeCount?: number;
  output: {
    /**
     * `edgeCount` rows: how many times matched tracks traversed each edge. A track that passes
     * the same edge twice (a loop) counts twice; a fix on the same edge as the previous fix adds
     * nothing because the traversed route lists it once. Overwritten each encoding.
     * With scoring/grid loss these counts describe the retained match; a different road can win.
     * Lower bounds apply only to omitted entries from an otherwise fixed traversal.
     */
    edgeVolumes: GraphDataView<'uint32'>;
    /**
     * Optional turning movements: a {@link GPUFlowAggregationOutput} whose zones are edges. A row
     * is the move from an edge to the next edge of the same sub-track; flows are sorted by count
     * descending, `ids` hold `edge * edgeCount + nextEdge` pair keys, `zoneOutCounts[e]` are the
     * traversals of `e` that continued onto another edge and `zoneInCounts[e]` the ones that
     * entered `e` from another edge. Requires `edgeCount <= 65535` (the flow aggregation pair key).
     */
    transitions?: MatchedEdgeTransitions;
    /** Required incompleteness diagnostic. With scoring/grid loss, counts are conditional on the retained match. */
    status: {candidateOverflow: GraphDataView<'uint32'>};
  };
};

const TRAVERSED_EDGE_FIELDS = [
  'edges',
  'counts',
  'status',
  'completeness'
] as const satisfies readonly (keyof GPUMapMatchedEdgeVolumesTraversedEdges)[];

const TRAVERSED_STATUS_FIELDS = ['overflow', 'candidateOverflow'] as const;

type TraversedStatusSnapshot<Status> = Status extends object
  ? Readonly<Pick<Status, keyof Status & (typeof TRAVERSED_STATUS_FIELDS)[number]>>
  : Status;

type TraversedEdgesSnapshot<
  Edges extends GPUMapMatchedEdgeVolumesTraversedEdges = GPUMapMatchedEdgeVolumesTraversedEdges
> = Edges extends GPUMapMatchedEdgeVolumesTraversedEdges
  ? Readonly<{
      [Field in keyof Edges as Field &
        (typeof TRAVERSED_EDGE_FIELDS)[number]]: Field extends 'status'
        ? TraversedStatusSnapshot<Edges[Field]>
        : Edges[Field];
    }>
  : never;

/**
 * Edge volumes of map-matched tracks: how many traversals each network edge received, and which
 * edge-to-edge movements the tracks made.
 *
 * `GPUMapMatching` lists the edges each vehicle passed, including the intermediate edges no fix
 * landed on, separated by `GPU_MAP_MATCHING_NONE` between sub-tracks. Each listed edge is one
 * traversal, counted into `edgeVolumes` with an integer atomic add (exact and independent of
 * thread order). With `output.transitions` the same list is also read as flows: an edge followed
 * by another edge of its sub-track is one movement of a {@link GPUFlowAggregation} whose zones
 * are the edges, which gives the busiest turning movements and per-edge in and out counts without
 * inventing an adjacency across a break. The last edge of a sub-track starts no movement.
 *
 * This is the traversal semantics of Valhalla `trace_attributes` and the per-edge count of a
 * pgRouting route table: one count per edge entry of the matched path, not per GPS fix.
 */
export class GPUMapMatchedEdgeVolumes implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: ReturnType<typeof snapshotMapMatchedEdgeVolumesProps>;
  /** Rows of the traversed-route list: `trackCount * traversedEdgeCapacity`. */
  readonly rowCount: number;

  constructor(originalProps: GPUMapMatchedEdgeVolumesProps) {
    const props = snapshotMapMatchedEdgeVolumesProps(originalProps);
    this.id = props.id ?? 'map-matched-edge-volumes';
    this.props = props;
    const {id} = this;
    validateRequirement(
      id,
      props.traversedEdges.completeness === 'known-complete' ||
        Boolean(props.traversedEdges.status?.candidateOverflow),
      'traversedEdges requires a completeness word (status.candidateOverflow) or completeness: known-complete for external sequences'
    );
    validateCapacity(id, 'trackCount', props.trackCount);
    validateCapacity(id, 'traversedEdgeCapacity', props.traversedEdgeCapacity);
    validateCapacity(id, 'edgeCount', props.edgeCount);
    this.rowCount = props.trackCount * props.traversedEdgeCapacity;
    // Row indices are u32 in the kernel.
    validateCapacity(id, 'trackCount * traversedEdgeCapacity', this.rowCount, 1, 0xfffffffe);
    validateSinglePackedView(props.traversedEdges.edges, ['uint32'], `${id} traversedEdges.edges`);
    validateSinglePackedView(
      props.traversedEdges.counts,
      ['uint32'],
      `${id} traversedEdges.counts`
    );
    validateViewLength(id, 'traversedEdges.edges', props.traversedEdges.edges, this.rowCount);
    validateViewLength(id, 'traversedEdges.counts', props.traversedEdges.counts, props.trackCount);
    validateSinglePackedView(props.output.edgeVolumes, ['uint32'], `${id} output.edgeVolumes`);
    validateViewLength(id, 'output.edgeVolumes', props.output.edgeVolumes, props.edgeCount);
    validateRequirement(
      id,
      Boolean(props.output.status?.candidateOverflow),
      'output.status.candidateOverflow is required to expose incomplete traversals'
    );
    validateSinglePackedView(
      props.output.status.candidateOverflow,
      ['uint32'],
      `${id} output.status.candidateOverflow`
    );
    validateViewLength(
      id,
      'output.status.candidateOverflow',
      props.output.status.candidateOverflow,
      1
    );
    for (const [name, view] of Object.entries(props.traversedEdges.status ?? {}))
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} traversedEdges.status.${name}`);
        validateViewLength(id, `traversedEdges.status.${name}`, view, 1);
      }
    if (props.output.transitions) {
      const transitionLoss = props.output.transitions.status?.candidateOverflow;
      validateRequirement(
        id,
        transitionLoss !== undefined && transitionLoss !== null,
        'output.transitions.status.candidateOverflow requires a one-row uint32 view'
      );
      validateSinglePackedView(
        transitionLoss,
        ['uint32'],
        `${id} output.transitions.status.candidateOverflow`
      );
      validateViewLength(id, 'output.transitions.status.candidateOverflow', transitionLoss, 1);
      validateCapacity(
        id,
        'edgeCount with output.transitions',
        props.edgeCount,
        1,
        GPU_FLOW_AGGREGATION_MAXIMUM_PACKED_ZONE_COUNT
      );
      if (props.transitionPairCapacity === undefined) {
        throw new Error(`${id} output.transitions requires transitionPairCapacity`);
      }
    }
    validateNetworkWritableViews(id, props.output, [
      {
        outputs: {transitionLoss: props.output.transitions?.status.candidateOverflow},
        inputs: {traversalLoss: props.output.status.candidateOverflow}
      },
      {outputs: {edgeVolumes: props.output.edgeVolumes, status: props.output.status}},
      {
        outputs: {
          flowCounts: props.output.transitions?.flowCounts,
          flowWeights: props.output.transitions?.flowWeights
        }
      },
      {
        outputs: {
          origins: props.output.transitions?.flowOriginZoneIds,
          destinations: props.output.transitions?.flowDestinationZoneIds
        },
        inputs: {ids: props.output.transitions?.ids}
      },
      {
        outputs: {
          count: props.output.transitions?.status.count,
          overflow: props.output.transitions?.status.overflow,
          requiredCount: props.output.transitions?.status.requiredCount,
          draw: props.output.transitions?.drawInstanceCount
        },
        inputs: {pairOverflow: props.output.transitions?.status.pairOverflow}
      }
    ]);
    validateNetworkOutputsDisjointFromInputs(id, getNetworkViews(props.output), [
      props.traversedEdges.edges,
      props.traversedEdges.counts,
      props.traversedEdges.status?.overflow,
      props.traversedEdges.status?.candidateOverflow
    ]);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, rowCount} = this;
    const {edges, counts} = props.traversedEdges;
    validateNetworkViewBindings(
      id,
      graph,
      [
        edges,
        counts,
        ...getNetworkViews(props.traversedEdges.status),
        ...getNetworkViews(props.output)
      ],
      {
        truncated: 4,
        transitionRows: props.output.transitions ? rowCount * 4 : 4
      }
    );
    // Reuse the transition contributor's preflight before declaring the route-to-pair scratch.
    // The traversed list is a metadata-only stand-in for both equal-length zone ID columns.
    if (props.output.transitions) {
      validateFlowAggregationBindings(
        graph,
        new GPUFlowAggregation({
          id: `${id}-transitions`,
          zones: {kind: 'ids', zoneCount: props.edgeCount},
          originZoneIds: edges,
          destinationZoneIds: edges,
          pairCapacity: props.transitionPairCapacity!,
          maximumProbeCount:
            props.maximumProbeCount ??
            Math.min(props.transitionPairCapacity!, Math.floor(0xffffffff / rowCount)),
          output: props.output.transitions
        })
      );
    }
    const capacity = props.traversedEdgeCapacity;
    const transitions = props.output.transitions;
    const hasTransitions = Boolean(transitions);
    const truncated = props.output.status.candidateOverflow;
    const originZones = hasTransitions
      ? createTransientView(graph, `${id}-origin-edges`, 'uint32', rowCount)
      : undefined;
    const destinationZones = hasTransitions
      ? createTransientView(graph, `${id}-destination-edges`, 'uint32', rowCount)
      : undefined;
    const nodes: GPUCommandNode<Parameters>[] = [
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-volumes`,
        operation: OPERATION,
        view: props.output.edgeVolumes,
        type: 'u32',
        value: '0u'
      }),
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-truncated`,
        operation: OPERATION,
        view: truncated,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-count`,
        operation: OPERATION,
        variant: hasTransitions ? 'count-and-transitions' : 'count',
        invocationCount: rowCount,
        bindings: [
          {name: 'edges', view: edges, type: 'u32', access: 'read'},
          {name: 'counts', view: counts, type: 'u32', access: 'read'},
          getWGSLKernelBinding('volumes', props.output.edgeVolumes, 'atomic'),
          getWGSLKernelBinding('truncated', truncated, 'atomic'),
          ...(props.traversedEdges.status?.overflow
            ? [
                {
                  name: 'inputOverflow',
                  view: props.traversedEdges.status.overflow,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          ...(props.traversedEdges.status?.candidateOverflow
            ? [
                {
                  name: 'inputCandidateOverflow',
                  view: props.traversedEdges.status.candidateOverflow,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          ...(originZones && destinationZones
            ? [
                {
                  name: 'origins',
                  view: originZones,
                  type: 'u32' as const,
                  access: 'read_write' as const
                },
                {
                  name: 'destinations',
                  view: destinationZones,
                  type: 'u32' as const,
                  access: 'read_write' as const
                }
              ]
            : [])
        ],
        // A row is a stored entry of a track that is an edge; its movement goes to the next entry
        // when that is an edge too (not a separator and not past the stored count).
        body: `let track = index / ${capacity}u; let slot = index - track * ${capacity}u;
${props.traversedEdges.status?.overflow ? 'if (index == 0u && inputOverflow[inputOverflowOffset] != 0u) { atomicStore(&truncated[truncatedOffset], 1u); }' : ''}
${props.traversedEdges.status?.candidateOverflow ? 'if (index == 0u && inputCandidateOverflow[inputCandidateOverflowOffset] != 0u) { atomicStore(&truncated[truncatedOffset], 1u); }' : ''}
let stored = min(counts[countsOffset + track], ${capacity}u);
if (slot == 0u && counts[countsOffset + track] > ${capacity}u) { atomicMax(&truncated[truncatedOffset], 1u); }
let edge = edges[edgesOffset + index];
let isEdge = slot < stored && edge < ${props.edgeCount}u;
var next = 0xffffffffu;
if (isEdge && slot + 1u < stored) { let candidate = edges[edgesOffset + index + 1u]; if (candidate < ${props.edgeCount}u) { next = candidate; } }
if (isEdge) { atomicAdd(&volumes[volumesOffset + edge], 1u); }
${
  hasTransitions
    ? `origins[originsOffset + index] = select(0xffffffffu, edge, isEdge && next != 0xffffffffu);
destinations[destinationsOffset + index] = next;`
    : ''
}`
      })
    ];
    if (transitions && originZones && destinationZones) {
      nodes.push(
        ...new GPUFlowAggregation({
          id: `${id}-transitions`,
          zones: {kind: 'ids', zoneCount: props.edgeCount},
          originZoneIds: originZones,
          destinationZoneIds: destinationZones,
          pairCapacity: props.transitionPairCapacity!,
          maximumProbeCount:
            props.maximumProbeCount ??
            Math.min(props.transitionPairCapacity!, Math.floor(0xffffffff / rowCount)),
          output: transitions
        }).getCommandNodes(graph),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-publish-transition-loss`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: [
            {name: 'traversalLoss', view: truncated, type: 'u32', access: 'read'},
            {
              name: 'transitionLoss',
              view: transitions.status.candidateOverflow,
              type: 'u32',
              access: 'read_write'
            }
          ],
          // Flow aggregation writes its table loss here before this pass on every encoding.
          body: `let lost = traversalLoss[traversalLossOffset] != 0u ||
  transitionLoss[transitionLossOffset] != 0u;
transitionLoss[transitionLossOffset] = u32(lost);`
        })
      );
    }
    return nodes;
  }
}

function snapshotMapMatchedEdgeVolumesProps(originalProps: GPUMapMatchedEdgeVolumesProps) {
  const snapshot = captureConstructionFields(originalProps, [
    'id',
    'traversedEdges',
    'trackCount',
    'traversedEdgeCapacity',
    'edgeCount',
    'transitionPairCapacity',
    'maximumProbeCount',
    'output'
  ]);
  const traversedEdges = captureConstructionFields(snapshot.traversedEdges, TRAVERSED_EDGE_FIELDS);
  const output = captureConstructionFields(snapshot.output, [
    'edgeVolumes',
    'transitions',
    'status'
  ]);
  const transitions =
    output.transitions &&
    captureConstructionFields(
      output.transitions as MatchedEdgeTransitions & GPUFlowAggregationOutput,
      [
        'ids',
        'status',
        'flowOriginZoneIds',
        'flowDestinationZoneIds',
        'flowCounts',
        'flowWeights',
        'zoneOutCounts',
        'zoneInCounts',
        'zoneOutWeights',
        'zoneInWeights',
        'drawInstanceCount',
        'zoneOutCountExtent',
        'zoneInCountExtent'
      ]
    );
  const unsupportedWeight =
    transitions &&
    (['zoneOutWeights', 'zoneInWeights'] as const).find(name => transitions[name] !== undefined);
  const id = snapshot.id ?? 'map-matched-edge-volumes';
  validateRequirement(
    id,
    !unsupportedWeight,
    `output.transitions.${unsupportedWeight} requires a weight input, but traversals are unweighted; use output.transitions.zoneOutCounts or output.transitions.zoneInCounts`
  );
  if (traversedEdges.status) {
    validateWritableStatusFields(
      id,
      traversedEdges.status,
      TRAVERSED_STATUS_FIELDS,
      'traversedEdges.status'
    );
  }
  return Object.freeze({
    ...snapshot,
    // Copying the fields of each input variant preserves the completeness/status union.
    traversedEdges: Object.freeze({
      ...traversedEdges,
      ...(traversedEdges.status
        ? {
            status: captureConstructionFields(traversedEdges.status, TRAVERSED_STATUS_FIELDS)
          }
        : {})
    }) as TraversedEdgesSnapshot,
    output: Object.freeze({
      ...output,
      status:
        output.status && captureWritableStatusFields(id, output.status, ['candidateOverflow']),
      ...(transitions
        ? {
            transitions: Object.freeze({
              ...transitions,
              status:
                transitions.status &&
                captureWritableStatusFields(
                  id,
                  transitions.status,
                  ['count', 'overflow', 'requiredCount', 'candidateOverflow', 'pairOverflow'],
                  'output.transitions.status'
                )
            })
          }
        : {})
    })
  });
}
