// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateNetworkViewBindings, validateNetworkWritableViews} from '../network-view-utils';

import type {Device} from '@luma.gl/core';
import {
  createTransientView,
  GPUScan,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPULineSplitMaximumPieceBound,
  GPULineSplit
} from '../../gpu-spatial-analysis/line-split/index';
import {validateLineNodingBounds} from '../../gpu-spatial-analysis/geometry-topology/gpu-line-noding';
import type {
  GPULineSplitPieces,
  GPULineSplitProps
} from '../../gpu-spatial-analysis/line-split/index';
import {
  resolveGPUSpatialContext,
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  type GPUSpatialContextSupport,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  getWorkgroupCounterKernelSource,
  WORKGROUP_COUNTER_WORKGROUP_SIZE
} from '../network-workgroup-counters';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  snapshotConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotLineFeatureGeometry} from '../../analysis-core/contracts/line-feature-provenance';

const NODING_SPATIAL_CONTEXT_SUPPORT: GPUSpatialContextSupport = Object.freeze({
  ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance'
});

const OPERATION = 'GPUNetworkNoding';

/**
 * Largest `intersectionCapacity` of {@link GPUNetworkNoding} on `device`: the internal line split
 * bounds its pieces by `lines + 4 * intersectionCapacity` (see
 * {@link getGPULineSplitMaximumPieceBound}), so a quarter of that bound, 1048576 on a default
 * device (128 MiB bindings). `lines + 4 * intersectionCapacity` is validated too.
 */
export function getGPUNetworkNodingMaximumIntersectionCapacity(device: Device): number {
  return Math.floor(getGPULineSplitMaximumPieceBound(device) / 4);
}

/** Order-preserving u32 keys of f32 values (for the atomic minimum origin) and the finite test. */
const NODING_SNAP_WGSL = /* wgsl */ `${IS_FINITE_VALUE_WGSL}
fn getOrderedKey(value: f32) -> u32 {
  let bits = bitcast<u32>(select(value, 0.0, value == 0.0));
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn getOrderedValue(key: u32) -> f32 {
  return bitcast<f32>(select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u));
}`;

/** Value written to node and neighbor slots that hold no node. */
export const GPU_NETWORK_NODING_NONE = 0xffffffff;

/** Nodes of a noded network. */
export type GPUNetworkNodingNodes = {
  /** Node coordinates. Capacity (`nodeCount` rows of the CSR) is the length. */
  positions: GraphDataView<'float32x2'>;
  /** GPU-written status words. */
  status: {
    /** One-row scalar receiving `min(requiredCount, positions.length)`. */
    count: GraphDataView<'uint32'>;
    /** Optional one-row scalar receiving the unclamped number of distinct nodes. */
    requiredCount?: GraphDataView<'uint32'>;
  };
};

/** Edge list of a noded network: edge `e` is piece `e` of {@link GPUNetworkNodingOutput.pieces}. */
export type GPUNetworkNodingEdges = {
  /** Node ID at the start of each piece. `GPU_NETWORK_NODING_NONE` beyond `pieces.status.count`. */
  fromNodes: GraphDataView<'uint32'>;
  /** Node ID at the end of each piece. */
  toNodes: GraphDataView<'uint32'>;
  /** Length of each piece along its vertices, in the context's length unit. */
  lengths: GraphDataView<'float32'>;
};

/**
 * Undirected CSR of the noded network: every edge appears twice, once in the row of each end node.
 * A loop (a closed ring, or a piece whose two ends merge within the tolerance) appears once in the
 * row of its node, as in official `GPUGraphAlgorithmsTopology`, `GPUNetworkCoarsening`,
 * `GPUNetworkSubgraphFilter` and `GPUNetworkStatistics`; the entry count is
 * `2 * edges - loops`. Rows are ordered by edge, then start before end. It has the
 * shape of `GPUNetworkTopology` (without node positions, which are `nodes.positions`), so it feeds
 * the `topology` of `GPUNetworkReachability` and `GPUNetworkServiceAreas`.
 */
export type GPUNetworkNodingTopology = {
  /** Row offsets with `nodes.positions.length + 1` entries. Rows of unused nodes are empty. */
  offsets: GraphDataView<'uint32'>;
  /** Neighbor node per entry. Capacity `2 * pieces.sourceFeatureRows.length`. */
  neighbors: GraphDataView<'uint32'>;
  /**
   * Edge length per entry in the context's length unit. NaN beyond the last valid entry (a
   * missing float; the routing contributors read a NaN cost as impassable, and the neighbor of
   * such a slot is `GPU_NETWORK_NODING_NONE`).
   */
  weights: GraphDataView<'float32'>;
  /** Optional edge row per entry. */
  edgeIds?: GraphDataView<'uint32'>;
};

/**
 * Properties for {@link GPUNetworkNoding}.
 *
 * Per-frame: the contents of every input buffer and `tolerance`. Topology: view lengths,
 * capacities, `leafCapacity`, `spatialSort`.
 */
export type GPUNetworkNodingProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'network-noding'`. */
  id?: string;
  /**
   * Coordinates of `lines`. Planar only: snapping cells, `tolerance` and edge lengths are
   * Euclidean, so longitude/latitude throws; project to a planar frame first (for example
   * `createGPULocalFrame`). Local frames must be azimuthal-equidistant, not Lambert equal-area.
   * Omitted means native planar coordinates.
   */
  spatialContext?: GPUSpatialContext;
  /** Linestrings in the context's length unit (meters for a local azimuthal-equidistant frame). */
  lines: GPULineSplitProps['lines'];
  /**
   * Capacity of the internal intersection pair list; see `GPULineSplitProps`. At most
   * {@link getGPUNetworkNodingMaximumIntersectionCapacity} (1048576 on a default device).
   */
  intersectionCapacity: number;
  /**
   * One-row per-frame snap tolerance in the context's length unit, at least 0. Piece end points whose integer tolerance cells
   * (`floor((coordinate - origin) / tolerance)`, with `origin` the minimum corner of the live end
   * points, computed on the GPU every encoding) coincide share one node, whose position is the
   * first such end point. 0 merges only bit-identical end points. Two end points closer than the
   * tolerance but on opposite sides of a cell boundary stay separate nodes. Cells are exact up to
   * 2^24 per axis (for example 8.3 km at 0.5 mm, or 8,388 km at 0.5 m); a wider extent raises
   * `output.status.overflow`.
   */
  tolerance: GraphDataView<'float32'>;
  /** Passed to `GPULineSplit`. */
  spatialSort?: boolean;
  /** Passed to GPULineSplit. Below lines.positions.length, requires pieces.status.candidateOverflow or status.overflow to expose dropped candidate crossings. */
  leafCapacity?: number;
  /** Caller-owned outputs. */
  output: GPUNetworkNodingOutput;
};

/** GPU-written outputs of {@link GPUNetworkNoding}. */
export type GPUNetworkNodingOutput = {
  /** Pieces, the geometry of the edges. */
  pieces: Omit<GPULineSplitPieces, 'geometry' | 'status'> & {
    geometry: Omit<GPULineSplitPieces['geometry'], 'sourceIds'>;
    status: Pick<
      GPULineSplitPieces['status'],
      | 'count'
      | 'requiredCount'
      | 'overflow'
      | 'candidateOverflow'
      | 'vertexCount'
      | 'requiredVertexCount'
    >;
  };
  /** Nodes. */
  nodes: GPUNetworkNodingNodes;
  /** Edge list. */
  edges: GPUNetworkNodingEdges;
  /** Undirected CSR network. */
  topology: GPUNetworkNodingTopology;
  /** Optional GPU-written status words. */
  status?: {
    /** Optional one-row count of uncertified segment pairs; see `GPUSegmentIntersection`. */
    uncertainCount?: GraphDataView<'uint32'>;
    /**
     * Optional one-row flag: 1 when pieces, vertices, intersections or nodes exceeded a capacity, or
     * the end points span more than 2^24 tolerance cells on an axis.
     */
    overflow?: GraphDataView<'uint32'>;
  };
};

/**
 * Builds a routable planar network from linestrings.
 *
 * `GPULineSplit` cuts the lines at every intersection, so each piece runs between two nodes. Piece
 * end points are then snapped within `tolerance` and numbered: a stable two-pass `GPUSort` by
 * snapped (x, y) cell groups equal cells, and the group rank is the node ID. Node IDs are
 * deterministic (ordered by snapped x, then y) and dense; edges keep piece order. The edge list
 * and an undirected CSR (both directions, edge-length weights) come out ready for
 * `GPUNetworkReachability`, `GPUNetworkServiceAreas` and other CSR contributors.
 *
 * Nodes appear at line ends and at proper crossings, T junctions, shared vertices and overlap ends;
 * a line passing through another line's vertex without a vertex of its own is split there too.
 * Lines meeting only in the interior of both without a crossing do not exist in the plane, but
 * lines that stop within `tolerance` of another line's interior are not connected: tolerance merges
 * end points only. Bridges and tunnels that cross without connecting are not modelled.
 *
 * Planar only: the snapping cells, `tolerance` and edge lengths are Euclidean in the input units,
 * so longitude/latitude lines must be projected first (a `spatialContext` with longitude/latitude
 * throws).
 *
 * Capacity: `output.pieces` bounds edges and vertices, `output.nodes.positions` bounds nodes. When any capacity
 * overflows, edges incident to a node beyond the capacity are left out of the CSR and `output.status.overflow`
 * is set. Nothing is read back.
 */
export class GPUNetworkNoding implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUNetworkNodingProps;
  private readonly lineSplit: GPULineSplit;
  private readonly splitCandidateOverflow?: GraphDataView<'uint32'>;
  /** Node capacity. */
  readonly nodeCapacity: number;
  /** Edge capacity. */
  readonly edgeCapacity: number;
  /** Resolved spatial context, always planar. */
  readonly spatialContext: GPUSpatialContext;

  /** Borrowed live topology, retaining node cardinality and source build diagnostics. */
  get outputTopology(): import('../../analysis-core/contracts/network-topology').GPUNodedNetworkTopologyPort {
    return this.props.output;
  }

  constructor(props: GPUNetworkNodingProps) {
    const snapshot = snapshotConstructionFields(props, [
      'id',
      'spatialContext',
      'lines',
      'intersectionCapacity',
      'tolerance',
      'spatialSort',
      'leafCapacity',
      'output'
    ]);
    const outputSnapshot = snapshotConstructionFields(snapshot.output, [
      'pieces',
      'nodes',
      'edges',
      'topology',
      'status'
    ]);
    const pieceSnapshot = snapshotConstructionFields(outputSnapshot.pieces, [
      'geometry',
      'sourceFeatureIds',
      'sourcePartRows',
      'sourceFeatureRows',
      'vertexSourceEdges',
      'status'
    ]);
    const nodeSnapshot = snapshotConstructionFields(outputSnapshot.nodes, ['positions', 'status']);
    props = Object.freeze({
      ...snapshot,
      spatialContext:
        snapshot.spatialContext && snapshotConstructionSpatialContext(snapshot.spatialContext),
      lines: snapshotLineFeatureGeometry(snapshot.id ?? 'network-noding', snapshot.lines),
      output: Object.freeze({
        ...outputSnapshot,
        pieces: Object.freeze({
          ...pieceSnapshot,
          // Capture unsupported inherited fields too, so refusals see a defined view
          // exactly once and explicitly undefined optional fields remain harmless.
          geometry: snapshotConstructionFields(
            pieceSnapshot.geometry as GPULineSplitPieces['geometry'],
            ['kind', 'positions', 'lineOffsets', 'featureOffsets', 'sourceIds']
          ),
          status: snapshotConstructionFields(pieceSnapshot.status as GPULineSplitPieces['status'], [
            'count',
            'requiredCount',
            'overflow',
            'candidateOverflow',
            'vertexCount',
            'requiredVertexCount',
            'complete',
            'unresolvedCount',
            'approximation',
            'converged',
            'invalidCount',
            'iterationCount',
            'iterationLimitReached',
            'requiredRingCount',
            'ringCount',
            'uncertainCount'
          ])
        }),
        nodes: Object.freeze({
          ...nodeSnapshot,
          status: snapshotConstructionFields(nodeSnapshot.status, ['count', 'requiredCount'])
        }),
        edges: snapshotConstructionFields(outputSnapshot.edges, [
          'fromNodes',
          'toNodes',
          'lengths'
        ]),
        topology: snapshotConstructionFields(outputSnapshot.topology, [
          'offsets',
          'neighbors',
          'weights',
          'edgeIds'
        ]),
        status:
          outputSnapshot.status &&
          snapshotConstructionFields(outputSnapshot.status, ['uncertainCount', 'overflow'])
      })
    }) as GPUNetworkNodingProps;
    this.id = props.id ?? 'network-noding';
    this.props = props;
    const {id} = this;
    validateRequirement(
      id,
      (props.output.pieces.geometry as GPULineSplitPieces['geometry']).sourceIds === undefined,
      'output.pieces.geometry.sourceIds is input identity metadata, not a written piece output; use output.pieces.sourceFeatureIds for caller identities and sourcePartRows for input line rows'
    );
    const unsupportedStatus = (
      [
        'complete',
        'unresolvedCount',
        'approximation',
        'converged',
        'invalidCount',
        'iterationCount',
        'iterationLimitReached',
        'requiredRingCount',
        'ringCount',
        'uncertainCount'
      ] as const
    ).find(
      name => (props.output.pieces.status as GPULineSplitPieces['status'])[name] !== undefined
    );
    validateRequirement(
      id,
      unsupportedStatus === undefined,
      `output.pieces.status.${unsupportedStatus} has no line-split output semantics; use output.status.uncertainCount for uncertified pairs or output.pieces.status.overflow for incomplete geometry`
    );
    this.spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext,
      NODING_SPATIAL_CONTEXT_SUPPORT
    );
    const writable = props.output;
    validateNetworkWritableViews(this.id, writable, [
      {
        outputs: {edges: writable.edges},
        inputs: {
          count: writable.pieces.status.count,
          offsets: writable.pieces.geometry.lineOffsets,
          positions: writable.pieces.geometry.positions
        }
      },
      {
        outputs: {
          neighbors: writable.topology.neighbors,
          weights: writable.topology.weights,
          edgeIds: writable.topology.edgeIds
        },
        inputs: {edges: writable.edges}
      },
      {
        outputs: {
          count: writable.nodes.status.count,
          requiredCount: writable.nodes.status.requiredCount,
          overflow: writable.status?.overflow
        },
        inputs: {
          splitOverflow: writable.pieces.status.overflow,
          splitCandidateOverflow: writable.pieces.status.candidateOverflow
        }
      }
    ]);
    const {nodes, edges, topology: csr, pieces} = props.output;
    validateRequirement(
      id,
      props.leafCapacity === undefined ||
        props.leafCapacity >= props.lines.positions.length ||
        Boolean(pieces.status.candidateOverflow || props.output.status?.overflow),
      `leafCapacity ${props.leafCapacity} below lines.positions.length ${props.lines.positions.length} requires output.pieces.status.candidateOverflow or output.status.overflow to expose candidate loss`
    );
    validateCapacity(id, 'intersectionCapacity', props.intersectionCapacity);
    validateSinglePackedView(props.tolerance, ['float32'], `${id} tolerance`);
    if (props.tolerance.length < 1) {
      throw new Error(`${id} tolerance must contain one float32 row`);
    }
    validateSinglePackedView(nodes.positions, ['float32x2'], `${id} output.nodes.positions`);
    for (const [name, view] of [
      ['output.nodes.status.count', nodes.status.count],
      ['output.nodes.status.requiredCount', nodes.status.requiredCount],
      ['output.status.overflow', props.output.status?.overflow],
      ['output.status.uncertainCount', props.output.status?.uncertainCount]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
        if (view.length < 1) {
          throw new Error(`${id} ${name} must contain one uint32 row`);
        }
      }
    }
    this.nodeCapacity = nodes.positions.length;
    validateRequirement(
      id,
      pieces.sourceFeatureRows !== undefined,
      'output.pieces.sourceFeatureRows is required'
    );
    this.edgeCapacity = pieces.sourceFeatureRows.length;
    if (this.nodeCapacity < 1) {
      throw new Error(`${id} output.nodes.positions must be non-empty`);
    }
    // The endpoint kernels index the last endpoint, so an empty piece capacity would compile to
    // an out-of-range constant (review B-25).
    if (this.edgeCapacity < 1) {
      throw new Error(`${id} output.pieces.sourceFeatureRows must be non-empty`);
    }
    if (csr.offsets.length !== this.nodeCapacity + 1) {
      throw new Error(
        `${id} output.topology.offsets length must be output.nodes.positions.length + 1`
      );
    }
    validateSinglePackedView(csr.offsets, ['uint32'], `${id} output.topology.offsets`);
    validateSinglePackedView(csr.neighbors, ['uint32'], `${id} output.topology.neighbors`);
    validateSinglePackedView(csr.weights, ['float32'], `${id} output.topology.weights`);
    for (const [name, view] of [
      ['topology.neighbors', csr.neighbors],
      ['topology.weights', csr.weights],
      ['topology.edgeIds', csr.edgeIds]
    ] as const) {
      if (view && view.length !== this.edgeCapacity * 2) {
        throw new Error(`${id} output.${name} length must be twice the edge capacity`);
      }
    }
    validateSinglePackedView(edges.fromNodes, ['uint32'], `${id} output.edges.fromNodes`);
    validateSinglePackedView(edges.toNodes, ['uint32'], `${id} output.edges.toNodes`);
    validateSinglePackedView(edges.lengths, ['float32'], `${id} output.edges.lengths`);
    for (const [name, view] of [
      ['output.edges.fromNodes', edges.fromNodes],
      ['output.edges.toNodes', edges.toNodes],
      ['output.edges.lengths', edges.lengths]
    ] as const) {
      if (view.length !== this.edgeCapacity) {
        throw new Error(`${id} ${name} length must equal output.pieces.sourceFeatureRows.length`);
      }
    }
    this.splitCandidateOverflow =
      pieces.status.candidateOverflow ??
      (props.output.status?.overflow
        ? createTransientView(
            pieces.status.count.buffer.graph as GPUCommandGraph,
            `${id}-split-candidate-overflow`,
            'uint32',
            1
          )
        : undefined);
    this.lineSplit = new GPULineSplit({
      id: `${id}-split`,
      lines: props.lines,
      intersectionCapacity: props.intersectionCapacity,
      spatialSort: props.spatialSort,
      leafCapacity: props.leafCapacity,
      output: {
        pieces: {
          ...pieces,
          status: {...pieces.status, candidateOverflow: this.splitCandidateOverflow}
        },
        status: props.output.status?.uncertainCount
          ? {uncertainCount: props.output.status.uncertainCount}
          : undefined
      }
    });
  }

  /** Returns line split, endpoint snapping, edge and CSR nodes in order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, nodeCapacity, edgeCapacity} = this;
    const {tolerance, output} = props;
    const {pieces, nodes: nodeOutputs, edges, topology: csr} = output;
    validateCapacity(
      id,
      'intersectionCapacity',
      props.intersectionCapacity,
      1,
      getGPUNetworkNodingMaximumIntersectionCapacity(graph.device)
    );
    validateLineNodingBounds(
      id,
      graph.device,
      props.lines.positions.length,
      Math.max(props.lines.lineOffsets.length - 1, 0),
      props.intersectionCapacity
    );
    validateNetworkViewBindings(id, graph, [
      props.lines.positions,
      props.lines.lineOffsets,
      pieces.geometry.positions,
      pieces.geometry.lineOffsets,
      pieces.sourceFeatureIds,
      pieces.sourcePartRows,
      pieces.sourceFeatureRows,
      pieces.status.count,
      pieces.status.requiredCount,
      pieces.status.overflow,
      this.splitCandidateOverflow,
      pieces.status.vertexCount,
      pieces.status.requiredVertexCount,
      pieces.vertexSourceEdges,
      output.status?.uncertainCount,
      tolerance,
      nodeOutputs.positions,
      nodeOutputs.status.count,
      nodeOutputs.status.requiredCount,
      edges.fromNodes,
      edges.toNodes,
      edges.lengths,
      csr.offsets,
      csr.neighbors,
      csr.weights,
      csr.edgeIds,
      props.output.status?.overflow
    ]);
    validateNetworkViewBindings(id, graph, [], {
      endpointPoints: edgeCapacity * 2 * 8,
      nodeScratch: nodeCapacity * 4,
      csrCounts: (nodeCapacity + 1) * 4
    });
    const nodes: GPUCommandNode<Parameters>[] = [];
    const endpointCount = edgeCapacity * 2;
    const T = <Format extends 'uint32' | 'float32x2'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, `${id}-${name}`, format, length);

    const splitOverflow = pieces.status.overflow;
    nodes.push(...this.lineSplit.getCommandNodes(graph));

    // Snap keys per piece end point (index = 2 * edge + side). Cells are counted from a per-frame
    // origin, the minimum corner of the live end points, so projected coordinates (UTM northings
    // of millions of meters) keep exact integer cells: an end point minus the origin is exact in
    // f32, and the quotient resolves unit cells up to 2^24 of them per axis. A larger extent in
    // tolerance cells raises `overflow` instead of silently merging cells.
    const keysX = T('keys-x', 'uint32', endpointCount);
    const keysY = T('keys-y', 'uint32', endpointCount);
    const endpointPoints = T('endpoint-points', 'float32x2', endpointCount);
    const endpointIndices = T('endpoint-indices', 'uint32', endpointCount);
    const snapOrigin = T('snap-origin', 'uint32', 2);
    const snapOverflow = T('snap-overflow', 'uint32', 1);
    // The snap origin is the minimum endpoint, folded per workgroup into one atomic per axis
    // (rule 14) instead of two atomics per endpoint.
    const endpointOrigin = getWorkgroupCounterKernelSource({
      counters: [
        {target: 'snapOrigin', word: 0, operation: 'min'},
        {target: 'snapOrigin', word: 1, operation: 'min'}
      ],
      rowCount: 'ENDPOINT_COUNT',
      rowSource: `let edge = index / 2u;
  endpointIndices[endpointIndicesOffset + index] = index;
  var point = vec2f(0.0);
  if (edge < pieceCount[pieceCountOffset]) {
    var vertex = pieceOffsets[pieceOffsetsOffset + edge];
    if ((index & 1u) == 1u) { vertex = pieceOffsets[pieceOffsetsOffset + edge + 1u] - 1u; }
    point = vec2f(piecePositions[piecePositionsOffset + vertex * 2u], piecePositions[piecePositionsOffset + vertex * 2u + 1u]);
    if (isFiniteValue(point.x) && isFiniteValue(point.y)) {
      minCounter(0u, getOrderedKey(point.x));
      minCounter(1u, getOrderedKey(point.y));
    }
  }
  endpointPoints[endpointPointsOffset + index * 2u] = point.x;
  endpointPoints[endpointPointsOffset + index * 2u + 1u] = point.y;`
    });
    nodes.push(
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-snap-origin`,
        operation: OPERATION,
        view: snapOrigin,
        type: 'u32',
        value: '0xffffffffu'
      }),
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-snap-overflow`,
        operation: OPERATION,
        view: snapOverflow,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-endpoints`,
        operation: OPERATION,
        variant: 'endpoints',
        bindings: [
          {name: 'pieceCount', view: pieces.status.count, type: 'u32', access: 'read'},
          {name: 'pieceOffsets', view: pieces.geometry.lineOffsets, type: 'u32', access: 'read'},
          {name: 'piecePositions', view: pieces.geometry.positions, type: 'f32', access: 'read'},
          {name: 'endpointPoints', view: endpointPoints, type: 'f32', access: 'read_write'},
          {name: 'endpointIndices', view: endpointIndices, type: 'u32', access: 'read_write'},
          {name: 'snapOrigin', view: snapOrigin, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: endpointCount,
        workgroupSize: WORKGROUP_COUNTER_WORKGROUP_SIZE,
        guardIndex: false,
        declarations: `${NODING_SNAP_WGSL}
const ENDPOINT_COUNT: u32 = ${endpointCount}u;
${endpointOrigin.declarations}`,
        body: endpointOrigin.body
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-endpoint-keys`,
        operation: OPERATION,
        variant: 'endpoint-keys',
        bindings: [
          {name: 'pieceCount', view: pieces.status.count, type: 'u32', access: 'read'},
          {name: 'endpointPoints', view: endpointPoints, type: 'f32', access: 'read'},
          {name: 'tolerance', view: tolerance, type: 'f32', access: 'read'},
          {name: 'snapOrigin', view: snapOrigin, type: 'u32', access: 'read'},
          {name: 'snapOverflow', view: snapOverflow, type: 'atomic<u32>', access: 'read_write'},
          {name: 'keysX', view: keysX, type: 'u32', access: 'read_write'},
          {name: 'keysY', view: keysY, type: 'u32', access: 'read_write'}
        ],
        invocationCount: endpointCount,
        declarations: `${NODING_SNAP_WGSL}
// Integer tolerance cell of value counted from origin, or the bit pattern for tolerance 0
// (only bit-identical end points merge). Sets isOverflow past 2^24 cells, where the f32 quotient
// no longer resolves unit cells.
fn snapKey(value: f32, origin: f32, size: f32, isOverflow: ptr<function, bool>) -> u32 {
  if (!isFiniteValue(value)) {
    return 0xfffffffeu;
  }
  if (size > 0.0) {
    let cell = floor(max(value - origin, 0.0) / size);
    if (!(cell < 16777216.0)) {
      *isOverflow = true;
      return 16777215u;
    }
    return u32(cell);
  }
  return min(bitcast<u32>(select(value, 0.0, value == 0.0)), 0xfffffffeu);
}`,
        body: `var keyX = 0xffffffffu;
  var keyY = 0xffffffffu;
  if (index / 2u < pieceCount[pieceCountOffset]) {
    let point = vec2f(endpointPoints[endpointPointsOffset + index * 2u], endpointPoints[endpointPointsOffset + index * 2u + 1u]);
    let origin = vec2f(
      getOrderedValue(snapOrigin[snapOriginOffset]),
      getOrderedValue(snapOrigin[snapOriginOffset + 1u])
    );
    let size = tolerance[toleranceOffset];
    var isOverflow = false;
    keyX = snapKey(point.x, origin.x, size, &isOverflow);
    keyY = snapKey(point.y, origin.y, size, &isOverflow);
    if (isOverflow) {
      atomicStore(&snapOverflow[snapOverflowOffset], 1u);
    }
  }
  keysX[keysXOffset + index] = keyX;
  keysY[keysYOffset + index] = keyY;`
      })
    );

    // Stable lexicographic order by (x cell, y cell).
    const sorted = createStableLexicographicIndexSortNodes(graph, {
      id: `${id}-sort`,
      operation: OPERATION,
      indices: endpointIndices,
      indicesAreIdentity: true,
      keys: [{view: keysX}, {view: keysY}]
    });
    nodes.push(...sorted.nodes);
    const order = sorted.sortedIndices;

    // Group heads, ranks (node IDs) and node positions.
    const headFlags = T('head-flags', 'uint32', endpointCount);
    const headRanks = T('head-ranks', 'uint32', endpointCount);
    const endpointNodes = T('endpoint-nodes', 'uint32', endpointCount);
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-head-flags`,
        operation: OPERATION,
        variant: 'head-flags',
        bindings: [
          {name: 'order', view: order, type: 'u32', access: 'read'},
          {name: 'keysX', view: keysX, type: 'u32', access: 'read'},
          {name: 'keysY', view: keysY, type: 'u32', access: 'read'},
          {name: 'headFlags', view: headFlags, type: 'u32', access: 'read_write'}
        ],
        invocationCount: endpointCount,
        body: `let current = order[orderOffset + index];
  var flag = select(0u, 1u, keysX[keysXOffset + current] != 0xffffffffu);
  if (flag == 1u && index > 0u) {
    let previous = order[orderOffset + index - 1u];
    if (keysX[keysXOffset + previous] == keysX[keysXOffset + current] &&
        keysY[keysYOffset + previous] == keysY[keysYOffset + current]) { flag = 0u; }
  }
  headFlags[headFlagsOffset + index] = flag;`
      }),
      ...new GPUScan({
        id: `${id}-head-scan`,
        input: headFlags,
        output: headRanks,
        mode: 'exclusive'
      }).getCommandNodes(graph),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-assign-nodes`,
        operation: OPERATION,
        variant: 'assign-nodes',
        bindings: [
          {name: 'order', view: order, type: 'u32', access: 'read'},
          {name: 'keysX', view: keysX, type: 'u32', access: 'read'},
          {name: 'headFlags', view: headFlags, type: 'u32', access: 'read'},
          {name: 'headRanks', view: headRanks, type: 'u32', access: 'read'},
          {name: 'endpointPoints', view: endpointPoints, type: 'f32', access: 'read'},
          {name: 'endpointNodes', view: endpointNodes, type: 'u32', access: 'read_write'},
          {name: 'nodePositions', view: nodeOutputs.positions, type: 'f32', access: 'read_write'}
        ],
        invocationCount: endpointCount,
        declarations: `const NODE_CAPACITY: u32 = ${nodeCapacity}u;`,
        body: `let endpoint = order[orderOffset + index];
  if (keysX[keysXOffset + endpoint] == 0xffffffffu) {
    endpointNodes[endpointNodesOffset + endpoint] = 0xffffffffu;
    return;
  }
  let group = headRanks[headRanksOffset + index] + headFlags[headFlagsOffset + index] - 1u;
  endpointNodes[endpointNodesOffset + endpoint] = group;
  if (headFlags[headFlagsOffset + index] == 1u && group < NODE_CAPACITY) {
    nodePositions[nodePositionsOffset + group * 2u] = endpointPoints[endpointPointsOffset + endpoint * 2u];
    nodePositions[nodePositionsOffset + group * 2u + 1u] = endpointPoints[endpointPointsOffset + endpoint * 2u + 1u];
  }`
      })
    );

    // Edge list.
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-edges`,
        operation: OPERATION,
        variant: 'edges',
        bindings: [
          {name: 'pieceCount', view: pieces.status.count, type: 'u32', access: 'read'},
          {name: 'pieceOffsets', view: pieces.geometry.lineOffsets, type: 'u32', access: 'read'},
          {name: 'piecePositions', view: pieces.geometry.positions, type: 'f32', access: 'read'},
          {name: 'endpointNodes', view: endpointNodes, type: 'u32', access: 'read'},
          {name: 'fromNodes', view: edges.fromNodes, type: 'u32', access: 'read_write'},
          {name: 'toNodes', view: edges.toNodes, type: 'u32', access: 'read_write'},
          {name: 'lengths', view: edges.lengths, type: 'f32', access: 'read_write'}
        ],
        invocationCount: edgeCapacity,
        body: `var length = 0.0;
  var fromNode = 0xffffffffu;
  var toNode = 0xffffffffu;
  if (index < pieceCount[pieceCountOffset]) {
    fromNode = endpointNodes[endpointNodesOffset + index * 2u];
    toNode = endpointNodes[endpointNodesOffset + index * 2u + 1u];
    let first = pieceOffsets[pieceOffsetsOffset + index];
    let last = pieceOffsets[pieceOffsetsOffset + index + 1u];
    for (var vertex = first + 1u; vertex < last; vertex++) {
      let a = vec2f(piecePositions[piecePositionsOffset + (vertex - 1u) * 2u], piecePositions[piecePositionsOffset + (vertex - 1u) * 2u + 1u]);
      let b = vec2f(piecePositions[piecePositionsOffset + vertex * 2u], piecePositions[piecePositionsOffset + vertex * 2u + 1u]);
      length = length + distance(a, b);
    }
  }
  fromNodes[fromNodesOffset + index] = fromNode;
  toNodes[toNodesOffset + index] = toNode;
  lengths[lengthsOffset + index] = length;`
      })
    );

    // Undirected CSR: two directed entries per edge (one for a loop), grouped by start node. The endpoint sort above
    // already groups endpoints by node (ascending node ID) and keeps endpoints of one node in
    // ascending endpoint index (`2 * edge + side`, both radix sorts are stable), which is exactly
    // the CSR entry order. The CSR therefore needs no second sort: a scan compacts out the
    // endpoints of edges that lost a node to overflow and the remaining entries stay grouped.
    const csrFlags = T('csr-flags', 'uint32', endpointCount);
    const csrPositions = T('csr-positions', 'uint32', endpointCount);
    const sortedStarts = T('sorted-starts', 'uint32', endpointCount);
    const sortedEntries = T('sorted-entries', 'uint32', endpointCount);
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-csr-flags`,
        operation: OPERATION,
        variant: 'csr-flags',
        bindings: [
          {name: 'order', view: order, type: 'u32', access: 'read'},
          {name: 'fromNodes', view: edges.fromNodes, type: 'u32', access: 'read'},
          {name: 'toNodes', view: edges.toNodes, type: 'u32', access: 'read'},
          {name: 'csrFlags', view: csrFlags, type: 'u32', access: 'read_write'}
        ],
        invocationCount: endpointCount,
        declarations: `const NODE_CAPACITY: u32 = ${nodeCapacity}u;`,
        // A loop (both ends at one node) keeps only its start entry, so its node lists it once.
        body: `let endpoint = order[orderOffset + index];
  let edge = endpoint / 2u;
  let fromNode = fromNodes[fromNodesOffset + edge];
  let toNode = toNodes[toNodesOffset + edge];
  let isValid = fromNode < NODE_CAPACITY && toNode < NODE_CAPACITY &&
    !(fromNode == toNode && (endpoint & 1u) == 1u);
  csrFlags[csrFlagsOffset + index] = select(0u, 1u, isValid);`
      }),
      ...new GPUScan({
        id: `${id}-csr-scan`,
        input: csrFlags,
        output: csrPositions,
        mode: 'exclusive'
      }).getCommandNodes(graph),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-csr-compact`,
        operation: OPERATION,
        variant: 'csr-compact',
        bindings: [
          {name: 'order', view: order, type: 'u32', access: 'read'},
          {name: 'fromNodes', view: edges.fromNodes, type: 'u32', access: 'read'},
          {name: 'toNodes', view: edges.toNodes, type: 'u32', access: 'read'},
          {name: 'csrFlags', view: csrFlags, type: 'u32', access: 'read'},
          {name: 'csrPositions', view: csrPositions, type: 'u32', access: 'read'},
          {name: 'sortedStarts', view: sortedStarts, type: 'u32', access: 'read_write'},
          {name: 'sortedEntries', view: sortedEntries, type: 'u32', access: 'read_write'}
        ],
        invocationCount: endpointCount,
        declarations: `const NODE_CAPACITY: u32 = ${nodeCapacity}u;
const LAST: u32 = ${endpointCount - 1}u;`,
        // Valid entries scatter to their compacted position; every position past the valid total
        // gets the sentinel start, written by the invocation with that index.
        body: `let total = csrPositions[csrPositionsOffset + LAST] + csrFlags[csrFlagsOffset + LAST];
  if (csrFlags[csrFlagsOffset + index] != 0u) {
    let endpoint = order[orderOffset + index];
    let edge = endpoint / 2u;
    let position = csrPositions[csrPositionsOffset + index];
    sortedStarts[sortedStartsOffset + position] =
      select(fromNodes[fromNodesOffset + edge], toNodes[toNodesOffset + edge], (endpoint & 1u) == 1u);
    sortedEntries[sortedEntriesOffset + position] = endpoint;
  }
  if (index >= total) {
    sortedStarts[sortedStartsOffset + index] = NODE_CAPACITY;
    sortedEntries[sortedEntriesOffset + index] = 0xffffffffu;
  }`
      }),
      createSortedSegmentOffsetsNode<Parameters>(graph, {
        id: `${id}-csr-offsets`,
        operation: OPERATION,
        variant: 'csr-offsets',
        segmentCount: nodeCapacity,
        sortedKeys: sortedStarts,
        segmentOffsets: csr.offsets
      })
    );
    const writeBindings: WGSLKernelBinding[] = [
      {name: 'sortedStarts', view: sortedStarts, type: 'u32', access: 'read'},
      {name: 'sortedEntries', view: sortedEntries, type: 'u32', access: 'read'},
      {name: 'fromNodes', view: edges.fromNodes, type: 'u32', access: 'read'},
      {name: 'toNodes', view: edges.toNodes, type: 'u32', access: 'read'},
      {name: 'lengths', view: edges.lengths, type: 'f32', access: 'read'},
      {name: 'neighbors', view: csr.neighbors, type: 'u32', access: 'read_write'},
      {name: 'weights', view: csr.weights, type: 'f32', access: 'read_write'}
    ];
    if (csr.edgeIds) {
      writeBindings.push({name: 'edgeIds', view: csr.edgeIds, type: 'u32', access: 'read_write'});
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-csr-entries`,
        operation: OPERATION,
        variant: 'csr-entries',
        bindings: writeBindings,
        invocationCount: endpointCount,
        declarations: `const NODE_CAPACITY: u32 = ${nodeCapacity}u;`,
        // A slot without an entry: a missing key is 0xffffffff and a missing float is NaN (the
        // bits pass through a runtime value so the shader compiler does not fold a NaN constant).
        body: `var neighbor = 0xffffffffu;
  var weight = bitcast<f32>(0x7fc00000u | (index & 0u));
  var edgeId = 0xffffffffu;
  if (sortedStarts[sortedStartsOffset + index] < NODE_CAPACITY) {
    let entry = sortedEntries[sortedEntriesOffset + index];
    let edge = entry / 2u;
    neighbor = select(toNodes[toNodesOffset + edge], fromNodes[fromNodesOffset + edge], (entry & 1u) == 1u);
    weight = lengths[lengthsOffset + edge];
    edgeId = edge;
  }
  neighbors[neighborsOffset + index] = neighbor;
  weights[weightsOffset + index] = weight;
  ${csr.edgeIds ? 'edgeIds[edgeIdsOffset + index] = edgeId;' : ''}`
      })
    );

    // Scalars.
    const scalarBindings: WGSLKernelBinding[] = [
      {name: 'headFlags', view: headFlags, type: 'u32', access: 'read'},
      {name: 'headRanks', view: headRanks, type: 'u32', access: 'read'},
      {name: 'splitOverflow', view: splitOverflow, type: 'u32', access: 'read'},
      {name: 'snapOverflow', view: snapOverflow, type: 'u32', access: 'read'},
      {name: 'nodeCount', view: nodeOutputs.status.count, type: 'u32', access: 'read_write'}
    ];
    if (nodeOutputs.status.requiredCount) {
      scalarBindings.push({
        name: 'requiredCount',
        view: nodeOutputs.status.requiredCount,
        type: 'u32',
        access: 'read_write'
      });
    }
    if (props.output.status?.overflow) {
      scalarBindings.push({
        name: 'splitCandidateOverflow',
        view: this.splitCandidateOverflow!,
        type: 'u32',
        access: 'read'
      });
      scalarBindings.push({
        name: 'overflow',
        view: props.output.status.overflow,
        type: 'u32',
        access: 'read_write'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-scalars`,
        operation: OPERATION,
        variant: 'scalars',
        bindings: scalarBindings,
        invocationCount: 1,
        declarations: `const NODE_CAPACITY: u32 = ${nodeCapacity}u;
const LAST: u32 = ${endpointCount - 1}u;`,
        body: `let total = headRanks[headRanksOffset + LAST] + headFlags[headFlagsOffset + LAST];
  nodeCount[nodeCountOffset] = min(total, NODE_CAPACITY);
  ${nodeOutputs.status.requiredCount ? 'requiredCount[requiredCountOffset] = total;' : ''}
  ${props.output.status?.overflow ? 'overflow[overflowOffset] = select(0u, 1u, total > NODE_CAPACITY || splitOverflow[splitOverflowOffset] != 0u || splitCandidateOverflow[splitCandidateOverflowOffset] != 0u || snapOverflow[snapOverflowOffset] != 0u);' : ''}`
      })
    );
    return nodes;
  }
}
