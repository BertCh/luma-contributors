// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUTensorStreetNetworkOutput} from '../gpu-tensor-field-street-tracing';
import {getStreetParcelNodes} from './street-parcel-nodes';
import {
  STREET_PARCEL_COMMAND_NODE_ALLOWANCE,
  STREET_PARCEL_ID,
  STREET_PARCEL_MAXIMUM_NODE_COUNT,
  STREET_PARCEL_MAXIMUM_POSITION_COUNT,
  STREET_PARCEL_STATUS_FIELDS
} from './street-parcel-parameters';
import {
  getStreetParcelSubdivisionOutputViews,
  GPUStreetParcelSubdivision,
  validateStreetParcelSubdivisionGraph,
  type GPUStreetParcelSubdivisionOptions
} from './street-parcel-subdivision/gpu-street-parcel-subdivision';
import {getStreetParcelSubdivisionNodes} from './street-parcel-subdivision/street-parcel-subdivision-nodes';

/** All words are written on every execution. */
export type GPUStreetParcelExtractionStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    | 'count'
    | 'requiredCount'
    | 'overflow'
    | 'candidateOverflow'
    | 'invalidCount'
    | 'unresolvedCount'
    | 'complete'
  >
> & {
  /** 1 if tracing or noding reported loss. No parcels are certified on that submission. */
  inputIncomplete: GPUStatusScalar;
};

/** A parcel is one polygon, with one counterclockwise shell and zero or more clockwise holes. */
export type GPUStreetParcelExtractionOutput = {
  geometry: {
    kind: 'polygons';
    /** Ring vertices in the network's planar frame, with implicit closure. */
    positions: GraphDataView<'float32x2'>;
    /** Identity through status.count, then padded flat. */
    featureOffsets: GraphDataView<'uint32'>;
    /** Polygon to ring offsets, padded flat past status.count. */
    polygonOffsets: GraphDataView<'uint32'>;
    /** Ring to vertex offsets, padded flat past the last written ring. */
    ringOffsets: GraphDataView<'uint32'>;
  };
  /** Noded edge row of the first boundary segment of each parcel's shell. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /**
   * One word per written vertex, for the segment from that vertex to the next cyclic
   * vertex in its ring. The word is 2 * noded edge row + (1 when traversed in reverse).
   * Multiple consecutive segments may reference the same street polyline.
   */
  boundaryHalfEdges: GraphDataView<'uint32'>;
  /**
   * count and requiredCount count whole parcels. overflow reports final parcel, ring or vertex
   * capacity loss. candidateOverflow echoes the source's candidate flag. invalidCount counts
   * malformed live positions, malformed piece rows or an invalid count header. unresolvedCount
   * counts unresolved boundary segments or uncertified walks. complete certifies the full result.
   */
  status: GPUStreetParcelExtractionStatus;
};

export type GPUStreetParcelExtractionProps = {
  id?: string;
  /** The network port at GPUTensorFieldStreetTracing.props.output.network. */
  network: Omit<GPUTensorStreetNetworkOutput, 'pieces'> & {
    pieces: Omit<GPUTensorStreetNetworkOutput['pieces'], 'status'> & {
      status: GPUTensorStreetNetworkOutput['pieces']['status'] & {
        /** A supplied certificate must equal 1 for parcel publication. */
        complete?: GPUStatusScalar;
      };
    };
  };
  /** The same native or local planar coordinate context used by tracing. */
  spatialContext?: GPUSpatialContext;
  output: GPUStreetParcelExtractionOutput;
  /** Optional single-line cut stage with separate caller-owned child geometry and status. */
  subdivision?: GPUStreetParcelSubdivisionOptions;
};

/**
 * Reference-tier extraction of bounded planar faces of a noded street network. Internal vertices of each edge
 * polyline are retained. In parcel copies, the endpoints are the noded representative positions.
 * The resulting embedding must be planar after this endpoint substitution: crossings and
 * partial overlaps must already be split. Exact coincident segments share the lowest source
 * row. Bridges and dead ends are omitted. Nested components supply holes to enclosing parcels.
 * The serial leaf queue and per-face split are bounded by 4,096 stored polyline vertices.
 * Each nonzero coordinate magnitude must be in [2^-40, float32(10^12)].
 *
 * Per-frame: live counts, loss flags, edge endpoints, node positions, polyline geometry and
 * the optional subdivision line.
 * Compile-time: planar context, view shapes and presence of optional network status views or subdivision.
 * A diagnosed malformed or incomplete network or unresolved face walk publishes no parcels.
 */
export class GPUStreetParcelExtraction implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUStreetParcelExtractionProps>;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly boundViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly subdivision?: GPUStreetParcelSubdivision;

  constructor(input: GPUStreetParcelExtractionProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'network',
      'spatialContext',
      'output',
      'subdivision'
    ]);
    const id = captured.id ?? STREET_PARCEL_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      captured.spatialContext && snapshotConstructionSpatialContext(captured.spatialContext),
      GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT
    );

    validateRequirement(id, Boolean(captured.network), 'network is required');
    validateRequirement(id, Boolean(captured.output), 'output is required');
    const network = captureNetwork(id, captured.network);
    const outputs = captureConstructionFields(captured.output, [
      'geometry',
      'sourceFeatureRows',
      'boundaryHalfEdges',
      'status'
    ]);
    validateRequirement(id, Boolean(outputs.geometry), 'output.geometry is required');
    validateRequirement(id, Boolean(outputs.status), 'output.status is required');
    const geometry = captureConstructionFields(outputs.geometry, [
      'kind',
      'positions',
      'featureOffsets',
      'polygonOffsets',
      'ringOffsets'
    ]);
    const status = captureWritableStatusFields(id, outputs.status, STREET_PARCEL_STATUS_FIELDS);
    const output = Object.freeze({...outputs, geometry, status});
    validateRequirement(id, geometry.kind === 'polygons', 'output.geometry.kind must be polygons');
    validateRequirement(
      id,
      network.pieces.geometry.kind === 'lines',
      'network.pieces.geometry.kind must be lines'
    );

    const readViews = {
      'network.pieces.geometry.positions': network.pieces.geometry.positions,
      'network.pieces.geometry.lineOffsets': network.pieces.geometry.lineOffsets,
      'network.nodes.positions': network.nodes.positions,
      'network.edges.fromNodes': network.edges.fromNodes,
      'network.edges.toNodes': network.edges.toNodes
    };
    const writeViews = {
      'output.geometry.positions': geometry.positions,
      'output.geometry.featureOffsets': geometry.featureOffsets,
      'output.geometry.polygonOffsets': geometry.polygonOffsets,
      'output.geometry.ringOffsets': geometry.ringOffsets,
      'output.sourceFeatureRows': output.sourceFeatureRows,
      'output.boundaryHalfEdges': output.boundaryHalfEdges
    };
    for (const [name, view] of Object.entries({...readViews, ...writeViews})) {
      const format = name.endsWith('.positions') ? 'float32x2' : 'uint32';
      validateSinglePackedView(view, [format], {id, contributor: STREET_PARCEL_ID}, name);
    }
    const statusInputs = {
      'network.pieces.status.count': network.pieces.status.count,
      'network.pieces.status.overflow': network.pieces.status.overflow,
      'network.pieces.status.candidateOverflow': network.pieces.status.candidateOverflow,
      'network.nodes.status.count': network.nodes.status.count,
      'network.status.overflow': network.status.overflow,
      'network.status.uncertainCount': network.status.uncertainCount
    };
    const optionalStatusInputs = {
      'network.pieces.status.complete': network.pieces.status.complete,
      'network.pieces.status.requiredCount': network.pieces.status.requiredCount,
      'network.pieces.status.vertexCount': network.pieces.status.vertexCount,
      'network.pieces.status.requiredVertexCount': network.pieces.status.requiredVertexCount,
      'network.nodes.status.requiredCount': network.nodes.status.requiredCount
    };
    const statusOutputs = Object.fromEntries(
      STREET_PARCEL_STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]])
    );
    for (const [name, word] of [
      ...Object.entries({...statusInputs, ...statusOutputs}),
      ...Object.entries(optionalStatusInputs).filter(([, word]) => word !== undefined)
    ]) {
      validateSinglePackedView(word!, ['uint32'], {id, contributor: STREET_PARCEL_ID}, name);
      validateViewLength(id, name, word!, 1);
    }
    const positionCapacity = network.pieces.geometry.positions.length;
    const edgeCapacity = network.edges.fromNodes.length;
    const halfEdgeCapacity = 2 * positionCapacity;
    const parcelCapacity = output.sourceFeatureRows.length;
    validateCapacity(
      id,
      'network.pieces.geometry.positions length',
      positionCapacity,
      1,
      STREET_PARCEL_MAXIMUM_POSITION_COUNT
    );
    validateCapacity(
      id,
      'network.edges.fromNodes length',
      edgeCapacity,
      1,
      STREET_PARCEL_MAXIMUM_POSITION_COUNT
    );
    validateViewLength(id, 'network.edges.toNodes', network.edges.toNodes, edgeCapacity);
    validateViewLength(
      id,
      'network.pieces.geometry.lineOffsets',
      network.pieces.geometry.lineOffsets,
      edgeCapacity + 1
    );
    validateCapacity(
      id,
      'network.nodes.positions length',
      network.nodes.positions.length,
      1,
      STREET_PARCEL_MAXIMUM_NODE_COUNT
    );
    validateCapacity(id, 'output.sourceFeatureRows length', parcelCapacity, 1, halfEdgeCapacity);
    validateViewLength(
      id,
      'output.geometry.featureOffsets',
      geometry.featureOffsets,
      parcelCapacity + 1
    );
    validateViewLength(
      id,
      'output.geometry.polygonOffsets',
      geometry.polygonOffsets,
      parcelCapacity + 1
    );
    validateCapacity(
      id,
      'output.geometry.ringOffsets length',
      geometry.ringOffsets.length,
      2,
      halfEdgeCapacity + 1
    );
    validateCapacity(
      id,
      'output.geometry.positions length',
      geometry.positions.length,
      1,
      halfEdgeCapacity
    );
    validateViewLength(
      id,
      'output.boundaryHalfEdges',
      output.boundaryHalfEdges,
      geometry.positions.length
    );

    const boundInputs = {...readViews, ...statusInputs, ...optionalStatusInputs};
    const protectedInputs = {
      ...boundInputs,
      'network.pieces.geometry.featureOffsets': network.pieces.geometry.featureOffsets,
      'network.pieces.sourceFeatureRows': network.pieces.sourceFeatureRows,
      'network.pieces.sourceFeatureIds': network.pieces.sourceFeatureIds,
      'network.pieces.sourcePartRows': network.pieces.sourcePartRows,
      'network.pieces.vertexSourceEdges': network.pieces.vertexSourceEdges,
      'network.edges.lengths': network.edges.lengths,
      'network.topology.offsets': network.topology.offsets,
      'network.topology.neighbors': network.topology.neighbors,
      'network.topology.weights': network.topology.weights,
      'network.topology.edgeIds': network.topology.edgeIds
    };
    const destinations = {...writeViews, ...statusOutputs};
    validateGraphOutputsDisjointFromInputs(id, destinations, protectedInputs);
    validateDisjointWritableViews(id, destinations);
    this.views = {...protectedInputs, ...destinations};
    this.boundViews = {...boundInputs, ...destinations};
    let subdivision: GPUStreetParcelSubdivisionOptions | undefined;
    if (captured.subdivision !== undefined) {
      validateRequirement(
        id,
        Boolean(captured.subdivision),
        'subdivision must be a parameter and output port'
      );
      const options = captureConstructionFields(captured.subdivision, ['parameters', 'output']);
      const subdivisionId = `${id}-subdivision`;
      this.subdivision = new GPUStreetParcelSubdivision({
        id: subdivisionId,
        blocks: output,
        spatialContext: this.spatialContext,
        ...options
      });
      subdivision = captureConstructionFields(this.subdivision.props, ['parameters', 'output']);
      validateGraphOutputsDisjointFromInputs(
        subdivisionId,
        getStreetParcelSubdivisionOutputViews(subdivision.output),
        protectedInputs
      );
      validateGraphOutputsDisjointFromInputs(subdivisionId, destinations, {
        'subdivision.parameters': subdivision.parameters
      });
    }
    this.estimatedCommandNodeCount =
      STREET_PARCEL_COMMAND_NODE_ALLOWANCE + (this.subdivision?.estimatedCommandNodeCount ?? 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = Object.freeze({
      ...captured,
      network,
      spatialContext: this.spatialContext,
      output,
      ...(subdivision ? {subdivision} : {})
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(graph, this.id, this.boundViews);
    const subdivision = this.subdivision;
    // The extraction builder checks its own scratch limit before registering its first view.
    if (subdivision) {
      validateStreetParcelSubdivisionGraph(graph, subdivision.id, subdivision.props);
    }
    const nodes = getStreetParcelNodes(graph, this.id, this.props);
    return subdivision
      ? [...nodes, ...getStreetParcelSubdivisionNodes(graph, subdivision.id, subdivision.props)]
      : nodes;
  }
}

function captureNetwork(
  id: string,
  input: GPUStreetParcelExtractionProps['network']
): GPUStreetParcelExtractionProps['network'] {
  const network = captureConstructionFields(input, [
    'pieces',
    'nodes',
    'edges',
    'topology',
    'status'
  ]);
  for (const [name, port] of [
    ['pieces', network.pieces],
    ['nodes', network.nodes],
    ['edges', network.edges],
    ['topology', network.topology],
    ['status', network.status]
  ] as const) {
    validateRequirement(id, Boolean(port), `network.${name} is required`);
  }
  const pieces = captureConstructionFields(network.pieces, [
    'geometry',
    'sourceFeatureRows',
    'sourceFeatureIds',
    'sourcePartRows',
    'vertexSourceEdges',
    'status'
  ]);
  const nodes = captureConstructionFields(network.nodes, ['positions', 'status']);
  validateRequirement(id, Boolean(pieces.geometry), 'network.pieces.geometry is required');
  validateRequirement(id, Boolean(pieces.status), 'network.pieces.status is required');
  validateRequirement(id, Boolean(nodes.status), 'network.nodes.status is required');
  return Object.freeze({
    pieces: Object.freeze({
      ...pieces,
      geometry: captureConstructionFields(pieces.geometry, [
        'kind',
        'positions',
        'lineOffsets',
        'featureOffsets'
      ]),
      status: captureConstructionFields(pieces.status, [
        'count',
        'requiredCount',
        'overflow',
        'candidateOverflow',
        'vertexCount',
        'requiredVertexCount',
        'complete'
      ])
    }),
    nodes: Object.freeze({
      ...nodes,
      status: captureConstructionFields(nodes.status, ['count', 'requiredCount'])
    }),
    edges: captureConstructionFields(network.edges, ['fromNodes', 'toNodes', 'lengths']),
    topology: captureConstructionFields(network.topology, [
      'offsets',
      'neighbors',
      'weights',
      'edgeIds'
    ]),
    status: captureConstructionFields(network.status, ['overflow', 'uncertainCount'])
  });
}
