// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompactPairPort} from '../../analysis-core/contracts/ports';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUGeneratedGeometryStatusPort
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUPolygonOverlayCapacity, GPUPolygonOverlayOutput} from '../polygon-overlay/index';
import {
  GPUSpatialPredicateJoin,
  preflightGPUSpatialPredicateJoin
} from '../spatial-join/gpu-spatial-predicate-join';
import {getMapBufferClosingNodes, preflightMapBufferClosing} from './map-buffer-closing-nodes';
import {GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH} from './map-buffer-closing-parameters';

const OPERATION = 'GPUMapBufferClosing';
const GEOMETRY_FIELDS = ['positions', 'featureOffsets', 'polygonOffsets', 'ringOffsets'] as const;
const GEOMETRY_STATUS_FIELDS = [
  'count',
  'ringCount',
  'requiredRingCount',
  'overflow',
  'candidateOverflow',
  'unresolvedCount',
  'approximation',
  'complete'
] as const;
const MEMBERSHIP_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'unresolvedCount',
  'complete'
] as const;

// Bound both arrangements and the product of result capacity and source feature count.
const MAXIMUM_SOURCE_FEATURES = 32;
const MAXIMUM_POLYGON_RINGS = 64;
const MAXIMUM_POLYGON_VERTICES = 1024;
const MAXIMUM_NODED_SEGMENTS = 16384;
const MAXIMUM_INTERSECTIONS = 16384;
const MAXIMUM_QUAD_SEGMENTS = 8;
// Match the overlay's accepted normal f32 snap-grid range.
const MINIMUM_VERTEX_TOLERANCE = 2 ** -126;
const MAXIMUM_VERTEX_TOLERANCE = 2 ** 127;
// Per buffer, covers the overlay's sort/scan/BVH/ring-assembly allowance (4096)
// plus the offset passes, orientation and input compaction.
const BUFFER_COMMAND_NODE_ALLOWANCE = 4352;
const CLOSING_COMMAND_NODE_COUNT = 5;

type ClosingGeometry = GPUPolygonOverlayOutput['geometry'];

export type GPUMapBufferClosingCapacity = {
  /** Overlay capacities for the positive buffer and its dissolve. */
  expansion: GPUPolygonOverlayCapacity & {vertices: number; rings: number};
  /** Overlay capacities for the negative buffer. Its vertex and ring capacities come from the output. */
  contraction: GPUPolygonOverlayCapacity;
};

export type GPUMapBufferClosingMembership = Omit<GPUCompactPairPort, 'status'> & {
  /**
   * Counts refer to pairs. Candidate loss includes an uncertified geometry input.
   * unresolvedCount counts uncertified pair predicates and, when pair storage and candidates
   * are complete, closed polygons with no matching original feature.
   * complete certifies an exhaustive overlap relation with at least one source for every polygon.
   */
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof MEMBERSHIP_STATUS_FIELDS)[number]>>;
};

export type GPUMapBufferClosingOutput = {
  /** Each feature contains one shell and any holes. All three offset tables share one ring capacity. */
  geometry: ClosingGeometry;
  /** Sorted pairs: leftRows are closed feature rows, rightRows are original input feature rows. */
  membership: GPUMapBufferClosingMembership;
  /**
   * count counts written features; on capacity loss these may be provisional.
   * requiredRingCount sizes the final ring assembly; expansion or noding loss can make it a lower bound.
   * overflow reports final geometry storage loss. candidateOverflow includes expansion and noding loss.
   * unresolvedCount is 1 for an invalid runtime radius and 0 otherwise. approximation is always 1.
   * complete certifies the geometry at this precision. Check membership.status.complete for the pairs.
   */
  status: Required<Pick<GPUGeneratedGeometryStatusPort, (typeof GEOMETRY_STATUS_FIELDS)[number]>>;
};

export type GPUMapBufferClosingProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  /**
   * Simple finite planar polygon rings, shell first. Feature and polygon terminals cover the
   * full polygon and ring tables respectively.
   */
  geometry: ClosingGeometry;
  /** One f32 radius from getGPUMapBufferClosingParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Segments per quarter-circle in both round buffers. Default 8. */
  quadSegments?: number;
  /** Lower bound for the snap-grid step of each overlay. */
  vertexTolerance: number;
  capacity: GPUMapBufferClosingCapacity;
  /** The caller owns all output views. Each uses a separate physical buffer. */
  output: GPUMapBufferClosingOutput;
};

/**
 * Bounded planar polygon closing: expand by a round radius, dissolve overlaps, then contract
 * the union by the same radius. Distances are in native linear position units.
 * Both stages check shrinking convex rings for empty inward offsets before winding assembly.
 *
 * Membership is a positive-area join of each contracted polygon against original source
 * footprints. This preserves contained and coincident sources and distinguishes descendants
 * when contraction splits an expanded component. A new polygon detached from all original
 * footprints has unresolved lineage, which clears membership.status.complete. Snap rounding can
 * change membership near a boundary. Inputs must be valid polygons, including their offset layout.
 *
 * Compile-time: spatial context, capacities, quadSegments, vertexTolerance and view layouts.
 * Per-frame: geometry and parameter buffer contents. Work is a fixed pipeline with no outer
 * iteration. Expansion loss empties the operand for contraction; any geometry loss withholds
 * dependent membership. This route is independent of GPUMapGeneralization's convex aggregation.
 */
export class GPUMapBufferClosing implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Required<Omit<GPUMapBufferClosingProps, 'spatialContext' | 'id'>>;
  private readonly views: Readonly<Record<string, GraphDataView>>;
  private readonly membershipJoin: GPUSpatialPredicateJoin;

  constructor(input: GPUMapBufferClosingProps) {
    const fields = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'geometry',
      'parameters',
      'quadSegments',
      'vertexTolerance',
      'capacity',
      'output'
    ]);
    const id = fields.id ?? 'map-buffer-closing';
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, fields.spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });
    const identity = {id, contributor: OPERATION};
    const quadSegments = fields.quadSegments ?? MAXIMUM_QUAD_SEGMENTS;
    validateCapacity(id, 'quadSegments', quadSegments, 1, MAXIMUM_QUAD_SEGMENTS);
    validateFiniteNumber(
      id,
      'vertexTolerance',
      fields.vertexTolerance,
      MINIMUM_VERTEX_TOLERANCE,
      MAXIMUM_VERTEX_TOLERANCE
    );
    const parameters = fields.parameters;
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    validateViewLength(id, 'parameters', parameters, GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH);

    const geometry = captureGeometry(id, 'geometry', fields.geometry, MAXIMUM_SOURCE_FEATURES, 3);
    const sourceFeatureCount = geometry.featureOffsets.length - 1;
    validateRequirement(
      id,
      Boolean(fields.capacity),
      'capacity must supply expansion and contraction'
    );
    const capacities = captureConstructionFields(fields.capacity, ['expansion', 'contraction']);
    validateRequirement(
      id,
      Boolean(capacities.expansion),
      'capacity.expansion must supply overlay, vertex and ring capacities'
    );
    validateRequirement(
      id,
      Boolean(capacities.contraction),
      'capacity.contraction must supply overlay capacities'
    );
    const expansion = captureConstructionFields(capacities.expansion, [
      'intersections',
      'nodedSegments',
      'vertices',
      'rings'
    ]);
    const contraction = captureConstructionFields(capacities.contraction, [
      'intersections',
      'nodedSegments'
    ]);
    for (const [stage, capacity] of [
      ['expansion', expansion],
      ['contraction', contraction]
    ] as const) {
      validateCapacity(
        id,
        `capacity.${stage}.intersections`,
        capacity.intersections,
        1,
        MAXIMUM_INTERSECTIONS
      );
      validateCapacity(
        id,
        `capacity.${stage}.nodedSegments`,
        capacity.nodedSegments,
        1,
        MAXIMUM_NODED_SEGMENTS
      );
    }
    validateCapacity(
      id,
      'capacity.expansion.vertices',
      expansion.vertices,
      1,
      MAXIMUM_POLYGON_VERTICES
    );
    validateCapacity(id, 'capacity.expansion.rings', expansion.rings, 1, MAXIMUM_POLYGON_RINGS);

    validateRequirement(
      id,
      Boolean(fields.output),
      'output must supply geometry, membership and status'
    );
    const output = captureConstructionFields(fields.output, ['geometry', 'membership', 'status']);
    const closed = captureGeometry(
      id,
      'output.geometry',
      output.geometry,
      MAXIMUM_POLYGON_RINGS,
      1
    );
    const ringCapacity = closed.ringOffsets.length - 1;
    for (const field of ['featureOffsets', 'polygonOffsets'] as const) {
      validateViewLength(id, `output.geometry.${field}`, closed[field], ringCapacity + 1);
    }
    validateRequirement(
      id,
      Boolean(output.membership),
      'output.membership must supply two pair views and status'
    );
    const pairs = captureConstructionFields(output.membership, ['leftRows', 'rightRows', 'status']);
    const pairCapacity = ringCapacity * sourceFeatureCount;
    validateSinglePackedView(pairs.leftRows, ['uint32'], identity, 'output.membership.leftRows');
    validateSinglePackedView(pairs.rightRows, ['uint32'], identity, 'output.membership.rightRows');
    validateCapacity(
      id,
      'output.membership.leftRows.length',
      pairs.leftRows.length,
      1,
      pairCapacity
    );
    validateViewLength(id, 'output.membership.rightRows', pairs.rightRows, pairs.leftRows.length);
    validateRequirement(
      id,
      Boolean(output.status),
      'output.status must supply the supported one-row uint32 views'
    );
    validateRequirement(
      id,
      Boolean(pairs.status),
      'output.membership.status must supply the supported one-row uint32 views'
    );
    const status = captureWritableStatusFields(id, output.status, GEOMETRY_STATUS_FIELDS);
    const membershipStatus = captureWritableStatusFields(
      id,
      pairs.status,
      MEMBERSHIP_STATUS_FIELDS,
      'output.membership.status'
    );
    const outputViews: Record<string, GraphDataView> = {
      ...getGeometryViews('output.geometry', closed),
      'output.membership.leftRows': pairs.leftRows,
      'output.membership.rightRows': pairs.rightRows
    };
    const validateStatusViews = <Field extends string>(
      path: string,
      names: readonly Field[],
      scalars: Readonly<Record<Field, GraphDataView<'uint32'>>>
    ) => {
      for (const field of names) {
        const name = `${path}.${field}`;
        const view = scalars[field];
        validateSinglePackedView(view, ['uint32'], identity, name);
        validateViewLength(id, name, view, 1);
        outputViews[name] = view;
      }
    };
    validateStatusViews('output.status', GEOMETRY_STATUS_FIELDS, status);
    validateStatusViews('output.membership.status', MEMBERSHIP_STATUS_FIELDS, membershipStatus);
    const inputViews = {...getGeometryViews('geometry', geometry), parameters};
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    const usedBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(outputViews)) {
      const buffer = getGraphViewBufferIdentity(view);
      const previous = usedBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a separate buffer from ${previous}`
      );
      usedBuffers.set(buffer, name);
    }
    this.views = Object.freeze({...inputViews, ...outputViews});
    this.props = {
      geometry,
      parameters,
      quadSegments,
      vertexTolerance: fields.vertexTolerance,
      capacity: {expansion, contraction},
      output: {geometry: closed, membership: {...pairs, status: membershipStatus}, status}
    };

    // Original feature rows remain resident across both buffers. Using a boundary representative
    // would lose enclosed inputs, and copying an expanded polygon's owners would mislabel splits.
    this.membershipJoin = new GPUSpatialPredicateJoin({
      id: `${id}-membership`,
      spatialContext: this.spatialContext,
      left: closed,
      leftFeatureCount: status.count,
      leftStatus: {complete: status.complete},
      right: geometry,
      predicate: 'relate',
      pattern: '2********',
      candidateCapacity: pairCapacity,
      output: {
        pairs: {
          leftRows: pairs.leftRows,
          rightRows: pairs.rightRows,
          status: {
            count: membershipStatus.count,
            requiredCount: membershipStatus.requiredCount,
            overflow: membershipStatus.overflow,
            candidateOverflow: membershipStatus.candidateOverflow
          }
        },
        status: {uncertainCount: membershipStatus.unresolvedCount}
      }
    });
    this.estimatedCommandNodeCount =
      2 * BUFFER_COMMAND_NODE_ALLOWANCE +
      this.membershipJoin.estimatedCommandNodeCount +
      CLOSING_COMMAND_NODE_COUNT;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    preflightMapBufferClosing(graph, this.id, this.spatialContext, this.props);
    preflightGPUSpatialPredicateJoin(this.membershipJoin, graph);
    return getMapBufferClosingNodes(
      graph,
      this.id,
      this.spatialContext,
      this.props,
      this.membershipJoin
    );
  }
}

function captureGeometry(
  id: string,
  path: string,
  input: ClosingGeometry,
  maximumFeatures: number,
  minimumVertices: number
): ClosingGeometry {
  validateRequirement(id, Boolean(input), `${path} must be a packed polygon port`);
  const geometry = captureConstructionFields(input, ['kind', ...GEOMETRY_FIELDS]);
  validateRequirement(id, geometry.kind === 'polygons', `${path}.kind must be polygons`);
  for (const name of GEOMETRY_FIELDS) {
    const view = geometry[name];
    const isPositions = name === 'positions';
    validateSinglePackedView(
      view,
      [isPositions ? 'float32x2' : 'uint32'],
      {id, contributor: OPERATION},
      `${path}.${name}`
    );
    validateCapacity(
      id,
      `${path}.${name}.length`,
      view.length,
      isPositions ? minimumVertices : 2,
      isPositions
        ? MAXIMUM_POLYGON_VERTICES
        : (name === 'featureOffsets' ? maximumFeatures : MAXIMUM_POLYGON_RINGS) + 1
    );
  }
  return geometry;
}

function getGeometryViews(path: string, geometry: ClosingGeometry): Record<string, GraphDataView> {
  return Object.fromEntries(GEOMETRY_FIELDS.map(name => [`${path}.${name}`, geometry[name]]));
}
