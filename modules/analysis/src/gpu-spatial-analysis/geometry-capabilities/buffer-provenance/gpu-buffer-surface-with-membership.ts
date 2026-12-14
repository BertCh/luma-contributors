// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUBufferSurface,
  type GPUBufferSurfaceOutput,
  type GPUBufferSurfaceProps
} from '../../polygon-buffer/gpu-buffer-surface';
import {GPUPolygonOverlay} from '../../polygon-overlay/gpu-polygon-overlay';
import {validatePolygons} from '../../polygon-overlay/overlay-input-validation';
import {planGPUPolygonOverlay} from '../../polygon-overlay/overlay-planning';
import {
  getSpatialPredicateCandidatePagePlan,
  resolveSpatialPredicateCandidateCapacity
} from '../../spatial-join/spatial-predicate-capacity-plan';
import {SPATIAL_RELATE_WORKGROUP_SIZE} from '../../spatial-join/spatial-relate-wgsl';
import type {GPUPolygonOverlayMembership} from '../gpu-polygon-overlay-with-membership';
import {
  captureBufferMembership,
  getBufferMembershipNodes,
  preflightBufferMembership
} from './buffer-source-membership';
import {GPUIndependentBufferSurface} from './gpu-independent-buffer-surface';
import {createBufferFeatureSlice, getBufferFeatureSliceNodes} from './buffer-feature-slice';
import {
  createBufferFeatureAssembly,
  createBufferFeatureOutput,
  getBufferFeatureAppendNodes,
  getBufferFeatureDissolveStatusNodes,
  getBufferFeatureFinishNodes
} from './buffer-feature-assembly';

const OPERATION = 'GPUBufferSurfaceWithMembership';

// Same 4096-node arrangement allowance as polygon overlay membership, plus buffer preparation,
// feature slicing and publication. The shared command budget bounds the number of arrangements.
const OVERLAY_COMMAND_NODE_ALLOWANCE = 4096;
const BUFFER_COMMAND_NODE_ALLOWANCE = OVERLAY_COMMAND_NODE_ALLOWANCE + 64;
// Includes up to four uint32 minimum-reduction levels and fixed assembly/publication nodes.
const PUBLICATION_COMMAND_NODE_ALLOWANCE = 16;

export type GPUBufferSurfaceWithMembershipOutput = GPUBufferSurfaceOutput & {
  /** Sorted (output polygon row, original input feature row) pairs. */
  membership: GPUPolygonOverlayMembership;
};

export type GPUBufferSurfaceWithMembershipProps = Omit<GPUBufferSurfaceProps, 'output'> & {
  /** Packed float32 distance per logical input feature. Overrides parameters[0]. */
  distances?: GraphDataView<'float32'>;
  /** Defaults to true. False retains overlapping buffers in original feature order. */
  dissolve?: boolean;
  /** Bounding-box candidate budget for the source intersection join. */
  candidateCapacity?: number;
  output: GPUBufferSurfaceWithMembershipOutput;
};

/**
 * Buffers planar line or polygon features with the ordinary joins and caps and publishes spatial
 * membership against the original source geometry. Polygon interiors must intersect in positive
 * area; line interiors must intersect along positive length. Boundary-only contact is excluded.
 * Rows index logical features and are independent of optional application identities.
 *
 * Scalar dissolved geometry uses the ordinary buffer directly. Varying distances or retaining
 * overlaps runs one arrangement per logical feature through the same buffer. The dissolved
 * route unions the resulting polygons; the undissolved route appends complete source buffers in
 * source order. A final capacity loss on the latter keeps a prefix of complete source buffers.
 * Geometry output ring and vertex capacities also bound each independent source buffer. A
 * dropped intermediate buffer clears membership completeness through geometry candidate loss.
 * Nonfinite independent distances skip their source buffer and report candidate loss.
 *
 * Both candidate and pair cutoffs preserve a prefix of whole output-polygon membership groups.
 * Its requiredCount may undercount after candidate loss; complete certifies the whole relation.
 *
 * Compile-time: view shapes, options, capacities and spatial context. Per-frame: contents of
 * geometry, parameters, distances and source ID buffers.
 */
export class GPUBufferSurfaceWithMembership implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUBufferSurfaceWithMembershipOutput;
  readonly estimatedCommandNodeCount: number;
  private readonly buffer: GPUBufferSurface;
  private readonly distances?: GraphDataView<'float32'>;
  private readonly dissolve: boolean;
  private readonly featureCount: number;
  private readonly candidateCapacity: number;
  private readonly inputViews;
  private readonly outputViews;

  constructor(inputProps: GPUBufferSurfaceWithMembershipProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'geometry',
      'parameters',
      'spatialContext',
      'joinStyle',
      'capStyle',
      'quadSegments',
      'vertexTolerance',
      'capacity',
      'output',
      'spatialSort',
      'leafCapacity',
      'distances',
      'dissolve',
      'candidateCapacity'
    ]);
    const id = captured.id ?? 'buffer-surface-with-membership';
    this.id = id;
    validateRequirement(
      id,
      captured.dissolve === undefined || typeof captured.dissolve === 'boolean',
      'dissolve must be a boolean'
    );
    this.dissolve = captured.dissolve ?? true;
    const outputFields = captureConstructionFields(captured.output, [
      'geometry',
      'status',
      'boundary',
      'featureSources',
      'membership'
    ]);
    validateRequirement(
      id,
      (outputFields.geometry as {sourceIds?: unknown}).sourceIds === undefined,
      'output.geometry.sourceIds is unsupported; use membership or featureSources'
    );
    this.buffer = new GPUBufferSurface({...captured, id, output: outputFields});
    const props = this.buffer.props;
    const geometry = props.geometry;
    const output = props.output;
    const sourceFeatureOffsets =
      geometry.kind === 'lines'
        ? (geometry.featureOffsets ?? geometry.lineOffsets)
        : geometry.featureOffsets;
    this.featureCount = sourceFeatureOffsets.length - 1;
    validateCapacity(id, 'geometry logical feature count', this.featureCount);
    for (const name of ['intersections', 'nodedSegments'] as const) {
      validateCapacity(id, `capacity.${name}`, props.capacity[name]);
    }
    this.distances = captured.distances;
    if (this.distances !== undefined) {
      validateSinglePackedView(this.distances, ['float32'], `${id} distances`);
      validateCapacity(
        id,
        'distances.length',
        this.distances.length,
        this.featureCount,
        this.featureCount
      );
    }

    validatePolygons(id, 'output.geometry', output.geometry);
    const ringCapacity = output.geometry.ringOffsets.length - 1;
    for (const name of ['featureOffsets', 'polygonOffsets'] as const) {
      validateCapacity(
        id,
        `output.geometry.${name}.length`,
        output.geometry[name].length,
        ringCapacity + 1,
        ringCapacity + 1
      );
    }
    validateSinglePackedView(
      output.boundary.endpoints,
      ['float32x4'],
      `${id} output.boundary.endpoints`
    );
    for (const name of ['operandIds', 'sourceFeatureIds'] as const) {
      const view = output.boundary[name];
      validateSinglePackedView(view, ['uint32'], `${id} output.boundary.${name}`);
      validateCapacity(
        id,
        `output.boundary.${name}.length`,
        view.length,
        output.boundary.endpoints.length,
        output.boundary.endpoints.length
      );
    }
    for (const [path, status] of [
      ['output.status', output.status],
      ['output.boundary.status', output.boundary.status]
    ] as const) {
      for (const name of ['count', 'overflow', 'candidateOverflow'] as const) {
        validateRequirement(id, Boolean(status[name]), `${path}.${name} is required`);
      }
      for (const [field, view] of Object.entries(status)) {
        if (!view) continue;
        validateSinglePackedView(view, ['uint32'], `${id} ${path}.${field}`);
        validateCapacity(id, `${path}.${field}.length`, view.length, 1, 1);
      }
    }
    validateRequirement(
      id,
      Boolean(output.boundary.status.requiredCount),
      'output.boundary.status.requiredCount is required'
    );

    const membership = captureBufferMembership(id, outputFields.membership);
    this.output = Object.freeze({...output, membership});
    this.inputViews = {
      'geometry.positions': geometry.positions,
      'geometry.featureOffsets': geometry.featureOffsets,
      'geometry.polygonOffsets': geometry.kind === 'polygons' ? geometry.polygonOffsets : undefined,
      'geometry.ringOffsets': geometry.kind === 'polygons' ? geometry.ringOffsets : undefined,
      'geometry.lineOffsets': geometry.kind === 'lines' ? geometry.lineOffsets : undefined,
      'geometry.sourceIds': geometry.sourceIds,
      parameters: props.parameters,
      distances: this.distances
    };
    const bufferViews = {
      'output.geometry.positions': output.geometry.positions,
      'output.geometry.featureOffsets': output.geometry.featureOffsets,
      'output.geometry.polygonOffsets': output.geometry.polygonOffsets,
      'output.geometry.ringOffsets': output.geometry.ringOffsets,
      'output.boundary.endpoints': output.boundary.endpoints,
      'output.boundary.operandIds': output.boundary.operandIds,
      'output.boundary.sourceFeatureIds': output.boundary.sourceFeatureIds,
      'output.boundary.sourceFeatureRows': output.boundary.sourceFeatureRows,
      ...Object.fromEntries(
        Object.entries(output.status).map(([key, view]) => [`output.status.${key}`, view])
      ),
      ...Object.fromEntries(
        Object.entries(output.boundary.status).map(([key, view]) => [
          `output.boundary.status.${key}`,
          view
        ])
      ),
      ...Object.fromEntries(
        Object.entries(output.featureSources ?? {}).map(([key, view]) => [
          `output.featureSources.${key}`,
          view
        ])
      )
    };
    const membershipViews = {
      'output.membership.leftRows': membership.leftRows,
      'output.membership.rightRows': membership.rightRows,
      ...Object.fromEntries(
        Object.entries(membership.status).map(([key, view]) => [
          `output.membership.status.${key}`,
          view
        ])
      )
    };
    this.outputViews = Object.freeze({...bufferViews, ...membershipViews});
    validateDisjointWritableViews(id, this.outputViews);
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.inputViews);
    validateGraphOutputsDisjointFromInputs(id, membershipViews, bufferViews);
    if (output.boundary.sourceFeatureRows || geometry.sourceIds) {
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {
          'output.boundary.sourceFeatureIds': output.boundary.sourceFeatureIds
        },
        {'output.boundary.status.count': output.boundary.status.count}
      );
    }
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.membership.count': membership.status.count,
        'output.membership.complete': membership.status.complete,
        'output.membership.overflow': membership.status.overflow
      },
      {
        'output.membership.candidateOverflow': membership.status.candidateOverflow,
        'output.membership.uncertainCount': membership.status.uncertainCount
      }
    );
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.membership.leftRows': membership.leftRows,
        'output.membership.rightRows': membership.rightRows
      },
      {'output.membership.count': membership.status.count}
    );

    this.candidateCapacity = resolveSpatialPredicateCandidateCapacity(
      id,
      ringCapacity,
      this.featureCount,
      captured.candidateCapacity
    );
    const membershipPlan = getSpatialPredicateCandidatePagePlan(
      (geometry.positions.buffer.graph as GPUCommandGraph).device,
      id,
      this.candidateCapacity,
      undefined,
      false,
      false,
      SPATIAL_RELATE_WORKGROUP_SIZE
    );
    const independent = Boolean(this.distances) || !this.dissolve;
    this.estimatedCommandNodeCount =
      membershipPlan.estimatedCommandNodeCount +
      PUBLICATION_COMMAND_NODE_ALLOWANCE +
      (independent
        ? this.featureCount * BUFFER_COMMAND_NODE_ALLOWANCE +
          (this.dissolve ? OVERLAY_COMMAND_NODE_ALLOWANCE : 0)
        : BUFFER_COMMAND_NODE_ALLOWANCE);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    if (independent && this.dissolve) {
      validateCapacity(
        id,
        'intermediate ring capacity',
        ringCapacity * this.featureCount,
        1,
        0x7ffffffe
      );
      validateCapacity(
        id,
        'intermediate vertex capacity',
        output.geometry.positions.length * this.featureCount,
        0,
        0x7fffffff
      );
    }
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, output} = this;
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(this.inputViews),
      ...Object.values(this.outputViews)
    ]);
    validateGraphChunkBindingRanges(graph, id, {...this.inputViews, ...this.outputViews});
    const membershipId = `${id}-membership`;
    const {geometry} = this.buffer.props;
    const spatialContext = this.buffer.spatialContext;
    preflightBufferMembership(
      graph,
      membershipId,
      geometry,
      spatialContext,
      output,
      this.candidateCapacity
    );
    // Preflight uses caller pair views. Actual intermediate pairs have one additional lookahead row.
    const lookaheadBytes = (output.membership.leftRows.length + 1) * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'membership lookahead pair bytes',
      lookaheadBytes,
      'reduce output.membership pair capacity'
    );
    validateCapacity(
      id,
      'membership lookahead pair bytes',
      lookaheadBytes,
      4,
      graph.device.limits.maxBufferSize
    );
    const nodes =
      this.distances || !this.dissolve
        ? this.getIndependentNodes(graph)
        : this.buffer.getCommandNodes(graph);
    return [
      ...nodes,
      ...getBufferMembershipNodes(
        graph,
        membershipId,
        geometry,
        spatialContext,
        output,
        this.candidateCapacity
      )
    ];
  }

  private getIndependentNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): GPUCommandNode<Parameters>[] {
    const {id, output, dissolve, featureCount} = this;
    const props = this.buffer.props;
    const ringCapacity = output.geometry.ringOffsets.length - 1;
    const vertexCapacity = output.geometry.positions.length;
    const edgeCapacity = dissolve ? props.capacity.nodedSegments : output.boundary.endpoints.length;
    for (const [name, byteLength] of [
      ['independent boundary', edgeCapacity * 16],
      ['grouped positions', (dissolve ? featureCount : 1) * vertexCapacity * 8],
      ['grouped offsets', ((dissolve ? featureCount : 1) * ringCapacity + 1) * 4]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        Math.max(4, byteLength),
        'reduce capacities or split input features'
      );
      validateCapacity(
        id,
        `${name} byteLength`,
        Math.max(4, byteLength),
        4,
        graph.device.limits.maxBufferSize
      );
    }
    const overlayPlan = {
      id,
      operation: 'dissolve' as const,
      capacity: props.capacity,
      spatialContext: this.buffer.spatialContext,
      vertexTolerance: props.vertexTolerance,
      leafCapacity: props.leafCapacity
    };
    const {geometry} = props;
    const {rowsPerVertex, capStyle, quadSegments} = this.buffer;
    const partCount =
      (geometry.kind === 'lines' ? geometry.lineOffsets : geometry.ringOffsets).length - 1;
    const capRows = capStyle === 'round' ? 2 * quadSegments - 1 : capStyle === 'square' ? 2 : 0;
    planGPUPolygonOverlay(graph.device, {
      ...overlayPlan,
      left:
        geometry.kind === 'lines'
          ? {
              vertexCount: 2 * rowsPerVertex * geometry.positions.length + 2 * capRows * partCount,
              ringCount: partCount
            }
          : {
              vertexCount: (1 + 2 * rowsPerVertex) * geometry.positions.length,
              ringCount: 3 * partCount
            },
      output: {ringCapacity, vertexCapacity, boundaryCapacity: edgeCapacity}
    });
    if (dissolve) {
      planGPUPolygonOverlay(graph.device, {
        ...overlayPlan,
        left: {vertexCount: featureCount * vertexCapacity, ringCount: featureCount * ringCapacity},
        output: {ringCapacity, vertexCapacity, boundaryCapacity: output.boundary.endpoints.length}
      });
    }
    const slice = createBufferFeatureSlice(graph, id, props.geometry);
    const intermediate = createBufferFeatureOutput(
      graph,
      `${id}-independent`,
      ringCapacity,
      vertexCapacity,
      edgeCapacity
    );
    const assembly = createBufferFeatureAssembly(graph, id, output, featureCount, dissolve);
    const nodes = [assembly.reset];
    for (let row = 0; row < featureCount; row++) {
      const prefix = `${id}-feature-${row}`;
      const buffer = new GPUIndependentBufferSurface({
        ...props,
        id: prefix,
        spatialContext: this.buffer.spatialContext,
        geometry: slice.geometry,
        parameters: slice.parameters,
        output: intermediate
      });
      nodes.push(
        ...getBufferFeatureSliceNodes(graph, prefix, row, props, this.distances, slice),
        ...buffer.getCommandNodes(graph),
        ...getBufferFeatureAppendNodes(
          graph,
          prefix,
          row,
          props,
          intermediate,
          assembly,
          slice.ranges,
          dissolve
        )
      );
    }
    nodes.push(...getBufferFeatureFinishNodes(graph, id, output, assembly, dissolve));
    if (dissolve) nodes.push(...this.getDissolveNodes(graph, assembly.grouped, assembly.state));
    return nodes;
  }

  private getDissolveNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    grouped: GPUBufferSurfaceOutput['geometry'],
    state: GraphDataView<'uint32'>
  ): GPUCommandNode<Parameters>[] {
    const {id, output} = this;
    const props = this.buffer.props;
    const {boundary} = output;
    const sourceRows = boundary.sourceFeatureRows;
    const sourceIds = props.geometry.sourceIds;
    const counts = {
      nodedSegmentRequiredCount: createTransientView(
        graph,
        `${id}-dissolve-noded-required`,
        'uint32',
        1
      ),
      ringCount:
        output.status.ringCount ??
        createTransientView(graph, `${id}-dissolve-rings-written`, 'uint32', 1),
      requiredRingCount:
        output.status.requiredRingCount ??
        createTransientView(graph, `${id}-dissolve-rings-required`, 'uint32', 1)
    };
    const overlayOutput = {
      ...output,
      status: {...output.status, ...counts},
      boundary: sourceRows ? {...boundary, sourceFeatureIds: sourceRows} : boundary
    };
    const overlay = new GPUPolygonOverlay({
      id: `${id}-dissolve`,
      left: {...grouped, sourceIds: sourceRows ? undefined : sourceIds},
      operation: 'dissolve',
      vertexTolerance: props.vertexTolerance,
      spatialContext: this.buffer.spatialContext,
      capacity: props.capacity,
      spatialSort: props.spatialSort,
      leafCapacity: props.leafCapacity,
      output: overlayOutput
    });
    const nodes = [
      ...overlay.getCommandNodes(graph),
      ...getBufferFeatureDissolveStatusNodes(
        graph,
        id,
        state,
        output,
        counts,
        props.capacity.nodedSegments
      )
    ];
    if (sourceRows) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-dissolved-identities`,
          operation: OPERATION,
          invocationCount: boundary.sourceFeatureIds.length,
          bindings: [
            getWGSLKernelBinding('rows', sourceRows),
            getWGSLKernelBinding('count', boundary.status.count),
            getWGSLKernelBinding('identities', boundary.sourceFeatureIds, 'read_write'),
            ...(sourceIds ? [getWGSLKernelBinding('sourceIds', sourceIds)] : [])
          ],
          body: `identities[identitiesOffset + index] = 0xffffffffu;
  if (index >= count[countOffset]) { return; }
  let row = rows[rowsOffset + index];
  identities[identitiesOffset + index] = ${sourceIds ? 'sourceIds[sourceIdsOffset + row]' : 'row'};`
        })
      );
    }
    return nodes;
  }
}
