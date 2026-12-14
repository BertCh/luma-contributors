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
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateGraphChunkGroupKernelSupport} from '../../analysis-core/kernels/graph-chunk-groups';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  getNextPowerOfTwo,
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createLinePrefixNode} from '../line-segmentize/line-segmentize-kernels';
import {
  createSpatialJoinBoundsNode,
  getFeatureBVHNodes,
  getSpatialJoinProbeNodes
} from '../spatial-join/spatial-join-passes';
import {
  createSectionAlignmentCheckNode,
  createSectionCardinalityNode,
  createSectionCompletenessNode,
  createSectionGatherNode,
  createSectionPrepareAlignmentNode,
  createSectionQueryNode,
  createSectionScatterNode,
  POINT_CLOUD_SECTION_OPERATION
} from './pointcloud-section-kernels';
import {
  createSectionProjectionNode,
  SECTION_CANDIDATE_WORD_COUNT
} from './pointcloud-section-projection';
import {
  GPU_POINT_CLOUD_SECTION_MAXIMUM_CANDIDATE_CAPACITY,
  GPU_POINT_CLOUD_SECTION_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_SECTION_MAXIMUM_VERTEX_COUNT,
  GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH,
  POINT_CLOUD_SECTION_ID
} from './pointcloud-section-parameters';

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'complete'
] as const;
const OUTPUT_FIELDS = [
  'ids',
  'chainage',
  'signedOffsets',
  'elevations',
  'validity',
  'status'
] as const;
// Covers the BVH and the counted/scan/scatter probe. There is one query chunk and one page.
const CANDIDATE_SEARCH_NODE_ALLOWANCE = 4096;
// A single packed scan at 2^20 rows has at most three 256-row levels and two add-offset passes.
const SCAN_NODE_ALLOWANCE = 8;

/** One uint32 row per field, rewritten on every execution. */
export type GPUPointCloudSectionStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>
>;

/** Caller-owned columns with a common capacity. Only `[0, status.count)` is live. */
export type GPUPointCloudSectionOutput = Omit<GPUCompactOutput, 'status'> & {
  /** Zero-based rows in the input positions, in ascending row order. */
  ids: GraphDataView<'uint32'>;
  /** Distance along the alignment from its first vertex to the nearest foot. */
  chainage: GraphDataView<'float32'>;
  /** Signed distance to the foot, positive on the left. Zero if collinear with the segment. */
  signedOffsets: GraphDataView<'float32'>;
  /** Elevation copied from the source position's third component. */
  elevations: GraphDataView<'float32'>;
  /** One when the alignment coordinates and half-width are usable. */
  validity: GPUStatusScalar;
  /** Cardinality and completeness of the section. */
  status: GPUPointCloudSectionStatus;
};

/** Packed inputs and caller-owned outputs for one horizontal point-cloud section. */
export type GPUPointCloudSectionProps = {
  /** Optional graph node and resource prefix. */
  id?: string;
  /** Planar, native Euclidean distances in the position units. */
  spatialContext?: GPUSpatialContext;
  /** Point cloud in packed local XYZ rows. */
  positions: GraphDataView<'float32x3'>;
  /** Ordered XY vertices of one finite polyline. Repeated vertices are permitted. */
  alignment: GraphDataView<'float32x2'>;
  /** Optional point mask. Nonzero selects a row for consideration. */
  mask?: GraphDataView<'uint32'>;
  /** Packed float32 `[halfWidth]`, as written by getGPUPointCloudSectionParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Maximum number of point/segment bounding-box candidates in the nearest search. */
  candidateCapacity: number;
  /** Output columns and named status on distinct buffers disjoint from all inputs. */
  output: GPUPointCloudSectionOutput;
};

/**
 * Extracts an elevation profile within the inclusive horizontal distance of a finite polyline.
 * Clamped projection gives round joins and end caps. Equal nearest distances favor the earliest
 * segment. A zero-length segment has its start as foot, zero chainage increment and zero signed
 * offset. Collinear endpoint extensions can also have a zero signed offset with positive
 * distance. Elevation has no effect on the crop and keeps its original units and datum.
 *
 * The shared planar BVH supplies candidate spans. Close distances are refined using exact
 * squared-distance fractions before applying segment order, and side is classified from the
 * original coordinates. A GPU scan preserves original point-row order during compaction.
 * `requiredCount` counts accepted rows before output truncation. On candidate loss it is a lower
 * bound and some reported feet may be second-best. `complete` certifies a valid frame with no
 * candidate or output loss. Invalid alignment or half-width yields an empty result and
 * `validity = 0`. Masked points, nonfinite XYZ and XY outside ±2^40 are excluded. A nonzero
 * alignment leg must have a component step of at least 2^-63 so its squared length is normal.
 * Use a local origin and a scale where meaningful chainage increments resolve in float32.
 *
 * **Per-frame inputs** are the contents of all input views, including half-width and alignment
 * coordinates. **Compile-time inputs** are view identities and lengths, output capacity,
 * candidateCapacity, mask presence, id and spatial context. The limits are 2–4096 vertices,
 * up to 2^20 points and output rows, and 1–2^23 candidate pairs. Device storage-binding limits
 * can reduce these bounds.
 */
export class GPUPointCloudSection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly spatialContext: GPUSpatialContext;

  private readonly props: Readonly<GPUPointCloudSectionProps>;
  private readonly views: Record<string, GraphDataView | undefined>;

  constructor(sourceProps: GPUPointCloudSectionProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'spatialContext',
      'positions',
      'alignment',
      'mask',
      'parameters',
      'candidateCapacity',
      'output'
    ]);
    const {positions, alignment, mask, parameters, candidateCapacity} = props;
    const id = props.id ?? POINT_CLOUD_SECTION_ID;
    const identity = {id, contributor: POINT_CLOUD_SECTION_OPERATION};
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    validateSinglePackedView(positions, ['float32x3'], identity, 'positions');
    validateCapacity(
      id,
      'positions.length',
      positions.length,
      0,
      GPU_POINT_CLOUD_SECTION_MAXIMUM_POINT_COUNT
    );
    validateSinglePackedView(alignment, ['float32x2'], identity, 'alignment');
    validateCapacity(
      id,
      'alignment.length',
      alignment.length,
      2,
      GPU_POINT_CLOUD_SECTION_MAXIMUM_VERTEX_COUNT
    );
    if (mask !== undefined) {
      validateSinglePackedView(mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', mask, positions.length);
    }
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    validateViewLength(id, 'parameters', parameters, GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH);
    validateCapacity(
      id,
      'candidateCapacity',
      candidateCapacity,
      1,
      GPU_POINT_CLOUD_SECTION_MAXIMUM_CANDIDATE_CAPACITY
    );

    validateRequirement(
      id,
      props.output != null && typeof props.output === 'object',
      'output must contain packed destinations'
    );
    const outputFields = captureConstructionFields(props.output, OUTPUT_FIELDS);
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      'output.status must contain named one-row uint32 views'
    );
    validateStatusFields(
      id,
      outputFields.status,
      STATUS_FIELDS,
      name =>
        `output.status.${String(name)} is unsupported; allowed fields are ${STATUS_FIELDS.join(', ')}`
    );
    const status = captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS);
    const output = {...outputFields, status};
    validateCompactOutput(identity, output);
    const capacity = output.ids.length;
    validateCapacity(
      id,
      'output.ids.length',
      capacity,
      0,
      GPU_POINT_CLOUD_SECTION_MAXIMUM_POINT_COUNT
    );
    for (const name of ['chainage', 'signedOffsets', 'elevations'] as const) {
      validateSinglePackedView(output[name], ['float32'], identity, `output.${name}`);
      validateViewLength(id, `output.${name}`, output[name], capacity);
    }
    for (const name of ['requiredCount', 'candidateOverflow'] as const) {
      validateRequirement(
        id,
        status[name] != null,
        `output.status.${name} must be a one-row uint32 view`
      );
    }
    validateSinglePackedView(status.complete, ['uint32'], identity, 'output.status.complete');
    validateViewLength(id, 'output.status.complete', status.complete, 1);
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.validity', output.validity, 1);
    const inputs = {positions, alignment, mask, parameters};
    const outputs = {
      'output.ids': output.ids,
      'output.chainage': output.chainage,
      'output.signedOffsets': output.signedOffsets,
      'output.elevations': output.elevations,
      'output.validity': output.validity,
      ...Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]]))
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const priorOutputs: Record<string, GraphDataView> = {};
    for (const [name, view] of Object.entries(outputs)) {
      validateGraphOutputsDisjointFromInputs(id, {[name]: view}, priorOutputs);
      priorOutputs[name] = view;
    }
    this.props = {...props, output};
    this.views = {...inputs, ...outputs};
    this.estimatedCommandNodeCount =
      positions.length === 0
        ? 5
        : 9 + (capacity > 0 ? 2 : 0) + CANDIDATE_SEARCH_NODE_ALLOWANCE + SCAN_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares alignment validation, nearest-segment projection and stable compact output. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id} = this;
    const {positions, alignment, mask, parameters, candidateCapacity, output} = this.props;
    const pointCount = positions.length;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.views));
    const writesRows = pointCount > 0 && output.ids.length > 0;
    validateGraphChunkBindingRanges(graph, id, {
      ...this.views,
      positions: pointCount > 0 ? positions : undefined,
      mask: pointCount > 0 ? mask : undefined,
      'output.ids': writesRows ? output.ids : undefined,
      'output.chainage': writesRows ? output.chainage : undefined,
      'output.signedOffsets': writesRows ? output.signedOffsets : undefined,
      'output.elevations': writesRows ? output.elevations : undefined
    });
    const segmentCount = alignment.length - 1;
    const leafCapacity = getNextPowerOfTwo(segmentCount);
    if (pointCount > 0) {
      validateGraphChunkGroupKernelSupport(graph, id, 8);
      for (const [name, bytes, hint] of [
        [
          'candidateCapacity pair storage',
          candidateCapacity * SECTION_CANDIDATE_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT,
          'reduce candidateCapacity'
        ],
        ['positions.length XY scratch', pointCount * 8, 'reduce positions.length'],
        ['alignment.length BVH scratch', (2 * leafCapacity - 1) * 8, 'reduce alignment.length']
      ] as const) {
        validateGPUStorageBindingByteLength(graph.device, id, name, bytes, hint);
        validateMaximumCount(id, `${name} byteLength`, bytes, graph.device.limits.maxBufferSize);
      }
    }

    const prefix = `${id}-internal`;
    const invalidAlignment = createTransientView(graph, `${prefix}-invalid-alignment`, 'uint32', 1);
    const radius = createTransientView(graph, `${prefix}-radius`, 'float32', 1);
    const lineOffsets =
      pointCount > 0
        ? createTransientView(graph, `${prefix}-line-offsets`, 'uint32', 2)
        : undefined;
    const nodes: GPUCommandNode<Parameters>[] = [
      createFillNode(graph, {
        id: `${id}-clear-alignment-check`,
        operation: POINT_CLOUD_SECTION_OPERATION,
        view: invalidAlignment,
        type: 'u32',
        value: '0u'
      }),
      createSectionAlignmentCheckNode(graph, id, alignment, invalidAlignment),
      createSectionPrepareAlignmentNode(
        graph,
        id,
        alignment.length,
        parameters,
        invalidAlignment,
        radius,
        lineOffsets
      )
    ];
    if (lineOffsets) {
      const queryPositions = createTransientView(
        graph,
        `${prefix}-query-positions`,
        'float32x2',
        pointCount
      );
      const vertexMeasures = createTransientView(
        graph,
        `${prefix}-vertex-measures`,
        'float32',
        alignment.length
      );
      const profile = createTransientView(graph, `${prefix}-profile`, 'float32x2', pointCount);
      const flags = createTransientView(graph, `${prefix}-flags`, 'uint32', pointCount);
      const offsets = createTransientView(graph, `${prefix}-offsets`, 'uint32', pointCount);
      const candidateCounts = createTransientView(
        graph,
        `${prefix}-candidate-counts`,
        'uint32',
        pointCount
      );
      const candidateOffsets = createTransientView(
        graph,
        `${prefix}-candidate-offsets`,
        'uint32',
        pointCount
      );
      const candidateTotal = createTransientView(graph, `${prefix}-candidate-total`, 'uint32', 1);
      const candidates = createTransientView(
        graph,
        `${prefix}-candidates`,
        'uint32x2',
        candidateCapacity * (SECTION_CANDIDATE_WORD_COUNT / 2)
      );
      const minima = createTransientView(
        graph,
        `${prefix}-segment-minima`,
        'float32x2',
        segmentCount
      );
      const maxima = createTransientView(
        graph,
        `${prefix}-segment-maxima`,
        'float32x2',
        segmentCount
      );
      const starts = graph.createDataView(alignment.buffer, {
        format: 'float32x2',
        length: segmentCount,
        byteOffset: alignment.byteOffset
      });
      const ends = graph.createDataView(alignment.buffer, {
        format: 'float32x2',
        length: segmentCount,
        byteOffset: alignment.byteOffset + alignment.rowByteLength
      });
      const {bvh, nodes: bvhNodes} = getFeatureBVHNodes(
        graph,
        prefix,
        minima,
        maxima,
        leafCapacity
      );
      const scan = new GPUScan({id: `${prefix}-scan`, input: flags, output: offsets});
      nodes.push(
        createSectionQueryNode(graph, id, positions, mask, queryPositions),
        createLinePrefixNode(graph, {
          id: `${prefix}-vertex-measures`,
          operation: POINT_CLOUD_SECTION_OPERATION,
          positions: alignment,
          lineOffsets,
          coordinateSystem: 'planar',
          radius: 1,
          rowMeasures: vertexMeasures
        }),
        createSpatialJoinBoundsNode(graph, {
          id: `${prefix}-segment-bounds`,
          operation: POINT_CLOUD_SECTION_OPERATION,
          featureCount: segmentCount,
          source: {kind: 'segments', starts, ends},
          minima,
          maxima
        }),
        ...bvhNodes,
        ...getSpatialJoinProbeNodes(graph, {
          id: `${prefix}-probe`,
          operation: POINT_CLOUD_SECTION_OPERATION,
          points: queryPositions,
          bvh,
          featureCount: segmentCount,
          candidateCapacity,
          state: candidateTotal,
          candidatePairs: candidates,
          packedCandidates: true,
          pointRowScale: 1,
          pointRowOffset: 0,
          radius,
          page: {
            firstSlot: 0,
            length: candidateCapacity,
            initialize: true,
            counts: candidateCounts,
            offsets: candidateOffsets
          },
          candidateOverflow: output.status.candidateOverflow,
          bvhOverflow: bvh.overflow
        }),
        createSectionProjectionNode(graph, id, {
          alignment,
          vertexMeasures,
          radius,
          candidates,
          candidateCapacity,
          candidateCounts,
          candidateOffsets,
          flags,
          profile
        }),
        ...scan.getCommandNodes(graph),
        createSectionCardinalityNode(graph, id, output, {flags, offsets})
      );
      if (writesRows) {
        nodes.push(
          createSectionScatterNode(graph, id, output.ids, {flags, offsets}),
          createSectionGatherNode(graph, id, output, {positions, profile})
        );
      }
    } else {
      nodes.push(createSectionCardinalityNode(graph, id, output));
    }
    nodes.push(createSectionCompletenessNode(graph, id, radius, output));
    return nodes;
  }
}
