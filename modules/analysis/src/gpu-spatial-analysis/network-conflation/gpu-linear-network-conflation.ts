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
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCandidateStatusPort,
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUOverflowStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  NETWORK_CONFLATION_ID,
  NETWORK_CONFLATION_PARAMETER_COUNT
} from './network-conflation-parameters';
import {getNetworkConflationNodes} from './network-conflation-nodes';
import {
  CONFLATION_RESULT_WORDS,
  CONFLATION_SCORE_WORDS,
  CONFLATION_SEGMENT_WORDS
} from './network-conflation-kernels';
import {
  CONFLATION_TOPOLOGY_COMMAND_NODE_ALLOWANCE,
  getTopologyScratchBytes
} from './network-conflation-topology-nodes';
import {TOPOLOGY_STATION_WORDS} from './network-conflation-topology-kernels';
import {
  captureConflationTopology,
  getConflationPathOutputViews,
  type GPULinearNetworkConflationPathOutput,
  type GPULinearNetworkConflationTopology
} from './network-conflation-topology-parameters';

// The two feature rows occupy 16 bits each in a sort key, reserving 0xffffffff for no pair.
const MAXIMUM_FEATURE_COUNT = 65535;
// A segment table has up to 32 MiB per side, and its padded hierarchy uses uint32 node indices.
const MAXIMUM_POSITION_COUNT = 2 ** 20;
// Bound candidate record storage and the depth of both parallel segmented prefix passes.
const MAXIMUM_CANDIDATE_CAPACITY = 2 ** 20;
// Upper bound for fixed stages, BVH/Morton sort, candidate scan and four lexicographic sorts.
const CONFLATION_COMMAND_NODE_ALLOWANCE = 2048;

const SPATIAL_CONTEXT_SUPPORT = {
  ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance'
} as const;

const GEOMETRY_FIELDS = ['positions', 'lineOffsets'] as const;
const FEATURE_OUTPUT_FIELDS = [
  'matchedSourceRows',
  'matchedLength',
  'coveredFraction',
  'matchedSourceInterval',
  'maximumDeviation',
  'validity',
  'attribute'
] as const;
const STATUS_FIELDS = [
  'complete',
  'candidateOverflow',
  'requiredCandidateCount',
  'invalidCount',
  'unresolvedCount'
] as const;
const PAIR_OUTPUT_FIELDS = [
  'targetSegmentRows',
  'sourceSegmentRows',
  'overlapLength',
  'directionAgreement',
  'maximumDeviation'
] as const;
const PAIR_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;

/** Packed planar polylines. Dense feature IDs are consecutive ranges in lineOffsets. */
export type GPULinearNetworkConflationGeometry = {
  /** Vertices in digitizing order, packed float32x2. Finite components in [-2^50, 2^50]. */
  positions: GraphDataView<'float32x2'>;
  /** Nondecreasing uint32 offsets, starting at zero and ending at positions.length. */
  lineOffsets: GraphDataView<'uint32'>;
};

/** Optional compact diagnostics for accepted segment pairs, ordered by target then source row. */
export type GPULinearNetworkConflationPairOutput = {
  /** Vertex row that starts the target segment. */
  targetSegmentRows: GraphDataView<'uint32'>;
  /** Vertex row that starts the source segment. */
  sourceSegmentRows: GraphDataView<'uint32'>;
  /** Length of the qualifying interval projected onto the source segment, in planar units. */
  overlapLength: GraphDataView<'float32'>;
  /** Signed cosine of the two digitizing directions, including in ignore-direction mode. */
  directionAgreement: GraphDataView<'float32'>;
  /** Maximum perpendicular deviation on the qualifying interval in planar units. */
  maximumDeviation: GraphDataView<'float32'>;
  /** Only rows [0, count) are defined. requiredCount is a lower bound after candidate or scoring loss. */
  status: Required<GPUCardinalityPort> & GPUOverflowStatusPort;
};

/** One caller-owned result row per target feature, plus optional compact segment diagnostics. */
export type GPULinearNetworkConflationOutput = {
  /** Winning source feature row, or 0xffffffff, including when a resolved path spans multiple edges. */
  matchedSourceRows: GraphDataView<'uint32'>;
  /** Union length of winning target intervals in planar units, or zero. */
  matchedLength: GraphDataView<'float32'>;
  /** matchedLength / target line length, clamped to [0, 1], or zero. */
  coveredFraction: GraphDataView<'float32'>;
  /** Ascending envelope of source projections in [0, 1] along the source line, or (NaN, NaN). */
  matchedSourceInterval: GraphDataView<'float32x2'>;
  /** Largest nearest projection distance on covered target intervals, or NaN if unavailable. */
  maximumDeviation: GraphDataView<'float32'>;
  /** One for a positive-length assignment. Consult status.complete before using a provisional row. */
  validity: GraphDataView<'uint32'>;
  /** Transferred value with the source format, or NaN (float32) / 0xffffffff (uint32). */
  attribute?: GraphDataView<'float32' | 'uint32'>;
  segmentPairs?: GPULinearNetworkConflationPairOutput;
  /** Required with topology. Retains source paths that can span multiple feature rows. */
  paths?: GPULinearNetworkConflationPathOutput;
  /** Validity and loss evidence for this submission. */
  status: Required<GPUCandidateStatusPort & GPUCompletenessStatusPort & GPUInvalidStatusPort> &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> & {
      /** Certifies all feature assignments, requested diagnostics and paths when one. */
      complete: GraphDataView<'uint32'>;
      /**
       * Number of invalid offsets and vertices, including starts of unsupported short segments,
       * plus one for an invalid parameter record.
       */
      invalidCount: GraphDataView<'uint32'>;
      /** Expanded-AABB pair count before clipping or angle checks, saturated at uint32 maximum. */
      requiredCandidateCount: GraphDataView<'uint32'>;
      /** Target features with an uncertified zero-buffer pair or an over-limit deviation window. */
      unresolvedCount?: GraphDataView<'uint32'>;
    };
};

/** Inputs and caller-owned outputs of {@link GPULinearNetworkConflation}. */
export type GPULinearNetworkConflationProps = {
  id?: string;
  source: GPULinearNetworkConflationGeometry;
  target: GPULinearNetworkConflationGeometry;
  /** Three packed float32 words from getGPULinearNetworkConflationParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Capacity of the bounding-box candidate prefix, 1 to 2^20 rows. */
  candidateCapacity: number;
  /** Both inputs share this planar coordinate frame. */
  spatialContext?: GPUSpatialContext;
  /** One scalar float32 numeric or uint32 categorical value per source feature. */
  sourceAttribute?: GraphDataView<'float32' | 'uint32'>;
  /** Optional junction and travel-permission refinement of ambiguous corridor assignments. */
  topology?: GPULinearNetworkConflationTopology;
  output: GPULinearNetworkConflationOutput;
};

/**
 * Matches each target polyline to the source with the greatest union coverage along that target.
 * Exact equal computed lengths favor the smallest source row. Different target features may
 * choose the same source. Clipped projection intervals exclude source endpoint caps.
 *
 * Per-frame: position, offset, attribute and parameter contents. Compile-time: view layouts,
 * counts, optional outputs, spatial context and candidate capacity. Invalid offset/vertex or
 * parameter records suppress matches and clear completeness. Corridor-only mode can retain
 * provisional assignments after candidate loss.
 *
 * Topology mode is reference tier, capped at 32 source and 16 target edges. Edge topology words
 * are per-frame. The path stride and search budget are compile-time. Only direction-consistent
 * source paths with ordered source evidence and disjoint, ordered target station envelopes
 * compete for ambiguous assignments.
 * Matched target junctions map injectively to source junctions and paths may meet only at a shared
 * mapped endpoint. A unique geometric owner keeps its legacy scalar result when that target's
 * geometric candidate set was complete, even if its topology result is unresolved or unmatched.
 * Resolved multi-edge
 * paths use the path output and publish the usual missing values in the scalar feature outputs.
 *
 * A nonzero segment with both absolute axis deltas below 2^-63 invalidates its frame.
 * This keeps the squared segment length out of the float32 underflow range.
 */
export class GPULinearNetworkConflation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPULinearNetworkConflationProps>;

  constructor(props: GPULinearNetworkConflationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'source',
      'target',
      'parameters',
      'candidateCapacity',
      'spatialContext',
      'sourceAttribute',
      'topology',
      'output'
    ]);
    const id = captured.id ?? NETWORK_CONFLATION_ID;
    validatePortMap(id, 'source', captured.source);
    validatePortMap(id, 'target', captured.target);
    validatePortMap(id, 'output', captured.output);
    const source = captureConstructionFields(captured.source, GEOMETRY_FIELDS);
    const target = captureConstructionFields(captured.target, GEOMETRY_FIELDS);
    const destinations = captureConstructionFields(captured.output, [
      ...FEATURE_OUTPUT_FIELDS,
      'segmentPairs',
      'paths',
      'status'
    ]);
    const pairDestinations = destinations.segmentPairs
      ? captureConstructionFields(destinations.segmentPairs, [...PAIR_OUTPUT_FIELDS, 'status'])
      : undefined;
    validatePortMap(id, 'output.status', destinations.status);
    if (pairDestinations)
      validatePortMap(id, 'output.segmentPairs.status', pairDestinations.status);
    const segmentPairs =
      pairDestinations &&
      Object.freeze({
        ...pairDestinations,
        status: captureWritableStatusFields(
          id,
          pairDestinations.status,
          PAIR_STATUS_FIELDS,
          'output.segmentPairs.status'
        )
      });
    const output = Object.freeze({
      ...destinations,
      segmentPairs,
      status: captureWritableStatusFields(id, destinations.status, STATUS_FIELDS)
    });

    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext`,
      captured.spatialContext,
      SPATIAL_CONTEXT_SUPPORT
    );
    validateCapacity(
      id,
      'candidateCapacity',
      captured.candidateCapacity,
      1,
      MAXIMUM_CANDIDATE_CAPACITY
    );
    for (const [name, geometry] of [
      ['source', source],
      ['target', target]
    ] as const) {
      validateSinglePackedView(geometry.positions, ['float32x2'], `${id} ${name}.positions`);
      validateSinglePackedView(geometry.lineOffsets, ['uint32'], `${id} ${name}.lineOffsets`);
      validateCapacity(
        id,
        `${name}.positions.length`,
        geometry.positions.length,
        0,
        MAXIMUM_POSITION_COUNT
      );
      validateCapacity(
        id,
        `${name}.lineOffsets.length`,
        geometry.lineOffsets.length,
        1,
        MAXIMUM_FEATURE_COUNT + 1
      );
    }
    validateColumn(
      id,
      'parameters',
      captured.parameters,
      ['float32'],
      NETWORK_CONFLATION_PARAMETER_COUNT
    );
    const targetCount = target.lineOffsets.length - 1;
    validateColumn(
      id,
      'output.matchedSourceRows',
      output.matchedSourceRows,
      ['uint32'],
      targetCount
    );
    validateColumn(id, 'output.matchedLength', output.matchedLength, ['float32'], targetCount);
    validateColumn(id, 'output.coveredFraction', output.coveredFraction, ['float32'], targetCount);
    validateColumn(
      id,
      'output.matchedSourceInterval',
      output.matchedSourceInterval,
      ['float32x2'],
      targetCount
    );
    validateColumn(
      id,
      'output.maximumDeviation',
      output.maximumDeviation,
      ['float32'],
      targetCount
    );
    validateColumn(id, 'output.validity', output.validity, ['uint32'], targetCount);

    validateRequirement(
      id,
      Boolean(captured.sourceAttribute) === Boolean(output.attribute),
      'sourceAttribute and output.attribute must both be supplied to transfer one column'
    );
    if (captured.sourceAttribute && output.attribute) {
      validateColumn(
        id,
        'sourceAttribute',
        captured.sourceAttribute,
        ['float32', 'uint32'],
        source.lineOffsets.length - 1
      );
      validateColumn(
        id,
        'output.attribute',
        output.attribute,
        [captured.sourceAttribute.format],
        targetCount
      );
    }
    if (segmentPairs) {
      const pairCapacity = segmentPairs.targetSegmentRows?.length;
      validateCapacity(
        id,
        'output.segmentPairs.targetSegmentRows.length',
        pairCapacity,
        1,
        captured.candidateCapacity
      );
      for (const field of PAIR_OUTPUT_FIELDS) {
        const format =
          field === 'sourceSegmentRows' || field === 'targetSegmentRows' ? 'uint32' : 'float32';
        validateColumn(
          id,
          `output.segmentPairs.${field}`,
          segmentPairs[field],
          [format],
          pairCapacity
        );
      }
      for (const field of PAIR_STATUS_FIELDS) {
        validateColumn(
          id,
          `output.segmentPairs.status.${field}`,
          segmentPairs.status[field],
          ['uint32'],
          1
        );
      }
    }
    for (const field of STATUS_FIELDS) {
      if (field === 'unresolvedCount' && !output.status.unresolvedCount) continue;
      validateColumn(id, `output.status.${field}`, output.status[field], ['uint32'], 1);
    }
    const refinement = captureConflationTopology(
      id,
      captured.topology,
      output.paths,
      source.lineOffsets.length - 1,
      targetCount
    );
    this.props = Object.freeze({
      ...captured,
      id,
      source,
      target,
      topology: refinement?.topology,
      output: Object.freeze({...output, paths: refinement?.paths}),
      spatialContext: this.spatialContext
    });
    const inputs = getInputViews(this.props);
    const outputs = getOutputViews(this.props.output);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateStatusDispatchBindings(
      id,
      this.props.output,
      targetCount > 0 &&
        source.lineOffsets.length > 1 &&
        source.positions.length > 1 &&
        target.positions.length > 1
    );
    this.estimatedCommandNodeCount =
      CONFLATION_COMMAND_NODE_ALLOWANCE +
      2 * Math.ceil(Math.log2(captured.candidateCapacity)) +
      (refinement ? CONFLATION_TOPOLOGY_COMMAND_NODE_ALLOWANCE : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares the indexed geometry, scoring, assignment and publication stages. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const views = {...getInputViews(props), ...getOutputViews(props.output)};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, id, views);
    const sourceVertexCount = props.source.positions.length;
    const targetVertexCount = props.target.positions.length;
    const leafCapacity = 2 ** Math.ceil(Math.log2(Math.max(1, sourceVertexCount)));
    for (const [name, bytes] of Object.entries({
      'source geometry validation': (sourceVertexCount + props.source.lineOffsets.length) * 4,
      'target geometry validation': (targetVertexCount + props.target.lineOffsets.length) * 4,
      'source segment table': sourceVertexCount * CONFLATION_SEGMENT_WORDS * 4,
      'target segment table': targetVertexCount * CONFLATION_SEGMENT_WORDS * 4,
      'source BVH bounds and children': (2 * leafCapacity - 1) * 8,
      'candidateCapacity scoring scratch': props.candidateCapacity * CONFLATION_SCORE_WORDS * 4,
      'target assignment scratch':
        (props.target.lineOffsets.length - 1) * CONFLATION_RESULT_WORDS * 4,
      ...(props.topology
        ? {
            ...getTopologyScratchBytes(props.topology),
            'topology candidate station scratch':
              props.candidateCapacity * TOPOLOGY_STATION_WORDS * 4,
            'topology target-segment truncation scratch': targetVertexCount * 4
          }
        : {})
    })) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce network size or candidateCapacity'
      );
    }
    return getNetworkConflationNodes(graph, props, id, leafCapacity);
  }
}

/** Status fields reused as inputs must be on compatible buffers in every publication pass. */
function validateStatusDispatchBindings(
  id: string,
  output: GPULinearNetworkConflationOutput,
  hasCandidateDispatches: boolean
): void {
  const {status, segmentPairs, paths} = output;
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {
      'output.status.complete': status.complete,
      'output.status.unresolvedCount': status.unresolvedCount
    },
    {
      'output.status.invalidCount': status.invalidCount,
      'output.status.candidateOverflow': status.candidateOverflow,
      'output.segmentPairs.status.overflow': segmentPairs?.status.overflow,
      'output.paths.status.complete': paths?.status.complete
    }
  );
  if (!hasCandidateDispatches) return;
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.status.candidateOverflow': status.candidateOverflow},
    {'output.status.requiredCandidateCount': status.requiredCandidateCount}
  );
  if (segmentPairs) {
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.segmentPairs.status.count': segmentPairs.status.count,
        'output.segmentPairs.status.overflow': segmentPairs.status.overflow
      },
      {'output.segmentPairs.status.requiredCount': segmentPairs.status.requiredCount}
    );
    validateWritableBuffersDisjointFromReadOnly(
      id,
      Object.fromEntries(
        PAIR_OUTPUT_FIELDS.map(field => [`output.segmentPairs.${field}`, segmentPairs[field]])
      ),
      {'output.segmentPairs.status.count': segmentPairs.status.count}
    );
  }
}

function validateColumn(
  id: string,
  name: string,
  view: GraphDataView | undefined,
  formats: readonly ('float32' | 'float32x2' | 'uint32')[],
  length: number
): void {
  validateRequirement(id, view !== undefined, `${name} must be a view with ${length} rows`);
  validateSinglePackedView(view, formats, `${id} ${name}`);
  validateViewLength(id, name, view, length);
}

function validatePortMap(id: string, name: string, ports: object): void {
  validateRequirement(
    id,
    typeof ports === 'object' && ports !== null,
    `${name} must be a port map`
  );
}

function getInputViews(props: GPULinearNetworkConflationProps) {
  return {
    'source.positions': props.source.positions,
    'source.lineOffsets': props.source.lineOffsets,
    'target.positions': props.target.positions,
    'target.lineOffsets': props.target.lineOffsets,
    'topology.sourceEdges': props.topology?.sourceEdges,
    'topology.targetEdges': props.topology?.targetEdges,
    parameters: props.parameters,
    sourceAttribute: props.sourceAttribute
  };
}

function getOutputViews(output: GPULinearNetworkConflationOutput) {
  return {
    ...Object.fromEntries([
      ...FEATURE_OUTPUT_FIELDS.map(field => [`output.${field}`, output[field]] as const),
      ...STATUS_FIELDS.map(field => [`output.status.${field}`, output.status[field]] as const),
      ...PAIR_OUTPUT_FIELDS.map(
        field => [`output.segmentPairs.${field}`, output.segmentPairs?.[field]] as const
      ),
      ...PAIR_STATUS_FIELDS.map(
        field =>
          [`output.segmentPairs.status.${field}`, output.segmentPairs?.status[field]] as const
      )
    ]),
    ...getConflationPathOutputViews(output.paths)
  };
}
