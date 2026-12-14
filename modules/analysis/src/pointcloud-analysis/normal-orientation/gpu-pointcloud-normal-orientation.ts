// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUFixedStrideNeighbors,
  GPUNeighborhoodQueryOrder
} from '../../analysis-core/contracts/neighborhoods';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY} from '../operations/pointcloud-limits';
import {getPointCloudNormalOrientationNodes} from './normal-orientation-nodes';
import {
  getNormalOrientationDepth,
  getNormalOrientationIndexedCapacity,
  getNormalOrientationIndexNodeAllowance,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_AUTOMATIC_POINT_COUNT,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_CANDIDATE_CAPACITY,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_POINT_COUNT,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_SLOT_COUNT,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_SLOT_COUNT,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_PARAMETER_LENGTH,
  NORMAL_ORIENTATION_STATUS_FIELDS
} from './normal-orientation-parameters';

export type GPUPointCloudNormalOrientationStatus = {
  /** One if the selected graph's forest converged and no input loss was reported. */
  complete: GraphDataView<'uint32'>;
  /** One if no known eligible edge crosses components and no indexed window was truncated. */
  converged: GraphDataView<'uint32'>;
  /** Number of Borůvka rounds that merged at least one pair of components. */
  iterationCount: GraphDataView<'uint32'>;
  /** One if a known cross-component edge remains after the merge-round budget. */
  iterationLimitReached: GraphDataView<'uint32'>;
  /** One for an unexamined radius window or truncation reported by a supplied list or status. */
  candidateOverflow: GraphDataView<'uint32'>;
  /** One for invalid live edge endpoints, unusable automatic coordinates or radius, nonfinite
   * live normals, or reported incomplete support or failed eigensolves. */
  inputIncomplete: GraphDataView<'uint32'>;
};

export type GPUPointCloudNormalOrientationOutput = {
  /** Original vectors with a possible sign flip, or zeros for invalid rows. */
  normals: GraphDataView<'float32x3'>;
  /** One for each usable normal, including usable rows in a budget-limited forest. */
  validity: GraphDataView<'uint32'>;
  /** Smallest point row in the current tree, or 0xffffffff for invalid rows. */
  componentRows: GraphDataView<'uint32'>;
  /** Caller-owned single-row diagnostics. */
  status: GPUPointCloudNormalOrientationStatus;
};

type NormalOrientationCommonProps = {
  /** Prefix for graph node IDs. Defaults to 'gpu-pointcloud-normal-orientation'. */
  id?: string;
  /** Fitted axes in source point row order. Used in a common Cartesian basis. */
  normals: GraphDataView<'float32x3'>;
  /** Optional per-row status from GPUPointCloudFeatures. */
  featureStatus?: GraphDataView<'uint32'>;
  /** Merge-round budget in [0, 30]. Defaults to the number of rounds sufficient for the shape. */
  maximumIterations?: number;
  /** Each result column has the same length as normals. */
  output: GPUPointCloudNormalOrientationOutput;
};

type SuppliedNormalOrientationSupport = {
  /** The outgoing lists of the kNN graph in source point row order. One listed direction suffices. */
  neighbors: Pick<GPUFixedStrideNeighbors, 'indices' | 'counts' | 'capacity' | 'status'> & {
    /** Must be identity when supplied. */
    queryOrder?: GPUNeighborhoodQueryOrder;
  };
  /**
   * Optional Euclidean MST of the tangent-plane centers. Packed uint32x2 source-row endpoints,
   * with max(0, pointCount - 1) rows. The caller supplies the tree. Its edges join the kNN graph
   * as undirected candidates for the angular minimum spanning forest.
   */
  euclideanTreeEdges?: GraphDataView<'uint32x2'>;
};

type AutomaticNormalOrientationSupport = {
  /** Cartesian tangent-plane centers in normal row order. Up to 1,024 rows exhaustively or
   * 32,768 with candidateCapacity. Each coordinate must be finite with magnitude at most 2^61. */
  positions: GraphDataView<'float32x3'>;
  /** Enables the sorted radius index. Refine up to this many later rows per sorted point, 1–1024.
   * The effective capacity is clamped to max(1, pointCount - 1). The product of point count and
   * effective capacity must be at most 2^24. An unexamined radius window sets candidateOverflow. */
  candidateCapacity?: number;
  /** Nonzero keeps the row. Masked positions, normals and feature flags are ignored. */
  mask?: GraphDataView<'uint32'>;
  /** One float32 radius from getGPUPointCloudNormalOrientationParameterValues. Default +Infinity. */
  parameters?: GraphDataView<'float32'>;
  /** Local Cartesian 3D metadata, declared using the planar/native context. */
  spatialContext?: GPUSpatialContext;
};

/** Orient normals on caller-supplied adjacency using angular edge costs. */
export type GPUPointCloudNormalOrientationProps = NormalOrientationCommonProps &
  SuppliedNormalOrientationSupport & {candidateCapacity?: never};

/** Orient normals on a Euclidean forest built from the supplied centers. */
export type GPUPointCloudAutomaticNormalOrientationProps = NormalOrientationCommonProps &
  AutomaticNormalOrientationSupport & {neighbors?: never; euclideanTreeEdges?: never};

type NormalOrientationProps =
  | GPUPointCloudNormalOrientationProps
  | GPUPointCloudAutomaticNormalOrientationProps;
type NormalOrientationConstructionProps = NormalOrientationCommonProps &
  Partial<SuppliedNormalOrientationSupport & AutomaticNormalOrientationSupport>;
// Keep the instance props typed to the selected route without retaining extra caller fields.
type CapturedNormalOrientationProps<Props extends NormalOrientationProps> =
  Props extends GPUPointCloudNormalOrientationProps
    ? Readonly<GPUPointCloudNormalOrientationProps>
    : Readonly<GPUPointCloudAutomaticNormalOrientationProps>;

const CONSTRUCTION_FIELDS = [
  'id',
  'normals',
  'neighbors',
  'euclideanTreeEdges',
  'positions',
  'candidateCapacity',
  'mask',
  'parameters',
  'spatialContext',
  'featureStatus',
  'maximumIterations',
  'output'
] as const;
const NEIGHBOR_FIELDS = ['indices', 'counts', 'capacity', 'status', 'queryOrder'] as const;
const OUTPUT_FIELDS = ['normals', 'validity', 'componentRows', 'status'] as const;

/**
 * Optional sign-orientation stage for GPUPointCloudFeatures. With supplied neighbors it builds
 * a minimum spanning forest under Hoppe et al.'s angular cost 1 - |dot(unitNormalA, unitNormalB)|.
 * Supply a Euclidean MST of the tangent-plane centers to augment the undirected kNN lists.
 * Equal GPU affinities prefer lower slots, with Euclidean edge rows following the kNN slots.
 * Signs are determined from the exact dot sign of the input vectors and propagate along the
 * selected links. The smallest row of each tree keeps its input sign.
 *
 * Finite vectors with at least one normal-range float32 component participate unless the input
 * status marks them degenerate, unconverged or invalid at the query. Truncation and incomplete
 * support qualify the result while retaining usable rows. Self links and duplicate slots are
 * harmless in kNN lists. At a zero dot product the selected edge imposes equal relative sign bits.
 * Float32 affinities can tie when tiny components underflow during unit-axis scaling.
 *
 * With positions and no supplied graph, the bounded automatic mode builds a Euclidean minimum
 * spanning forest over usable rows. It uses exact squared XYZ distances to enforce the inclusive
 * radius and rounds them to nearest-even float32 for edge ordering, then breaks ties by ascending
 * endpoint rows. With candidateCapacity, rows are sorted on the axis of largest exact span
 * of the usable positions, breaking ties X, Y, then Z. Exact axis bounds limit the refinement
 * windows. A capacity exit publishes the forest on the examined subset and clears the
 * convergence certificate.
 * Omitting candidateCapacity selects exhaustive search for at most 1,024 rows.
 *
 * Compile-time: view shapes, optional inputs, spatialContext, maximumIterations, candidateCapacity
 * and neighbor capacity (1–64). Per-frame: all input contents, including the optional radius.
 * All views are single packed views. Device buffer limits apply.
 */
export class GPUPointCloudNormalOrientation<
  Props extends NormalOrientationProps = GPUPointCloudNormalOrientationProps
> implements GPUCommandNodeProducer
{
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly props: CapturedNormalOrientationProps<Props>;
  private readonly roundCount: number;

  constructor(inputProps: Props) {
    const constructionProps: NormalOrientationConstructionProps = inputProps;
    const {
      neighbors: inputNeighbors,
      euclideanTreeEdges,
      positions,
      candidateCapacity,
      mask,
      parameters,
      spatialContext,
      ...captured
    } = captureConstructionFields(constructionProps, CONSTRUCTION_FIELDS);
    const id = captured.id ?? 'gpu-pointcloud-normal-orientation';
    this.id = id;
    validateRequirement(
      id,
      Boolean(captured.output),
      'output must provide normals, validity, componentRows and status'
    );
    const output = captureConstructionFields(captured.output, OUTPUT_FIELDS);
    validateRequirement(
      id,
      Boolean(output.status),
      'output.status must provide six uint32 scalars'
    );
    validateStatusFields(
      id,
      output.status,
      NORMAL_ORIENTATION_STATUS_FIELDS,
      field => `output.status.${String(field)} is unsupported`
    );
    const status = captureWritableStatusFields(id, output.status, NORMAL_ORIENTATION_STATUS_FIELDS);
    validateStatusFields(
      id,
      output.status,
      NORMAL_ORIENTATION_STATUS_FIELDS,
      field => `output.status.${String(field)} is unsupported`
    );
    validateSinglePackedView(captured.normals, ['float32x3'], `${id} normals`, id);
    const pointCount = captured.normals.length;
    validateCapacity(
      id,
      'normals row count',
      pointCount,
      0,
      GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_POINT_COUNT
    );
    let support: SuppliedNormalOrientationSupport | AutomaticNormalOrientationSupport;
    if (inputNeighbors) {
      for (const [name, value] of Object.entries({
        positions,
        mask,
        parameters,
        spatialContext,
        candidateCapacity
      })) {
        validateRequirement(
          id,
          value === undefined,
          `${name} must be omitted with supplied neighbors`
        );
      }
      support = captureSuppliedNormalOrientationSupport(
        id,
        pointCount,
        inputNeighbors,
        euclideanTreeEdges
      );
    } else {
      validateRequirement(
        id,
        inputNeighbors === undefined && positions !== undefined,
        'neighbors must provide counts, indices and capacity, or provide positions for automatic orientation'
      );
      validateRequirement(
        id,
        euclideanTreeEdges === undefined,
        'euclideanTreeEdges requires supplied neighbors'
      );
      validateSinglePackedView(positions, ['float32x3'], `${id} positions`, id);
      validateViewLength(id, 'positions', positions, pointCount);
      validateCapacity(
        id,
        'positions row count',
        pointCount,
        0,
        candidateCapacity === undefined
          ? GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_AUTOMATIC_POINT_COUNT
          : GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_POINT_COUNT
      );
      if (candidateCapacity !== undefined) {
        validateCapacity(
          id,
          'candidateCapacity',
          candidateCapacity,
          1,
          GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_CANDIDATE_CAPACITY
        );
        validateMaximumCount(
          id,
          'positions row count times effective candidateCapacity',
          pointCount * getNormalOrientationIndexedCapacity(pointCount, candidateCapacity),
          GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_SLOT_COUNT
        );
      }
      if (mask !== undefined) {
        validateSinglePackedView(mask, ['uint32'], `${id} mask`, id);
        validateViewLength(id, 'mask', mask, pointCount);
      }
      if (parameters !== undefined) {
        validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
        validateViewLength(
          id,
          'parameters',
          parameters,
          GPU_POINT_CLOUD_NORMAL_ORIENTATION_PARAMETER_LENGTH
        );
      }
      support = {
        positions,
        ...(candidateCapacity !== undefined ? {candidateCapacity} : {}),
        mask,
        parameters,
        spatialContext: resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
          coordinateSpaces: ['planar'],
          metrics: ['native'],
          measure: 'distance'
        })
      };
    }
    const props: NormalOrientationProps = Object.freeze({
      ...captured,
      ...support,
      output: Object.freeze({...output, status})
    });
    for (const [name, view] of [
      ['featureStatus', props.featureStatus],
      ['neighbors.status', props.neighbors?.status]
    ] as const) {
      if (view === undefined) continue;
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`, id);
      validateViewLength(id, name, view, pointCount);
    }

    validateSinglePackedView(output.normals, ['float32x3'], `${id} output.normals`, id);
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`, id);
    validateSinglePackedView(output.componentRows, ['uint32'], `${id} output.componentRows`, id);
    const rowViews = getNormalOrientationOutputRows(output);
    const statusViews = getNormalOrientationStatusViews(status);
    for (const [name, view] of Object.entries(rowViews)) {
      validateViewLength(id, name, view, pointCount);
    }
    for (const [name, view] of Object.entries(statusViews)) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`, id);
      validateViewLength(id, name, view, 1);
    }
    const writable = {...rowViews, ...statusViews};
    validateGraphOutputsDisjointFromInputs(id, writable, getNormalOrientationInputViews(props));
    validateDisjointWritableViews(id, writable, {separateDispatches: true});
    if (pointCount > 0) {
      validateDisjointWritableViews(id, rowViews, {strictAlignedBindings: true});
    }
    validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});

    const depth = getNormalOrientationDepth(pointCount);
    const maximumIterations =
      props.maximumIterations === undefined ? depth : props.maximumIterations;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_ITERATIONS
    );
    this.roundCount = Math.min(maximumIterations, depth);
    // Seven fixed nodes plus six per round and a decreasing number of pointer doublings.
    this.estimatedCommandNodeCount =
      pointCount === 0
        ? 1
        : 7 +
          this.roundCount * (6 + depth) -
          (this.roundCount * (this.roundCount - 1)) / 2 +
          (candidateCapacity === undefined ? 0 : getNormalOrientationIndexNodeAllowance(depth));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    // A successful construction selects the same branch as the input type and snapshots its fields.
    this.props = props as CapturedNormalOrientationProps<Props>;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id} = this;
    const props: NormalOrientationProps = this.props;
    const views = {
      ...getNormalOrientationInputViews(props),
      ...getNormalOrientationOutputRows(props.output),
      ...getNormalOrientationStatusViews(props.output.status)
    };
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    const pointCount = props.normals.length;
    const candidateCapacity = 'positions' in props ? props.candidateCapacity : undefined;
    const indexedCapacity =
      candidateCapacity === undefined
        ? undefined
        : getNormalOrientationIndexedCapacity(pointCount, candidateCapacity);
    const slotCount = props.neighbors
      ? props.neighbors.indices.length + (props.euclideanTreeEdges?.length ?? 0)
      : pointCount * (indexedCapacity ?? pointCount);
    if (pointCount > 0) {
      validateGraphChunkBindingRanges(graph, id, views);
      // This also bounds the smaller index bindings: two words per point for window ends and
      // inverse ranks, and fewer than two per point for each padded sort or extent scratch view.
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'normal axis scratch',
        pointCount * 12,
        'reduce normals row count'
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'edge scratch',
        slotCount * 4,
        props.neighbors
          ? 'reduce normals row count or neighbors.capacity'
          : indexedCapacity === undefined
            ? 'reduce positions row count'
            : 'reduce positions row count or candidateCapacity'
      );
    } else {
      validateGraphChunkBindingRanges(graph, id, {
        ...getNormalOrientationStatusViews(props.output.status),
        parameters: 'positions' in props ? props.parameters : undefined
      });
    }
    return getPointCloudNormalOrientationNodes(
      graph,
      id,
      props,
      this.roundCount,
      slotCount,
      indexedCapacity
    );
  }
}

function captureSuppliedNormalOrientationSupport(
  id: string,
  pointCount: number,
  inputNeighbors: SuppliedNormalOrientationSupport['neighbors'],
  euclideanTreeEdges: SuppliedNormalOrientationSupport['euclideanTreeEdges']
): SuppliedNormalOrientationSupport {
  const neighbors = captureConstructionFields(inputNeighbors, NEIGHBOR_FIELDS);
  const queryOrder = neighbors.queryOrder;
  validateRequirement(
    id,
    queryOrder === undefined || queryOrder?.kind === 'identity',
    'neighbors.queryOrder must be identity so normal and neighbor rows share the same order'
  );
  validateCapacity(
    id,
    'neighbors.capacity',
    neighbors.capacity,
    1,
    GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY
  );
  if (euclideanTreeEdges !== undefined) {
    validateSinglePackedView(euclideanTreeEdges, ['uint32x2'], `${id} euclideanTreeEdges`, id);
    validateViewLength(id, 'euclideanTreeEdges', euclideanTreeEdges, Math.max(0, pointCount - 1));
  }
  const slotCount = pointCount * neighbors.capacity + (euclideanTreeEdges?.length ?? 0);
  validateCapacity(
    id,
    'neighbors.indices and euclideanTreeEdges slot count',
    slotCount,
    0,
    GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_SLOT_COUNT
  );
  validateSinglePackedView(neighbors.counts, ['uint32'], `${id} neighbors.counts`, id);
  validateSinglePackedView(neighbors.indices, ['uint32'], `${id} neighbors.indices`, id);
  validateViewLength(id, 'neighbors.counts', neighbors.counts, pointCount);
  validateViewLength(id, 'neighbors.indices', neighbors.indices, pointCount * neighbors.capacity);
  return {
    neighbors: queryOrder
      ? Object.freeze({...neighbors, queryOrder: Object.freeze({kind: 'identity' as const})})
      : neighbors,
    euclideanTreeEdges
  };
}

function getNormalOrientationInputViews(props: NormalOrientationConstructionProps) {
  return {
    normals: props.normals,
    'neighbors.counts': props.neighbors?.counts,
    'neighbors.indices': props.neighbors?.indices,
    'neighbors.status': props.neighbors?.status,
    euclideanTreeEdges: props.euclideanTreeEdges,
    positions: props.positions,
    mask: props.mask,
    parameters: props.parameters,
    featureStatus: props.featureStatus
  };
}

function getNormalOrientationOutputRows(output: GPUPointCloudNormalOrientationOutput) {
  return {
    'output.normals': output.normals,
    'output.validity': output.validity,
    'output.componentRows': output.componentRows
  };
}

function getNormalOrientationStatusViews(status: GPUPointCloudNormalOrientationStatus) {
  return Object.fromEntries(
    NORMAL_ORIENTATION_STATUS_FIELDS.map(
      field => [`output.status.${field}`, status[field]] as const
    )
  );
}
