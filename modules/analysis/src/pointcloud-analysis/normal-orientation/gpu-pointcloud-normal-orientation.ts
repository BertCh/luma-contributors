// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {
  GPUFixedStrideNeighbors,
  GPUNeighborhoodQueryOrder
} from '../../analysis-core/contracts/neighborhoods';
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
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY} from '../operations/pointcloud-limits';
import {getPointCloudNormalOrientationNodes} from './normal-orientation-nodes';
import {
  getNormalOrientationDepth,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_SLOT_COUNT,
  NORMAL_ORIENTATION_STATUS_FIELDS
} from './normal-orientation-parameters';

export type GPUPointCloudNormalOrientationStatus = {
  /** One if the supplied graph's forest converged and no input loss was reported. */
  complete: GraphDataView<'uint32'>;
  /** One if no edge of the usable supplied graph connects two different output components. */
  converged: GraphDataView<'uint32'>;
  /** Number of Borůvka rounds that merged at least one pair of components. */
  iterationCount: GraphDataView<'uint32'>;
  /** One if a cross-component edge remains after the budget. */
  iterationLimitReached: GraphDataView<'uint32'>;
  /** One if any list, input neighborhood status or input feature status reported truncation. */
  candidateOverflow: GraphDataView<'uint32'>;
  /** One for invalid live edge endpoints, nonfinite normals or supplied invalid query,
   * incomplete support or failed eigensolve flags. */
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

export type GPUPointCloudNormalOrientationProps = {
  /** Prefix for graph node IDs. Defaults to 'gpu-pointcloud-normal-orientation'. */
  id?: string;
  /** Fitted axes in source point row order. Used in a common Cartesian basis. */
  normals: GraphDataView<'float32x3'>;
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
  /** Optional per-row status from GPUPointCloudFeatures. */
  featureStatus?: GraphDataView<'uint32'>;
  /** Merge-round budget in [0, 30]. Defaults to the number of rounds sufficient for the shape. */
  maximumIterations?: number;
  /** Each result column has the same length as normals. */
  output: GPUPointCloudNormalOrientationOutput;
};

const CONSTRUCTION_FIELDS = [
  'id',
  'normals',
  'neighbors',
  'euclideanTreeEdges',
  'featureStatus',
  'maximumIterations',
  'output'
] as const;
const NEIGHBOR_FIELDS = ['indices', 'counts', 'capacity', 'status', 'queryOrder'] as const;
const OUTPUT_FIELDS = ['normals', 'validity', 'componentRows', 'status'] as const;

/**
 * Optional sign-orientation stage for GPUPointCloudFeatures. It builds a minimum spanning
 * forest under Hoppe et al.'s angular cost 1 - |dot(unitNormalA, unitNormalB)|. Supply the
 * Euclidean MST of the tangent-plane centers to augment the undirected kNN lists. Equal GPU
 * affinities prefer lower slots, with Euclidean edge rows following the fixed-stride kNN slots.
 * Signs are determined from the exact dot sign of the input vectors and propagate along the
 * selected links. The smallest row of each tree keeps its input sign.
 *
 * Finite vectors with at least one normal-range float32 component participate unless the input
 * status marks them degenerate, unconverged or invalid at the query. Truncation and incomplete
 * support qualify the result while retaining usable rows. Self links and duplicate slots are
 * harmless in kNN lists. At a zero dot product the selected edge imposes equal relative sign bits.
 * Float32 affinities can tie when tiny components underflow during unit-axis scaling.
 *
 * Compile-time: view shapes, optional status inputs, maximumIterations and neighbor capacity
 * (1–64). Per-frame: all input contents. All views are single packed views. Device buffer limits
 * apply. The stage reads axes and adjacency only and performs no spatial search.
 */
export class GPUPointCloudNormalOrientation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly props: Readonly<GPUPointCloudNormalOrientationProps>;
  private readonly roundCount: number;

  constructor(inputProps: GPUPointCloudNormalOrientationProps) {
    const captured = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    const id = captured.id ?? 'gpu-pointcloud-normal-orientation';
    this.id = id;
    validateRequirement(
      id,
      Boolean(captured.neighbors),
      'neighbors must provide counts, indices and capacity'
    );
    validateRequirement(
      id,
      Boolean(captured.output),
      'output must provide normals, validity, componentRows and status'
    );
    const neighbors = captureConstructionFields(captured.neighbors, NEIGHBOR_FIELDS);
    const output = captureConstructionFields(captured.output, OUTPUT_FIELDS);
    const queryOrder = neighbors.queryOrder;
    validateRequirement(
      id,
      queryOrder === undefined || queryOrder?.kind === 'identity',
      'neighbors.queryOrder must be identity so normal and neighbor rows share the same order'
    );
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
    const props = Object.freeze({
      ...captured,
      neighbors: queryOrder
        ? Object.freeze({...neighbors, queryOrder: Object.freeze({kind: 'identity' as const})})
        : neighbors,
      output: Object.freeze({...output, status})
    });

    validateSinglePackedView(props.normals, ['float32x3'], `${id} normals`, id);
    const pointCount = props.normals.length;
    validateCapacity(
      id,
      'normals row count',
      pointCount,
      0,
      GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_POINT_COUNT
    );
    validateCapacity(
      id,
      'neighbors.capacity',
      neighbors.capacity,
      1,
      GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY
    );
    const {euclideanTreeEdges} = props;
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
    for (const [name, view] of [
      ['featureStatus', props.featureStatus],
      ['neighbors.status', neighbors.status]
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
        : 7 + this.roundCount * (6 + depth) - (this.roundCount * (this.roundCount - 1)) / 2;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = props;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const views = {
      ...getNormalOrientationInputViews(props),
      ...getNormalOrientationOutputRows(props.output),
      ...getNormalOrientationStatusViews(props.output.status)
    };
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    const pointCount = props.normals.length;
    if (pointCount > 0) {
      validateGraphChunkBindingRanges(graph, id, views);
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
        (props.neighbors.indices.length + (props.euclideanTreeEdges?.length ?? 0)) * 4,
        'reduce normals row count or neighbors.capacity'
      );
    } else {
      validateGraphChunkBindingRanges(
        graph,
        id,
        getNormalOrientationStatusViews(props.output.status)
      );
    }
    return getPointCloudNormalOrientationNodes(graph, id, props, this.roundCount);
  }
}

function getNormalOrientationInputViews(props: GPUPointCloudNormalOrientationProps) {
  return {
    normals: props.normals,
    'neighbors.counts': props.neighbors.counts,
    'neighbors.indices': props.neighbors.indices,
    'neighbors.status': props.neighbors.status,
    euclideanTreeEdges: props.euclideanTreeEdges,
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
