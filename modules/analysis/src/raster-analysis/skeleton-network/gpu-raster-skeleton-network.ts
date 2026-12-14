// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUOverflowStatusPort,
  GPUVertexCountStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  SKELETON_NETWORK_COMPONENT_ROUNDS,
  SKELETON_NETWORK_SCAN_NODE_ALLOWANCE
} from './skeleton-network-kernels';
import {getSkeletonNetworkTopologyNodes} from './skeleton-network-topology';
import {getSkeletonNetworkPruningNodes} from './skeleton-network-pruning';
import {getSkeletonNetworkPublicationNodes} from './skeleton-network-publication';
import {
  packSkeletonNetworkParameters,
  SKELETON_NETWORK_PARAMETER_LENGTH
} from './skeleton-network-parameters';

/** Eight directed candidate slots per cell with three words each, at most 24 MiB in one binding. */
export const GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS = 262144;
/** Three thinning dispatches per iteration leave room in the shared command budget. */
export const GPU_RASTER_SKELETON_NETWORK_MAXIMUM_THINNING_ITERATIONS = 1024;
/** Each pruning iteration clears and counts graph degrees, applies removals and updates a gate. */
export const GPU_RASTER_SKELETON_NETWORK_MAXIMUM_ITERATIONS = 64;

const DEFAULT_MAXIMUM_THINNING_ITERATIONS = 64;
const DEFAULT_MAXIMUM_ITERATIONS = 8;

type CompactStatus = Required<GPUCardinalityPort & GPUOverflowStatusPort>;
export type GPURasterSkeletonNetworkStatus = Required<
  GPUCompletenessStatusPort & GPUIterationStatusPort & GPUApproximationStatusPort
>;

/** All views are caller-owned. Read only the count-delimited prefixes. */
export type GPURasterSkeletonNetworkOutput = {
  nodes: {
    /** One cell centre per node relative to localOrigin, in representative cell order. */
    positions: GraphDataView<'float32x2'>;
    status: CompactStatus;
  };
  edges: {
    /** Compact undirected endpoints, as row indices into nodes.positions. */
    endpoints: GraphDataView<'uint32x2'>;
    /** Exclusive polyline offsets. Capacity is endpoints.length + 1, including the terminal offset. */
    polylineOffsets: GraphDataView<'uint32'>;
    /** Packed cell centres along each polyline, including both ends. */
    vertices: GraphDataView<'float32x2'>;
    /** Contracted-graph cost between attachments, in affine units or scaled ground metres. */
    lengths: GraphDataView<'float32'>;
    /** One input row-major cell index per edge for its canonical start attachment. */
    sourceFeatureRows: GraphDataView<'uint32'>;
    /** One input row-major cell index per edge for its canonical end attachment. */
    endAttachmentCells: GraphDataView<'uint32'>;
    /** Edge and vertex requirements before any final capacity loss. */
    status: CompactStatus & Required<GPUVertexCountStatusPort>;
  };
  /**
   * Complete requires stable thinning, component labelling and pruning, and no output overflow.
   * iterationCount counts executed pruning rounds, excluding the final probe. The stopping flags
   * summarize all three stages. approximation is one for latitude-scaled ground lengths.
   */
  status: GPURasterSkeletonNetworkStatus;
};

export type GPURasterSkeletonNetworkProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Packed uint32 binary raster. Nonzero valid samples outside the per-frame nodata sentinel are foreground. */
  input: GPURasterBufferBand<'uint32'>;
  /**
   * Exact per-frame nodata sentinel, one uint32 word. Required if input declares noDataValue.
   * Seed from input.noDataValue with getGPURasterSkeletonNetworkUint32ParameterValues.
   */
  uint32Parameters?: GraphDataView<'uint32'>;
  /** Packed affine and minimumSpurLength from getGPURasterSkeletonNetworkParameterValues. */
  parameters: GraphDataView<'float32'>;
  cellSizeMode?: GPURasterCellSizeMode;
  spatialContext?: GPUSpatialContext;
  /** Additional origin subtracted from output positions in the declared affine frame. */
  localOrigin?: readonly [number, number];
  /** Maximum simultaneous spur-removal rounds. Default eight. Zero still checks for pending work. */
  maximumIterations?: number;
  /** Maximum Zhang–Suen iterations, default 64. */
  maximumThinningIterations?: number;
  output: GPURasterSkeletonNetworkOutput;
};

const STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
const EDGE_STATUS_FIELDS = [...STATUS_FIELDS, 'vertexCount', 'requiredVertexCount'] as const;
const NETWORK_STATUS_FIELDS = [
  'complete',
  'approximation',
  'converged',
  'iterationCount',
  'iterationLimitReached'
] as const;

function getOutputViews(output: GPURasterSkeletonNetworkOutput) {
  return {
    'output.nodes.positions': output.nodes.positions,
    'output.nodes.status.count': output.nodes.status.count,
    'output.nodes.status.requiredCount': output.nodes.status.requiredCount,
    'output.nodes.status.overflow': output.nodes.status.overflow,
    'output.edges.endpoints': output.edges.endpoints,
    'output.edges.polylineOffsets': output.edges.polylineOffsets,
    'output.edges.vertices': output.edges.vertices,
    'output.edges.lengths': output.edges.lengths,
    'output.edges.sourceFeatureRows': output.edges.sourceFeatureRows,
    'output.edges.endAttachmentCells': output.edges.endAttachmentCells,
    'output.edges.status.count': output.edges.status.count,
    'output.edges.status.requiredCount': output.edges.status.requiredCount,
    'output.edges.status.overflow': output.edges.status.overflow,
    'output.edges.status.vertexCount': output.edges.status.vertexCount,
    'output.edges.status.requiredVertexCount': output.edges.status.requiredVertexCount,
    'output.status.complete': output.status.complete,
    'output.status.approximation': output.status.approximation,
    'output.status.converged': output.status.converged,
    'output.status.iterationCount': output.status.iterationCount,
    'output.status.iterationLimitReached': output.status.iterationLimitReached
  };
}

// Outputs in each row are bound together by a publication kernel.
const COBOUND_OUTPUTS = [
  ['output.edges.endpoints', 'output.edges.lengths', 'output.edges.sourceFeatureRows'],
  ['output.edges.polylineOffsets', 'output.edges.vertices', 'output.edges.endAttachmentCells'],
  [
    'output.nodes.status.count',
    'output.nodes.status.requiredCount',
    'output.nodes.status.overflow'
  ],
  [
    'output.edges.status.count',
    'output.edges.status.requiredCount',
    'output.edges.status.overflow',
    'output.edges.status.vertexCount',
    'output.edges.status.requiredVertexCount'
  ],
  [
    'output.status.complete',
    'output.status.converged',
    'output.status.iterationCount',
    'output.status.iterationLimitReached'
  ]
] as const;

/**
 * Thins a binary raster and builds an undirected network over its eight-neighbour skeleton.
 * Adjacent junction cells contract to their minimum row-major cell. Edge polylines trace the
 * original attachment cells, so a junction-cluster attachment can differ from the node position.
 * A degree-two cycle gets one node at its minimum cell and one self-edge. Degree-zero cells are
 * retained as nodes, as are contracted junctions with no original edge. Short terminal branches are removed in simultaneous, GPU-gated rounds.
 *
 * Compile-time: raster dimensions, pixel interpretation, cellSizeMode, spatialContext, localOrigin,
 * band storage and calibration, iteration budgets and view shapes. Per-frame: raster values and
 * validity, affine, minimumSpurLength and the exact nodata parameter. Positions follow the affine
 * in its declared frame, relative to localOrigin. Costs exclude travel inside contracted junctions.
 * The affine must bound every ground step component by 2^126 for float32 normalization.
 */
export class GPURasterSkeletonNetwork implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURasterSkeletonNetworkProps;
  private readonly cellCount: number;
  private readonly maximumIterations: number;
  private readonly maximumThinningIterations: number;

  constructor(props: GPURasterSkeletonNetworkProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'parameters',
      'uint32Parameters',
      'cellSizeMode',
      'spatialContext',
      'localOrigin',
      'maximumIterations',
      'maximumThinningIterations',
      'output'
    ]);
    const id = captured.id ?? 'raster-skeleton-network';
    this.id = id;
    validateRequirement(id, captured.grid != null, 'grid must be a raster metadata object');
    const capturedGrid = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem'
    ]);
    validateRequirement(
      id,
      Array.isArray(capturedGrid.affine),
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(capturedGrid);
    validateRequirement(
      id,
      captured.input != null,
      'input must be a buffer-backed uint32 raster band'
    );
    const cellSizeMode = captured.cellSizeMode ?? 'uniform';
    const input = captureConstructionFields(captured.input, [
      'id',
      'format',
      'storage',
      'noDataValue',
      'validity',
      'scale',
      'offset'
    ]);
    validateRequirement(
      id,
      input.format === 'uint32' && input.storage?.kind === 'buffer',
      'input must be a buffer-backed uint32 raster band'
    );
    validateRequirement(
      id,
      (input.scale ?? 1) === 1 && (input.offset ?? 0) === 0,
      'input.scale and input.offset must be 1 and 0 for a binary raster band'
    );
    if (input.noDataValue !== undefined) {
      validateCapacity(id, 'input.noDataValue', input.noDataValue, 0);
      validateRequirement(
        id,
        captured.uint32Parameters !== undefined,
        'uint32Parameters must contain the per-frame sentinel when input.noDataValue is declared'
      );
    }
    const band = {...input, storage: captureConstructionFields(input.storage, ['kind', 'values'])};
    validateRequirement(id, captured.output != null, 'output must contain nodes, edges and status');
    const output = captureConstructionFields(captured.output, ['nodes', 'edges', 'status']);
    validateRequirement(id, output.nodes != null, 'output.nodes must contain positions and status');
    validateRequirement(
      id,
      output.edges != null,
      'output.edges must contain endpoints, polylineOffsets, vertices, lengths, sourceFeatureRows, endAttachmentCells and status'
    );
    const nodes = captureConstructionFields(output.nodes, ['positions', 'status']);
    const edges = captureConstructionFields(output.edges, [
      'endpoints',
      'polylineOffsets',
      'vertices',
      'lengths',
      'sourceFeatureRows',
      'endAttachmentCells',
      'status'
    ]);
    for (const [path, status] of [
      ['output.nodes.status', nodes.status],
      ['output.edges.status', edges.status],
      ['output.status', output.status]
    ] as const) {
      validateRequirement(
        id,
        status != null && typeof status === 'object',
        `${path} must be a status record`
      );
    }
    const outputs = {
      nodes: {
        ...nodes,
        status: captureWritableStatusFields(id, nodes.status, STATUS_FIELDS, 'output.nodes.status')
      },
      edges: {
        ...edges,
        status: captureWritableStatusFields(
          id,
          edges.status,
          EDGE_STATUS_FIELDS,
          'output.edges.status'
        )
      },
      status: captureWritableStatusFields(id, output.status, NETWORK_STATUS_FIELDS)
    };
    const {parameters, uint32Parameters} = captured;
    const outputViews = getOutputViews(outputs);
    const namedInputs = {
      'input.storage.values': band.storage.values,
      'input.validity': band.validity,
      parameters,
      uint32Parameters
    };
    const formats: Readonly<Record<string, GraphDataView['format']>> = {
      'output.nodes.positions': 'float32x2',
      'output.edges.endpoints': 'uint32x2',
      'output.edges.vertices': 'float32x2',
      'output.edges.lengths': 'float32',
      parameters: 'float32'
    };
    for (const [path, view] of Object.entries({...namedInputs, ...outputViews})) {
      if ((path === 'input.validity' || path === 'uint32Parameters') && view === undefined)
        continue;
      validateSinglePackedView(
        view!,
        [formats[path] ?? 'uint32'],
        {id, contributor: 'GPURasterSkeletonNetwork'},
        path
      );
    }
    validateCapacity(id, 'grid.width', grid.width, 1, GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS);
    validateCapacity(id, 'grid.height', grid.height, 1, GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS);
    const cellCount = grid.width * grid.height;
    validateMaximumCount(id, 'grid cells', cellCount, GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS);
    packSkeletonNetworkParameters(id, {
      grid,
      cellSizeMode,
      spatialContext: captured.spatialContext,
      localOrigin: captured.localOrigin
    });
    validateViewLength(id, 'input.storage.values', band.storage.values, cellCount);
    if (band.validity) validateViewLength(id, 'input.validity', band.validity, cellCount);
    validateViewLength(id, 'parameters', parameters, SKELETON_NETWORK_PARAMETER_LENGTH);
    if (uint32Parameters) validateViewLength(id, 'uint32Parameters', uint32Parameters, 1);
    validateViewLength(id, 'output.edges.lengths', edges.lengths, edges.endpoints.length);
    validateViewLength(
      id,
      'output.edges.sourceFeatureRows',
      edges.sourceFeatureRows,
      edges.endpoints.length
    );
    validateViewLength(
      id,
      'output.edges.endAttachmentCells',
      edges.endAttachmentCells,
      edges.endpoints.length
    );
    validateViewLength(
      id,
      'output.edges.polylineOffsets',
      edges.polylineOffsets,
      edges.endpoints.length + 1
    );
    for (const [path, view] of Object.entries(outputViews)) {
      if (path.includes('.status.')) validateViewLength(id, path, view, 1);
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, namedInputs);
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    for (const paths of COBOUND_OUTPUTS) {
      validateDisjointWritableViews(
        id,
        Object.fromEntries(paths.map(path => [path, outputViews[path]])),
        {strictAlignedBindings: true}
      );
    }

    this.maximumIterations = captured.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    this.maximumThinningIterations =
      captured.maximumThinningIterations ?? DEFAULT_MAXIMUM_THINNING_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      GPU_RASTER_SKELETON_NETWORK_MAXIMUM_ITERATIONS
    );
    validateCapacity(
      id,
      'maximumThinningIterations',
      this.maximumThinningIterations,
      1,
      GPU_RASTER_SKELETON_NETWORK_MAXIMUM_THINNING_ITERATIONS
    );
    this.cellCount = cellCount;
    // Reserve at most 16 nodes per scan and four nodes per round plus four per labeller.
    this.estimatedCommandNodeCount =
      32 +
      2 * (4 * SKELETON_NETWORK_COMPONENT_ROUNDS + 4) +
      3 * SKELETON_NETWORK_SCAN_NODE_ALLOWANCE +
      4 +
      3 * (this.maximumThinningIterations + 1) +
      Math.ceil(Math.log2(cellCount)) +
      4 * this.maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = {grid, cellSizeMode, parameters, uint32Parameters, input: band, output: outputs};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    const views = [
      props.input.storage.values,
      props.input.validity,
      props.parameters,
      props.uint32Parameters,
      ...Object.values(getOutputViews(props.output))
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRequirement(id, graph.device.type === 'webgpu', 'graph.device must be WebGPU');
    validateRequirement(
      id,
      graph.device.limits.maxStorageBuffersPerShaderStage >= 8,
      'graph.device maxStorageBuffersPerShaderStage must be at least 8'
    );
    validateRasterStorageBindings(graph, id, views, {
      'directed edge candidates': cellCount * 8 * 3 * 4,
      'degree-two path summaries': cellCount * 2 * 3 * 4,
      'edge scan': (cellCount * 8 + 1) * 4,
      'cell planes': (cellCount + 1) * 4,
      'dispatch and status': 64
    });
    const topology = getSkeletonNetworkTopologyNodes(
      graph,
      id,
      props,
      this.maximumThinningIterations
    );
    const pruning = getSkeletonNetworkPruningNodes(
      graph,
      id,
      props.parameters,
      topology,
      this.maximumIterations
    );
    return [
      ...topology.nodes,
      ...pruning.nodes,
      ...getSkeletonNetworkPublicationNodes(graph, id, props, topology, pruning)
    ];
  }
}
