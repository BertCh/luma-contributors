// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUNetworkTopology} from '../../../analysis-core/contracts/network-topology';
import type {GPUStatusScalar} from '../../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {
  GPU_RASTER_SKELETON_NETWORK_MAXIMUM_ITERATIONS,
  GPU_RASTER_SKELETON_NETWORK_MAXIMUM_THINNING_ITERATIONS
} from '../../skeleton-network/index';
import {
  packSkeletonNetworkParameters,
  SKELETON_NETWORK_PARAMETER_LENGTH,
  type GPURasterSkeletonNetworkParameterOptions
} from '../../skeleton-network/skeleton-network-parameters';
import type {GPURoadExtractionRoutingPort} from '../road-extraction-recipe';
import {
  planRoadEndpointStitching,
  ROAD_ENDPOINT_STITCHING_ID,
  type GPURoadEndpointStitchingTile,
  type RoadEndpointStitchingLayout
} from './road-endpoint-stitching-layout';
import {getRoadEndpointStitchingNodes} from './road-endpoint-stitching-kernels';
import {
  getRoadRetraceCommandNodeEstimate,
  getRoadRetraceGrid,
  type RoadRetraceOptions
} from './road-endpoint-stitching-retrace';

const STATUS_FIELDS = [
  'count',
  'complete',
  'overflow',
  'inputIncomplete',
  'uncertainCount',
  'approximation',
  'converged',
  'iterationLimitReached'
] as const;
const PUBLICATION_FIELDS = [
  'count',
  'complete',
  'overflow',
  'inputIncomplete',
  'uncertainCount',
  'approximation'
] as const;
/** Covers the shared CSR radix sort and copy, tile count scan and piece count reduction. */
const FIXED_COMMAND_NODE_ALLOWANCE = 320;

export type GPURoadEndpointStitchingOutput = {
  /** CSR uses the planned node and edge capacities. Node positions retain input units and origin. */
  topology: Required<GPUNetworkTopology>;
  nodes: {status: {count: GPUStatusScalar}};
  pieces: {status: {count: GPUStatusScalar}};
  status: {
    /** Number of live directed slots, counting a local self-edge once. */
    count: GPUStatusScalar;
    /** One if all mask-backed components or explicitly declared seam links were reconciled. */
    complete: GPUStatusScalar;
    /** Capacity loss from source extraction or retracing. */
    overflow: GPUStatusScalar;
    /** One on incomplete extraction, missing seam evidence or malformed live input. */
    inputIncomplete: GPUStatusScalar;
    /** Zero. The routing handoff reuses the road extraction status layout. */
    uncertainCount: GPUStatusScalar;
    /** One for latitude-scaled ground lengths, matching the skeleton stage. */
    approximation: GPUStatusScalar;
    /** One when all retracing stages converged. Also one when no retracing was needed. */
    converged: GPUStatusScalar;
    /** One when any retracing stage reached its thinning, labelling or pruning limit. */
    iterationLimitReached: GPUStatusScalar;
  };
};

export type GPURoadEndpointStitchingProps = Omit<
  GPURasterSkeletonNetworkParameterOptions,
  'minimumSpurLength'
> & {
  id?: string;
  tiles: readonly GPURoadEndpointStitchingTile[];
  /** Maximum pruning rounds per retraced component. Default eight. */
  maximumIterations?: number;
  /** Maximum thinning rounds per retraced component. Default 64. */
  maximumThinningIterations?: number;
  /** Global affine and retracing spur threshold packed by getGPURasterSkeletonNetworkParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPURoadEndpointStitchingOutput;
};

/**
 * Stitches road extraction outputs on halo-free tiles of one raster lattice. Touching same-grade
 * mask-backed tiles retrace on their shared cell window, reclassifying junctions and splitting
 * tile-local traces where the joined skeleton branches. Isolated tiles retain their CSR words.
 * Supplying an attachment map selects direct links for that seam component. Direct links use an
 * affine lattice step and retain local junction decisions. Without masks or explicit maps at both
 * ends, the available endpoint attachments yield a partial result.
 * All tiles use the common affine axes, pixel interpretation, cellSizeMode and localOrigin.
 *
 * Per-frame: all view contents. Compile-time: tile order, grades, bounds, grid dimensions,
 * pixel interpretation, spatial context, localOrigin, cellSizeMode, iteration budgets, binding
 * identities and shapes.
 */
export class GPURoadEndpointStitching implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly outputTopology: GPURoadExtractionRoutingPort;
  private readonly layout: RoadEndpointStitchingLayout;
  private readonly grid: GPURoadEndpointStitchingProps['grid'];
  private readonly options: RoadRetraceOptions;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly output: GPURoadEndpointStitchingOutput;
  private readonly views: readonly GraphDataView[];

  constructor(props: GPURoadEndpointStitchingProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'spatialContext',
      'localOrigin',
      'tiles',
      'maximumIterations',
      'maximumThinningIterations',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? ROAD_ENDPOINT_STITCHING_ID;
    this.id = id;
    validateRequirement(id, captured.grid != null, 'grid must contain dimensions and an affine');
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine),
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const options: RoadRetraceOptions = {
      cellSizeMode: captured.cellSizeMode ?? 'uniform',
      spatialContext:
        captured.spatialContext && snapshotConstructionSpatialContext(captured.spatialContext),
      localOrigin:
        captured.localOrigin &&
        (Object.freeze([...captured.localOrigin]) as readonly [number, number]),
      maximumIterations: captured.maximumIterations ?? 8,
      maximumThinningIterations: captured.maximumThinningIterations ?? 64
    };
    validateCapacity(
      id,
      'maximumIterations',
      options.maximumIterations,
      0,
      GPU_RASTER_SKELETON_NETWORK_MAXIMUM_ITERATIONS
    );
    validateCapacity(
      id,
      'maximumThinningIterations',
      options.maximumThinningIterations,
      1,
      GPU_RASTER_SKELETON_NETWORK_MAXIMUM_THINNING_ITERATIONS
    );
    const layout = planRoadEndpointStitching(id, grid, captured.tiles);
    packSkeletonNetworkParameters(id, {...options, grid});
    for (const group of layout.retraceGroups) {
      packSkeletonNetworkParameters(id, {...options, grid: getRoadRetraceGrid(grid, group)});
    }
    const parameters = captured.parameters;
    const identity = {id, contributor: ROAD_ENDPOINT_STITCHING_ID};
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    validateViewLength(id, 'parameters', parameters, SKELETON_NETWORK_PARAMETER_LENGTH);
    const output = captureRoadStitchingOutput(id, captured.output);
    const {topology, nodes, pieces, status} = output;
    const outputs: Record<string, GraphDataView> = {};
    for (const [name, view, format, length] of [
      ['topology.nodePositions', topology.nodePositions, 'float32x2', layout.nodeCapacity],
      ['topology.offsets', topology.offsets, 'uint32', layout.nodeCapacity + 1],
      ['topology.neighbors', topology.neighbors, 'uint32', 2 * layout.edgeCapacity],
      ['topology.weights', topology.weights, 'float32', 2 * layout.edgeCapacity],
      ['nodes.status.count', nodes.status.count, 'uint32', 1],
      ['pieces.status.count', pieces.status.count, 'uint32', 1],
      ...STATUS_FIELDS.map(name => [`status.${name}`, status[name], 'uint32', 1] as const)
    ] as const) {
      const path = `output.${name}`;
      validateSinglePackedView(view, [format], identity, path);
      validateViewLength(id, path, view, length);
      outputs[path] = view;
    }
    const inputs = {...layout.inputs, parameters};
    const statusWrites = Object.fromEntries(
      PUBLICATION_FIELDS.map(name => [`output.status.${name}`, status[name]])
    );
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, statusWrites, {strictAlignedBindings: true});
    validateDisjointWritableViews(
      id,
      {
        'output.status.converged': status.converged,
        'output.status.iterationLimitReached': status.iterationLimitReached
      },
      {strictAlignedBindings: true}
    );
    validateWritableBuffersDisjointFromReadOnly(id, statusWrites, {
      'output.topology.offsets': topology.offsets
    });

    this.estimatedCommandNodeCount =
      7 +
      4 * (layout.tiles.length + layout.retraceGroups.length) +
      layout.seams.length +
      FIXED_COMMAND_NODE_ALLOWANCE +
      layout.retraceGroups.reduce(
        (count, group) => count + getRoadRetraceCommandNodeEstimate(group, options),
        0
      );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.layout = layout;
    this.grid = grid;
    this.options = options;
    this.parameters = parameters;
    this.output = output;
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    this.outputTopology = Object.freeze({
      topology,
      nodes,
      pieces: Object.freeze({
        status: Object.freeze({count: pieces.status.count, overflow: status.overflow})
      }),
      status
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const id = this.id;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRequirement(id, graph.device.type === 'webgpu', 'graph.device must be WebGPU');
    validateRequirement(
      id,
      graph.device.limits.maxStorageBuffersPerShaderStage >= 8,
      'graph.device maxStorageBuffersPerShaderStage must be at least 8'
    );
    const largestRetrace = Math.max(
      0,
      ...this.layout.retraceGroups.map(group => group.width * group.height)
    );
    validateRasterStorageBindings(graph, id, this.views, {
      'tile attachment table': this.layout.seams.length ? 4 * this.layout.cellCount : 0,
      'stitched edge and CSR scratch': 8 * this.layout.edgeCapacity,
      'retraced edge candidates': 96 * largestRetrace
    });
    return getRoadEndpointStitchingNodes(
      graph,
      id,
      this.layout,
      this.grid,
      this.options,
      this.parameters,
      this.output
    );
  }
}

function captureRoadStitchingOutput(id: string, original: GPURoadEndpointStitchingOutput) {
  validateRequirement(
    id,
    original != null,
    'output must contain topology, nodes, pieces and status'
  );
  const {topology, nodes, pieces, status} = captureConstructionFields(original, [
    'topology',
    'nodes',
    'pieces',
    'status'
  ]);
  validateRequirement(
    id,
    topology != null,
    'output.topology must contain nodePositions, offsets, neighbors and weights'
  );
  validateRequirement(id, nodes != null, 'output.nodes must contain status');
  validateRequirement(id, pieces != null, 'output.pieces must contain status');
  validateRequirement(id, status != null, 'output.status must contain one-row uint32 views');
  const nodeFields = captureConstructionFields(nodes, ['status']);
  const pieceFields = captureConstructionFields(pieces, ['status']);
  validateRequirement(id, nodeFields.status != null, 'output.nodes.status must contain count');
  validateRequirement(id, pieceFields.status != null, 'output.pieces.status must contain count');
  return {
    topology: captureConstructionFields(topology, [
      'nodePositions',
      'offsets',
      'neighbors',
      'weights'
    ]),
    nodes: Object.freeze({
      status: captureWritableStatusFields(id, nodeFields.status, ['count'], 'output.nodes.status')
    }),
    pieces: {
      status: captureWritableStatusFields(id, pieceFields.status, ['count'], 'output.pieces.status')
    },
    status: captureWritableStatusFields(id, status, STATUS_FIELDS)
  };
}
