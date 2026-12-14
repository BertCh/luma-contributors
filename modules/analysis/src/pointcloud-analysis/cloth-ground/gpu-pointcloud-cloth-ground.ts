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
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {getTimeStepReductionShapes} from '../../analysis-core/adaptive-time-step/adaptive-time-step-nodes';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validatePointCloudPackedViews,
  validatePointCloudScratchBindings
} from '../operations/pointcloud-kernel-nodes';
import {
  validatePointCloudGrid,
  type PointCloudRasterGrid
} from '../operations/gpu-pointcloud-surfaces';
import {GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH} from '../operations/pointcloud-grid-parameters';
import {
  CLOTH_FIXED_NODE_COUNT,
  CLOTH_NODES_PER_ROUND,
  getPointCloudClothGroundNodes
} from './cloth-ground-nodes';
import {
  GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH,
  POINT_CLOUD_CLOTH_GROUND_ID,
  POINT_CLOUD_CLOTH_GROUND_MAXIMUM_POINT_COUNT
} from './cloth-ground-parameters';

export type GPUPointCloudClothGroundStatus = Required<
  GPUIterationStatusPort & GPUCompletenessStatusPort & GPUApproximationStatusPort
>;

export type GPUPointCloudClothGroundOutput = {
  /** Row-major cloth heights in the input's positive-up Z datum. Zero without usable support. */
  groundSurface: GraphDataView<'float32'>;
  /** One for a point within threshold of the cloth. Zero otherwise. Source-position row order. */
  groundMask: GraphDataView<'uint32'>;
  /** One for each admitted and classified point, including provisional labels on budget exit. */
  validity: GraphDataView<'uint32'>;
  /**
   * Named uint32 scalars. complete certifies classification to the stopping tolerance for all
   * eligible rows (including a valid empty result). approximation is one whenever a supported
   * cloth was estimated. Invalid cloth or grid settings clear all status words and labels.
   */
  status: GPUPointCloudClothGroundStatus;
};

export type GPUPointCloudClothGroundProps = {
  id?: string;
  /** Native planar coordinates in a common frame with the raster grid. */
  spatialContext?: GPUSpatialContext;
  /** Already calibrated positive-up XYZ, with Z in the datum and units desired for the output. */
  positions: GraphDataView<'float32x3'>;
  /** A nonzero entry admits the corresponding source row, subject to coordinate checks. */
  mask?: GraphDataView<'uint32'>;
  /** Fixed dimensions and storage row order of the raster. */
  grid: Pick<PointCloudRasterGrid, 'width' | 'height' | 'rowDirection'>;
  /** Current origin and cell size, packed with getGPUPointCloudGridParameterValues. */
  gridParameters: GraphDataView<'float32'>;
  /** Four packed float32 settings from getGPUPointCloudClothGroundParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** GPU relaxation sweep budget, [0, 256], default 128. Zero publishes the starting plane. */
  maximumIterations?: number;
  /** Caller-owned packed views. Point outputs have one row per input position. */
  output: GPUPointCloudClothGroundOutput;
};

const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'approximation'
] as const;
// The published reduction uses one block of 256 lanes and three shared scalar arrays.
const REDUCTION_WORKGROUP_SIZE = 256;
const REDUCTION_WORKGROUP_STORAGE_BYTES =
  3 * REDUCTION_WORKGROUP_SIZE * Uint32Array.BYTES_PER_ELEMENT;

/**
 * Drops a vertically constrained, overdamped cloth onto an inverted point cloud. Each occupied
 * cell supplies a collision height from its lowest admitted return. Four-neighbor springs can
 * bridge an elevated object or a gap. Empty cells have a fall boundary at the deepest inverted
 * collision in the grid. Each point is compared to the cloth in its containing cell.
 *
 * Admission requires finite XYZ, |Z| <= 2^120, finite float32 XY offsets from the grid origin,
 * a cell in the half-open grid, and a nonzero mask when supplied. The simulation and point
 * comparisons use heights relative to the occupied minimum. Float32 resolution of the relative
 * heights limits the minimum useful step across a large elevation range.
 *
 * Per-frame: positions, optional mask, packed cloth settings and packed grid origin and cell size.
 * Compile-time: grid dimensions and row direction, spatial context, maximumIterations, id,
 * view layouts and presence of the optional mask.
 */
export class GPUPointCloudClothGround implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly props;
  private readonly reductionShapes;

  constructor(inputProps: GPUPointCloudClothGroundProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'positions',
      'mask',
      'grid',
      'gridParameters',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const identifier = captured.id ?? POINT_CLOUD_CLOTH_GROUND_ID;
    this.id = identifier;
    validateRequirement(identifier, captured.grid != null, 'grid must be provided');
    validateRequirement(identifier, captured.output != null, 'output must be provided');
    const grid = captureConstructionFields(captured.grid, ['width', 'height', 'rowDirection']);
    const outputFields = captureConstructionFields(captured.output, [
      'groundSurface',
      'groundMask',
      'validity',
      'status'
    ]);
    validateRequirement(
      identifier,
      outputFields.status !== null && typeof outputFields.status === 'object',
      'output.status must provide five scalar views'
    );
    const output = Object.freeze({
      ...outputFields,
      status: captureWritableStatusFields(identifier, outputFields.status, STATUS_FIELDS)
    });
    const maximumIterations = captured.maximumIterations ?? 128;
    const props = Object.freeze({...captured, grid, output, maximumIterations});
    this.props = props;
    this.spatialContext = resolveGPUSpatialContext(identifier, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    // The shared validator also takes static affine values. This route reads the real affine
    // from gridParameters, so only the grid's dimensions and row direction are checked here.
    validatePointCloudGrid({...grid, origin: [0, 0], cellSize: 1}, identifier);
    validateCapacity(
      identifier,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ITERATIONS
    );
    validateSinglePackedView(props.positions, ['float32x3'], `${identifier} positions`);
    const pointCount = props.positions.length;
    const cellCount = grid.width * grid.height;
    validateCapacity(
      identifier,
      'positions row count',
      pointCount,
      0,
      POINT_CLOUD_CLOTH_GROUND_MAXIMUM_POINT_COUNT
    );
    validateSinglePackedView(props.parameters, ['float32'], `${identifier} parameters`);
    validateViewLength(
      identifier,
      'parameters',
      props.parameters,
      GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH
    );
    validateSinglePackedView(props.gridParameters, ['float32'], `${identifier} gridParameters`);
    validateViewLength(
      identifier,
      'gridParameters',
      props.gridParameters,
      GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH
    );
    if (props.mask !== undefined) {
      validateSinglePackedView(props.mask, ['uint32'], `${identifier} mask`);
      validateViewLength(identifier, 'mask', props.mask, pointCount);
    }
    validateSinglePackedView(
      output.groundSurface,
      ['float32'],
      `${identifier} output.groundSurface`
    );
    validateViewLength(identifier, 'output.groundSurface', output.groundSurface, cellCount);
    for (const [name, view, length] of [
      ['output.groundMask', output.groundMask, pointCount],
      ['output.validity', output.validity, pointCount],
      ...STATUS_FIELDS.map(field => [`output.status.${field}`, output.status[field], 1] as const)
    ] as const) {
      validateSinglePackedView(view, ['uint32'], `${identifier} ${name}`);
      validateViewLength(identifier, name, view, length);
    }
    const {groundSurface, groundMask, validity, status} = output;
    validatePointCloudPackedViews(
      identifier,
      {
        positions: props.positions,
        mask: props.mask,
        parameters: props.parameters,
        gridParameters: props.gridParameters
      },
      {groundSurface, groundMask, validity, ...status},
      [
        {outputs: {groundSurface}},
        {
          inputs: {positions: props.positions, parameters: props.parameters},
          outputs: {groundMask, validity}
        },
        {outputs: status}
      ]
    );
    this.reductionShapes = getTimeStepReductionShapes(cellCount);
    this.estimatedCommandNodeCount =
      CLOTH_FIXED_NODE_COUNT +
      this.reductionShapes.length +
      maximumIterations * (CLOTH_NODES_PER_ROUND + this.reductionShapes.length);
    validateCommandNodeBudget(identifier, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id: identifier, props, reductionShapes} = this;
    const {positions, mask, parameters, grid, gridParameters, output} = props;
    const {status, groundSurface, groundMask, validity} = output;
    const hasPointRows = positions.length > 0;
    if (!hasPointRows) {
      validateGraphViewsBelongToGraph(identifier, graph, [positions, mask, groundMask, validity]);
    }
    validateGraphChunkBindingRanges(graph, identifier, {
      ...(hasPointRows && {positions, mask, groundMask, validity}),
      parameters,
      gridParameters,
      groundSurface,
      ...status
    });
    validatePointCloudScratchBindings(graph, identifier, {
      'cloth cells, obstacle keys and reduction scratch': grid.width * grid.height * 4,
      'point-to-cell rows': positions.length * 4,
      'control and sweep dispatch rows': (1 + reductionShapes.length) * 12,
      'decision dispatch rows': props.maximumIterations * 12
    });
    validateRequirement(
      identifier,
      graph.device.limits.maxComputeWorkgroupSizeX >= REDUCTION_WORKGROUP_SIZE &&
        graph.device.limits.maxComputeInvocationsPerWorkgroup >= REDUCTION_WORKGROUP_SIZE &&
        graph.device.limits.maxComputeWorkgroupStorageSize >= REDUCTION_WORKGROUP_STORAGE_BYTES,
      `device must support ${REDUCTION_WORKGROUP_SIZE} invocations per workgroup and ${REDUCTION_WORKGROUP_STORAGE_BYTES} workgroup storage bytes for GPUReduction`
    );
    const requiredStorageBindings = hasPointRows || props.maximumIterations > 0 ? 7 : 6;
    validateRequirement(
      identifier,
      graph.device.limits.maxStorageBuffersPerShaderStage >= requiredStorageBindings,
      `device maxStorageBuffersPerShaderStage must be at least ${requiredStorageBindings} for sweeps and output publication`
    );
    return getPointCloudClothGroundNodes(graph, identifier, props, reductionShapes);
  }
}
