// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {SKYLINE_PARTIAL_WIDTH, SKYLINE_WORKGROUP_SIZE} from './skyline-camera-pose-kernels';
import {createSkylineCameraPoseNodes} from './skyline-camera-pose-nodes';
import {
  GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH,
  MAXIMUM_EXACT_SKYLINE_COUNT,
  MAXIMUM_SKYLINE_INVOCATIONS,
  MINIMUM_SKYLINE_COLUMNS,
  SKYLINE_CAMERA_POSE_ID,
  validateSkylineGrid,
  validateSkylineHorizon,
  type GPUSkylineCameraPoseGrid
} from './skyline-camera-pose-parameters';

type CandidateStatus = Required<
  Pick<GPUCompactOutput['status'], 'count' | 'requiredCount' | 'overflow'>
>;

export type GPUSkylineCameraPoseOutput = {
  /** Lowest grid cost at each yaw across pitch, roll and FOV, or NaN if that yaw is unusable. */
  yawCosts: GraphDataView<'float32'>;
  /** Optional lowest-ID cell attaining each yaw cost, or 0xffffffff for an unusable yaw. */
  yawBestIds?: GraphDataView<'uint32'>;
  /** Optional audit output: mean truncated L1 row error in pixels per grid cell, or NaN if unusable. */
  scores?: GraphDataView<'float32'>;
  candidates: {
    /** Flat grid indices in increasing cost order. Exact ties use increasing grid index. */
    ids: GraphDataView<'uint32'>;
    /** requiredCount is the lesser of maximumCandidates and the number of usable grid cells. */
    status: CandidateStatus;
  };
};

export type GPUSkylineCameraPoseProps = {
  id?: string;
  /** Device used for construction-time preflight and for the graph. */
  device: Device;
  grid: GPUSkylineCameraPoseGrid;
  /** Photo row at each column center (column + 0.5), measured down from the upper image edge.
   * Rows outside [0, imageHeight) and nonfinite rows are excluded. */
  skylineRows: GraphDataView<'float32'>;
  /** One observer's packed GPUPointHorizonProfile skylineAngle slice, in degrees.
   * Azimuth increases clockwise from grid north. Nonfinite values and angles outside (-90, 90)
   * mark unavailable DEM samples. */
  horizonAngles: GraphDataView<'float32'>;
  /** Full turn azimuth division, even when horizonAngles holds a smaller window. */
  azimuthCount: number;
  /** Packed by getGPUSkylineCameraPoseParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Requested shortlist size before applying output.candidates.ids capacity. */
  maximumCandidates: number;
  output: GPUSkylineCameraPoseOutput;
};

/** Upper bound for the published stable sort: eight digits (histogram, hierarchical scan,
 * scatter per digit), or one small-sort pass. A uint32 scan needs at most four levels. */
const SKYLINE_SORT_NODE_ALLOWANCE = 96;
/** Fill, column scoring, rank generation, shortlist publication, yaw publication. */
const SKYLINE_FIXED_NODE_COUNT = 5;
/** luma.gl's stable radix sort and scan use 256-lane workgroups. */
const SKYLINE_SORT_WORKGROUP_SIZE = 256;
/** The published local sort can hold two uint32 arrays of 256 rows. */
const SKYLINE_WORKGROUP_STORAGE_BYTES =
  2 * SKYLINE_SORT_WORKGROUP_SIZE * Uint32Array.BYTES_PER_ELEMENT;
/** The rank and shortlist publication passes may each bind six storage views. */
const SKYLINE_MAXIMUM_STORAGE_BINDINGS = 6;
const CANDIDATE_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;

/**
 * Exhaustively scores a pinhole-camera pose grid against a fixed observer's DEM horizon.
 *
 * A fixed-order tiled reduction scores all usable photo columns in parallel. The score is the
 * mean truncated absolute row error in pixels for sky-to-terrain crossings. A missing DEM
 * interpolation or an unverified cross-bin extrapolation costs the cutoff. A candidate needs at least four DEM-supported columns and the requested overlap
 * fraction. The graph publishes a stable top shortlist and one minimum per yaw. The caller may
 * feed those results to `polishSkylineCameraPose` for bounded float64 refinement and confidence.
 *
 * Compile-time: device, grid counts, view shapes and identities, azimuth topology and
 * maximumCandidates. Per-frame: skyline rows, horizon angles and window origin, axis starts and steps, image height,
 * truncation and overlap, via the parameters view. Only candidate IDs below status.count are live.
 */
export class GPUSkylineCameraPose implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUSkylineCameraPoseProps;
  private readonly cellCount: number;
  private readonly tileCounts: readonly number[];
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(input: GPUSkylineCameraPoseProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'device',
      'grid',
      'skylineRows',
      'horizonAngles',
      'azimuthCount',
      'parameters',
      'maximumCandidates',
      'output'
    ]);
    const id = captured.id ?? SKYLINE_CAMERA_POSE_ID;
    this.id = id;
    const identity = {id, contributor: SKYLINE_CAMERA_POSE_ID};
    const {device, skylineRows, horizonAngles, azimuthCount, parameters, maximumCandidates} =
      captured;
    validateRequirement(id, Boolean(captured.grid), 'grid must provide the four grid counts');
    const grid = captureConstructionFields(captured.grid, [
      'yawCount',
      'pitchCount',
      'rollCount',
      'fieldOfViewCount'
    ]);
    this.cellCount = validateSkylineGrid(id, grid);
    validateRequirement(id, Boolean(device?.limits), 'device must provide WebGPU limits');
    validateCapacity(id, 'maximumCandidates', maximumCandidates, 1, this.cellCount);
    validateSinglePackedView(skylineRows, ['float32'], identity, 'skylineRows');
    validateCapacity(
      id,
      'skylineRows length',
      skylineRows.length,
      MINIMUM_SKYLINE_COLUMNS,
      MAXIMUM_EXACT_SKYLINE_COUNT
    );
    validateSinglePackedView(horizonAngles, ['float32'], identity, 'horizonAngles');
    validateSkylineHorizon(id, azimuthCount, horizonAngles.length);
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    validateViewLength(
      identity,
      'parameters',
      parameters,
      GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH
    );

    validateRequirement(
      id,
      Boolean(captured.output),
      'output must provide yawCosts and candidates views'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'candidates',
      'scores',
      'yawCosts',
      'yawBestIds'
    ]);
    validateRequirement(
      id,
      Boolean(outputFields.candidates),
      'output.candidates must provide ids and status views'
    );
    const candidateFields = captureConstructionFields(outputFields.candidates, ['ids', 'status']);
    const inputStatus = candidateFields.status;
    validateRequirement(
      id,
      Boolean(inputStatus),
      'output.candidates.status must provide count, requiredCount and overflow uint32 views'
    );
    validateStatusFields(
      id,
      inputStatus,
      CANDIDATE_STATUS_FIELDS,
      name =>
        `output.candidates.status.${String(name)} is unsupported; expected count, requiredCount or overflow`
    );
    const candidates = {
      ids: candidateFields.ids,
      status: captureConstructionFields(inputStatus, CANDIDATE_STATUS_FIELDS)
    };
    validateCompactOutput(identity, candidates, 'output.candidates');
    validateSinglePackedView(
      candidates.status.requiredCount,
      ['uint32'],
      identity,
      'output.candidates.status.requiredCount'
    );
    validateCapacity(id, 'output.candidates.ids length', candidates.ids.length, 1, this.cellCount);
    const {scores, yawCosts, yawBestIds} = outputFields;
    validateSinglePackedView(yawCosts, ['float32'], identity, 'output.yawCosts');
    validateViewLength(identity, 'output.yawCosts', yawCosts, grid.yawCount);
    if (yawBestIds !== undefined) {
      validateSinglePackedView(yawBestIds, ['uint32'], identity, 'output.yawBestIds');
      validateViewLength(identity, 'output.yawBestIds', yawBestIds, grid.yawCount);
    }
    if (scores !== undefined) {
      validateSinglePackedView(scores, ['float32'], identity, 'output.scores');
      validateViewLength(identity, 'output.scores', scores, this.cellCount);
    }
    const inputs = {skylineRows, horizonAngles, parameters};
    const shortlistOutputs = {
      'output.candidates.ids': candidates.ids,
      'output.candidates.status.count': candidates.status.count,
      'output.candidates.status.requiredCount': candidates.status.requiredCount,
      'output.candidates.status.overflow': candidates.status.overflow
    };
    const outputs = {
      ...shortlistOutputs,
      'output.yawCosts': yawCosts,
      'output.yawBestIds': yawBestIds,
      'output.scores': scores
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, shortlistOutputs, {strictAlignedBindings: true});
    this.bindingViews = {...inputs, ...outputs};
    for (const [name, view] of Object.entries(this.bindingViews)) {
      if (!view) continue;
      const prefixBytes = getViewElementOffset(view) * Uint32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        prefixBytes + view.length * view.rowByteLength,
        'reduce the view length'
      );
    }

    const tileCounts = [Math.ceil(skylineRows.length / SKYLINE_WORKGROUP_SIZE)];
    while (tileCounts[tileCounts.length - 1] > 1) {
      tileCounts.push(Math.ceil(tileCounts[tileCounts.length - 1] / SKYLINE_WORKGROUP_SIZE));
    }
    this.tileCounts = tileCounts;
    const firstPassGroups = this.cellCount * tileCounts[0];
    validateMaximumCount(
      id,
      'grid cell count times padded skylineRows length',
      firstPassGroups * SKYLINE_WORKGROUP_SIZE,
      MAXIMUM_SKYLINE_INVOCATIONS
    );
    validateMaximumCount(
      id,
      'score workgroup count',
      firstPassGroups,
      device.limits.maxComputeWorkgroupsPerDimension ** 3,
      'device.limits.maxComputeWorkgroupsPerDimension'
    );
    for (const [limit, required] of [
      ['maxComputeWorkgroupSizeX', SKYLINE_SORT_WORKGROUP_SIZE],
      ['maxComputeInvocationsPerWorkgroup', SKYLINE_SORT_WORKGROUP_SIZE],
      ['maxComputeWorkgroupStorageSize', SKYLINE_WORKGROUP_STORAGE_BYTES],
      ['maxStorageBuffersPerShaderStage', SKYLINE_MAXIMUM_STORAGE_BINDINGS]
    ] as const) {
      validateRequirement(
        id,
        device.limits[limit] >= required,
        `device.limits.${limit} must be at least ${required}`
      );
    }
    // The score tiles are at least three times as wide as a sort key, and bound all scratch sizes.
    const scoreBytes = firstPassGroups * SKYLINE_PARTIAL_WIDTH * Float32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      device,
      id,
      'grid × skylineRows score scratch',
      scoreBytes,
      'reduce the grid counts or skylineRows length'
    );
    validateMaximumCount(
      id,
      'grid × skylineRows score scratch bytes',
      scoreBytes,
      device.limits.maxBufferSize,
      'device.limits.maxBufferSize'
    );
    this.estimatedCommandNodeCount =
      SKYLINE_FIXED_NODE_COUNT +
      tileCounts.length -
      1 +
      SKYLINE_SORT_NODE_ALLOWANCE +
      (yawBestIds ? 2 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = {...captured, id, grid, output: {candidates, yawCosts, yawBestIds, scores}};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateRequirement(
      this.id,
      this.props.device === graph.device,
      'device must be the target graph device'
    );
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    return createSkylineCameraPoseNodes(
      graph,
      this.id,
      this.props,
      this.cellCount,
      this.tileCounts
    );
  }
}
