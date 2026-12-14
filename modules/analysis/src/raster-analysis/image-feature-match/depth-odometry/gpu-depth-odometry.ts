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
import type {
  GPUApproximationStatusPort,
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createDepthOdometryNodes} from './depth-odometry-nodes';
import {
  DEPTH_ODOMETRY_ID,
  DEPTH_ODOMETRY_MOMENT_LENGTH,
  DEPTH_ODOMETRY_PARAMETER_COUNT,
  DEPTH_ODOMETRY_TRANSFORM_LENGTH,
  MAXIMUM_DEPTH_ODOMETRY_IMAGE_AXIS,
  MAXIMUM_DEPTH_ODOMETRY_MATCH_COUNT
} from './depth-odometry-parameters';

type FloatView = GraphDataView<'float32'>;
type UIntView = GraphDataView<'uint32'>;

export type GPUDepthOdometryFrame = {
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** Flat (column, row) pairs in zero-based pixel-center coordinates, keyed by match row IDs. */
  coordinates: FloatView;
  /** Packed positive axial Z in common linear units, with identity calibration and optional validity. */
  depth: GPURasterBufferBand<'float32'>;
};

export type GPUDepthOdometryMatches = {
  leftRows: UIntView;
  rightRows: UIntView;
  status: {
    count: GPUStatusScalar;
    requiredCount?: GPUStatusScalar;
    overflow?: GPUStatusScalar;
  } & GPUCompletenessStatusPort &
    GPUCandidateStatusPort;
};

export type GPUDepthOdometryPose = {
  /** Row-major float32 3×4 [R | t], mapping the path's world frame into this camera. */
  transform: FloatView;
  validity: GPUStatusScalar;
};

export type GPUDepthOdometryOutput = {
  /** Row-major 3×4 [R | translation], mapping the first camera into the second camera. */
  relativeTransform: FloatView;
  /** One when a usable relative pose was found. */
  validity: GPUStatusScalar;
  /** Final support within the inlier radius. Zero when relative validity is zero. */
  inlierCount: GPUStatusScalar;
  /** World-to-camera extrinsic for the second camera, in the path's origin frame. */
  path: GPUDepthOdometryPose;
  drift?: {
    /** Distance between camera origins in depth units, then orientation error in radians. */
    values: FloatView;
    validity: GPUStatusScalar;
  };
  status: Required<
    Pick<
      GPUCompletenessStatusPort & GPUInvalidStatusPort & GPUApproximationStatusPort,
      'complete' | 'invalidCount' | 'approximation'
    >
  > & {
    /** One when the supplied match status or count indicates an unusable match list. */
    inputIncomplete: GPUStatusScalar;
  };
};

export type GPUDepthOdometryProps = {
  id?: string;
  first: GPUDepthOdometryFrame;
  second: GPUDepthOdometryFrame;
  /** A bounded match list such as GPUImageFeatureMatch.output.matches. */
  matches: GPUDepthOdometryMatches;
  /** Caller-owned parameter record from getGPUDepthOdometryParameterValues. */
  parameters: FloatView;
  /** Origin to first camera. Omit to use the first camera as the path origin. */
  previousPose?: GPUDepthOdometryPose;
  /** Known origin-to-second-camera extrinsic. Supply together with output.drift. */
  knownPose?: FloatView;
  /** Native linear camera coordinates with optional units. Raster coordinates are always pixels. */
  spatialContext?: GPUSpatialContext;
  output: GPUDepthOdometryOutput;
};

/**
 * Fits a rigid relative pose from matched pixel rows and their two aligned axial depths.
 * Camera axes are +X right, +Y down and +Z forward. Depth is read from the nearest texel
 * while unprojection uses the original (possibly fractional) pixel coordinates.
 *
 * Fits all usable pairs, performs one inlier refit, then recounts inliers against the returned
 * transform. Requires at least four pairs and full-rank centered cross-covariance at each stage.
 * Planar and poorly conditioned support is withheld by design. The mean cross-covariance
 * must have a Frobenius norm of at least 1e-16 in squared depth units. The fit is approximate
 * and sensitive to outliers that prevent the initial fit from finding a usable consensus.
 *
 * Compile-time: view shapes and optional ports, both grids and spatial context.
 * Per-frame: the contents of every input view, including intrinsics, match status and prior path.
 */
export class GPUDepthOdometry implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: DepthOdometryPlan;

  constructor(props: GPUDepthOdometryProps) {
    this.plan = resolveDepthOdometryProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputs, outputs, levelRows} = this.plan;
    validateRequirement(id, graph.device.type === 'webgpu', 'graph.device must support WebGPU');
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'match moment scratch',
      levelRows[0] * DEPTH_ODOMETRY_MOMENT_LENGTH * Float32Array.BYTES_PER_ELEMENT,
      'reduce matches capacity'
    );
    return createDepthOdometryNodes(graph, this.plan);
  }
}

const MATCH_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'candidateOverflow'
] as const;
const OUTPUT_STATUS_FIELDS = [
  'complete',
  'invalidCount',
  'inputIncomplete',
  'approximation'
] as const;

function checkDepthOdometryView<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateViewLength(id, name, view, length);
  validateSinglePackedView(view, [format], {id, contributor: 'GPUDepthOdometry'}, name);
  return view;
}

function captureDepthOdometryFrame(id: string, name: string, frame: GPUDepthOdometryFrame) {
  validateRequirement(id, Boolean(frame), `${name} must supply grid, coordinates and depth`);
  const {grid, coordinates, depth} = captureConstructionFields(frame, [
    'grid',
    'coordinates',
    'depth'
  ]);
  validateRequirement(id, Boolean(grid), `${name}.grid must supply width and height`);
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, `${name}.grid.width`, width, 1, MAXIMUM_DEPTH_ODOMETRY_IMAGE_AXIS);
  validateCapacity(id, `${name}.grid.height`, height, 1, MAXIMUM_DEPTH_ODOMETRY_IMAGE_AXIS);
  const pointCount = (coordinates?.length ?? 0) / 2;
  validateCapacity(
    id,
    `${name}.coordinates point count (two words per point)`,
    pointCount,
    1,
    MAXIMUM_DEPTH_ODOMETRY_MATCH_COUNT
  );
  checkDepthOdometryView(id, `${name}.coordinates`, coordinates, 'float32', pointCount * 2);
  validateRequirement(id, Boolean(depth), `${name}.depth must be a float32 buffer band`);
  const {format, storage, validity, scale, offset, noDataValue} = captureConstructionFields(depth, [
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    format === 'float32' && storage?.kind === 'buffer',
    `${name}.depth must be a float32 buffer band`
  );
  validateRequirement(
    id,
    (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
    `${name}.depth.scale and offset must be identity (1 and 0)`
  );
  validateRequirement(
    id,
    noDataValue === undefined,
    `${name}.depth.noDataValue must be undefined and missing depth must use validity`
  );
  const values = checkDepthOdometryView(
    id,
    `${name}.depth.storage.values`,
    storage.values,
    'float32',
    width * height
  );
  if (validity !== undefined) {
    checkDepthOdometryView(id, `${name}.depth.validity`, validity, 'uint32', width * height);
  }
  return {width, height, pointCount, coordinates, values, validity};
}

function captureDepthOdometryPose(id: string, name: string, pose: GPUDepthOdometryPose) {
  validateRequirement(id, Boolean(pose), `${name} must supply transform and validity`);
  const {transform, validity} = captureConstructionFields(pose, ['transform', 'validity']);
  checkDepthOdometryView(
    id,
    `${name}.transform`,
    transform,
    'float32',
    DEPTH_ODOMETRY_TRANSFORM_LENGTH
  );
  checkDepthOdometryView(id, `${name}.validity`, validity, 'uint32', 1);
  return {transform, validity};
}

function resolveDepthOdometryProps(props: GPUDepthOdometryProps) {
  const {
    id = DEPTH_ODOMETRY_ID,
    first,
    second,
    matches,
    parameters,
    previousPose,
    knownPose,
    spatialContext,
    output
  } = captureConstructionFields(props, [
    'id',
    'first',
    'second',
    'matches',
    'parameters',
    'previousPose',
    'knownPose',
    'spatialContext',
    'output'
  ]);
  const context = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native']
  });
  validateRequirement(
    id,
    !context.frame && !context.datum,
    'spatialContext must describe a local camera with no projected frame or datum'
  );
  const firstFrame = captureDepthOdometryFrame(id, 'first', first);
  const secondFrame = captureDepthOdometryFrame(id, 'second', second);
  validateRequirement(
    id,
    Boolean(matches),
    'matches must supply leftRows, rightRows and status.count'
  );
  const {
    leftRows,
    rightRows,
    status: matchStatus
  } = captureConstructionFields(matches, ['leftRows', 'rightRows', 'status']);
  const matchCapacity = leftRows?.length ?? 0;
  validateCapacity(
    id,
    'matches.leftRows length',
    matchCapacity,
    1,
    MAXIMUM_DEPTH_ODOMETRY_MATCH_COUNT
  );
  checkDepthOdometryView(id, 'matches.leftRows', leftRows, 'uint32', matchCapacity);
  checkDepthOdometryView(id, 'matches.rightRows', rightRows, 'uint32', matchCapacity);
  validateRequirement(id, Boolean(matchStatus), 'matches.status must supply count');
  const matchEvidence = captureConstructionFields(matchStatus, MATCH_STATUS_FIELDS);
  checkDepthOdometryView(id, 'matches.status.count', matchEvidence.count, 'uint32', 1);
  for (const field of MATCH_STATUS_FIELDS.slice(1)) {
    const view = matchEvidence[field];
    if (view !== undefined)
      checkDepthOdometryView(id, `matches.status.${field}`, view, 'uint32', 1);
  }
  checkDepthOdometryView(id, 'parameters', parameters, 'float32', DEPTH_ODOMETRY_PARAMETER_COUNT);
  const previous =
    previousPose === undefined
      ? undefined
      : captureDepthOdometryPose(id, 'previousPose', previousPose);

  validateRequirement(
    id,
    Boolean(output),
    'output must supply relativeTransform, validity, inlierCount, path and status'
  );
  const {relativeTransform, validity, inlierCount, path, drift, status} = captureConstructionFields(
    output,
    ['relativeTransform', 'validity', 'inlierCount', 'path', 'drift', 'status']
  );
  checkDepthOdometryView(
    id,
    'output.relativeTransform',
    relativeTransform,
    'float32',
    DEPTH_ODOMETRY_TRANSFORM_LENGTH
  );
  checkDepthOdometryView(id, 'output.validity', validity, 'uint32', 1);
  checkDepthOdometryView(id, 'output.inlierCount', inlierCount, 'uint32', 1);
  const outputPath = captureDepthOdometryPose(id, 'output.path', path);
  validateRequirement(
    id,
    Boolean(status),
    'output.status must supply complete, invalidCount, inputIncomplete and approximation'
  );
  const outputStatus = captureWritableStatusFields(id, status, OUTPUT_STATUS_FIELDS);
  for (const name of OUTPUT_STATUS_FIELDS) {
    checkDepthOdometryView(id, `output.status.${name}`, outputStatus[name], 'uint32', 1);
  }
  validateRequirement(
    id,
    (drift !== undefined) === (knownPose !== undefined),
    'knownPose and output.drift must be supplied together'
  );
  let outputDrift: GPUDepthOdometryOutput['drift'];
  if (knownPose !== undefined && drift !== undefined) {
    validateRequirement(id, Boolean(drift), 'output.drift must supply values and validity');
    outputDrift = captureConstructionFields(drift, ['values', 'validity']);
    checkDepthOdometryView(id, 'knownPose', knownPose, 'float32', DEPTH_ODOMETRY_TRANSFORM_LENGTH);
    checkDepthOdometryView(id, 'output.drift.values', outputDrift.values, 'float32', 2);
    checkDepthOdometryView(id, 'output.drift.validity', outputDrift.validity, 'uint32', 1);
  }

  const inputs = {
    'first.coordinates': firstFrame.coordinates,
    'first.depth.values': firstFrame.values,
    'first.depth.validity': firstFrame.validity,
    'second.coordinates': secondFrame.coordinates,
    'second.depth.values': secondFrame.values,
    'second.depth.validity': secondFrame.validity,
    'matches.leftRows': leftRows,
    'matches.rightRows': rightRows,
    'matches.status.count': matchEvidence.count,
    'matches.status.requiredCount': matchEvidence.requiredCount,
    'matches.status.overflow': matchEvidence.overflow,
    'matches.status.complete': matchEvidence.complete,
    'matches.status.candidateOverflow': matchEvidence.candidateOverflow,
    parameters,
    'previousPose.transform': previous?.transform,
    'previousPose.validity': previous?.validity,
    knownPose
  };
  const pathOutputs = {
    'output.path.transform': outputPath.transform,
    'output.path.validity': outputPath.validity
  };
  const driftOutputs = {
    'output.drift.values': outputDrift?.values,
    'output.drift.validity': outputDrift?.validity
  };
  const diagnosticOutputs = {
    'output.status.invalidCount': outputStatus.invalidCount,
    'output.status.inputIncomplete': outputStatus.inputIncomplete,
    'output.status.approximation': outputStatus.approximation
  };
  const completeOutput = {'output.status.complete': outputStatus.complete};
  const outputs = {
    'output.relativeTransform': relativeTransform,
    'output.validity': validity,
    'output.inlierCount': inlierCount,
    ...pathOutputs,
    ...driftOutputs,
    ...diagnosticOutputs,
    ...completeOutput
  };
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  validateDisjointWritableViews(id, {
    'output.relativeTransform': relativeTransform,
    'output.validity': validity,
    'output.inlierCount': inlierCount
  });
  validateDisjointWritableViews(id, diagnosticOutputs);
  const pathWrites = outputDrift ? pathOutputs : {...pathOutputs, ...completeOutput};
  validateDisjointWritableViews(id, pathWrites);
  validateWritableBuffersDisjointFromReadOnly(id, pathWrites, {
    'output.relativeTransform': relativeTransform,
    'output.validity': validity
  });
  if (outputDrift) {
    const driftWrites = {...driftOutputs, ...completeOutput};
    validateDisjointWritableViews(id, driftWrites);
    validateWritableBuffersDisjointFromReadOnly(id, driftWrites, pathOutputs);
  }
  validateWritableBuffersDisjointFromReadOnly(id, diagnosticOutputs, {'output.validity': validity});

  const levelRows = [matchCapacity];
  while (levelRows[levelRows.length - 1] > 1) {
    levelRows.push(Math.ceil(levelRows[levelRows.length - 1] / 2));
  }
  // Three moment trees, two fits, one header, two lifts and three or four publications.
  const estimatedCommandNodeCount = 8 + 3 * levelRows.length + Number(Boolean(outputDrift));
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    first: firstFrame,
    second: secondFrame,
    leftRows,
    rightRows,
    matchEvidence,
    parameters,
    previousPose: previous,
    knownPose,
    inputs,
    outputs,
    levelRows,
    estimatedCommandNodeCount,
    output: {
      relativeTransform,
      validity,
      inlierCount,
      path: outputPath,
      drift: outputDrift,
      status: outputStatus
    }
  };
}

export type DepthOdometryPlan = ReturnType<typeof resolveDepthOdometryProps>;
