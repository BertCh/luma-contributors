// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {createGPUSpatialFrameFromCRS} from '../../analysis-core/contracts/spatial-frame-crs';
import type {
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../object-boxes-3d/object-box-record';
import {createMultiCameraAssociationNodes} from './multi-camera-association-nodes';
import {
  getGPUMultiCameraAssociationTrackStateWordCount,
  GPU_MULTI_CAMERA_CALIBRATION_LAYOUT,
  GPU_MULTI_CAMERA_DETECTION_LAYOUT,
  GPU_MULTI_CAMERA_TRACK_LAYOUT,
  GROUP_FIXED_WORDS,
  GROUP_HEADER_WORDS,
  TRACK_STATE_RESIDUAL_WORDS,
  OBSERVATION_WORDS,
  REPORT_HEADER_WORDS
} from './multi-camera-association-layout';
import {
  GPU_MULTI_CAMERA_MAXIMUM_CAMERA_COUNT,
  GPU_MULTI_CAMERA_MAXIMUM_DETECTION_COUNT,
  GPU_MULTI_CAMERA_MAXIMUM_EMBEDDING_DIMENSION,
  GPU_MULTI_CAMERA_MAXIMUM_TRACK_COUNT,
  GPU_MULTI_CAMERA_PARAMETER_LAYOUT,
  MAXIMUM_IMAGE_AXIS,
  MULTI_CAMERA_ASSOCIATION_ID
} from './multi-camera-association-parameters';

export type GPUMultiCameraAssociationCamera = {
  width: number;
  height: number;
  /** Packed GPU_MULTI_CAMERA_DETECTION_LAYOUT rows, in camera-local slot order. */
  detections?: GraphDataView<'uint32'>;
  /** Packed SP-OBJ3D-01 records. When also supplying detections, align the same object to the same slot. */
  objectBoxes?: GraphDataView<'uint32'>;
  /** Packed [slot, component] pooled features. All-zero rows omit appearance. */
  embeddings?: GraphDataView<'float32'>;
  /** Optional aligned camera Z in metres for centre visibility. Finite positive words provide evidence. */
  occlusionDepth?: GraphDataView<'float32'>;
};

const REQUIRED_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'unresolvedCount',
  'iterationLimitReached',
  'complete',
  'converged'
] as const;
const STATUS_FIELDS = [...REQUIRED_STATUS_FIELDS, 'candidateOverflow'] as const;

export type GPUMultiCameraAssociationOutput = {
  /** Fixed detection slots in camera order, then local slot order. Unassigned rows are 0xffffffff. */
  objectIds: GraphDataView<'uint32'>;
  /** One when the corresponding objectIds word names a live track. */
  validity: GraphDataView<'uint32'>;
  /** Fixed sparse track table in slot order, using GPU_MULTI_CAMERA_TRACK_LAYOUT. */
  tracks: GraphDataView<'uint32'>;
  /** Flattened [track slot, camera], containing a flattened detection row or 0xffffffff. */
  membership: GraphDataView<'uint32'>;
  /**
   * Optional v1 fused boxes in the pose target frame, one record per track slot.
   * Only metric members of the current frame contribute. A missing shape has a missing object ID.
   * Use the frameStamp input as frame metadata and tracks.missedFrames for track age.
   */
  boxes?: GraphDataView<'uint32'>;
  /** Flattened [track slot, camera], using GPU_MULTI_CAMERA_VISIBILITY. */
  visibility: GraphDataView<'uint32'>;
  /**
   * count is live tracks, requiredCount includes localized new groups dropped at the capacity/ID limit.
   * invalidCount counts enabled malformed observation slots and unresolvedCount counts usable but
   * unassigned observations. complete certifies assignment of usable observations, valid inputs,
   * no recorded input loss or numerical iteration exhaustion, and any supplied inputComplete certificate.
   * Inspect the optional box records for their geometric status and flags.
   * converged is one when no attempted DLT solve exhausted its sweep budget.
   * candidateOverflow reports capacity loss recorded by SP-OBJ3D-01 records of available cameras.
   */
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof REQUIRED_STATUS_FIELDS)[number]>> &
    Pick<GPUBoundedResultStatusPort, 'candidateOverflow'>;
};

export type GPUMultiCameraAssociationProps = {
  id?: string;
  cameras: readonly GPUMultiCameraAssociationCamera[];
  /** Legacy packed rows. Prefer separate cameraToRig/cameraToWorld and intrinsics views. */
  calibration?: GraphDataView<'float32'>;
  /** Shared row-major 3×4 pose records in camera order, mapping camera coordinates to a stable rig. */
  cameraToRig?: GraphDataView<'float32'>;
  /** Shared row-major 3×4 pose records in camera order, mapping camera coordinates to world. */
  cameraToWorld?: GraphDataView<'float32'>;
  /** Shared zero-skew, integer-centre pinhole records. Accepts flat float32 or float32x4 rows. */
  intrinsics?: GraphDataView<'float32' | 'float32x4'>;
  /** Shared four-word frame stamp. When supplied its frame index governs ageing. */
  frameStamp?: GraphDataView<'uint32'>;
  /**
   * One uint32 word per camera. Bind GPUCameraRigFrames output.cameraValidity directly.
   * Zero skips that camera, one admits it, and any other word clears completeness.
   * When omitted, 16-float rows imply all cameras are available and 17-float rows use their final word.
   */
  cameraValidity?: GraphDataView<'uint32'>;
  /** Shared output frame, local Cartesian metric in metres. Keep this frame stable across submissions. */
  spatialContext?: GPUSpatialContext;
  /** Caller-updated packed uint32 settings from getGPUMultiCameraAssociationParameterValues. */
  parameters: GraphDataView<'uint32'>;
  /** All supplied descriptors share this dimension and feature space. Defaults to zero. */
  embeddingDimension?: number;
  trackCapacity: number;
  /**
   * Caller-owned non-transient read/write state. Start with all words zero; preserve it between
   * ordered frame submissions. Each state buffer must have one writer and one track capacity/layout.
   * Allocate with getGPUMultiCameraAssociationTrackStateWordCount for sub-ULP temporal matching.
   * Earlier state allocations remain usable at float32 world-centre precision.
   * Do not use it as a published track table.
   */
  trackState: GraphDataView<'uint32'>;
  /** Optional aggregate upstream completeness. Values other than one suppress the certificate. */
  inputComplete?: GPUStatusScalar;
  output: GPUMultiCameraAssociationOutput;
};

/**
 * Reference-tier, fixed-capacity exhaustive association across calibrated cameras. Forms
 * groups by increasing gated pair cost, with ties broken by source row pair. An uninformative
 * bearing pair is allowed within a group when the combined fit passes every member's gates.
 * It matches groups to retained tracks in a second greedy pass by cost, group row, then track slot.
 * Track centres hold through bearing-only matches and through misses until expiry.
 *
 * Compile-time: capacities, camera sizes, spatial context and view topology.
 * Per-frame: input view contents, including settings, calibration, availability and occluder depth.
 * Each synchronized frame set supplies a GPU frame stamp or an elapsed frame gap through the parameter view.
 */
export class GPUMultiCameraAssociation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: MultiCameraAssociationPlan;

  constructor(props: GPUMultiCameraAssociationProps) {
    this.plan = resolveMultiCameraAssociationProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputViews, outputViews, detectionCount, trackCapacity, embeddingDimension} =
      this.plan;
    const {device} = graph;
    const views = {...inputViews, ...outputViews};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateMaximumCount(id, 'storage bindings', 8, device.limits.maxStorageBuffersPerShaderStage);
    for (const [name, view] of Object.entries(views)) {
      if (!view) continue;
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
      validateMaximumCount(
        id,
        `${name} buffer bytes`,
        view.buffer.byteLength,
        device.limits.maxBufferSize
      );
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        4 * getViewElementOffset(view) + view.length * view.rowByteLength,
        'use a smaller view'
      );
    }
    const maximumScratchWords = Math.max(
      detectionCount * OBSERVATION_WORDS,
      detectionCount * embeddingDimension,
      detectionCount * detectionCount,
      detectionCount * trackCapacity,
      GROUP_HEADER_WORDS + detectionCount * (GROUP_FIXED_WORDS + this.plan.cameras.length),
      REPORT_HEADER_WORDS + detectionCount + trackCapacity,
      this.plan.output.boxes ? detectionCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords : 0
    );
    validateMaximumCount(
      id,
      'scratch buffer bytes',
      maximumScratchWords * 4,
      device.limits.maxBufferSize
    );
    validateGPUStorageBindingByteLength(
      device,
      id,
      'association scratch',
      maximumScratchWords * 4,
      'reduce the detection count, track capacity or embedding dimension'
    );
    return createMultiCameraAssociationNodes(graph, this.plan);
  }
}

export type MultiCameraAssociationPlan = ReturnType<typeof resolveMultiCameraAssociationProps>;

// Each 32-bit published radix sort has eight passes with at most seven nodes per pass.
const SORT_NODE_ALLOWANCE = 56;
// Delegated transform diagnostics and merge, including parameter uploads and scan.
const BOX_TRANSFORM_NODE_ALLOWANCE = 18;

function resolveMultiCameraAssociationProps(props: GPUMultiCameraAssociationProps) {
  const {
    id = MULTI_CAMERA_ASSOCIATION_ID,
    cameras,
    calibration,
    cameraToRig,
    cameraToWorld,
    intrinsics,
    cameraValidity,
    frameStamp,
    spatialContext,
    parameters,
    embeddingDimension = 0,
    trackCapacity,
    trackState,
    inputComplete,
    output
  } = captureConstructionFields(props, [
    'id',
    'cameras',
    'calibration',
    'cameraToRig',
    'cameraToWorld',
    'intrinsics',
    'cameraValidity',
    'frameStamp',
    'spatialContext',
    'parameters',
    'embeddingDimension',
    'trackCapacity',
    'trackState',
    'inputComplete',
    'output'
  ]);
  validateRequirement(
    id,
    Array.isArray(cameras),
    'cameras must be an array of calibrated camera ports'
  );
  const suppliedCameraCount = cameras.length;
  validateCapacity(
    id,
    'cameras.length',
    suppliedCameraCount,
    1,
    GPU_MULTI_CAMERA_MAXIMUM_CAMERA_COUNT
  );
  const cameraSnapshot = Array.from(
    {length: suppliedCameraCount},
    (_, cameraIndex) => cameras[cameraIndex]
  );
  const cameraCount = cameraSnapshot.length;
  validateCapacity(id, 'trackCapacity', trackCapacity, 1, GPU_MULTI_CAMERA_MAXIMUM_TRACK_COUNT);
  validateCapacity(
    id,
    'embeddingDimension',
    embeddingDimension,
    0,
    GPU_MULTI_CAMERA_MAXIMUM_EMBEDDING_DIMENSION
  );
  const context = spatialContext && snapshotConstructionSpatialContext(spatialContext);
  resolveGPUSpatialContext(
    `${id} spatialContext`,
    {
      ...(context ?? {coordinateSpace: 'planar', metric: 'native'}),
      units: context?.units === undefined ? 'meters' : context.units
    },
    {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      units: ['meters'],
      measure: 'distance'
    }
  );
  const frame = context?.frame;
  const unit = frame?.unit;
  if (unit && unit.metersPerUnit === undefined) {
    validateRequirement(
      id,
      /^(?:m|metre|metres|meter|meters)$/i.test(unit.name.trim()),
      'spatialContext frame unit ' + unit.name + ' must identify metres or have metersPerUnit 1'
    );
  }
  if (frame?.crs?.trim().startsWith('+')) {
    const declaredUnit = createGPUSpatialFrameFromCRS(frame.crs).unit;
    validateRequirement(
      id,
      !declaredUnit || declaredUnit.metersPerUnit === 1,
      'spatialContext frame CRS unit ' + declaredUnit?.name + ' must be metres'
    );
  }
  const geometry = resolveCameraGeometry(
    id,
    cameraCount,
    calibration,
    cameraToRig,
    cameraToWorld,
    intrinsics
  );
  if (frameStamp !== undefined)
    checkView(id, 'frameStamp', frameStamp, 'uint32', GPU_FRAME_STAMP_LAYOUT.wordCount);
  if (cameraValidity !== undefined)
    checkView(id, 'cameraValidity', cameraValidity, 'uint32', cameraCount);
  checkView(id, 'parameters', parameters, 'uint32', GPU_MULTI_CAMERA_PARAMETER_LAYOUT.wordCount);
  validateSinglePackedView(
    trackState,
    ['uint32'],
    {id, contributor: 'GPUMultiCameraAssociation'},
    'trackState'
  );
  const stateWords = getGPUMultiCameraAssociationTrackStateWordCount(
    trackCapacity,
    embeddingDimension
  );
  const legacyStateWords = stateWords - trackCapacity * TRACK_STATE_RESIDUAL_WORDS;
  const hasStateResidual = trackState.length === stateWords;
  validateRequirement(
    id,
    hasStateResidual || trackState.length === legacyStateWords,
    'trackState must have ' + stateWords + ' rows or ' + legacyStateWords + ' rows for legacy state'
  );
  validateRequirement(
    id,
    !trackState.buffer.transient,
    'trackState must use non-transient storage'
  );
  if (inputComplete !== undefined) checkView(id, 'inputComplete', inputComplete, 'uint32', 1);

  const inputViews: Record<string, GraphDataView | undefined> = {
    calibration,
    cameraToRig,
    cameraToWorld,
    intrinsics,
    cameraValidity,
    frameStamp,
    parameters,
    inputComplete
  };
  let detectionCount = 0;
  const cameraPlans = cameraSnapshot.map((camera, cameraIndex) => {
    const path = `cameras[${cameraIndex}]`;
    validateRequirement(id, Boolean(camera), `${path} must supply width and height`);
    const entry = captureConstructionFields(camera, [
      'width',
      'height',
      'detections',
      'objectBoxes',
      'embeddings',
      'occlusionDepth'
    ]);
    validateCapacity(id, `${path}.width`, entry.width, 1, MAXIMUM_IMAGE_AXIS);
    validateCapacity(id, `${path}.height`, entry.height, 1, MAXIMUM_IMAGE_AXIS);
    const pixelRows = recordCount(
      id,
      `${path}.detections`,
      entry.detections,
      GPU_MULTI_CAMERA_DETECTION_LAYOUT.strideWords
    );
    const boxRows = recordCount(
      id,
      `${path}.objectBoxes`,
      entry.objectBoxes,
      GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords
    );
    const count = pixelRows ?? boxRows ?? 0;
    validateRequirement(
      id,
      pixelRows === undefined || boxRows === undefined || pixelRows === boxRows,
      `${path}.objectBoxes must contain the same number of slots as detections`
    );
    if (entry.embeddings !== undefined) {
      validateRequirement(
        id,
        embeddingDimension > 0 && count > 0,
        `${path}.embeddings requires positive embeddingDimension and detection slots`
      );
      checkView(id, `${path}.embeddings`, entry.embeddings, 'float32', count * embeddingDimension);
    }
    if (entry.occlusionDepth !== undefined) {
      checkView(
        id,
        `${path}.occlusionDepth`,
        entry.occlusionDepth,
        'float32',
        entry.width * entry.height
      );
    }
    for (const key of ['detections', 'objectBoxes', 'embeddings', 'occlusionDepth'] as const) {
      if ((key === 'detections' && pixelRows === 0) || (key === 'objectBoxes' && boxRows === 0))
        continue;
      inputViews[`${path}.${key}`] = entry[key];
    }
    const firstRow = detectionCount;
    detectionCount += count;
    return {...entry, firstRow, count};
  });
  validateCapacity(
    id,
    'total camera detection slots',
    detectionCount,
    1,
    GPU_MULTI_CAMERA_MAXIMUM_DETECTION_COUNT
  );
  validateRequirement(
    id,
    Boolean(output),
    'output must supply caller-owned association destinations'
  );
  const captured = captureConstructionFields(output, [
    'objectIds',
    'validity',
    'tracks',
    'membership',
    'visibility',
    'boxes',
    'status'
  ]);
  validateRequirement(
    id,
    Boolean(captured.status),
    'output.status must supply named scalar destinations'
  );
  const status = captureWritableStatusFields(id, captured.status, STATUS_FIELDS);
  const result = {...captured, status};
  checkView(id, 'output.objectIds', result.objectIds, 'uint32', detectionCount);
  checkView(id, 'output.validity', result.validity, 'uint32', detectionCount);
  checkView(
    id,
    'output.tracks',
    result.tracks,
    'uint32',
    trackCapacity * GPU_MULTI_CAMERA_TRACK_LAYOUT.strideWords
  );
  checkView(id, 'output.membership', result.membership, 'uint32', trackCapacity * cameraCount);
  checkView(id, 'output.visibility', result.visibility, 'uint32', trackCapacity * cameraCount);
  const outputViews: Record<string, GraphDataView> = {
    trackState,
    'output.objectIds': result.objectIds,
    'output.validity': result.validity,
    'output.tracks': result.tracks,
    'output.membership': result.membership,
    'output.visibility': result.visibility
  };
  if (result.boxes !== undefined) {
    checkView(
      id,
      'output.boxes',
      result.boxes,
      'uint32',
      trackCapacity * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords
    );
    outputViews['output.boxes'] = result.boxes;
  }
  for (const field of REQUIRED_STATUS_FIELDS) {
    const path = `output.status.${field}`;
    checkView(id, path, status[field], 'uint32', 1);
    outputViews[path] = status[field];
  }
  if (status.candidateOverflow !== undefined) {
    checkView(id, 'output.status.candidateOverflow', status.candidateOverflow, 'uint32', 1);
    outputViews['output.status.candidateOverflow'] = status.candidateOverflow;
  }
  validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
  validateGraphOutputsDisjointFromInputs(id, {trackState}, {...outputViews, trackState: undefined});

  // Normalize at most once per camera, publish visibility once per camera, plus nine fixed nodes.
  const cameraNodeCount = Number(geometry.kind === 'separate');
  const stampNodeCount = Number(frameStamp !== undefined);
  const boxNodeCount = result.boxes ? cameraCount + 2 + BOX_TRANSFORM_NODE_ALLOWANCE : 0;
  const estimatedCommandNodeCount =
    2 * SORT_NODE_ALLOWANCE + 2 * cameraCount + 9 + cameraNodeCount + stampNodeCount + boxNodeCount;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    cameras: cameraPlans,
    geometry,
    cameraValidity,
    frameStamp,
    parameters,
    trackCapacity,
    embeddingDimension,
    trackState,
    hasStateResidual,
    inputComplete,
    output: result,
    inputViews,
    outputViews,
    detectionCount,
    estimatedCommandNodeCount
  };
}

function resolveCameraGeometry(
  id: string,
  cameraCount: number,
  calibration: GraphDataView<'float32'> | undefined,
  cameraToRig: GraphDataView<'float32'> | undefined,
  cameraToWorld: GraphDataView<'float32'> | undefined,
  intrinsics: GraphDataView<'float32' | 'float32x4'> | undefined
) {
  const bareLength = cameraCount * GPU_MULTI_CAMERA_CALIBRATION_LAYOUT.strideWithoutAvailability;
  const inlineLength = cameraCount * GPU_MULTI_CAMERA_CALIBRATION_LAYOUT.stride;
  if (calibration !== undefined) {
    validateRequirement(
      id,
      cameraToRig === undefined && cameraToWorld === undefined && intrinsics === undefined,
      'calibration cannot be combined with cameraToRig, cameraToWorld or intrinsics'
    );
    validateSinglePackedView(calibration, ['float32'], `${id} calibration`, id);
    validateRequirement(
      id,
      calibration.length === bareLength || calibration.length === inlineLength,
      `calibration must have ${bareLength} or ${inlineLength} rows`
    );
    return {kind: 'packed' as const, calibration, stride: calibration.length / cameraCount};
  }
  validateRequirement(
    id,
    (cameraToRig === undefined) !== (cameraToWorld === undefined),
    'exactly one of cameraToRig and cameraToWorld must be supplied with intrinsics'
  );
  const pose = cameraToRig ?? cameraToWorld!;
  checkView(
    id,
    cameraToRig ? 'cameraToRig' : 'cameraToWorld',
    pose,
    'float32',
    cameraCount * GPU_POSE_RECORD_LAYOUT.wordCount
  );
  validateRequirement(
    id,
    intrinsics !== undefined,
    'intrinsics must be supplied with cameraToRig or cameraToWorld'
  );
  validateSinglePackedView(intrinsics, ['float32', 'float32x4'], `${id} intrinsics`, id);
  validateViewLength(
    id,
    'intrinsics',
    intrinsics,
    intrinsics.format === 'float32x4'
      ? cameraCount
      : cameraCount * GPU_PINHOLE_RECORD_LAYOUT.wordCount
  );
  return {
    kind: 'separate' as const,
    pose,
    intrinsics,
    stride: GPU_MULTI_CAMERA_CALIBRATION_LAYOUT.strideWithoutAvailability
  };
}

function checkView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}

function recordCount(
  id: string,
  name: string,
  view: GraphDataView<'uint32'> | undefined,
  stride: number
): number | undefined {
  if (view === undefined) return undefined;
  validateSinglePackedView(view, ['uint32'], `${id} ${name}`, id);
  validateRequirement(
    id,
    view.length % stride === 0,
    `${name} must contain whole ${stride}-word records`
  );
  return view.length / stride;
}
