// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPU_POSE_RECORD_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUImageFeatureMatchPairs} from '../image-feature-match/gpu-image-feature-match';
import {getRigCalibrationNodes} from './rig-calibration-nodes';
import {
  DEFAULT_RIG_HYPOTHESIS_COUNT,
  DEFAULT_RIG_ITERATION_COUNT,
  MAXIMUM_RIG_CAMERA_COUNT,
  MAXIMUM_RIG_HYPOTHESIS_COUNT,
  MAXIMUM_RIG_ITERATION_COUNT,
  MAXIMUM_RIG_KEYPOINT_COUNT,
  MAXIMUM_RIG_MATCH_COUNT,
  MAXIMUM_RIG_OBSERVATION_COUNT,
  RIG_CALIBRATION_ID,
  RIG_CALIBRATION_PARAMETER_COUNT
} from './rig-extrinsic-calibration-parameters';

type FloatView = GraphDataView<'float32'>;
type UIntView = GraphDataView<'uint32'>;

type RigObservationPair = {
  /** Host topology label for a synchronized set. It is independent of a stream's frame stamp. */
  frameSet: number;
  leftCamera: number;
  rightCamera: number;
};

export type GPURigExtrinsicMatchObservation = RigObservationPair & {
  kind: 'matches';
  /** Undistorted (column, row) tuples. Integer coordinates are pixel centres, as in LightGlue. */
  leftCoordinates: FloatView;
  rightCoordinates: FloatView;
  /**
   * Compact indexed matches with 1 to 256 slots per row view. For a larger LightGlue
   * allocation, pass views over its first 256 row slots and retain the original status.
   * A live count above the bound rejects the observation.
   */
  matches: Pick<GPUImageFeatureMatchPairs, 'leftRows' | 'rightRows'> & {
    status: GPUImageFeatureMatchPairs['status'] &
      Pick<GPUIterationStatusPort, 'converged' | 'iterationLimitReached'>;
  };
  scale: {kind: 'baseline'; baseline: FloatView} | {kind: 'depth'; depth: FloatView};
};

/** One metric target-to-camera pose, using the shared record or a fixed-intrinsics P3P result. */
export type GPURigTargetPose = {validity: UIntView} & (
  | {
      /** Twelve shared [R | t] words mapping the target frame into the camera. */
      targetToCamera: FloatView;
      transform?: never;
    }
  | {
      targetToCamera?: never;
      /** Direct GPUAbsolutePoseConsensus output, with focal scale 1 in the thirteenth word. */
      transform: FloatView;
    }
);

export type GPURigExtrinsicTargetObservation = RigObservationPair & {
  kind: 'known-target';
  /** Both solves use the same metric target coordinates in this synchronized set. */
  leftPose: GPURigTargetPose;
  rightPose: GPURigTargetPose;
};

export type GPURigExtrinsicCalibrationStatus = Required<GPUIterationStatusPort> &
  Required<GPUCompletenessStatusPort> & {
    /** See RIG_CALIBRATION_STATUS. Disconnection is reported even when a subset converges. */
    code: UIntView;
    /** One when matches report loss, lack of convergence, exhaustion or inconsistent counts. */
    inputIncomplete: UIntView;
  };

export type GPURigExtrinsicCalibrationOutput = {
  /**
   * Twelve row-major 3 × 4 [R | t] words per camera, in camera zero's frame and metres.
   * Camera zero is identity. A disconnected camera has twelve NaNs.
   */
  cameraToRig: FloatView;
  /** One for every camera reachable from camera zero through usable metric observations. */
  validity: UIntView;
  /** RMS of rotation-log radians and translation error in metres over usable incident edges. */
  residuals: GraphDataView<'float32x2'>;
  /** Number of usable incident observations in the anchored component. */
  edgeCounts: UIntView;
  /** One RIG_CALIBRATION_EDGE_STATUS value per observation in caller order. */
  edgeStatus: UIntView;
  status: GPURigExtrinsicCalibrationStatus;
};

export type GPURigExtrinsicCalibrationProps = {
  id?: string;
  /** Local Cartesian metric rig frame, fixed to the optics of camera zero. */
  spatialContext?: GPUSpatialContext;
  cameraCount: number;
  /** One zero-skew [fx, fy, cx, cy] row per camera in integer pixel centres. Required for matches. */
  intrinsics?: GraphDataView<'float32x4'>;
  observations: readonly (GPURigExtrinsicMatchObservation | GPURigExtrinsicTargetObservation)[];
  hypothesisCount?: number;
  maximumIterations?: number;
  parameters: UIntView;
  output: GPURigExtrinsicCalibrationOutput;
};

export const RIG_STATUS_FIELDS = [
  'code',
  'complete',
  'inputIncomplete',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

type Observation = GPURigExtrinsicCalibrationProps['observations'][number];
type ViewFormat = 'float32' | 'float32x2' | 'float32x4' | 'uint32';

function captureObservation(id: string, path: string, observation: Observation): Observation {
  validateRequirement(id, observation != null, `${path} must supply an observation`);
  const pair = captureConstructionFields(observation, ['frameSet', 'leftCamera', 'rightCamera']);
  const kind = observation.kind;
  if (kind === 'known-target') {
    const {leftPose, rightPose} = captureConstructionFields(observation, ['leftPose', 'rightPose']);
    validateRequirement(
      id,
      leftPose != null && rightPose != null,
      `${path}.leftPose and rightPose must supply target-to-camera transform and validity views`
    );
    const captureTarget = (pose: GPURigTargetPose, name: string): GPURigTargetPose => {
      const {targetToCamera, transform, validity} = captureConstructionFields(pose, [
        'targetToCamera',
        'transform',
        'validity'
      ]);
      const requirement = `${path}.${name} must supply exactly one targetToCamera record or fixed-intrinsics P3P transform`;
      if (targetToCamera !== undefined) {
        validateRequirement(id, transform === undefined, requirement);
        return Object.freeze({targetToCamera, validity});
      }
      validateRequirement(id, transform !== undefined, requirement);
      return Object.freeze({transform, validity});
    };
    return Object.freeze({
      ...pair,
      kind: 'known-target',
      leftPose: captureTarget(leftPose, 'leftPose'),
      rightPose: captureTarget(rightPose, 'rightPose')
    });
  }
  validateRequirement(id, kind === 'matches', `${path}.kind must be matches or known-target`);
  const {leftCoordinates, rightCoordinates, matches, scale} = captureConstructionFields(
    observation,
    ['leftCoordinates', 'rightCoordinates', 'matches', 'scale']
  );
  validateRequirement(
    id,
    matches != null,
    `${path}.matches must supply row views and compact status`
  );
  const matchViews = captureConstructionFields(matches, ['leftRows', 'rightRows', 'status']);
  validateRequirement(
    id,
    matchViews.status != null,
    `${path}.matches.status must supply count, requiredCount and overflow`
  );
  const status = captureConstructionFields(matchViews.status, [
    'count',
    'requiredCount',
    'overflow',
    'complete',
    'converged',
    'iterationLimitReached'
  ]);
  validateRequirement(id, scale != null, `${path}.scale must supply a metric baseline or depth`);
  const scaleKind = scale.kind;
  validateRequirement(
    id,
    scaleKind === 'baseline' || scaleKind === 'depth',
    `${path}.scale.kind must be baseline or depth`
  );
  return Object.freeze({
    ...pair,
    kind: 'matches',
    leftCoordinates,
    rightCoordinates,
    matches: Object.freeze({...matchViews, status}),
    scale:
      scaleKind === 'baseline'
        ? Object.freeze({kind: scaleKind, baseline: scale.baseline})
        : Object.freeze({kind: scaleKind, depth: scale.depth})
  });
}

/**
 * Reference-tier anchored SE(3) rig calibration. Known-target observations may use different
 * 3D points for each camera if their target-to-camera PnP solves share a metric target frame.
 * Images must use undistorted pinhole pixel coordinates. Depth is axial Z in metres, one
 * value per left keypoint. A baseline is a one-word camera-centre distance in metres.
 *
 * Compile-time: ID, context, camera count, observation order, frame IDs, endpoints, routes,
 * view layouts and iteration/hypothesis budgets. Per-frame: all view contents including
 * poses, compact status, metric scale, intrinsics and parameter words. Graph scratch and the
 * caller's input/output views stay GPU-resident. Camera zero is the fixed gauge.
 */
export class GPURigExtrinsicCalibration implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly props: Readonly<
    GPURigExtrinsicCalibrationProps &
      Required<Pick<GPURigExtrinsicCalibrationProps, 'hypothesisCount' | 'maximumIterations'>>
  >;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(props: GPURigExtrinsicCalibrationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'cameraCount',
      'intrinsics',
      'observations',
      'hypothesisCount',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = snapshot.id ?? RIG_CALIBRATION_ID;
    const {cameraCount} = snapshot;
    const identity = {id, contributor: 'GPURigExtrinsicCalibration'};
    const spatialContext = resolveGPUSpatialContext(id, snapshot.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      units: ['meters', 'native'],
      measure: 'distance'
    });
    validateRequirement(
      id,
      spatialContext.frame?.unit?.metersPerUnit === undefined ||
        spatialContext.frame.unit.metersPerUnit === 1,
      'spatialContext.frame.unit must use metres when a linear unit is declared'
    );
    validateCapacity(id, 'cameraCount', cameraCount, 2, MAXIMUM_RIG_CAMERA_COUNT);
    validateRequirement(
      id,
      Array.isArray(snapshot.observations),
      `observations must be an array of 1 to ${MAXIMUM_RIG_OBSERVATION_COUNT} pairs`
    );
    validateCapacity(
      id,
      'observations.length',
      snapshot.observations.length,
      1,
      MAXIMUM_RIG_OBSERVATION_COUNT
    );
    const observations = Object.freeze(
      Array.from(snapshot.observations, (observation, index) => {
        validateCapacity(id, 'observations.length', index + 1, 1, MAXIMUM_RIG_OBSERVATION_COUNT);
        return captureObservation(id, `observations[${index}]`, observation);
      })
    );
    validateCapacity(
      id,
      'observations.length',
      observations.length,
      1,
      MAXIMUM_RIG_OBSERVATION_COUNT
    );
    const hypothesisCount = snapshot.hypothesisCount ?? DEFAULT_RIG_HYPOTHESIS_COUNT;
    const maximumIterations = snapshot.maximumIterations ?? DEFAULT_RIG_ITERATION_COUNT;
    validateCapacity(id, 'hypothesisCount', hypothesisCount, 1, MAXIMUM_RIG_HYPOTHESIS_COUNT);
    validateCapacity(id, 'maximumIterations', maximumIterations, 0, MAXIMUM_RIG_ITERATION_COUNT);
    validateRequirement(
      id,
      snapshot.output != null,
      'output must supply cameraToRig, validity, residuals, edgeCounts, edgeStatus and status views'
    );
    const outputViews = captureConstructionFields(snapshot.output, [
      'cameraToRig',
      'validity',
      'residuals',
      'edgeCounts',
      'edgeStatus',
      'status'
    ]);
    validateRequirement(
      id,
      outputViews.status != null,
      'output.status must supply code, complete, inputIncomplete and iteration status views'
    );
    const status = captureWritableStatusFields(id, outputViews.status, RIG_STATUS_FIELDS);
    const output = Object.freeze({...outputViews, status});
    const inputs: Record<string, GraphDataView> = {};
    const outputs: Record<string, GraphDataView> = {};
    const check = (
      views: Record<string, GraphDataView>,
      path: string,
      view: GraphDataView | undefined,
      format: ViewFormat,
      length?: number
    ) => {
      validateRequirement(id, view != null, `${path} must supply a packed ${format} graph view`);
      validateSinglePackedView(view, [format], identity, path);
      if (length !== undefined) validateViewLength(id, path, view, length);
      views[path] = view;
      return view.length;
    };
    const checkInput = (
      path: string,
      view: GraphDataView | undefined,
      format: ViewFormat,
      length?: number
    ) => check(inputs, path, view, format, length);

    const overlapCount = observations.filter(observation => observation.kind === 'matches').length;
    if (overlapCount > 0 || snapshot.intrinsics !== undefined) {
      checkInput('intrinsics', snapshot.intrinsics, 'float32x4', cameraCount);
    }
    checkInput('parameters', snapshot.parameters, 'uint32', RIG_CALIBRATION_PARAMETER_COUNT);
    const pairKeys = new Set<string>();
    for (const [index, observation] of observations.entries()) {
      const path = `observations[${index}]`;
      const {frameSet, leftCamera, rightCamera} = observation;
      validateCapacity(id, `${path}.frameSet`, frameSet, 0, 0xffffffff);
      validateCapacity(id, `${path}.leftCamera`, leftCamera, 0, cameraCount - 1);
      validateCapacity(id, `${path}.rightCamera`, rightCamera, 0, cameraCount - 1);
      validateRequirement(
        id,
        leftCamera !== rightCamera,
        `${path}.rightCamera must differ from leftCamera`
      );
      const key = `${frameSet}:${Math.min(leftCamera, rightCamera)}:${Math.max(leftCamera, rightCamera)}:${observation.kind}`;
      validateRequirement(
        id,
        !pairKeys.has(key),
        `${path}.frameSet must have at most one observation of each kind for this camera pair`
      );
      pairKeys.add(key);
      if (observation.kind === 'known-target') {
        for (const name of ['leftPose', 'rightPose'] as const) {
          const pose = observation[name];
          if (pose.targetToCamera !== undefined) {
            checkInput(
              `${path}.${name}.targetToCamera`,
              pose.targetToCamera,
              'float32',
              GPU_POSE_RECORD_LAYOUT.wordCount
            );
          } else {
            checkInput(
              `${path}.${name}.transform`,
              pose.transform,
              'float32',
              GPU_POSE_RECORD_LAYOUT.wordCount + 1
            );
          }
          checkInput(`${path}.${name}.validity`, pose.validity, 'uint32', 1);
        }
      } else {
        const {matches, scale} = observation;
        const leftCount =
          checkInput(`${path}.leftCoordinates`, observation.leftCoordinates, 'float32') / 2;
        const rightCount =
          checkInput(`${path}.rightCoordinates`, observation.rightCoordinates, 'float32') / 2;
        validateCapacity(
          id,
          `${path}.leftCoordinates keypoint count`,
          leftCount,
          1,
          MAXIMUM_RIG_KEYPOINT_COUNT
        );
        validateCapacity(
          id,
          `${path}.rightCoordinates keypoint count`,
          rightCount,
          1,
          MAXIMUM_RIG_KEYPOINT_COUNT
        );
        const capacity = checkInput(`${path}.matches.leftRows`, matches.leftRows, 'uint32');
        validateCapacity(
          id,
          `${path}.matches.leftRows.length`,
          capacity,
          1,
          MAXIMUM_RIG_MATCH_COUNT
        );
        checkInput(`${path}.matches.rightRows`, matches.rightRows, 'uint32', capacity);
        for (const name of ['count', 'requiredCount', 'overflow'] as const) {
          checkInput(`${path}.matches.status.${name}`, matches.status[name], 'uint32', 1);
        }
        for (const name of ['complete', 'converged', 'iterationLimitReached'] as const) {
          const view = matches.status[name];
          if (view !== undefined) checkInput(`${path}.matches.status.${name}`, view, 'uint32', 1);
        }
        if (scale.kind === 'baseline') {
          checkInput(`${path}.scale.baseline`, scale.baseline, 'float32', 1);
        } else {
          checkInput(`${path}.scale.depth`, scale.depth, 'float32', leftCount);
        }
      }
    }
    check(
      outputs,
      'output.cameraToRig',
      output.cameraToRig,
      'float32',
      cameraCount * GPU_POSE_RECORD_LAYOUT.wordCount
    );
    check(outputs, 'output.validity', output.validity, 'uint32', cameraCount);
    check(outputs, 'output.residuals', output.residuals, 'float32x2', cameraCount);
    check(outputs, 'output.edgeCounts', output.edgeCounts, 'uint32', cameraCount);
    check(outputs, 'output.edgeStatus', output.edgeStatus, 'uint32', observations.length);
    const outputIdentities = new Set<object>();
    for (const name of RIG_STATUS_FIELDS)
      check(outputs, `output.status.${name}`, status[name], 'uint32', 1);
    for (const [name, view] of Object.entries(outputs)) {
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      validateRequirement(
        id,
        !outputIdentities.has(buffer),
        `${name} must use a distinct output buffer`
      );
      outputIdentities.add(buffer);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    this.estimatedCommandNodeCount =
      5 * overlapCount + (observations.length - overlapCount) + 4 + 2 * maximumIterations;
    validateCommandNodeBudget(
      `${id} observations and maximumIterations`,
      this.estimatedCommandNodeCount
    );
    this.id = id;
    this.views = Object.freeze({...inputs, ...outputs});
    this.props = Object.freeze({
      ...snapshot,
      spatialContext,
      observations,
      hypothesisCount,
      maximumIterations,
      output
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    return getRigCalibrationNodes(graph, this.id, this.props);
  }
}
