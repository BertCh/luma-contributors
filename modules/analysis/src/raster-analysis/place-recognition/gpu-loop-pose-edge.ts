// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {validateOption} from '../../analysis-core/kernels/analysis-validation-error';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_POSE_RECORD_LAYOUT,
  MAXIMUM_GPU_POSE_INVERSION_TRANSLATION
} from '../../analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../analysis-core/contracts/pose-record-convert-kernels';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  validateWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {resolveLoopPoseSpatialContext, validateLoopPoseView} from './loop-pose-views';

type FloatView = GraphDataView<'float32'>;
type UIntView = GraphDataView<'uint32'>;

const OPERATION = 'GPULoopPoseEdge';
const ID = 'loop-pose-edge';
const DIRECTIONS = ['destinationToSource', 'sourceToDestination'] as const;
const MAXIMUM_EXACT_INLIER_COUNT = 2 ** 24;
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;
const POSE_WORD_COUNT = GPU_POSE_RECORD_LAYOUT.wordCount;

export const GPU_LOOP_POSE_EDGE_PARAMETER_WORD_COUNT = 2;

export type GPULoopPoseEdgeParameters = {
  minimumInlierCount: number;
  /** Maximum total truncated squared reprojection cost in pixels squared. */
  maximumTruncatedCost: number;
};

export function getGPULoopPoseEdgeParameterValues({
  minimumInlierCount,
  maximumTruncatedCost
}: GPULoopPoseEdgeParameters): Float32Array {
  validateCapacity(ID, 'minimumInlierCount', minimumInlierCount, 3, MAXIMUM_EXACT_INLIER_COUNT);
  validateFiniteNumber(ID, 'maximumTruncatedCost', maximumTruncatedCost, 0, MAXIMUM_FLOAT32);
  return Float32Array.of(minimumInlierCount, maximumTruncatedCost);
}

export type GPULoopPoseEdgeOutput = {
  /** Twelve shared pose words in the selected measurement direction. NaNs on rejection. */
  measurement: FloatView;
  /** One when the edge can be submitted to the optimizer. */
  status: {validity: UIntView};
};

export type GPULoopPoseEdgeProps = {
  id?: string;
  /** Local Cartesian world frame in metres. */
  spatialContext?: GPUSpatialContext;
  /** The graph edge is ordered [candidate, current]. */
  direction: (typeof DIRECTIONS)[number];
  worldToCandidate: FloatView;
  /** Outputs of GPUAbsolutePoseConsensus in p3p or dlt mode, fitting the current image. */
  absolutePose: {
    /** Twelve world-to-current pose words followed by the focal multiplier. */
    transform: FloatView;
    validity: UIntView;
    inlierCount: UIntView;
    truncatedCost: FloatView;
  };
  /** Two float32 words from getGPULoopPoseEdgeParameterValues. */
  parameters: FloatView;
  output: GPULoopPoseEdgeOutput;
};

/**
 * Qualifies a resident absolute-pose result and writes a measurement for an existing [candidate,
 * current] graph edge. The candidate extrinsic and current fit must use the same local metric world.
 * Direction and view shapes are compile-time. All view contents are per-frame.
 * The caller owns graph topology and residual-frame information, and uses status before admission.
 */
export class GPULoopPoseEdge implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: Readonly<GPULoopPoseEdgeProps>;
  private readonly graphViews: Readonly<Record<string, GraphDataView>>;

  constructor(input: GPULoopPoseEdgeProps) {
    const props = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'direction',
      'worldToCandidate',
      'absolutePose',
      'parameters',
      'output'
    ]);
    const id = props.id ?? ID;
    this.id = id;
    const spatialContext = resolveLoopPoseSpatialContext(id, props.spatialContext);
    validateOption(id, 'direction', props.direction, DIRECTIONS);
    validateRequirement(
      id,
      props.absolutePose != null,
      'absolutePose must supply transform, validity, inlierCount and truncatedCost'
    );
    validateRequirement(
      id,
      props.output?.status != null,
      'output must supply measurement and status.validity'
    );
    validateWritableStatusFields(id, props.output.status, ['validity']);

    const absolutePose = captureConstructionFields(props.absolutePose, [
      'transform',
      'validity',
      'inlierCount',
      'truncatedCost'
    ]);
    const {measurement} = props.output;
    const status = captureConstructionFields(props.output.status, ['validity']);
    const inputs = {
      worldToCandidate: validateLoopPoseView(
        id,
        'worldToCandidate',
        props.worldToCandidate,
        'float32',
        POSE_WORD_COUNT
      ),
      'absolutePose.transform': validateLoopPoseView(
        id,
        'absolutePose.transform',
        absolutePose.transform,
        'float32',
        POSE_WORD_COUNT + 1
      ),
      'absolutePose.validity': validateLoopPoseView(
        id,
        'absolutePose.validity',
        absolutePose.validity,
        'uint32',
        1
      ),
      'absolutePose.inlierCount': validateLoopPoseView(
        id,
        'absolutePose.inlierCount',
        absolutePose.inlierCount,
        'uint32',
        1
      ),
      'absolutePose.truncatedCost': validateLoopPoseView(
        id,
        'absolutePose.truncatedCost',
        absolutePose.truncatedCost,
        'float32',
        1
      ),
      parameters: validateLoopPoseView(
        id,
        'parameters',
        props.parameters,
        'float32',
        GPU_LOOP_POSE_EDGE_PARAMETER_WORD_COUNT
      )
    };
    const outputs = {
      'output.measurement': validateLoopPoseView(
        id,
        'output.measurement',
        measurement,
        'float32',
        POSE_WORD_COUNT
      ),
      'output.status.validity': validateLoopPoseView(
        id,
        'output.status.validity',
        status.validity,
        'uint32',
        1
      )
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs);
    this.graphViews = {...inputs, ...outputs};
    this.props = {...props, spatialContext, absolutePose, output: {measurement, status}};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id} = this;
    const {direction, worldToCandidate, absolutePose, parameters, output} = this.props;
    const {measurement, status} = output;
    validateGraphChunkBindingRanges(graph, id, this.graphViews);
    const binding = getWGSLKernelBinding;
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        // The shared exact rigidity fallback checks 12 Gram entries and 1 determinant per pose, for at most 6 poses.
        // contract-allow: single-invocation Each exact product or sign check traverses at most 71 words.
        invocationCount: 1,
        bindings: [
          binding('worldToCandidate', worldToCandidate),
          binding('poseFit', absolutePose.transform),
          binding('fitValidity', absolutePose.validity),
          binding('inlierCount', absolutePose.inlierCount),
          binding('truncatedCost', absolutePose.truncatedCost),
          binding('thresholds', parameters),
          binding('measurement', measurement, 'read_write'),
          binding('edgeValidity', status.validity, 'read_write')
        ],
        declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${GPU_CAMERA_GEOMETRY_WGSL}
${VALID_MATRIX_POSE_BASIS_WGSL}
${getGPUCameraRecordLoadWGSL('worldToCandidate', 'pose')}
${getGPUCameraRecordLoadWGSL('poseFit', 'pose')}
fn isUsableLoopPose(pose: array<f32, ${POSE_WORD_COUNT}>) -> bool {
  ${Array.from(
    {length: POSE_WORD_COUNT},
    (_, word) => `if (!isFiniteValue(pose[${word}u])) { return false; }`
  ).join('\n  ')}
  return all(abs(poseRecordTranslation(pose)) <= vec3f(${MAXIMUM_GPU_POSE_INVERSION_TRANSLATION})) &&
    poseConvertIsRigid(poseRecordRotation(pose));
}
fn canonicalizeLoopPose(pose: array<f32, ${POSE_WORD_COUNT}>) -> array<f32, ${POSE_WORD_COUNT}> {
  let rotation = quaternionToRotation(rotationToQuaternion(poseRecordRotation(pose)));
  return makePoseRecord(rotation, poseRecordTranslation(pose));
}`,
        body: /* wgsl */ `
edgeValidity[edgeValidityOffset] = 0u;
${Array.from(
  {length: POSE_WORD_COUNT},
  (_, word) => `measurement[measurementOffset + ${word}u] = getNaN();`
).join('\n')}
let minimumInliers = thresholds[thresholdsOffset];
let maximumCost = thresholds[thresholdsOffset + 1u];
let cost = truncatedCost[truncatedCostOffset];
if (fitValidity[fitValidityOffset] != 1u ||
    !(minimumInliers >= 3.0 && minimumInliers <= ${MAXIMUM_EXACT_INLIER_COUNT}.0 &&
      minimumInliers == floor(minimumInliers)) ||
    !isFiniteValue(maximumCost) || maximumCost < 0.0 ||
    !isFiniteValue(cost) || cost < 0.0 || cost > maximumCost) { return; }
if (inlierCount[inlierCountOffset] < u32(minimumInliers)) { return; }
let focalScale = poseFit[poseFitOffset + ${POSE_WORD_COUNT}u];
if (!isFiniteValue(focalScale) || focalScale <= 0.0) { return; }
let candidate = load_worldToCandidate(worldToCandidateOffset);
let current = load_poseFit(poseFitOffset);
if (!isUsableLoopPose(candidate) || !isUsableLoopPose(current)) { return; }
// The tolerance admits slightly nonorthogonal input. Project to SO(3) before using
// transpose for inversion, then derive both directions from one relative transform.
let currentToWorld = invertPoseRecord(canonicalizeLoopPose(current));
if (!isUsableLoopPose(currentToWorld)) { return; }
let currentRotation = poseRecordRotation(current);
let candidateRotation = poseRecordRotation(candidate);
let commonBasis = all(currentRotation[0] == candidateRotation[0]) &&
  all(currentRotation[1] == candidateRotation[1]) && all(currentRotation[2] == candidateRotation[2]);
var canonical: array<f32, ${POSE_WORD_COUNT}>;
if (commonBasis) {
  // Even the same canonicalized float32 basis can drift from orthogonality.
  // Cancel the common rotation before it can act on either large translation.
  canonical = makePoseRecord(mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, 0.0, 1.0)), poseRecordTranslation(candidate) - poseRecordTranslation(current));
} else {
  canonical = composePoseRecords(currentToWorld, canonicalizeLoopPose(candidate));
}
if (!isUsableLoopPose(canonical)) { return; }
let reverse = invertPoseRecord(canonical);
if (!isUsableLoopPose(reverse)) { return; }
// The optimizer inverts the reverse port again. Check that exact, rounded handoff.
if (!isUsableLoopPose(invertPoseRecord(reverse))) { return; }
let edge = ${direction === 'destinationToSource' ? 'canonical' : 'reverse'};
${Array.from(
  {length: POSE_WORD_COUNT},
  (_, word) => `measurement[measurementOffset + ${word}u] = edge[${word}u];`
).join('\n')}
edgeValidity[edgeValidityOffset] = 1u;`
      })
    ];
  }
}
