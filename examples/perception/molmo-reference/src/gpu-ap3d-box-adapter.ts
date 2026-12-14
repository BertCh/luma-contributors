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
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_POSE_RECORD_LAYOUT
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../../../modules/analysis/src/analysis-core/contracts/pose-record-convert-kernels';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  validateCapacity,
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../../modules/analysis/src/analysis-core/index';
import {GET_NAN_WGSL} from '../../../../modules/analysis/src/analysis-core/kernels/wgsl-common';
import {
  GPU_OBJECT_BOX_AXES_WGSL,
  GPU_OBJECT_BOX_RECORD_LAYOUT as RECORD,
  GPU_OBJECT_BOX_STATUS
} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {
  GPUPerceptionMetrics,
  MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO,
  MAXIMUM_PERCEPTION_METRIC_INSTANCES,
  type GPUPerceptionBoxRows
} from '../../../../modules/analysis/src/raster-analysis/perception-metrics/index';
import {
  GPUPerceptionBoxRecordAdapter,
  type GPUPerceptionBoxRecordAdapterOutput,
  type GPUPerceptionBoxRecordAdapterProps
} from '../../../../modules/analysis/src/pointcloud-analysis/perception-metrics-adapters/index';
import {
  OBJECT_BOX_YAW_MAXIMUM,
  OBJECT_BOX_YAW_MINIMUM
} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {AP3D_MAXIMUM_TILT_RADIANS} from './ap3d-box-adapter';

/** Per-object status. Unusable rows publish NaNs in the scoring views. */
export const GPU_AP3D_BOX_STATUS = {
  ok: 0,
  partial: 1,
  unavailable: 2,
  invalidInput: 3,
  unsupportedTilt: 4
} as const;

export type GPUAP3DBoxAdapterOutput = {
  centerYaw: GraphDataView<'float32x4'>;
  size: GraphDataView<'float32x3'>;
  scores: GraphDataView<'float32'>;
  status: GraphDataView<'uint32'>;
};

export type GPUAP3DBoxAdapterProps = {
  id?: string;
  /** Exact-length packed v1 camera-space records from GPUObjectBoxes3D. */
  boxes: GraphDataView<'uint32'>;
  /** One shared row-major camera-to-scoring-frame pose. Its target has +Z up. */
  cameraToGravity: GraphDataView<'float32'>;
  output: GPUAP3DBoxAdapterOutput;
};

/** One GPU invocation per fitter row. All view contents can change between submissions. */
export class GPUAP3DBoxAdapter implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly boxes: GraphDataView<'uint32'>;
  private readonly cameraToGravity: GraphDataView<'float32'>;
  private readonly output: GPUAP3DBoxAdapterOutput;
  private readonly rowCount: number;

  constructor({
    id = 'gpu-ap3d-box-adapter',
    boxes,
    cameraToGravity,
    output
  }: GPUAP3DBoxAdapterProps) {
    this.id = id;
    this.boxes = boxes;
    this.cameraToGravity = cameraToGravity;
    validateRequirement(
      id,
      typeof output === 'object' && output !== null,
      'output must supply scoring and status views'
    );
    const {centerYaw, size, scores, status} = output;
    this.output = {centerYaw, size, scores, status};
    const identity = {id, contributor: 'GPUAP3DBoxAdapter'};
    validateSinglePackedView(boxes, ['uint32'], identity, 'boxes');
    const rowCount = boxes.length / RECORD.strideWords;
    validateCapacity(id, 'boxes row count', rowCount, 0, MAXIMUM_PERCEPTION_METRIC_INSTANCES);
    this.rowCount = rowCount;
    validateSinglePackedView(cameraToGravity, ['float32'], identity, 'cameraToGravity');
    validateViewLength(id, 'cameraToGravity', cameraToGravity, GPU_POSE_RECORD_LAYOUT.wordCount);
    for (const [name, view, format] of [
      ['centerYaw', centerYaw, 'float32x4'],
      ['size', size, 'float32x3'],
      ['scores', scores, 'float32'],
      ['status', status, 'uint32']
    ] as const) {
      validateSinglePackedView(view, [format], identity, `output.${name}`);
      validateViewLength(id, `output.${name}`, view, rowCount);
    }
    validateGraphOutputsDisjointFromInputs(id, this.output, {boxes, cameraToGravity});
    validateDisjointWritableViews(id, this.output, {strictAlignedBindings: true});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const ports = {boxes: this.boxes, cameraToGravity: this.cameraToGravity, ...this.output};
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(ports));
    validateGraphChunkBindingRanges(graph, this.id, ports);
    if (this.rowCount === 0) return [];
    const binding = getWGSLKernelBinding;
    return [
      createWGSLKernelNode(graph, {
        id: this.id,
        operation: 'GPUAP3DBoxAdapter',
        invocationCount: this.rowCount,
        bindings: [
          binding('boxes', ports.boxes),
          binding('cameraToGravity', ports.cameraToGravity),
          binding('centerYaw', ports.centerYaw, 'read_write'),
          binding('size', ports.size, 'read_write'),
          binding('scores', ports.scores, 'read_write'),
          binding('status', ports.status, 'read_write')
        ],
        declarations: /* wgsl */ `
${GET_NAN_WGSL}
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('cameraToGravity', 'pose')}
${GPU_OBJECT_BOX_AXES_WGSL}
fn readFitterVector(word: u32) -> vec3f {
  return bitcast<vec3f>(vec3u(boxes[word], boxes[word + 1u], boxes[word + 2u]));
}
fn finiteBoxVector(value: vec3f) -> bool {
  return all((bitcast<vec3u>(value) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}
${VALID_MATRIX_POSE_BASIS_WGSL}`,
        body: /* wgsl */ `
let recordWord = boxesOffset + index * ${RECORD.strideWords}u;
let centerWord = centerYawOffset + index * 4u;
let sizeWord = sizeOffset + index * 3u;
let statusWord = statusOffset + index;
let missing = getNaN();
centerYaw[centerWord] = missing;
centerYaw[centerWord + 1u] = missing;
centerYaw[centerWord + 2u] = missing;
centerYaw[centerWord + 3u] = missing;
size[sizeWord] = missing;
size[sizeWord + 1u] = missing;
size[sizeWord + 2u] = missing;
scores[scoresOffset + index] = missing;

let fitStatus = boxes[recordWord + ${RECORD.status}u];
if (fitStatus != ${GPU_OBJECT_BOX_STATUS.ok}u && fitStatus != ${GPU_OBJECT_BOX_STATUS.partial}u) {
  status[statusWord] = ${GPU_AP3D_BOX_STATUS.unavailable}u;
  return;
}
status[statusWord] = ${GPU_AP3D_BOX_STATUS.invalidInput}u;
let fittedSize = readFitterVector(recordWord + ${RECORD.size}u).xzy;
let fittedYaw = bitcast<f32>(boxes[recordWord + ${RECORD.yaw}u]);
let confidence = bitcast<f32>(boxes[recordWord + ${RECORD.confidence}u]);
let recordedUp = readFitterVector(recordWord + ${RECORD.up}u);
if (!finiteBoxVector(fittedSize) || !all(fittedSize > vec3f(0.0)) ||
    max(fittedSize.x, fittedSize.y) > min(fittedSize.x, fittedSize.y) * ${MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO}.0 ||
    !(fittedYaw >= ${OBJECT_BOX_YAW_MINIMUM} && fittedYaw <= ${OBJECT_BOX_YAW_MAXIMUM} &&
      confidence >= 0.0 && confidence <= 1.0) ||
    !finiteBoxVector(recordedUp) || !any(recordedUp != vec3f(0.0))) { return; }

let pose = load_cameraToGravity(cameraToGravityOffset);
let rotation = poseRecordRotation(pose);
if (!poseConvertIsRigid(rotation)) { return; }
let center = applyPoseRecord(pose, readFitterVector(recordWord + ${RECORD.center}u));
if (!finiteBoxVector(center)) { return; }
let axes = getObjectBoxAxes(recordedUp, fittedYaw);
let scoringUp = rotation * axes[1];
if (length(scoringUp.xy) > ${Math.sin(AP3D_MAXIMUM_TILT_RADIANS)}) {
  status[statusWord] = ${GPU_AP3D_BOX_STATUS.unsupportedTilt}u;
  return;
}
let heading = rotation * axes[0];
if (!finiteBoxVector(heading) || !any(heading.xy != vec2f(0.0))) { return; }
var yaw = select(-1.5707963267948966, 1.5707963267948966, heading.y > 0.0);
if (heading.x != 0.0) { yaw = atan2(heading.y, heading.x); }
centerYaw[centerWord] = center.x;
centerYaw[centerWord + 1u] = center.y;
centerYaw[centerWord + 2u] = center.z;
centerYaw[centerWord + 3u] = yaw;
size[sizeWord] = fittedSize.x;
size[sizeWord + 1u] = fittedSize.y;
size[sizeWord + 2u] = fittedSize.z;
scores[scoresOffset + index] = confidence;
status[statusWord] = select(${GPU_AP3D_BOX_STATUS.ok}u, ${GPU_AP3D_BOX_STATUS.partial}u, fitStatus == ${GPU_OBJECT_BOX_STATUS.partial}u);`
      })
    ];
  }
}

type AP3DComparisonPorts = {
  reference: Pick<GPUPerceptionBoxRows, 'centerYaw' | 'size'>;
  thresholds: GraphDataView<'float32'>;
  output: {iou: GraphDataView<'float32'>; averagePrecision: GraphDataView<'float32'>};
};

export type AP3DBoxComparisonProps = AP3DComparisonPorts &
  Omit<GPUAP3DBoxAdapterProps, 'output'> & {prediction: GPUAP3DBoxAdapterOutput};

export type AP3DParameterizedBoxComparisonProps = AP3DComparisonPorts &
  Omit<GPUPerceptionBoxRecordAdapterProps, 'output'> & {
    prediction: GPUPerceptionBoxRecordAdapterOutput;
  };

/** Attach a single-scene, single-class comparison to a graph with a prior fitter. */
export function addAP3DBoxComparison<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: AP3DBoxComparisonProps | AP3DParameterizedBoxComparisonProps
): void {
  const {id = 'ap3d-box-comparison', boxes, prediction, reference, thresholds, output} = props;
  const adapterInput = 'cameraToGravity' in props ? props.cameraToGravity : props.parameters;
  validateGraphOutputsDisjointFromInputs(
    id,
    {
      'prediction.centerYaw': prediction.centerYaw,
      'prediction.size': prediction.size,
      ...('cameraToGravity' in props
        ? {
            'prediction.scores': props.prediction.scores,
            'prediction.status': props.prediction.status
          }
        : {
            'prediction.confidence': props.prediction.confidence,
            'prediction.validity': props.prediction.validity
          }),
      'output.iou': output.iou,
      'output.averagePrecision': output.averagePrecision
    },
    {
      boxes,
      adapterInput,
      thresholds,
      'reference.centerYaw': reference.centerYaw,
      'reference.size': reference.size
    }
  );
  const legacy = 'cameraToGravity' in props;
  const adapter = legacy
    ? new GPUAP3DBoxAdapter({
        id: `${id}-adapter`,
        boxes,
        cameraToGravity: props.cameraToGravity,
        output: props.prediction
      })
    : new GPUPerceptionBoxRecordAdapter({
        id: `${id}-adapter`,
        boxes,
        parameters: props.parameters,
        output: props.prediction
      });
  const adapterOutputs = legacy
    ? [
        props.prediction.centerYaw,
        props.prediction.size,
        props.prediction.scores,
        props.prediction.status
      ]
    : [
        props.prediction.centerYaw,
        props.prediction.size,
        props.prediction.confidence,
        props.prediction.validity
      ];
  validateGraphOutputsDisjointFromInputs(id, output, adapterOutputs);
  const metrics = new GPUPerceptionMetrics({
    id: `${id}-metrics`,
    metric: 'boxes',
    prediction: {centerYaw: prediction.centerYaw, size: prediction.size},
    reference: {centerYaw: reference.centerYaw, size: reference.size},
    averagePrecision: {
      scores: legacy ? props.prediction.scores : props.prediction.confidence,
      thresholds
    },
    output
  });
  graph.add(adapter);
  graph.add(metrics);
}
