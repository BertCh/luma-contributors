// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCameraPoint} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_OBJECT_BOX_RECORD_LAYOUT as RECORD,
  GPU_OBJECT_BOX_STATUS as STATUS
} from '../object-boxes-3d/object-box-record';
import {
  MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO,
  MAXIMUM_PERCEPTION_METRIC_INSTANCES
} from '../../raster-analysis/perception-metrics/index';

const ID = 'perception-box-record-adapter';
const LEGACY_PARAMETER_LENGTH = 10;
export const GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH = LEGACY_PARAMETER_LENGTH + 3;
// Larger tolerances would admit a visibly tilted box into a yaw-only metric.
const MAXIMUM_GRAVITY_TOLERANCE = Math.fround(0.1);
const MINIMUM_HORIZONTAL_PROJECTION = 1e-5;

export type GPUPerceptionBoxRecordFrame = {
  /** Common scoring frame origin in the input records' linear frame. */
  origin?: GPUCameraPoint;
  /** Scoring +Z (gravity up) and a direction whose horizontal projection gives scoring +X. */
  up: GPUCameraPoint;
  horizontalX: GPUCameraPoint;
  /** Largest angle between the record up and scoring up in radians. Defaults to 0.0001. */
  gravityTolerance?: number;
};

/** Packs the scoring frame for replay. Use the same physical frame for each row in one scene. */
export function getGPUPerceptionBoxRecordParameterValues(
  frame: GPUPerceptionBoxRecordFrame
): Float32Array {
  const {origin = [0, 0, 0] as const, up, horizontalX, gravityTolerance = 1e-4} = frame;
  function packVector(name: string, vector: GPUCameraPoint): number[] {
    validateRequirement(
      ID,
      vector?.length === 3,
      `${name} must contain exactly three finite values`
    );
    return Array.from(vector, (component, axis) => {
      validateFiniteNumber(ID, `${name}[${axis}]`, component);
      return Math.fround(component);
    });
  }
  function normalizeDirection(name: string, values: readonly number[]): number[] {
    const magnitude = Math.hypot(...values);
    validateRequirement(ID, magnitude > 0, `${name} must be a finite nonzero direction`);
    return values.map(component => Math.fround(component / magnitude));
  }
  const translation = packVector('origin', origin);
  const encodedUp = packVector('up', up);
  const vertical = normalizeDirection('up', encodedUp);
  const horizontal = normalizeDirection('horizontalX', packVector('horizontalX', horizontalX));
  const projection = Math.hypot(
    vertical[1] * horizontal[2] - vertical[2] * horizontal[1],
    vertical[2] * horizontal[0] - vertical[0] * horizontal[2],
    vertical[0] * horizontal[1] - vertical[1] * horizontal[0]
  );
  validateRequirement(
    ID,
    projection >= MINIMUM_HORIZONTAL_PROJECTION,
    `horizontalX must have an up-perpendicular projection of at least ${MINIMUM_HORIZONTAL_PROJECTION}`
  );
  validateFiniteNumber(ID, 'gravityTolerance', gravityTolerance, 0, MAXIMUM_GRAVITY_TOLERANCE);
  // The shader can exactly compare a raw direction against the same words in the v1 record.
  return Float32Array.of(
    ...translation,
    ...(gravityTolerance === 0 ? encodedUp : vertical),
    ...horizontal,
    Math.sin(gravityTolerance),
    ...encodedUp
  );
}

export type GPUPerceptionBoxRecordAdapterOutput = {
  /** Center and yaw in scoring coordinates, directly usable as GPUPerceptionBoxRows.centerYaw. */
  centerYaw: GraphDataView<'float32x4'>;
  /** Full heading, horizontal cross and vertical extent in that order. */
  size: GraphDataView<'float32x3'>;
  /** Directly usable as AP3D scores. NaN excludes an unavailable or unusable prediction. */
  confidence: GraphDataView<'float32'>;
  /** One for successfully converted geometry. Invalid rows publish NaN geometry and confidence. */
  validity: GraphDataView<'uint32'>;
};

export type GPUPerceptionBoxRecordAdapterProps = {
  id?: string;
  /** Packed shared v1 box records in one linear frame. */
  boxes: GraphDataView<'uint32'>;
  /** Per-submission frame from getGPUPerceptionBoxRecordParameterValues. The extended record
   * preserves the supplied up direction for exact equality at any gravity tolerance.
   * Legacy ten-word scoring frames remain accepted.
   */
  parameters: GraphDataView<'float32'>;
  output: GPUPerceptionBoxRecordAdapterOutput;
};

/**
 * Adapts shared v1 box records to +Z-up AP3D rows without a readback. Record status,
 * geometry, and gravity alignment are evaluated on the GPU. Partial fits are admitted.
 * Views and shape are fixed at construction. Records and scoring parameters may change on replay.
 */
export class GPUPerceptionBoxRecordAdapter implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly boxes: GraphDataView<'uint32'>;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly output: GPUPerceptionBoxRecordAdapterOutput;
  private readonly rowCount: number;

  constructor(props: GPUPerceptionBoxRecordAdapterProps) {
    this.id = props.id ?? ID;
    const {id} = this;
    const {boxes, parameters} = props;
    const destination = props.output;
    validateRequirement(
      id,
      typeof destination === 'object' && destination !== null,
      'output must supply centerYaw, size, confidence and validity'
    );
    const {centerYaw, size, confidence, validity} = destination;
    validateSinglePackedView(boxes, ['uint32'], `${id} boxes`, id);
    const rowCount = boxes.length / RECORD.strideWords;
    validateCapacity(
      id,
      'boxes.length / v1 strideWords',
      rowCount,
      0,
      MAXIMUM_PERCEPTION_METRIC_INSTANCES
    );
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateRequirement(
      id,
      parameters.length === LEGACY_PARAMETER_LENGTH ||
        parameters.length === GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH,
      'parameters must have ' +
        LEGACY_PARAMETER_LENGTH +
        ' rows (legacy) or ' +
        GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH +
        ' rows'
    );
    const output = {centerYaw, size, confidence, validity};
    validateSinglePackedView(centerYaw, ['float32x4'], `${id} output.centerYaw`, id);
    validateSinglePackedView(size, ['float32x3'], `${id} output.size`, id);
    validateSinglePackedView(confidence, ['float32'], `${id} output.confidence`, id);
    validateSinglePackedView(validity, ['uint32'], `${id} output.validity`, id);
    for (const [name, view] of Object.entries(output)) {
      validateViewLength(id, `output.${name}`, view, rowCount);
    }
    validateGraphOutputsDisjointFromInputs(id, output, {boxes, parameters});
    validateDisjointWritableViews(id, output, {strictAlignedBindings: true});
    this.boxes = boxes;
    this.parameters = parameters;
    this.output = output;
    this.rowCount = rowCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, boxes, parameters, output, rowCount} = this;
    if (rowCount === 0) {
      validateGraphViewsBelongToGraph(id, graph, [boxes, parameters, ...Object.values(output)]);
      return [];
    }
    validateGraphChunkBindingRanges(graph, id, {
      boxes,
      parameters,
      'output.centerYaw': output.centerYaw,
      'output.size': output.size,
      'output.confidence': output.confidence,
      'output.validity': output.validity
    });
    const binding = getWGSLKernelBinding;
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-convert`,
        operation: 'GPUPerceptionBoxRecordAdapter',
        invocationCount: rowCount,
        bindings: [
          binding('boxes', boxes),
          binding('parameters', parameters),
          binding('centerYaw', output.centerYaw, 'read_write'),
          binding('sizes', output.size, 'read_write'),
          binding('confidence', output.confidence, 'read_write'),
          binding('validity', output.validity, 'read_write')
        ],
        declarations:
          GET_NAN_WGSL +
          IS_FINITE_VALUE_WGSL +
          GUARDED_ATAN2_WGSL +
          /* wgsl */ `
fn isFiniteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn unitOrZero(value: vec3f) -> vec3f {
  if (!isFiniteVector(value)) { return vec3f(0.0); }
  let magnitude = max(abs(value.x), max(abs(value.y), abs(value.z)));
  if (magnitude == 0.0) { return vec3f(0.0); }
  return normalize(value / magnitude);
}

fn sameDirectionWords(first: vec3f, second: vec3f) -> bool {
  return first.x == second.x && first.y == second.y && first.z == second.z;
}

fn readBoxVector(word: u32) -> vec3f {
  return vec3f(bitcast<f32>(boxes[word]), bitcast<f32>(boxes[word + 1u]), bitcast<f32>(boxes[word + 2u]));
}

fn readFrameVector(word: u32) -> vec3f {
  return vec3f(parameters[word], parameters[word + 1u], parameters[word + 2u]);
}
`,
        body: /* wgsl */ `
let centerWord = centerYawOffset + 4u * index;
let sizeWord = sizesOffset + 3u * index;
let missing = getNaN();
centerYaw[centerWord] = missing;
centerYaw[centerWord + 1u] = missing;
centerYaw[centerWord + 2u] = missing;
centerYaw[centerWord + 3u] = missing;
sizes[sizeWord] = missing;
sizes[sizeWord + 1u] = missing;
sizes[sizeWord + 2u] = missing;
confidence[confidenceOffset + index] = missing;
validity[validityOffset + index] = 0u;

let recordWord = boxesOffset + index * ${RECORD.strideWords}u;
let boxStatus = boxes[recordWord + ${RECORD.status}u];
if (boxStatus != ${STATUS.ok}u && boxStatus != ${STATUS.partial}u) { return; }
let recordedUp = readBoxVector(recordWord + ${RECORD.up}u);
let frameUp = readFrameVector(parametersOffset + 3u);
let comparisonUp = ${parameters.length === GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH ? 'readFrameVector(parametersOffset + 10u)' : 'frameUp'};
let sameInputUp = sameDirectionWords(recordedUp, comparisonUp);
let boxUp = unitOrZero(recordedUp);
let up = unitOrZero(frameUp);
let origin = readFrameVector(parametersOffset);
let horizontal = unitOrZero(readFrameVector(parametersOffset + 6u));
let crossDirection = cross(up, horizontal);
let tolerance = parameters[parametersOffset + 9u];
if (!isFiniteVector(origin) || !isFiniteValue(tolerance) || tolerance < 0.0 || tolerance > ${getWGSLFloatLiteral(Math.sin(MAXIMUM_GRAVITY_TOLERANCE))} ||
    length(crossDirection) < ${MINIMUM_HORIZONTAL_PROJECTION} ||
    dot(boxUp, up) <= 0.0 || (!sameInputUp && !sameDirectionWords(boxUp, up) && length(cross(boxUp, up)) > tolerance)) { return; }

let horizontalY = normalize(crossDirection);
let horizontalX = cross(horizontalY, up);
let relativeCenter = readBoxVector(recordWord + ${RECORD.center}u) - origin;
let center = vec3f(dot(relativeCenter, horizontalX), dot(relativeCenter, horizontalY), dot(relativeCenter, up));
let extent = readBoxVector(recordWord + ${RECORD.size}u);
let recordYaw = bitcast<f32>(boxes[recordWord + ${RECORD.yaw}u]);
if (!isFiniteVector(center) || !isFiniteVector(extent) || any(extent <= vec3f(0.0)) ||
    !isFiniteValue(recordYaw) || recordYaw < -1.5707963267948966 || recordYaw >= 1.5707963267948966 ||
    max(extent.x, extent.z) > min(extent.x, extent.z) * ${MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO}.0) {
  return;
}

let recordAxis = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(recordedUp.x) > 0.9);
let recordHorizontal = normalize(recordAxis - dot(recordAxis, boxUp) * boxUp);
let heading = cos(recordYaw) * recordHorizontal + sin(recordYaw) * cross(boxUp, recordHorizontal);
let yaw = guardedAtan2(dot(heading, horizontalY), dot(heading, horizontalX));
if (!isFiniteValue(yaw)) { return; }
centerYaw[centerWord] = center.x;
centerYaw[centerWord + 1u] = center.y;
centerYaw[centerWord + 2u] = center.z;
centerYaw[centerWord + 3u] = yaw;
sizes[sizeWord] = extent.x;
sizes[sizeWord + 1u] = extent.z;
sizes[sizeWord + 2u] = extent.y;
let score = bitcast<f32>(boxes[recordWord + ${RECORD.confidence}u]);
if (isFiniteValue(score) && score >= 0.0 && score <= 1.0) {
  confidence[confidenceOffset + index] = score;
}
validity[validityOffset + index] = 1u;`
      })
    ];
  }
}
