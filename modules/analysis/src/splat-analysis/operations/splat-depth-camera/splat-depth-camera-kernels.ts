// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandNode, GraphDataView} from '@luma.gl/graph/gpu-core';
import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../../analysis-core/kernels/philox-random';
import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from '../splat-covariance-wgsl';
import type {GPUSplatDepthCameraProps} from './gpu-splat-depth-camera';
import {
  MAXIMUM_RANGE,
  MINIMUM_RANGE,
  MINIMUM_RANGE_RESOLUTION,
  SPLAT_DEPTH_CAMERA_PARAMETER_WORD as word
} from './splat-depth-camera-parameters';

type SplatDepthCameraPlan = Pick<
  GPUSplatDepthCameraProps,
  'directions' | 'raycast' | 'parameters' | 'output'
>;

const OPERATION = 'GPUSplatDepthCamera';
const RANDOM_PURPOSE = PHILOX_PURPOSES.splatSimulateLiDAR.id;
// Shared purpose with disjoint stage words: original splat LiDAR 0, LiDAR noise 1, terrain camera 2.
const RANDOM_STAGE = 3;

const CAMERA_SETTINGS_WGSL = /* wgsl */ `
const MINIMUM_RANGE: f32 = ${getWGSLFloatLiteral(MINIMUM_RANGE)};
const MAXIMUM_RANGE: f32 = ${getWGSLFloatLiteral(MAXIMUM_RANGE)};
const MINIMUM_RANGE_RESOLUTION: f32 = ${getWGSLFloatLiteral(MINIMUM_RANGE_RESOLUTION)};

struct CameraSettings {
  minimumRange: f32,
  maximumRange: f32,
  sigmaIntercept: f32,
  sigmaSlope: f32,
  resolution: f32,
  dropout: f32,
}

fn readCameraParameter(wordIndex: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + wordIndex]);
}

fn readCameraSettings() -> CameraSettings {
  return CameraSettings(
    readCameraParameter(${word.minimumRange}u), readCameraParameter(${word.maximumRange}u),
    readCameraParameter(${word.rangeSigmaIntercept}u), readCameraParameter(${word.rangeSigmaSlope}u),
    readCameraParameter(${word.rangeResolution}u), readCameraParameter(${word.incidenceDropout}u)
  );
}

fn areCameraSettingsUsable(camera: CameraSettings) -> bool {
  let limits = vec2f(camera.minimumRange, camera.maximumRange);
  let noise = vec4f(camera.sigmaIntercept, camera.sigmaSlope, camera.resolution, camera.dropout);
  let limitExponents = bitcast<vec2u>(limits) & vec2u(0x7f800000u);
  let noiseWords = bitcast<vec4u>(noise);
  let noiseExponents = noiseWords & vec4u(0x7f800000u);
  // Read the encoding as well as the numeric value so a nonzero subnormal resolution cannot
  // be accepted as "disabled" on devices that flush subnormal arithmetic.
  let resolutionBits = bitcast<u32>(camera.resolution) & 0x7fffffffu;
  return all(limitExponents != vec2u(0x7f800000u)) &&
    all(noiseExponents != vec4u(0x7f800000u)) && all(noiseWords <= vec4u(0x80000000u)) &&
    camera.minimumRange >= MINIMUM_RANGE && camera.maximumRange <= MAXIMUM_RANGE &&
    camera.maximumRange > camera.minimumRange &&
    camera.sigmaIntercept >= 0.0 && camera.sigmaIntercept <= MAXIMUM_RANGE &&
    camera.sigmaSlope >= 0.0 && camera.sigmaSlope <= 1.0 &&
    (resolutionBits == 0u || camera.resolution >= MINIMUM_RANGE_RESOLUTION) &&
    camera.resolution <= MAXIMUM_RANGE &&
    camera.dropout >= 0.0 && camera.dropout <= 1.0;
}
`;

const NORMALIZE_DIRECTION_WGSL = /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}

fn normalizeCameraDirection(words: vec3u) -> vec3f {
  let magnitudes = words & vec3u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), magnitudes.z);
  if (largest == 0u || largest >= 0x7f800000u) {
    return vec3f(0.0);
  }
  return getSplatUnitVector(bitcast<vec3f>(words));
}
`;

const SAMPLE_WGSL = /* wgsl */ `
${CAMERA_SETTINGS_WGSL}
${GET_NAN_WGSL}
${GUARDED_ATAN2_WGSL}
${IS_FINITE_VALUE_WGSL}
${PHILOX_WGSL}
${NORMALIZE_DIRECTION_WGSL}

const MAXIMUM_QUANTIZATION_SHIFT: u32 = 25u;

struct CameraReturn {
  range: f32,
  angle: f32,
  validity: u32,
}

// Same half-up rule as GPUVirtualDepthCamera's quantiseSensorDepth. Dividing the represented
// significands keeps a rounded floating-point quotient from creating a false half tie.
fn quantizeCameraRange(value: f32, resolution: f32) -> f32 {
  if (value < 0.5 * resolution) {
    return 0.0;
  }
  if (resolution < value * (1.0 / 16777216.0)) {
    return value;
  }
  let valueBits = bitcast<u32>(value);
  let resolutionBits = bitcast<u32>(resolution);
  let shift = ((valueBits >> 23u) + 1u) - (resolutionBits >> 23u);
  let valueSignificand = (valueBits & 0x7fffffu) | 0x800000u;
  let resolutionSignificand = (resolutionBits & 0x7fffffu) | 0x800000u;
  let initialShift = min(shift, 8u);
  let numerator = valueSignificand << initialShift;
  var doubledBins = numerator / resolutionSignificand;
  var remainder = numerator % resolutionSignificand;
  // value / resolution is at most 2^24 here. At most 17 more bits are needed.
  for (var bitIndex = initialShift; bitIndex < MAXIMUM_QUANTIZATION_SHIFT; bitIndex++) {
    if (bitIndex >= shift) { break; }
    remainder <<= 1u;
    let carries = remainder >= resolutionSignificand;
    doubledBins = (doubledBins << 1u) | u32(carries);
    remainder -= select(0u, resolutionSignificand, carries);
  }
  return f32((doubledBins + 1u) >> 1u) * resolution;
}

fn getMeasuredCameraRange(pixel: u32, camera: CameraSettings, cleanRange: f32, incidenceCosine: f32) -> f32 {
  var measured = cleanRange;
  let sigma = camera.sigmaIntercept + camera.sigmaSlope * cleanRange;
  if (sigma > 0.0 || camera.dropout > 0.0) {
    let seed = parameters[parametersOffset + ${word.seed}u];
    let words = philox4x32(vec4u(pixel, 0u, ${RANDOM_STAGE}u, 0u), vec2u(seed, ${RANDOM_PURPOSE}u));
    if (philoxUnitFloat(words.z) < camera.dropout * (1.0 - incidenceCosine)) {
      return getNaN();
    }
    if (sigma > 0.0) {
      let radius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.x)));
      let phaseFraction = philoxOpenUnitFloat(words.y);
      // Cosine is symmetric. Fold to the interval with the WGSL accuracy guarantee.
      let phase = 6.283185307179586 * min(phaseFraction, 1.0 - phaseFraction);
      measured = fma(radius * cos(phase), sigma, cleanRange);
    }
  }
  if (camera.resolution > 0.0 && isFiniteValue(measured)) {
    measured = quantizeCameraRange(measured, camera.resolution);
  }
  return measured;
}

fn measureCameraPixel(pixel: u32) -> CameraReturn {
  let missing = CameraReturn(getNaN(), getNaN(), 0u);
  let camera = readCameraSettings();
  if (!areCameraSettingsUsable(camera) || rowStatus[rowStatusOffset + pixel] != 0u) {
    return missing;
  }
  let cleanRange = hitDistances[hitDistancesOffset + pixel];
  if (!isFiniteValue(cleanRange) || cleanRange < camera.minimumRange || cleanRange > camera.maximumRange) {
    return missing;
  }
  let directionStart = directionsOffset + pixel * 3u;
  let normalStart = hitNormalsOffset + pixel * 3u;
  let unitRay = normalizeCameraDirection(vec3u(
    directions[directionStart], directions[directionStart + 1u], directions[directionStart + 2u]
  ));
  let normal = normalizeCameraDirection(vec3u(
    hitNormals[normalStart], hitNormals[normalStart + 1u], hitNormals[normalStart + 2u]
  ));
  if (all(unitRay == vec3f(0.0)) || all(normal == vec3f(0.0))) {
    return missing;
  }
  let incidenceCosine = clamp(abs(dot(normal, unitRay)), 0.0, 1.0);
  let measured = getMeasuredCameraRange(pixel, camera, cleanRange, incidenceCosine);
  if (!isFiniteValue(measured) || measured < camera.minimumRange || measured > camera.maximumRange) {
    return missing;
  }
  let angle = guardedAtan2(length(cross(normal, unitRay)), incidenceCosine);
  return CameraReturn(measured, angle, 1u);
}
`;

export function createSplatDepthCameraSampleNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {directions, raycast, parameters, output}: SplatDepthCameraPlan
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-measure`,
    operation: OPERATION,
    variant: 'measure',
    invocationCount: directions.length,
    bindings: [
      // Read the packed float32x3 encodings as uint32 words before any float arithmetic.
      {name: 'directions', view: directions, type: 'u32', access: 'read'},
      {name: 'hitDistances', view: raycast.hitDistances, type: 'f32', access: 'read'},
      {name: 'hitNormals', view: raycast.hitNormals, type: 'u32', access: 'read'},
      {name: 'rowStatus', view: raycast.rowStatus, type: 'u32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      {name: 'rangeOutput', view: output.range, type: 'f32', access: 'read_write'},
      {name: 'angleOutput', view: output.incidenceAngle, type: 'f32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
    ],
    declarations: SAMPLE_WGSL,
    body: /* wgsl */ `
  let measured = measureCameraPixel(index);
  rangeOutput[rangeOutputOffset + index] = measured.range;
  angleOutput[angleOutputOffset + index] = measured.angle;
  validity[validityOffset + index] = measured.validity;
`
  });
}

export function createSplatDepthCameraStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {raycast, parameters, output}: SplatDepthCameraPlan
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-status`,
    operation: OPERATION,
    variant: 'status',
    invocationCount: 1,
    bindings: [
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      {name: 'incomingLoss', view: raycast.status.candidateOverflow, type: 'u32', access: 'read'},
      {name: 'candidateOverflow', view: output.status.candidateOverflow, type: 'u32', access: 'read_write'},
      {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'}
    ],
    declarations: CAMERA_SETTINGS_WGSL,
    body: /* wgsl */ `
  let lost = incomingLoss[incomingLossOffset] != 0u;
  candidateOverflow[candidateOverflowOffset] = u32(lost);
  complete[completeOffset] = u32(!lost && areCameraSettingsUsable(readCameraSettings()));
`
  });
}

export function createSplatDepthCameraAxialNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  directions: GraphDataView<'float32x3'>,
  cameraForward: GraphDataView<'float32x3'>,
  range: GraphDataView<'float32'>,
  axialDepth: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-axial-depth`,
    operation: OPERATION,
    variant: 'axial-depth',
    invocationCount: directions.length,
    bindings: [
      {name: 'directions', view: directions, type: 'u32', access: 'read'},
      {name: 'cameraForward', view: cameraForward, type: 'u32', access: 'read'},
      {name: 'range', view: range, type: 'f32', access: 'read'},
      {name: 'axialDepth', view: axialDepth, type: 'f32', access: 'read_write'}
    ],
    declarations: `${GET_NAN_WGSL}${IS_FINITE_VALUE_WGSL}${NORMALIZE_DIRECTION_WGSL}`,
    body: /* wgsl */ `
let base = directionsOffset + index * 3u;
let unitRay = normalizeCameraDirection(vec3u(directions[base], directions[base + 1u], directions[base + 2u]));
let unitForward = normalizeCameraDirection(vec3u(cameraForward[cameraForwardOffset],
  cameraForward[cameraForwardOffset + 1u], cameraForward[cameraForwardOffset + 2u]));
let cosine = min(dot(unitRay, unitForward), 1.0);
let measured = range[rangeOffset + index];
var depth = getNaN();
if (isFiniteValue(measured) && cosine > 0.0) {
  let projected = measured * cosine;
  if (projected > 0.0) { depth = projected; }
}
axialDepth[axialDepthOffset + index] = depth;`
  });
}
