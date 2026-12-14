// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_BROWN_CONRADY_RECORD_LAYOUT,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../analysis-core/contracts/pose-record-convert-kernels';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createPreflightedWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  preflightWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {PINHOLE_CAMERA_RAY_WGSL} from '../../splat-analysis/depth-terrain-anchor/depth-terrain-anchor-camera-wgsl';
import {SPLAT_FRAME_DYADIC_WGSL} from '../../splat-analysis/operations/splat-frame-dyadic-wgsl';
import type {DepthUnprojectionPlan} from './gpu-depth-unprojection';
import {
  DEFAULT_DISTORTION_TOLERANCE,
  DEPTH_UNPROJECTION_OPTION,
  DEPTH_UNPROJECTION_PARAMETER,
  GPU_DEPTH_UNPROJECTION_PARAMETER_LENGTH,
  MAXIMUM_DEPTH,
  MAXIMUM_DEPTH_MAPPING_MAGNITUDE,
  MAXIMUM_DISTORTION_COEFFICIENT,
  MAXIMUM_DISTORTION_COORDINATE,
  MAXIMUM_DISTORTION_TOLERANCE,
  MAXIMUM_INTRINSIC_MAGNITUDE,
  MAXIMUM_RELATIVE_INPUT_MAGNITUDE,
  MAXIMUM_TRANSLATION_MAGNITUDE,
  MINIMUM_DEPTH,
  MINIMUM_DISTORTION_RADIAL_FACTOR,
  MINIMUM_DISTORTION_TOLERANCE,
  MINIMUM_FOCAL_LENGTH
} from './depth-unprojection-parameters';

const parameterWords = DEPTH_UNPROJECTION_PARAMETER;
const poseWord = parameterWords.pose;
const floatLiteral = getWGSLFloatLiteral;

const FLAGS_WGSL = /* wgsl */ `
const FRAME_READY: u32 = 1u;
const FRAME_DISTORTED: u32 = 2u;
const INVERSION_UNSAFE: u32 = 1u;
const INVERSION_EXHAUSTED: u32 = 2u;
const RAY_PRECISION_LOSS: u32 = 4u;
`;

const PARAMETER_WGSL = /* wgsl */ `
fn parameter(word: u32) -> f32 {
  return calibration[calibrationOffset + word];
}
`;

function getCalibrationWGSL(sharedRecords: boolean): string {
  const distortionLayout = GPU_BROWN_CONRADY_RECORD_LAYOUT;
  const distortionWord = parameterWords.radial;
  const firstRadial = sharedRecords ? distortionWord + distortionLayout.k1 : parameterWords.radial;
  const secondRadial = sharedRecords
    ? distortionWord + distortionLayout.k2
    : parameterWords.radial + 1;
  const thirdRadial = sharedRecords
    ? distortionWord + distortionLayout.k3
    : parameterWords.radial + 2;
  const firstTangential = sharedRecords
    ? distortionWord + distortionLayout.p1
    : parameterWords.tangential;
  const secondTangential = sharedRecords
    ? distortionWord + distortionLayout.p2
    : parameterWords.tangential + 1;
  return /* wgsl */ `
${PARAMETER_WGSL}
fn focalLengths() -> vec2f {
  return vec2f(parameter(${parameterWords.focalColumn}u), parameter(${parameterWords.focalRow}u));
}
fn principalPoint() -> vec2f {
  return vec2f(parameter(${parameterWords.principalColumn}u), parameter(${parameterWords.principalRow}u));
}
fn radialCoefficients() -> vec3f {
  return vec3f(parameter(${firstRadial}u), parameter(${secondRadial}u), parameter(${thirdRadial}u));
}
fn tangentialCoefficients() -> vec2f {
  return vec2f(parameter(${firstTangential}u), parameter(${secondTangential}u));
}
`;
}

function getResidentCalibrationLoaders(inputs: DepthUnprojectionPlan['inputs']): string {
  return [
    getGPUCameraRecordLoadWGSL('pinholeRecord', 'pinhole'),
    inputs.distortion ? getGPUCameraRecordLoadWGSL('distortionRecord', 'brownConrady') : '',
    inputs.cameraToWorld ? getGPUCameraRecordLoadWGSL('poseRecord', 'pose') : ''
  ].join('\n');
}

function getResidentCalibrationBody(inputs: DepthUnprojectionPlan['inputs']): string {
  const pinhole = GPU_PINHOLE_RECORD_LAYOUT;
  const option = DEPTH_UNPROJECTION_OPTION;
  const options = inputs.unprojectionParameters
    ? [
        `optionRecord[optionRecordOffset + ${option.skew}u]`,
        `optionRecord[optionRecordOffset + ${option.depthScale}u]`,
        `optionRecord[optionRecordOffset + ${option.depthShift}u]`,
        `optionRecord[optionRecordOffset + ${option.distortionTolerance}u]`
      ]
    : ['0.0', '1.0', '0.0', floatLiteral(DEFAULT_DISTORTION_TOLERANCE)];
  const distortionWords = Array.from(
    {length: GPU_BROWN_CONRADY_RECORD_LAYOUT.wordCount},
    (_, word) => (inputs.distortion ? `lens[${word}u]` : '0.0')
  );
  const poseWords = Array.from({length: GPU_POSE_RECORD_LAYOUT.wordCount}, (_, word) =>
    inputs.cameraToWorld
      ? `cameraPose[${word}u]`
      : word % (GPU_POSE_RECORD_LAYOUT.rowStride + 1) === 0
        ? '1.0'
        : '0.0'
  );
  const words = [
    `pinhole[${pinhole.fx}u]`,
    `pinhole[${pinhole.fy}u]`,
    `pinhole[${pinhole.cx}u]`,
    `pinhole[${pinhole.cy}u]`,
    ...options,
    ...distortionWords,
    ...poseWords
  ];
  return /* wgsl */ `
let pinhole = load_pinholeRecord(pinholeRecordOffset);
${inputs.distortion ? 'let lens = load_distortionRecord(distortionRecordOffset);' : ''}
${inputs.cameraToWorld ? 'let cameraPose = load_poseRecord(poseRecordOffset);' : ''}
${words.map((value, word) => `calibration[calibrationOffset + ${word}u] = ${value};`).join('\n')}
`;
}

const POSE_WGSL = /* wgsl */ `
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('calibration', 'pose', 'loadCalibrationPose')}
fn readPose() -> array<f32, ${GPU_POSE_RECORD_LAYOUT.wordCount}> {
  return loadCalibrationPose(calibrationOffset + ${poseWord}u);
}
`;

const FINITE_VECTORS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn finitePair(vector: vec2f) -> bool {
  return isFiniteValue(vector.x) && isFiniteValue(vector.y);
}
fn finiteVector(vector: vec3f) -> bool {
  return finitePair(vector.xy) && isFiniteValue(vector.z);
}
`;

const FRAME_VALIDATION_WGSL = /* wgsl */ `
${FLAGS_WGSL}
${POSE_WGSL}
${FINITE_VECTORS_WGSL}
override RELATIVE_DEPTH: bool;
${VALID_MATRIX_POSE_BASIS_WGSL}

fn boundedVector(vector: vec3f, limit: f32) -> bool {
  return finiteVector(vector) && all(abs(vector) <= vec3f(limit));
}

fn frameIsReady() -> bool {
  let focal = focalLengths();
  let principalAndSkew = vec3f(principalPoint(), parameter(${parameterWords.skew}u));
  let calibrationLimit = ${floatLiteral(MAXIMUM_INTRINSIC_MAGNITUDE)};
  if (!finitePair(focal) || any(focal < vec2f(${floatLiteral(MINIMUM_FOCAL_LENGTH)})) ||
      any(focal > vec2f(calibrationLimit)) || !boundedVector(principalAndSkew, calibrationLimit)) {
    return false;
  }
  if (RELATIVE_DEPTH) {
    let scale = parameter(${parameterWords.depthScale}u);
    let shift = parameter(${parameterWords.depthShift}u);
    let mappingLimit = ${floatLiteral(MAXIMUM_DEPTH_MAPPING_MAGNITUDE)};
    if (!isFiniteValue(scale) || !isFiniteValue(shift) || abs(scale) < ${floatLiteral(MINIMUM_DEPTH)} ||
        abs(scale) > mappingLimit || abs(shift) > mappingLimit) { return false; }
  }

  let distortionTolerance = parameter(${parameterWords.distortionTolerance}u);
  let distortionLimit = ${floatLiteral(MAXIMUM_DISTORTION_COEFFICIENT)};
  let tangential = tangentialCoefficients();
  if (!isFiniteValue(distortionTolerance) ||
      distortionTolerance < ${floatLiteral(MINIMUM_DISTORTION_TOLERANCE)} ||
      distortionTolerance > ${floatLiteral(MAXIMUM_DISTORTION_TOLERANCE)} ||
      !boundedVector(radialCoefficients(), distortionLimit) ||
      !finitePair(tangential) || any(abs(tangential) > vec2f(distortionLimit))) { return false; }

  let pose = readPose();
  let rotation = poseRecordRotation(pose);
  if (!boundedVector(rotation[0], 2.0) || !boundedVector(rotation[1], 2.0) ||
      !boundedVector(rotation[2], 2.0) ||
      !boundedVector(poseRecordTranslation(pose), ${floatLiteral(MAXIMUM_TRANSLATION_MAGNITUDE)})) {
    return false;
  }
  return poseConvertIsRigid(rotation);
}
`;

const POINTS_WGSL = /* wgsl */ `
${FLAGS_WGSL}
${POSE_WGSL}
${FINITE_VECTORS_WGSL}
${PINHOLE_CAMERA_RAY_WGSL}
${SPLAT_FRAME_DYADIC_WGSL}
override WIDTH: u32;
override SAMPLED_WIDTH: u32;
override STRIDE: u32;
override MAXIMUM_ITERATIONS: u32;
override RAY_DISTANCE: bool;
override RELATIVE_DEPTH: bool;

struct LensInverse {
  coordinate: vec2f,
  issue: u32,
}

// The Jacobian of the radial map has eigenvalues 1 + sum(k_i r^(2i)) and
// 1 + sum((1 + 2i) k_i r^(2i)). Discard positive terms for a lower bound
// over the entire disk. Each unit tangential term has Jacobian norm <= 6r.
// A positive lower bound makes the full map strictly monotone on that disk.
fn lensDiskIsInjective(squaredRadius: f32, radial: vec3f, tangential: vec2f) -> bool {
  let negativeRadial = max(-radial, vec3f(0.0));
  let radialLoss = squaredRadius *
    (3.0 * negativeRadial.x + squaredRadius * (5.0 * negativeRadial.y +
      squaredRadius * 7.0 * negativeRadial.z));
  let tangentialLoss = 6.0 * (abs(tangential.x) + abs(tangential.y)) * sqrt(squaredRadius);
  return radialLoss + tangentialLoss <= 1.0 - ${floatLiteral(MINIMUM_DISTORTION_RADIAL_FACTOR)};
}

fn undistort(observed: vec2f) -> LensInverse {
  let coordinateLimit = ${floatLiteral(MAXIMUM_DISTORTION_COORDINATE)};
  if (any(abs(observed) > vec2f(coordinateLimit))) {
    return LensInverse(vec2f(0.0), INVERSION_UNSAFE);
  }
  let radial = radialCoefficients();
  let tangential = tangentialCoefficients();
  let tolerance = parameter(${parameterWords.distortionTolerance}u);
  var estimate = observed;
  var bestEstimate = observed;
  var bestResidual = bitcast<f32>(0x7f7fffffu);
  // Test the seed plus each updated estimate. The last evaluation performs no extra update.
  for (var iteration = 0u; iteration <= MAXIMUM_ITERATIONS; iteration++) {
    let squaredRadius = dot(estimate, estimate);
    if (!lensDiskIsInjective(squaredRadius, radial, tangential)) {
      return LensInverse(estimate, INVERSION_UNSAFE);
    }
    let radialFactor = 1.0 + squaredRadius * (radial.x + squaredRadius * (radial.y + squaredRadius * radial.z));
    if (radialFactor < ${floatLiteral(MINIMUM_DISTORTION_RADIAL_FACTOR)}) {
      return LensInverse(estimate, INVERSION_UNSAFE);
    }
    let twiceProduct = 2.0 * estimate.x * estimate.y;
    let tangent = vec2f(
      tangential.x * twiceProduct + tangential.y * (squaredRadius + 2.0 * estimate.x * estimate.x),
      tangential.x * (squaredRadius + 2.0 * estimate.y * estimate.y) + tangential.y * twiceProduct
    );
    // Check the forward model. A small update alone can hide a large residual.
    let reprojection = estimate * radialFactor + tangent;
    let residual = abs(reprojection - observed);
    let worstAxis = max(residual.x, residual.y);
    if (worstAxis <= tolerance) {
      return LensInverse(estimate, 0u);
    }
    if (worstAxis < bestResidual) {
      bestResidual = worstAxis;
      bestEstimate = estimate;
    }
    if (iteration == MAXIMUM_ITERATIONS) { break; }
    estimate = (observed - tangent) / radialFactor;
    if (any(abs(estimate) > vec2f(coordinateLimit))) {
      return LensInverse(estimate, INVERSION_UNSAFE);
    }
  }
  return LensInverse(bestEstimate, INVERSION_EXHAUSTED);
}

fn sumRayTerms(first: FrameDyadic, second: FrameDyadic) -> FrameDyadic {
  return sumFrameTerms(first, second, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
}

// Recover ((pixel - principal) - offset) * factor. Cancel the rounded product
// against the larger input first so alignment cannot truncate a small principal word.
fn getRayOffsetProductError(pixel: f32, principal: f32, offset: f32, factor: f32) -> FrameDyadic {
  let pixelTerm = getFrameProduct(pixel, factor);
  let principalTerm = getFrameProduct(-principal, factor);
  let roundedTerm = getFrameProduct(-offset, factor);
  if (abs(pixel) >= abs(principal)) {
    return sumRayTerms(sumRayTerms(pixelTerm, roundedTerm), principalTerm);
  }
  return sumRayTerms(sumRayTerms(principalTerm, roundedTerm), pixelTerm);
}

fn addRayOffsetErrors(
  rounded: FrameDyadic, horizontal: FrameDyadic, vertical: FrameDyadic
) -> FrameDyadic {
  // Combine the two largest terms first, in case they cancel and expose the smallest.
  if (rounded.exponent <= min(horizontal.exponent, vertical.exponent)) {
    return sumRayTerms(sumRayTerms(horizontal, vertical), rounded);
  }
  if (horizontal.exponent <= vertical.exponent) {
    return sumRayTerms(sumRayTerms(rounded, vertical), horizontal);
  }
  return sumRayTerms(sumRayTerms(rounded, horizontal), vertical);
}

fn magnitudeBits(value: f32) -> u32 {
  return bitcast<u32>(value) & 0x7fffffffu;
}

struct CheckedRay {
  ray: ScaledPinholeRay,
  precisionLost: bool,
}

fn getCheckedRay(pixel: vec2u, principal: vec2f, focal: vec2f, skew: f32) -> CheckedRay {
  var ray = getScaledPinholeRay(vec2f(pixel), principal, focal, skew);
  // At a zero pixel coordinate preserve the signed principal word for the conditioning check.
  let offset = select(vec2f(pixel) - principal,
    bitcast<vec2f>(bitcast<vec2u>(principal) ^ vec2u(0x80000000u)), pixel == vec2u(0u));
  let verticalNonzero = magnitudeBits(offset.y) != 0u;
  var horizontalNonzero = magnitudeBits(offset.x) != 0u;
  if (magnitudeBits(skew) != 0u && verticalNonzero) {
    let left = abs(offset.x * focal.y);
    let right = abs(skew * offset.y);
    let oppositeTerms =
      ((bitcast<u32>(offset.x) ^ bitcast<u32>(skew) ^ bitcast<u32>(offset.y)) & 0x80000000u) == 0u;
    if (horizontalNonzero && oppositeTerms && min(left, right) >= 0.5 * max(left, right)) {
      // Keep the exact products of the rounded offsets, then include the parts
      // lost when subtracting the principal point on each axis.
      let roundedNumerator =
        sumRayTerms(getFrameProduct(offset.x, focal.y), getFrameProduct(-skew, offset.y));
      let horizontalError = getRayOffsetProductError(f32(pixel.x), principal.x, offset.x, focal.y);
      let verticalError = getRayOffsetProductError(f32(pixel.y), principal.y, offset.y, -skew);
      let numerator = addRayOffsetErrors(roundedNumerator, horizontalError, verticalError);
      horizontalNonzero = numerator.words.x != 0u;
      var horizontal = 0.0;
      if (horizontalNonzero) {
        let denominator = frexp(focal.x * focal.y);
        let exponent = numerator.exponent + 121 - denominator.exp;
        let commonExponent = max(ray.exponent, exponent);
        ray.components = vec3f(0.0, ray.components.yz * ldexp(1.0, ray.exponent - commonExponent));
        ray.exponent = commonExponent;
        if (exponent - commonExponent >= -126) {
          horizontal = ldexp(getFrameDyadicFraction(numerator) / denominator.fract,
            exponent - commonExponent);
        }
      }
      ray.components.x = horizontal;
    } else {
      horizontalNonzero = true;
    }
  }
  // This shared-exponent representation cannot retain arbitrarily disparate components.
  // Suppress rays with a nonzero numerator whose scaled component became zero or subnormal.
  let precisionLost = (horizontalNonzero && magnitudeBits(ray.components.x) < 0x00800000u) ||
    (verticalNonzero && magnitudeBits(ray.components.y) < 0x00800000u);
  return CheckedRay(ray, precisionLost);
}

fn getDepth(sourcePixel: u32) -> f32 {
  let sourceDepth = depthValues[depthValuesOffset + sourcePixel];
  if (!isFiniteValue(sourceDepth)) { return 0.0; }
  if (RELATIVE_DEPTH) {
    if (abs(sourceDepth) > ${floatLiteral(MAXIMUM_RELATIVE_INPUT_MAGNITUDE)}) { return 0.0; }
    let scaled = getFrameProduct(parameter(${parameterWords.depthScale}u), sourceDepth);
    let shift = getFrameProduct(parameter(${parameterWords.depthShift}u), 1.0);
    let mapped = sumRayTerms(scaled, shift);
    if (mapped.exponent + 121 < -126) { return 0.0; }
    return getFrameDyadicValue(mapped);
  }
  return sourceDepth;
}

fn cameraPoint(ray: ScaledPinholeRay, depth: f32) -> vec3f {
  if (RAY_DISTANCE) { return normalize(ray.components) * depth; }
  // The camera bounds keep the ray exponent below 75 and the axial scale below 2^123.
  // Restore axial values without losing Z to a shared scale and subsequent rounding.
  let horizontalScale = depth * ldexp(1.0, ray.exponent);
  return vec3f(ray.components.xy * horizontalScale, depth);
}
`;

function getPointsBody(hasMask: boolean): string {
  return /* wgsl */ `
let pixel = vec2u(index % SAMPLED_WIDTH, index / SAMPLED_WIDTH) * STRIDE;
let sourcePixel = pixel.y * WIDTH + pixel.x;
pixelRowsOut[pixelRowsOutOffset + index] = sourcePixel;
let positionWord = positionsOutOffset + 3u * index;
positionsOut[positionWord] = 0x7fc00000u;
positionsOut[positionWord + 1u] = 0x7fc00000u;
positionsOut[positionWord + 2u] = 0x7fc00000u;
validityOut[validityOutOffset + index] = 0u;
let frameState = frameFlags[frameFlagsOffset];
if ((frameState & FRAME_READY) == 0u) { return; }
${hasMask ? 'if (depthMask[depthMaskOffset + sourcePixel] == 0u) { return; }' : ''}
let depth = getDepth(sourcePixel);
if (depth < ${floatLiteral(MINIMUM_DEPTH)} || depth > ${floatLiteral(MAXIMUM_DEPTH)}) { return; }

let checkedRay = getCheckedRay(pixel, principalPoint(), focalLengths(), parameter(${parameterWords.skew}u));
if (checkedRay.precisionLost) {
  atomicOr(&inversionIssues[inversionIssuesOffset], RAY_PRECISION_LOSS);
  return;
}
var ray = checkedRay.ray;
var certified = true;
if ((frameState & FRAME_DISTORTED) != 0u) {
  let inverse = undistort(ray.components.xy / ray.components.z);
  if (inverse.issue != 0u) {
    atomicOr(&inversionIssues[inversionIssuesOffset], inverse.issue);
    if (inverse.issue != INVERSION_EXHAUSTED) { return; }
    certified = false;
  }
  ray = ScaledPinholeRay(vec3f(inverse.coordinate, 1.0), 0);
}
let world = applyPoseRecord(readPose(), cameraPoint(ray, depth));
let words = bitcast<vec3u>(world);
positionsOut[positionWord] = words.x;
positionsOut[positionWord + 1u] = words.y;
positionsOut[positionWord + 2u] = words.z;
validityOut[validityOutOffset + index] = u32(certified);
`;
}

/** @internal Declare frame validation, independent pixel lifting and optional attribute gathers. */
export function createDepthUnprojectionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: DepthUnprojectionPlan
): readonly GPUCommandNode<Parameters>[] {
  const {id, inputs, output} = plan;
  if (!inputs.parameters) {
    const calibrationBytes =
      GPU_DEPTH_UNPROJECTION_PARAMETER_LENGTH * Float32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'resident calibration scratch',
      calibrationBytes,
      'use a device that supports the calibration record'
    );
    validateMaximumCount(
      id,
      'resident calibration scratch byteLength',
      calibrationBytes,
      graph.device.limits.maxBufferSize
    );
  }
  // A validated scalar models both one-word scratch bindings during preflight.
  // The packed resident calibration size is checked separately before allocation.
  const kernels = getDepthUnprojectionKernels<Parameters>(
    plan,
    output.status.complete,
    inputs.parameters ?? inputs.depth
  );
  const layouts = kernels.map(kernel =>
    preflightWGSLKernelNode(graph, {
      ...kernel,
      workgroupSize: getAutomaticWGSLKernelWorkgroupSize(kernel.invocationCount)
    })
  );
  const frameFlags = createContributorTransientView(
    graph,
    `${id}-internal-frame-flags`,
    'uint32',
    1
  );
  const inversionIssues = createContributorTransientView(
    graph,
    `${id}-internal-inversion-issues`,
    'uint32',
    1
  );
  const calibration =
    inputs.parameters ??
    createContributorTransientView(
      graph,
      `${id}-internal-calibration`,
      'float32',
      GPU_DEPTH_UNPROJECTION_PARAMETER_LENGTH
    );
  return kernels.map((kernel, index) =>
    createPreflightedWGSLKernelNode(
      graph,
      {
        ...kernel,
        bindings: kernel.bindings.map(binding => {
          if (binding.name === 'frameFlags') return {...binding, view: frameFlags};
          if (binding.name === 'inversionIssues') return {...binding, view: inversionIssues};
          if (binding.name === 'calibration') return {...binding, view: calibration};
          return binding;
        })
      },
      layouts[index]
    )
  );
}

function getDepthUnprojectionKernels<Parameters>(
  plan: DepthUnprojectionPlan,
  scratchScalar: GraphDataView<'uint32'>,
  calibration: GraphDataView<'float32'>
): WGSLKernelProps<Parameters>[] {
  const {id, inputs, output, pointCount} = plan;
  const sharedRecords = inputs.parameters === undefined;
  const calibrationDeclarations = getCalibrationWGSL(sharedRecords);
  const cameraBindings = [
    ...(inputs.intrinsics ? [getWGSLKernelBinding('pinholeRecord', inputs.intrinsics)] : []),
    ...(inputs.distortion ? [getWGSLKernelBinding('distortionRecord', inputs.distortion)] : []),
    ...(inputs.cameraToWorld ? [getWGSLKernelBinding('poseRecord', inputs.cameraToWorld)] : []),
    ...(inputs.unprojectionParameters
      ? [getWGSLKernelBinding('optionRecord', inputs.unprojectionParameters)]
      : [])
  ];
  const kernels: WGSLKernelProps<Parameters>[] = [
    {
      id: `${id}-validate-frame`,
      operation: id,
      variant: 'validate-frame',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('calibration', calibration, sharedRecords ? 'read_write' : 'read'),
        ...cameraBindings,
        getWGSLKernelBinding('frameFlags', scratchScalar, 'read_write'),
        getWGSLKernelBinding('inversionIssues', scratchScalar, 'read_write'),
        ...(inputs.inputComplete
          ? [getWGSLKernelBinding('inputComplete', inputs.inputComplete)]
          : [])
      ],
      declarations:
        calibrationDeclarations +
        FRAME_VALIDATION_WGSL +
        (sharedRecords ? getResidentCalibrationLoaders(inputs) : ''),
      constants: {RELATIVE_DEPTH: Number(plan.depthKind === 'relative')},
      body: /* wgsl */ `
inversionIssues[inversionIssuesOffset] = 0u;
frameFlags[frameFlagsOffset] = 0u;
${inputs.inputComplete ? 'if (inputComplete[inputCompleteOffset] != 1u) { return; }' : ''}
${sharedRecords ? getResidentCalibrationBody(inputs) : ''}
if (!frameIsReady()) { return; }
let distorted = any(radialCoefficients() != vec3f(0.0)) || any(tangentialCoefficients() != vec2f(0.0));
frameFlags[frameFlagsOffset] = FRAME_READY | select(0u, FRAME_DISTORTED, distorted);
`
    },
    {
      id: `${id}-points`,
      operation: id,
      variant: 'points',
      invocationCount: pointCount,
      bindings: [
        getWGSLKernelBinding('depthValues', inputs.depth),
        ...(inputs.depthValidity ? [getWGSLKernelBinding('depthMask', inputs.depthValidity)] : []),
        getWGSLKernelBinding('calibration', calibration),
        getWGSLKernelBinding('frameFlags', scratchScalar),
        getWGSLKernelBinding('inversionIssues', scratchScalar, 'atomic'),
        {name: 'positionsOut', view: output.positions, type: 'u32', access: 'read_write'},
        getWGSLKernelBinding('pixelRowsOut', output.pixelRows, 'read_write'),
        getWGSLKernelBinding('validityOut', output.validity, 'read_write')
      ],
      declarations: calibrationDeclarations + POINTS_WGSL,
      constants: {
        WIDTH: plan.width,
        SAMPLED_WIDTH: plan.sampledWidth,
        STRIDE: plan.stride,
        MAXIMUM_ITERATIONS: plan.maximumIterations,
        RAY_DISTANCE: Number(plan.depthKind === 'ray-distance'),
        RELATIVE_DEPTH: Number(plan.depthKind === 'relative')
      },
      body: getPointsBody(Boolean(inputs.depthValidity))
    }
  ];
  if (inputs.colors && output.colors) {
    kernels.push(
      getAttributeKernel<Parameters>(
        plan,
        calibration,
        inputs.colors,
        output.colors,
        inputs.colorValidity,
        output.colorValidity
      )
    );
  }
  if (inputs.normals && output.normals) {
    kernels.push(
      getAttributeKernel<Parameters>(
        plan,
        calibration,
        inputs.normals,
        output.normals,
        inputs.normalValidity,
        output.normalValidity
      )
    );
  }
  kernels.push({
    id: `${id}-publish-status`,
    operation: id,
    variant: 'publish-status',
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('frameFlags', scratchScalar),
      getWGSLKernelBinding('inversionIssues', scratchScalar),
      getWGSLKernelBinding('completeOut', output.status.complete, 'read_write'),
      getWGSLKernelBinding('approximationOut', output.status.approximation, 'read_write'),
      getWGSLKernelBinding('convergedOut', output.status.converged, 'read_write'),
      getWGSLKernelBinding(
        'iterationLimitReachedOut',
        output.status.iterationLimitReached,
        'read_write'
      )
    ],
    declarations: FLAGS_WGSL,
    body: /* wgsl */ `
let frameState = frameFlags[frameFlagsOffset];
let issues = inversionIssues[inversionIssuesOffset];
let complete = u32((frameState & FRAME_READY) != 0u && issues == 0u);
completeOut[completeOutOffset] = complete;
convergedOut[convergedOutOffset] = complete;
approximationOut[approximationOutOffset] = u32((frameState & FRAME_DISTORTED) != 0u);
iterationLimitReachedOut[iterationLimitReachedOutOffset] = u32((issues & INVERSION_EXHAUSTED) != 0u);
`
  });
  return kernels;
}

function getAttributeKernel<Parameters>(
  {id, output, pointCount}: DepthUnprojectionPlan,
  calibration: GraphDataView<'float32'>,
  source: GraphDataView<'float32x3' | 'float32x4'>,
  destination: GraphDataView<'float32x3' | 'float32x4'>,
  sourceValidity?: GraphDataView<'uint32'>,
  destinationValidity?: GraphDataView<'uint32'>
): WGSLKernelProps<Parameters> {
  const normal = source.format === 'float32x3';
  const variant = normal ? 'normals' : 'colors';
  const components = normal ? 3 : 4;
  const copyAttribute = normal
    ? /* wgsl */ `
let direction = vec3f(sourceValues[base], sourceValues[base + 1u], sourceValues[base + 2u]);
if (finiteVector(direction)) {
  let largest = max(abs(direction.x), max(abs(direction.y), abs(direction.z)));
  // Rescale before rotation and normalization, without tiny divisors or large products.
  if (largest >= ${floatLiteral(2 ** -60)} && largest <= ${floatLiteral(2 ** 60)}) {
    attributeValue = normalize(poseRecordRotation(readPose()) * (direction / largest));
    attributeValid = 1u;
  }
}`
    : /* wgsl */ `
let color = vec4f(sourceValues[base], sourceValues[base + 1u],
                  sourceValues[base + 2u], sourceValues[base + 3u]);
if (finiteVector(color.xyz) && isFiniteValue(color.w)) {
  attributeValue = color;
  attributeValid = 1u;
}`;
  return {
    id: `${id}-${variant}`,
    operation: id,
    variant,
    invocationCount: pointCount,
    bindings: [
      getWGSLKernelBinding('pointValidity', output.validity),
      getWGSLKernelBinding('pixelRows', output.pixelRows),
      getWGSLKernelBinding('sourceValues', source),
      ...(sourceValidity ? [getWGSLKernelBinding('sourceValidity', sourceValidity)] : []),
      ...(normal ? [getWGSLKernelBinding('calibration', calibration)] : []),
      getWGSLKernelBinding('attributeOut', destination, 'read_write'),
      ...(destinationValidity
        ? [getWGSLKernelBinding('attributeValidityOut', destinationValidity, 'read_write')]
        : [])
    ],
    declarations: FINITE_VECTORS_WGSL + (normal ? POSE_WGSL : ''),
    body: /* wgsl */ `
var attributeValue = vec${components}f(0.0);
var attributeValid = 0u;
if (pointValidity[pointValidityOffset + index] != 0u) {
  let sourcePixel = pixelRows[pixelRowsOffset + index];
  if (${sourceValidity ? 'sourceValidity[sourceValidityOffset + sourcePixel] != 0u' : 'true'}) {
    let base = sourceValuesOffset + ${components}u * sourcePixel;
    ${copyAttribute}
  }
}
let destination = attributeOutOffset + ${components}u * index;
attributeOut[destination] = attributeValue.x;
attributeOut[destination + 1u] = attributeValue.y;
attributeOut[destination + 2u] = attributeValue.z;
${normal ? '' : 'attributeOut[destination + 3u] = attributeValue.w;'}
${destinationValidity ? 'attributeValidityOut[attributeValidityOutOffset + index] = attributeValid;' : ''}
`
  };
}
