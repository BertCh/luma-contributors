// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_AVAILABILITY,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE} from '../voxelization/occupancy-fusion/occupancy-fusion-parameters';
import {SPLAT_FRAME_DYADIC_WGSL} from '../../splat-analysis/operations/splat-frame-dyadic-wgsl';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../analysis-core/contracts/pose-record-convert-kernels';
import {
  BIRDS_EYE_VIEW_PROBABILITY_SCALE,
  BIRDS_EYE_VIEW_PROBABILITY_TOLERANCE_DENOMINATOR,
  BIRDS_EYE_VIEW_RIGID_TOLERANCE_DENOMINATOR,
  GPU_BIRDS_EYE_VIEW_FUSION_CAMERA_PARAMETER_LENGTH
} from './birds-eye-view-fusion-parameters';
import {BIRDS_EYE_VIEW_TRAVERSAL_WGSL} from './birds-eye-view-fusion-traversal-wgsl';
import type {GPUBirdsEyeViewFusionProps} from './gpu-birds-eye-view-fusion';

const OPERATION = 'GPUBirdsEyeViewFusion';
const EVIDENCE_HEADER_WORDS = 4;
const DIAGNOSTIC_WORDS = 7;

const EVIDENCE_WGSL = /* wgsl */ `
override EVIDENCE_STRIDE: u32;
const FREE_WORD: u32 = 0u;
const HIT_WORD: u32 = 1u;
const HEIGHT_WORD: u32 = 2u;
const COVERAGE_WORD: u32 = 3u;
const PROBABILITY_WORD: u32 = ${EVIDENCE_HEADER_WORDS}u;
`;

const DIAGNOSTICS_WGSL = /* wgsl */ `
const INVALID_COUNT_WORD: u32 = 0u;
const INVALID_PARAMETERS_WORD: u32 = 1u;
const INPUT_INCOMPLETE_WORD: u32 = 2u;
const GLOBAL_INVALID_WORD: u32 = 3u;
const APPROXIMATION_WORD: u32 = 4u;
const CAMERA_BIT_WORD: u32 = 5u;
const ENABLED_CAMERA_BIT_WORD: u32 = 6u;
`;

const FRAME_COMPLETENESS_WGSL = /* wgsl */ `
fn isFrameComplete() -> bool {
  return (diagnostics[diagnosticsOffset + INVALID_COUNT_WORD] |
          diagnostics[diagnosticsOffset + INVALID_PARAMETERS_WORD] |
          diagnostics[diagnosticsOffset + INPUT_INCOMPLETE_WORD]) == 0u;
}
`;

const HEIGHT_ORDER_WGSL = /* wgsl */ `
${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
fn getHeightKey(value: f32) -> u32 {
  return getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(value));
}
`;

const TRANSFORM_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}

fn isFiniteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
${GPU_CAMERA_GEOMETRY_WGSL}
`;

const VALIDATE_TRANSFORM_WGSL = /* wgsl */ `
${VALID_MATRIX_POSE_BASIS_WGSL}

fn isValidTransform(pose: array<f32, ${GPU_POSE_RECORD_LAYOUT.wordCount}>, usesSharedRecord: bool) -> bool {
  let rotation = poseRecordRotation(pose);
  let rowsMatrix = transpose(rotation);
  let first = rowsMatrix[0];
  let second = rowsMatrix[1];
  let third = rowsMatrix[2];
  if (!isFiniteVector(first) || !isFiniteVector(second) || !isFiniteVector(third) ||
      !isFiniteVector(poseRecordTranslation(pose)) ||
      any(abs(first) > vec3f(2.0)) || any(abs(second) > vec3f(2.0)) ||
      any(abs(third) > vec3f(2.0))) {
    return false;
  }
  if (usesSharedRecord) { return poseConvertIsRigid(rotation); }
  var rows = array<vec3f, 3>(first, second, third);
  for (var left = 0u; left < 3u; left++) {
    for (var right = left; right < 3u; right++) {
      if (!hasValidMappingGramEntry(rows[left], rows[right], left == right,
      ${BIRDS_EYE_VIEW_RIGID_TOLERANCE_DENOMINATOR}u)) { return false; }
    }
  }
  // The Gram bound above makes the determinant's magnitude close to one. Only its sign is needed.
  return dot(first, cross(second, third)) > 0.0;
}

fn isPositiveNormal(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  return bits >= 0x00800000u && bits < 0x7f800000u;
}
`;

const READ_RIG_WGSL = getGPUCameraRecordLoadWGSL('rigToWorld', 'pose');
const READ_CAMERA_WGSL =
  getGPUCameraRecordLoadWGSL('cameraParameters', 'pinhole', 'loadCameraIntrinsics') +
  getGPUCameraRecordLoadWGSL('cameraParameters', 'pose', 'loadCameraToRig');

const STAMP_HISTORY_WGSL = /* wgsl */ `
let stampWord = lastSeenFrameStampOffset + index * ${GPU_FRAME_STAMP_LAYOUT.wordCount}u;
let validityWord = lastSeenValidityOffset + index;
let resetHistory = parameters[parametersOffset + 6u] == 1u;
if (evidence[base + COVERAGE_WORD] == 0u) {
  if (resetHistory) {
    lastSeenValidity[validityWord] = 0u;
    ${Array.from(
      {length: GPU_FRAME_STAMP_LAYOUT.wordCount},
      (_, word) => `lastSeenFrameStamp[stampWord + ${word}u] = 0u;`
    ).join('\n    ')}
  }
  return;
}
if (!resetHistory && lastSeenValidity[validityWord] != 0u) {
  let previous = vec2u(
    lastSeenFrameStamp[stampWord + ${GPU_FRAME_STAMP_LAYOUT.frameIndexHigh}u],
    lastSeenFrameStamp[stampWord + ${GPU_FRAME_STAMP_LAYOUT.frameIndexLow}u]
  );
  let current = vec2u(
    frameStamp[frameStampOffset + ${GPU_FRAME_STAMP_LAYOUT.frameIndexHigh}u],
    frameStamp[frameStampOffset + ${GPU_FRAME_STAMP_LAYOUT.frameIndexLow}u]
  );
  if (!isLessUint64(previous, current)) { return; }
}
${Array.from(
  {length: GPU_FRAME_STAMP_LAYOUT.wordCount},
  (_, word) => `lastSeenFrameStamp[stampWord + ${word}u] = frameStamp[frameStampOffset + ${word}u];`
).join('\n')}
lastSeenValidity[validityWord] = 1u;
`;

const PROBABILITY_WGSL = /* wgsl */ `
override CLASS_COUNT: u32;
const PROBABILITY_TOLERANCE_DENOMINATOR: u32 = ${BIRDS_EYE_VIEW_PROBABILITY_TOLERANCE_DENOMINATOR}u;

fn hasValidProbabilityTotal(pixelBase: u32, roundedTotal: f32) -> bool {
  let tolerance = 1.0 / f32(PROBABILITY_TOLERANCE_DENOMINATOR);
  let deviation = abs(roundedTotal - 1.0);
  // Summing at most 32 nonnegative components in f32 has relative error below 1e-5.
  if (abs(deviation - tolerance) > 0.00001 * max(1.0, roundedTotal)) {
    return deviation < tolerance;
  }
  var sum: VoxelSum;
  // contract-allow: single-invocation CLASS_COUNT is capped at 32 at construction.
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let probability = classInputs[pixelBase + classIndex];
    addScaledVoxelProduct(&sum, vec3f(probability, 1.0, 1.0),
      PROBABILITY_TOLERANCE_DENOMINATOR, false);
  }
  // Compare exactly with 99/100 and 101/100 using the binary32 input words.
  let denominator = f32(PROBABILITY_TOLERANCE_DENOMINATOR);
  addVoxelProduct(&sum, vec3f(denominator - 1.0, 1.0, 1.0), true);
  if (voxelSumSign(&sum) < 0) { return false; }
  addVoxelProduct(&sum, vec3f(2.0, 1.0, 1.0), true);
  return voxelSumSign(&sum) <= 0;
}

fn depositProbabilityMass(pixelIndex: u32, cellBase: u32) {
  let pixelBase = classInputsOffset + pixelIndex * CLASS_COUNT;
  var probabilityTotal = 0.0;
  // contract-allow: single-invocation CLASS_COUNT is capped at 32 at construction.
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let probability = classInputs[pixelBase + classIndex];
    let bits = bitcast<u32>(probability);
    let magnitude = bits & 0x7fffffffu;
    // Preserve the sign test on devices that flush subnormal f32 operands.
    if (magnitude > 0x3f800000u || ((bits >> 31u) != 0u && magnitude != 0u)) {
      atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
      return;
    }
    probabilityTotal += probability;
  }
  if (!hasValidProbabilityTotal(pixelBase, probabilityTotal)) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
    return;
  }
  // At most 1051 units per accepted vector: 1024 × 1.01 plus half a unit per class,
  // rounded up conservatively. Even all 2097151 rays in one cell fit a u32 total.
  var approximated = probabilityTotal != 1.0;
  // contract-allow: single-invocation CLASS_COUNT is capped at 32 at construction.
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let probability = classInputs[pixelBase + classIndex];
    let scaled = probability * ${BIRDS_EYE_VIEW_PROBABILITY_SCALE}.0;
    let integerPart = floor(scaled);
    let units = u32(integerPart) + select(0u, 1u, scaled - integerPart >= 0.5);
    approximated = approximated || f32(units) / ${BIRDS_EYE_VIEW_PROBABILITY_SCALE}.0 != probability;
    atomicAdd(&evidence[cellBase + PROBABILITY_WORD + classIndex], units);
  }
  if (approximated) { atomicOr(&diagnostics[diagnosticsOffset + APPROXIMATION_WORD], 1u); }
}
`;

export function getBirdsEyeViewFusionScratchLayout(cellCount: number, classCount: number) {
  const evidenceStride = EVIDENCE_HEADER_WORDS + classCount;
  return {
    evidenceStride,
    evidenceLength: cellCount * evidenceStride,
    diagnosticsLength: DIAGNOSTIC_WORDS,
    cameraRecordLength: GPU_BIRDS_EYE_VIEW_FUSION_CAMERA_PARAMETER_LENGTH
  };
}

export function createBirdsEyeViewFusionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: Pick<
    GPUBirdsEyeViewFusionProps,
    'grid' | 'cameras' | 'frameStamp' | 'parameters' | 'output'
  > & {
    classCount: number;
    rigToWorld: NonNullable<GPUBirdsEyeViewFusionProps['rigToWorld']>;
    sharedRigPose: boolean;
  },
  cellCount: number,
  maximumCellVisitsPerRay: number
): GPUCommandNode<Parameters>[] {
  const {grid, cameras, rigToWorld, sharedRigPose, frameStamp, parameters, output, classCount} =
    configuration;
  const {evidenceStride, evidenceLength, diagnosticsLength, cameraRecordLength} =
    getBirdsEyeViewFusionScratchLayout(cellCount, classCount);
  const evidence = createContributorTransientView(
    graph,
    `${id}-internal-evidence`,
    'uint32',
    evidenceLength
  );
  const diagnostics = createContributorTransientView(
    graph,
    `${id}-internal-diagnostics`,
    'uint32',
    diagnosticsLength
  );
  const cameraRecord = cameras.some(camera => camera.intrinsics !== undefined)
    ? createContributorTransientView(
        graph,
        `${id}-internal-camera-record`,
        'float32',
        cameraRecordLength
      )
    : undefined;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      // contract-allow: single-invocation six Gram entries use at most 71 words per sign check.
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('rigToWorld', rigToWorld),
        getWGSLKernelBinding('diagnostics', diagnostics, 'read_write')
      ],
      declarations: `${DIAGNOSTICS_WGSL}${TRANSFORM_WGSL}${VALIDATE_TRANSFORM_WGSL}${READ_RIG_WGSL}${HEIGHT_ORDER_WGSL}`,
      body: /* wgsl */ `
let originX = bitcast<f32>(parameters[parametersOffset]);
let originY = bitcast<f32>(parameters[parametersOffset + 1u]);
let cellSize = bitcast<f32>(parameters[parametersOffset + 2u]);
let minimumHeight = bitcast<f32>(parameters[parametersOffset + 3u]);
let maximumHeight = bitcast<f32>(parameters[parametersOffset + 4u]);
let reset = parameters[parametersOffset + 6u];
let valid = isFiniteValue(originX) && isFiniteValue(originY) && isPositiveNormal(cellSize) &&
  isFiniteValue(minimumHeight) && isFiniteValue(maximumHeight) &&
  getHeightKey(minimumHeight) < getHeightKey(maximumHeight) &&
  ${frameStamp ? '' : 'parameters[parametersOffset + 5u] != 0xffffffffu && '}
  reset <= 1u && isValidTransform(load_rigToWorld(rigToWorldOffset), ${sharedRigPose});
let bad = select(1u, 0u, valid);
diagnostics[diagnosticsOffset + INVALID_COUNT_WORD] = 0u;
diagnostics[diagnosticsOffset + INVALID_PARAMETERS_WORD] = bad;
diagnostics[diagnosticsOffset + INPUT_INCOMPLETE_WORD] = 0u;
diagnostics[diagnosticsOffset + GLOBAL_INVALID_WORD] = bad;
diagnostics[diagnosticsOffset + APPROXIMATION_WORD] = 0u;
diagnostics[diagnosticsOffset + CAMERA_BIT_WORD] = 0u;
`
    }),
    createFillNode(graph, {
      id: `${id}-clear-evidence`,
      operation: OPERATION,
      view: evidence,
      type: 'u32',
      value: '0u'
    })
  ];

  // Each prepare/fuse pair uses the same read-write diagnostics view, so graph hazards preserve
  // camera order. Passing the bit through that view lets equal-shaped cameras share pipelines.
  for (const [cameraIndex, camera] of cameras.entries()) {
    const {
      imageGrid,
      cameraParameters,
      intrinsics,
      cameraToRig,
      depth,
      classProbabilities,
      availability,
      inputComplete
    } = camera;
    const {validity} = depth;
    const packedCamera = cameraParameters ?? cameraRecord;
    if (!packedCamera) throw new Error(`${id} camera records scratch is required`);
    const pinholeWords = GPU_PINHOLE_RECORD_LAYOUT.wordCount;
    const split = intrinsics !== undefined && cameraToRig !== undefined;
    const prepareBindings = split
      ? [
          getWGSLKernelBinding('intrinsics', intrinsics),
          getWGSLKernelBinding('cameraToRig', cameraToRig),
          getWGSLKernelBinding('cameraParameters', packedCamera, 'read_write')
        ]
      : [getWGSLKernelBinding('cameraParameters', packedCamera)];
    const prepareLoaders = split
      ? getGPUCameraRecordLoadWGSL('intrinsics', 'pinhole') +
        getGPUCameraRecordLoadWGSL('cameraToRig', 'pose')
      : READ_CAMERA_WGSL;
    const copyCamera = split
      ? Array.from(
          {length: GPU_BIRDS_EYE_VIEW_FUSION_CAMERA_PARAMETER_LENGTH},
          (_, word) =>
            `cameraParameters[packedBase + ${word}u] = ${
              word < pinholeWords ? `optics[${word}]` : `pose[${word - pinholeWords}]`
            };`
        ).join('\n  ')
      : '';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prepare-camera-${cameraIndex}`,
        operation: OPERATION,
        // contract-allow: single-invocation six Gram entries use at most 71 words per sign check.
        invocationCount: 1,
        bindings: [
          ...prepareBindings,
          getWGSLKernelBinding('diagnostics', diagnostics, 'read_write'),
          ...(availability ? [getWGSLKernelBinding('availability', availability)] : []),
          ...(inputComplete ? [getWGSLKernelBinding('inputComplete', inputComplete)] : [])
        ],
        declarations: `${DIAGNOSTICS_WGSL}${TRANSFORM_WGSL}${VALIDATE_TRANSFORM_WGSL}${prepareLoaders}`,
        body: /* wgsl */ `
// Every slot advances the bit, including unavailable cameras. The rig has at most 32 slots.
let cameraBitWord = diagnosticsOffset + CAMERA_BIT_WORD;
let cameraBit = max(1u, diagnostics[cameraBitWord] << 1u);
diagnostics[cameraBitWord] = cameraBit;
let enabledBitWord = diagnosticsOffset + ENABLED_CAMERA_BIT_WORD;
diagnostics[enabledBitWord] = 0u;
${availability ? `if (availability[availabilityOffset] != ${GPU_CAMERA_AVAILABILITY.available}u) { return; }` : ''}
${
  inputComplete
    ? `
if (inputComplete[inputCompleteOffset] != 1u) {
  diagnostics[diagnosticsOffset + INPUT_INCOMPLETE_WORD] = 1u;
  return;
}
`
    : ''
}
if (diagnostics[diagnosticsOffset + GLOBAL_INVALID_WORD] != 0u) { return; }
let packedBase = cameraParametersOffset;
let optics = ${split ? 'load_intrinsics(intrinsicsOffset)' : 'loadCameraIntrinsics(packedBase)'};
let pose = ${split ? 'load_cameraToRig(cameraToRigOffset)' : `loadCameraToRig(packedBase + ${pinholeWords}u)`};
let valid =
  isPositiveNormal(optics[${GPU_PINHOLE_RECORD_LAYOUT.fx}]) &&
  isPositiveNormal(optics[${GPU_PINHOLE_RECORD_LAYOUT.fy}]) &&
  isFiniteValue(optics[${GPU_PINHOLE_RECORD_LAYOUT.cx}]) &&
  isFiniteValue(optics[${GPU_PINHOLE_RECORD_LAYOUT.cy}]) &&
  isValidTransform(pose, ${Boolean(split)});
if (!valid) {
  diagnostics[diagnosticsOffset + INVALID_PARAMETERS_WORD] = 1u;
  return;
}
${copyCamera}
diagnostics[enabledBitWord] = cameraBit;
`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-fuse-camera-${cameraIndex}`,
        operation: OPERATION,
        invocationCount: imageGrid.width * imageGrid.height,
        bindings: [
          getWGSLKernelBinding('parameters', parameters),
          getWGSLKernelBinding('rigToWorld', rigToWorld),
          getWGSLKernelBinding('cameraParameters', packedCamera),
          getWGSLKernelBinding('depthValues', depth.storage.values),
          getWGSLKernelBinding('diagnostics', diagnostics, 'atomic'),
          getWGSLKernelBinding('evidence', evidence, 'atomic'),
          ...(validity ? [getWGSLKernelBinding('depthValidity', validity)] : []),
          ...(classProbabilities ? [getWGSLKernelBinding('classInputs', classProbabilities)] : [])
        ],
        constants: {
          GRID_WIDTH: grid.width,
          GRID_HEIGHT: grid.height,
          IMAGE_WIDTH: imageGrid.width,
          EVIDENCE_STRIDE: evidenceStride,
          MAXIMUM_CELL_VISITS: maximumCellVisitsPerRay,
          ...(classProbabilities ? {CLASS_COUNT: classCount} : {})
        },
        declarations: /* wgsl */ `
${DIAGNOSTICS_WGSL}
${EVIDENCE_WGSL}
${TRANSFORM_WGSL}
${READ_RIG_WGSL}
${READ_CAMERA_WGSL}
${HEIGHT_ORDER_WGSL}
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
override IMAGE_WIDTH: u32;
override MAXIMUM_CELL_VISITS: u32;
${BIRDS_EYE_VIEW_TRAVERSAL_WGSL}
${SCALED_QUOTIENT_WGSL}
${SPLAT_FRAME_DYADIC_WGSL}
fn getGroundReturnCell(endpoint: vec3f, placement: GroundPlacement, dimensions: vec2u) -> vec2i {
  return vec2i(
    getPointVoxelAxis(endpoint.x, placement.origin.x, placement.cellSize, dimensions.x),
    getPointVoxelAxis(endpoint.y, placement.origin.y, placement.cellSize, dimensions.y)
  );
}

fn isGroundObstacleHeight(height: f32, placement: GroundPlacement) -> bool {
  let heightKey = getHeightKey(height);
  return heightKey >= getHeightKey(placement.minimumHeight) &&
    heightKey <= getHeightKey(placement.maximumHeight);
}

fn isRoundedGroundReturnOnBoundary(
  start: vec3f, endpoint: vec3f, cell: vec2i, placement: GroundPlacement, dimensions: vec2u
) -> bool {
  for (var axis = 0u; axis < 2u; axis++) {
    if (endpoint[axis] == start[axis]) { continue; }
    // A rounded return on the upper border is already outside the grid.
    let face = select(f32(dimensions[axis]), f32(cell[axis]), cell[axis] >= 0);
    if (compareVoxelPlane(endpoint[axis], placement.origin[axis], placement.cellSize, face) == 0) {
      return true;
    }
  }
  return endpoint.z != start.z &&
    (endpoint.z == placement.minimumHeight || endpoint.z == placement.maximumHeight);
}

fn getGroundRayRemainder(pixel: f32, principal: f32, depth: f32, focal: f32, rounded: f32) -> f32 {
  let residual = sumFrameTerms(getFrameProduct(pixel, depth), getFrameProduct(-principal, depth),
    getFrameProduct(-rounded, focal), FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return getScaledQuotient(getFrameDyadicFraction(residual), focal, 1.0, residual.exponent + 121);
}

fn getGroundRotatedCoordinate(axis: vec3f, high: vec3f, low: vec3f, origin: f32) -> FrameDyadic {
  let lowPart = sumFrameTerms(getFrameProduct(axis.x, low.x), getFrameProduct(axis.y, low.y),
    getFrameProduct(axis.z, low.z), FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return sumFrameTerms(getFrameProduct(axis.x, high.x), getFrameProduct(axis.y, high.y),
    getFrameProduct(axis.z, high.z), getFrameProduct(origin, 1.0), lowPart);
}

fn getGroundCoordinateWords(value: FrameDyadic) -> vec2f {
  let high = getFrameDyadicValue(value);
  let low = sumFrameTerms(value, getFrameProduct(-high, 1.0),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return vec2f(high, getFrameDyadicValue(low));
}

fn getGroundPreciseEndpoint(
  high: vec3f, low: vec3f, cameraRotation: mat3x3f, rigRotation: mat3x3f, start: vec3f
) -> vec3f {
  let cameraAxes = transpose(cameraRotation);
  let rigAxes = transpose(rigRotation);
  let first = getGroundCoordinateWords(getGroundRotatedCoordinate(cameraAxes[0], high, low, 0.0));
  let second = getGroundCoordinateWords(getGroundRotatedCoordinate(cameraAxes[1], high, low, 0.0));
  let third = getGroundCoordinateWords(getGroundRotatedCoordinate(cameraAxes[2], high, low, 0.0));
  let rigHigh = vec3f(first.x, second.x, third.x);
  let rigLow = vec3f(first.y, second.y, third.y);
  return vec3f(
    getFrameDyadicValue(getGroundRotatedCoordinate(rigAxes[0], rigHigh, rigLow, start.x)),
    getFrameDyadicValue(getGroundRotatedCoordinate(rigAxes[1], rigHigh, rigLow, start.y)),
    getFrameDyadicValue(getGroundRotatedCoordinate(rigAxes[2], rigHigh, rigLow, start.z))
  );
}

fn getDepthScaledRayComponent(pixelOffset: f32, depth: f32, focal: f32) -> f32 {
  let offsetParts = frexp(pixelOffset);
  let depthParts = frexp(depth);
  return getScaledQuotient(offsetParts.fract * depthParts.fract, focal, 1.0,
    offsetParts.exp + depthParts.exp);
}
${classProbabilities ? PROBABILITY_WGSL : ''}
`,
        body: /* wgsl */ `
let cameraBit = atomicLoad(&diagnostics[diagnosticsOffset + ENABLED_CAMERA_BIT_WORD]);
if (cameraBit == 0u) { return; }
${validity ? 'if (depthValidity[depthValidityOffset + index] == 0u) { return; }' : ''}
let axialDepth = depthValues[depthValuesOffset + index];
if (!isFiniteValue(axialDepth) || axialDepth <= 0.0) {
  atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
  return;
}
let pixel = vec2f(f32(index % IMAGE_WIDTH), f32(index / IMAGE_WIDTH));
let packedBase = cameraParametersOffset;
let optics = loadCameraIntrinsics(packedBase);
let cameraPoint = unprojectPinhole(pixel, axialDepth, optics);
let cameraPose = loadCameraToRig(packedBase + ${pinholeWords}u);
let worldPose = load_rigToWorld(rigToWorldOffset);
let start = applyPoseRecord(worldPose, poseRecordTranslation(cameraPose));
let cameraRotation = poseRecordRotation(cameraPose);
let rigRotation = poseRecordRotation(worldPose);
let displacement = rigRotation * (cameraRotation * cameraPoint);
var endpoint = start + displacement;
if (!isFiniteVector(start) || !isFiniteVector(endpoint)) {
  atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
  return;
}
let placement = getGroundPlacement();
let dimensions = vec2u(GRID_WIDTH, GRID_HEIGHT);
var returnCell = getGroundReturnCell(endpoint, placement, dimensions);
// The shared unprojection divides before applying depth. Multiplying first, with scaled
// mantissas, avoids a lost unit at exact lattice faces without changing ordinary ray words.
let scaledPoint = vec3f(
  getDepthScaledRayComponent(pixel.x - optics[${GPU_PINHOLE_RECORD_LAYOUT.cx}u], axialDepth,
    optics[${GPU_PINHOLE_RECORD_LAYOUT.fx}u]),
  getDepthScaledRayComponent(pixel.y - optics[${GPU_PINHOLE_RECORD_LAYOUT.cy}u], axialDepth,
    optics[${GPU_PINHOLE_RECORD_LAYOUT.fy}u]),
  axialDepth
);
let onBoundary = isRoundedGroundReturnOnBoundary(start, endpoint, returnCell, placement, dimensions);
if (onBoundary || any(cameraPoint.xy != scaledPoint.xy)) {
  let scaledEndpoint = start + rigRotation * (cameraRotation * scaledPoint);
  if (isFiniteVector(scaledEndpoint)) {
    let scaledReturnCell = getGroundReturnCell(scaledEndpoint, placement, dimensions);
    let obstacleAtEndpoint = isGroundObstacleHeight(endpoint.z, placement);
    if (onBoundary || any(scaledReturnCell != returnCell) ||
        isGroundObstacleHeight(scaledEndpoint.z, placement) != obstacleAtEndpoint) {
      // Decide in world space. A closer camera coordinate alone can round onto
      // the wrong side of a translated face after the final addition.
      let low = vec3f(
        getGroundRayRemainder(pixel.x, optics[${GPU_PINHOLE_RECORD_LAYOUT.cx}u], axialDepth,
          optics[${GPU_PINHOLE_RECORD_LAYOUT.fx}u], scaledPoint.x),
        getGroundRayRemainder(pixel.y, optics[${GPU_PINHOLE_RECORD_LAYOUT.cy}u], axialDepth,
          optics[${GPU_PINHOLE_RECORD_LAYOUT.fy}u], scaledPoint.y),
        0.0);
      let correctedEndpoint = getGroundPreciseEndpoint(scaledPoint, low, cameraRotation, rigRotation, start);
      if (isFiniteVector(correctedEndpoint)) {
        let correctedReturnCell = getGroundReturnCell(correctedEndpoint, placement, dimensions);
        if (any(correctedReturnCell != returnCell) ||
            isGroundObstacleHeight(correctedEndpoint.z, placement) != obstacleAtEndpoint) {
          endpoint = correctedEndpoint;
          returnCell = correctedReturnCell;
        }
      }
    }
  }
}
let direction = vec3i(
  compareVoxelCoordinates(endpoint.x, start.x),
  compareVoxelCoordinates(endpoint.y, start.y),
  compareVoxelCoordinates(endpoint.z, start.z)
);
if (all(direction == vec3i(0))) {
  atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
  return;
}
var obstacleCell = vec2i(-1);
if (isInsideGroundGrid(returnCell, dimensions)) {
  let base = getGroundEvidenceBase(returnCell);
  let heightKey = getHeightKey(endpoint.z);
  atomicMax(&evidence[base + HEIGHT_WORD], heightKey);
  atomicOr(&evidence[base + COVERAGE_WORD], cameraBit);
  if (isGroundObstacleHeight(endpoint.z, placement)) {
    obstacleCell = returnCell;
    atomicAdd(&evidence[base + HIT_WORD], 1u);
  }
  ${classProbabilities ? 'depositProbabilityMass(index, base);' : ''}
}
recordGroundFreeSpace(GroundRay(start, endpoint, direction), placement, dimensions, obstacleCell, cameraBit);
`
      })
    );
  }

  const {
    logOdds,
    validity,
    maximumHeight,
    coverageMask,
    coverageCount,
    lastSeenFrame,
    lastSeenFrameStamp,
    lastSeenValidity,
    friction,
    status
  } = output;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-grid`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('evidence', evidence),
        getWGSLKernelBinding('logOdds', logOdds, 'read_write'),
        getWGSLKernelBinding('validity', validity, 'read_write'),
        getWGSLKernelBinding('maximumHeight', maximumHeight, 'read_write'),
        getWGSLKernelBinding('coverageMask', coverageMask, 'read_write'),
        getWGSLKernelBinding('coverageCount', coverageCount, 'read_write')
      ],
      constants: {EVIDENCE_STRIDE: evidenceStride},
      declarations: `${EVIDENCE_WGSL}${GET_NAN_WGSL}${DECODE_ORDERED_KEY_WGSL}`,
      body: /* wgsl */ `
let base = evidenceOffset + index * EVIDENCE_STRIDE;
let freeCount = evidence[base + FREE_WORD];
let hitCount = evidence[base + HIT_WORD];
// Compute in half-log units before scaling, so even the largest frame fits safely in i32.
let odds = clamp(2 * i32(hitCount) - i32(freeCount), -8, 8);
logOdds[logOddsOffset + index] = odds * ${GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE / 2};
validity[validityOffset + index] = select(0u, 1u, (freeCount | hitCount) != 0u);
let heightKey = evidence[base + HEIGHT_WORD];
maximumHeight[maximumHeightOffset + index] =
  select(getNaN(), decodeOrderedKey(heightKey), heightKey != 0u);
let cameras = evidence[base + COVERAGE_WORD];
coverageMask[coverageMaskOffset + index] = cameras;
coverageCount[coverageCountOffset + index] = countOneBits(cameras);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-history`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('evidence', evidence),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('diagnostics', diagnostics),
        ...(lastSeenFrame
          ? [getWGSLKernelBinding('lastSeenFrame', lastSeenFrame, 'read_write')]
          : []),
        ...(frameStamp && lastSeenFrameStamp && lastSeenValidity
          ? [
              getWGSLKernelBinding('frameStamp', frameStamp),
              getWGSLKernelBinding('lastSeenFrameStamp', lastSeenFrameStamp, 'read_write'),
              getWGSLKernelBinding('lastSeenValidity', lastSeenValidity, 'read_write')
            ]
          : []),
        ...(friction ? [getWGSLKernelBinding('friction', friction, 'read_write')] : [])
      ],
      constants: {EVIDENCE_STRIDE: evidenceStride},
      declarations: `${EVIDENCE_WGSL}${DIAGNOSTICS_WGSL}${frameStamp ? UINT64_WGSL : ''}${friction ? FRAME_COMPLETENESS_WGSL + GET_NAN_WGSL : ''}`,
      body: /* wgsl */ `
let base = evidenceOffset + index * EVIDENCE_STRIDE;
${
  friction
    ? `
let freeOnly = evidence[base + FREE_WORD] != 0u && evidence[base + HIT_WORD] == 0u;
friction[frictionOffset + index] = select(getNaN(), 1.0, isFrameComplete() && freeOnly);
`
    : ''
}
if (diagnostics[diagnosticsOffset + GLOBAL_INVALID_WORD] != 0u) { return; }
${
  frameStamp
    ? STAMP_HISTORY_WGSL
    : `
let word = lastSeenFrameOffset + index;
var previous = 0xffffffffu;
if (parameters[parametersOffset + 6u] == 0u) { previous = lastSeenFrame[word]; }
if (evidence[base + COVERAGE_WORD] == 0u) {
  lastSeenFrame[word] = previous;
  return;
}
let frameIndex = parameters[parametersOffset + 5u];
lastSeenFrame[word] = select(max(previous, frameIndex), frameIndex, previous == 0xffffffffu);
`
}
`
    })
  );

  if (output.classProbabilities) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-classes`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          getWGSLKernelBinding('evidence', evidence),
          getWGSLKernelBinding('classOutputs', output.classProbabilities, 'read_write')
        ],
        constants: {EVIDENCE_STRIDE: evidenceStride, CLASS_COUNT: classCount},
        declarations: /* wgsl */ `
${EVIDENCE_WGSL}
${GET_NAN_WGSL}
override CLASS_COUNT: u32;
`,
        body: /* wgsl */ `
let classBase = evidenceOffset + index * EVIDENCE_STRIDE + PROBABILITY_WORD;
var total = 0u;
// contract-allow: single-invocation CLASS_COUNT is capped at 32 at construction.
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  total += evidence[classBase + classIndex];
}
let outputBase = classOutputsOffset + index * CLASS_COUNT;
// contract-allow: single-invocation CLASS_COUNT is capped at 32 at construction.
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  let probability = f32(evidence[classBase + classIndex]) / f32(max(total, 1u));
  classOutputs[outputBase + classIndex] = select(getNaN(), probability, total != 0u);
}
`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics),
        getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write'),
        getWGSLKernelBinding('invalidParameters', status.invalidParameters, 'read_write'),
        getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('approximation', status.approximation, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      declarations: `${DIAGNOSTICS_WGSL}${FRAME_COMPLETENESS_WGSL}`,
      body: /* wgsl */ `
let invalid = diagnostics[diagnosticsOffset + INVALID_COUNT_WORD];
let badParameters = diagnostics[diagnosticsOffset + INVALID_PARAMETERS_WORD];
let incomplete = diagnostics[diagnosticsOffset + INPUT_INCOMPLETE_WORD];
invalidCount[invalidCountOffset] = invalid;
invalidParameters[invalidParametersOffset] = badParameters;
inputIncomplete[inputIncompleteOffset] = incomplete;
approximation[approximationOffset] = diagnostics[diagnosticsOffset + APPROXIMATION_WORD];
complete[completeOffset] = select(0u, 1u, isFrameComplete());
`
    })
  );
  return nodes;
}
