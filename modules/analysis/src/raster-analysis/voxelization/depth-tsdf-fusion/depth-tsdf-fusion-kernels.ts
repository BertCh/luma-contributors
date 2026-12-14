// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_PINHOLE_RECORD_LAYOUT
} from '../../../analysis-core/contracts/camera-geometry';
import type {GPUStatusScalar} from '../../../analysis-core/contracts/status';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../../analysis-core/kernels/addition-rounding-error-wgsl';
import {allocateScratchResource} from '../../../analysis-core/kernels/allocate-scratch-resource';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {ROUNDED_DIFFERENCE_WGSL} from '../../../analysis-core/kernels/rounded-difference-wgsl';
import {createSpatialStatisticsParameterNodes} from '../../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_FRAME_CAMERA_WGSL} from '../../../splat-analysis/operations/splat-frame-projection-wgsl';
import {
  getVolumeDimensions,
  VOLUME_DIMENSIONS_WGSL,
  VOLUME_GRID_WGSL
} from '../voxelization-kernels';
import type {GPUVolumeVoxelizationGrid} from '../voxelization-parameters';
import type {GPUDepthTSDFFusionOutput} from './gpu-depth-tsdf-fusion';
import {
  DEPTH_TSDF_CAMERA_LIMITS_WGSL,
  DEPTH_TSDF_GRID_LIMITS_WGSL,
  MAXIMUM_METRIC_VALUE,
  MAXIMUM_WEIGHT,
  MINIMUM_NORMAL
} from './depth-tsdf-fusion-parameters';

const OPERATION = 'GPUDepthTSDFFusion';

// The geometry and rejection tallies each use one power-of-two set of independent atomic
// counters. Sharding avoids a single contended global counter and the planes reduce separately.
const COUNTER_SHARDS = 256;
export const DEPTH_TSDF_COUNTER_COUNT = COUNTER_SHARDS * 2;

// Replace the camera translation with the grid corner expressed in camera coordinates.
// Keep this term separate from the per-voxel displacement, as in splat TSDF fusion.
const PREPARED_WORD = {
  focalColumn: 0,
  focalRow: 1,
  principalColumn: 2,
  principalRow: 3,
  right: 4,
  down: 7,
  forward: 10,
  cameraCorner: 13,
  truncation: 16,
  maximumWeight: 17,
  voxelSize: 18,
  invalidParameters: 19,
  inputIncomplete: 20,
  band: 21,
  roundingGuard: 25,
  cornerRemainder: 26,
  worldCorner: 29,
  cameraOrigin: 32
} as const;
export const DEPTH_TSDF_PREPARED_LENGTH = PREPARED_WORD.cameraOrigin + 3;

type DepthTSDFRecordSource = GraphDataView<'float32'> | Float32Array;
type DepthTSDFFrame = {
  cameraToWorld: DepthTSDFRecordSource;
  intrinsics: DepthTSDFRecordSource;
  settings: DepthTSDFRecordSource;
};

export type DepthTSDFFusionConfiguration = {
  width: number;
  height: number;
  cellCount: number;
  grid: GPUVolumeVoxelizationGrid;
  depthValues: GraphDataView<'float32'>;
  depthValidity?: GraphDataView<'uint32'>;
  rangeInput: boolean;
  color?: GraphDataView<'float32x3'>;
  inputComplete?: GPUStatusScalar;
  reset: boolean;
  frame: DepthTSDFFrame;
  bandParameters: Float32Array;
  output: GPUDepthTSDFFusionOutput;
};

const TSDF_STATE_WGSL = /* wgsl */ `
fn isUsableTSDFWeight(weight: f32) -> bool {
  let bits = bitcast<u32>(weight);
  return bits >= 0x00800000u && bits <= bitcast<u32>(${MAXIMUM_WEIGHT}.0f);
}
fn isObservedTSDF(distanceValue: f32, weight: f32) -> bool {
  return isUsableTSDFWeight(weight) &&
    (bitcast<u32>(distanceValue) & 0x7fffffffu) <= 0x3f800000u;
}
`;

const BLEND_COLOR_WGSL = /* wgsl */ `
fn isUsableTSDFColor(colorValue: vec3f) -> bool {
  return all((bitcast<vec3u>(colorValue) & vec3u(0x7fffffffu)) <= vec3u(0x3f800000u)) &&
    all(colorValue >= vec3f(0.0));
}
fn accumulateTSDFColor(voxelIndex: u32, pixelIndex: u32, maximumWeight: f32) {
  let pixelWord = inputColorOffset + pixelIndex * 3u;
  let observationColor = vec3f(inputColor[pixelWord], inputColor[pixelWord + 1u], inputColor[pixelWord + 2u]);
  if (!isUsableTSDFColor(observationColor)) { return; }
  let cellWord = voxelColorOffset + voxelIndex * 4u;
  let previousWeight = voxelColor[cellWord + 3u];
  var nextColor = observationColor;
  var nextWeight = 1.0;
  if (isUsableTSDFWeight(previousWeight)) {
    let previousColor = vec3f(voxelColor[cellWord], voxelColor[cellWord + 1u], voxelColor[cellWord + 2u]);
    if (isUsableTSDFColor(previousColor)) {
      nextWeight = previousWeight + 1.0;
      nextColor = clamp((previousWeight * previousColor + observationColor) / nextWeight, vec3f(0.0), vec3f(1.0));
    }
  }
  voxelColor[cellWord] = nextColor.x;
  voxelColor[cellWord + 1u] = nextColor.y;
  voxelColor[cellWord + 2u] = nextColor.z;
  voxelColor[cellWord + 3u] = min(nextWeight, maximumWeight);
}
`;

function prepareDepthTSDFFrame<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  frame: DepthTSDFFrame
) {
  const pose = allocateScratchResource(`${id}-pose`, resourceId =>
    createSpatialStatisticsParameterNodes(graph, resourceId, frame.cameraToWorld)
  );
  const pinhole = allocateScratchResource(`${id}-intrinsics`, resourceId =>
    createSpatialStatisticsParameterNodes(graph, resourceId, frame.intrinsics)
  );
  const settings = allocateScratchResource(`${id}-settings`, resourceId =>
    createSpatialStatisticsParameterNodes(graph, resourceId, frame.settings)
  );
  return {
    nodes: [...pose.nodes, ...pinhole.nodes, ...settings.nodes],
    bindings: [
      getWGSLKernelBinding('cameraToWorld', pose.parameters),
      getWGSLKernelBinding('intrinsics', pinhole.parameters),
      getWGSLKernelBinding('fusionSettings', settings.parameters)
    ],
    declarations:
      GPU_CAMERA_GEOMETRY_WGSL +
      getGPUCameraRecordLoadWGSL('cameraToWorld', 'pose') +
      getGPUCameraRecordLoadWGSL('intrinsics', 'pinhole'),
    body: /* wgsl */ `
let pose = load_cameraToWorld(cameraToWorldOffset);
let pinhole = load_intrinsics(intrinsicsOffset);
let focal = vec2f(pinhole[${GPU_PINHOLE_RECORD_LAYOUT.fx}u], pinhole[${GPU_PINHOLE_RECORD_LAYOUT.fy}u]);
let principal = vec2f(pinhole[${GPU_PINHOLE_RECORD_LAYOUT.cx}u], pinhole[${GPU_PINHOLE_RECORD_LAYOUT.cy}u]);
let rotation = poseRecordRotation(pose);
let cameraOrigin = poseRecordTranslation(pose);
let truncation = fusionSettings[fusionSettingsOffset];
let maximumWeight = fusionSettings[fusionSettingsOffset + 1u];
`
  };
}

export function createDepthTSDFFusionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: DepthTSDFFusionConfiguration
) {
  const {
    grid,
    width,
    height,
    cellCount,
    depthValues,
    depthValidity,
    rangeInput,
    color,
    inputComplete,
    reset,
    frame,
    bandParameters,
    output
  } = configuration;
  const {distances, weights, validity, color: colorState, status} = output;
  const internalId = `${id}-internal`;
  const calibration = prepareDepthTSDFFrame(graph, internalId, frame);
  const band = allocateScratchResource(`${internalId}-band`, resourceId =>
    createSpatialStatisticsParameterNodes(graph, resourceId, bandParameters)
  );
  const prepared = createContributorTransientView(
    graph,
    `${internalId}-prepared`,
    'float32',
    DEPTH_TSDF_PREPARED_LENGTH
  );
  const counters = createContributorTransientView(
    graph,
    `${internalId}-counters`,
    'uint32',
    DEPTH_TSDF_COUNTER_COUNT
  );
  const updated = graph.createDataView(counters.buffer, {format: 'uint32', length: COUNTER_SHARDS});
  const invalid = graph.createDataView(counters.buffer, {
    format: 'uint32',
    length: COUNTER_SHARDS,
    byteOffset: COUNTER_SHARDS * 4
  });
  const hasColor = color !== undefined && colorState !== undefined;
  return [
    ...calibration.nodes,
    ...band.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      // contract-allow: single-invocation one 3×3 pose check; each exact product and sign scan is bounded by 71 words.
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('parameters', grid.parameters),
        ...calibration.bindings,
        getWGSLKernelBinding('band', band.parameters),
        getWGSLKernelBinding('prepared', prepared, 'read_write'),
        ...(inputComplete === undefined
          ? []
          : [getWGSLKernelBinding('inputComplete', inputComplete)])
      ],
      declarations: /* wgsl */ `
${VOLUME_GRID_WGSL}
${DEPTH_TSDF_GRID_LIMITS_WGSL}
${DEPTH_TSDF_CAMERA_LIMITS_WGSL}
${SPLAT_FRAME_CAMERA_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${calibration.declarations}
fn setPreparedVector(word: u32, value: vec3f) {
  prepared[preparedOffset + word] = value.x;
  prepared[preparedOffset + word + 1u] = value.y;
  prepared[preparedOffset + word + 2u] = value.z;
}
`,
      body: /* wgsl */ `
${calibration.body}
let right = rotation[0];
let down = rotation[1];
let forward = rotation[2];
let usable = hasUsableTSDFPlacement() && hasUsableTSDFIntrinsics(focal, principal) &&
  hasUsableTSDFRotation(rotation) && isFinitePosition(cameraOrigin) &&
  all(abs(cameraOrigin) <= vec3f(TSDF_MAXIMUM_METRIC)) &&
  isFiniteValue(truncation) && truncation >= TSDF_MINIMUM_NORMAL && truncation <= TSDF_MAXIMUM_METRIC &&
  isFiniteValue(maximumWeight) && maximumWeight >= 1.0 && maximumWeight <= TSDF_MAXIMUM_WEIGHT;
let incomplete = ${inputComplete === undefined ? 'false' : 'inputComplete[inputCompleteOffset] != 1u'};
prepared[preparedOffset + ${PREPARED_WORD.invalidParameters}u] = select(1.0, 0.0, usable);
prepared[preparedOffset + ${PREPARED_WORD.inputIncomplete}u] = select(0.0, 1.0, incomplete);
if (!usable || incomplete) { return; }
prepared[preparedOffset + ${PREPARED_WORD.focalColumn}u] = focal.x;
prepared[preparedOffset + ${PREPARED_WORD.focalRow}u] = focal.y;
prepared[preparedOffset + ${PREPARED_WORD.principalColumn}u] = principal.x;
prepared[preparedOffset + ${PREPARED_WORD.principalRow}u] = principal.y;
setPreparedVector(${PREPARED_WORD.right}u, right);
setPreparedVector(${PREPARED_WORD.down}u, down);
setPreparedVector(${PREPARED_WORD.forward}u, forward);
let origin = getOrigin();
setPreparedVector(${PREPARED_WORD.worldCorner}u, origin);
setPreparedVector(${PREPARED_WORD.cameraOrigin}u, cameraOrigin);
let relativeCorner = origin - cameraOrigin;
let remainder = vec3f(
  getAdditionRoundingError(origin.x, -cameraOrigin.x, relativeCorner.x),
  getAdditionRoundingError(origin.y, -cameraOrigin.y, relativeCorner.y),
  getAdditionRoundingError(origin.z, -cameraOrigin.z, relativeCorner.z)
);
setPreparedVector(${PREPARED_WORD.cameraCorner}u, vec3f(
  getFrameCameraCoordinate(right, relativeCorner, 0.0),
  getFrameCameraCoordinate(down, relativeCorner, 0.0),
  getFrameCameraCoordinate(forward, relativeCorner, 0.0)
));
setPreparedVector(${PREPARED_WORD.cornerRemainder}u, vec3f(
  getFrameCameraCoordinate(right, remainder, 0.0),
  getFrameCameraCoordinate(down, remainder, 0.0),
  getFrameCameraCoordinate(forward, remainder, 0.0)
));
prepared[preparedOffset + ${PREPARED_WORD.truncation}u] = truncation;
prepared[preparedOffset + ${PREPARED_WORD.maximumWeight}u] = maximumWeight;
prepared[preparedOffset + ${PREPARED_WORD.voxelSize}u] = getVoxelSize();
prepared[preparedOffset + ${PREPARED_WORD.band}u] = band[bandOffset];
prepared[preparedOffset + ${PREPARED_WORD.band + 1}u] = band[bandOffset + 1u];
prepared[preparedOffset + ${PREPARED_WORD.band + 2}u] = band[bandOffset + 2u];
prepared[preparedOffset + ${PREPARED_WORD.band + 3}u] = band[bandOffset + 3u];
prepared[preparedOffset + ${PREPARED_WORD.roundingGuard}u] = 0.0;
`
    }),
    createFillNode(graph, {
      id: `${id}-clear-counters`,
      operation: OPERATION,
      view: counters,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-integrate`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('prepared', prepared),
        getWGSLKernelBinding('depthValues', depthValues),
        ...(depthValidity === undefined
          ? []
          : [getWGSLKernelBinding('depthValidity', depthValidity)]),
        getWGSLKernelBinding('distances', distances, 'read_write'),
        getWGSLKernelBinding('weights', weights, 'read_write'),
        getWGSLKernelBinding('counters', counters, 'atomic'),
        ...(hasColor
          ? [
              getWGSLKernelBinding('inputColor', color),
              getWGSLKernelBinding('voxelColor', colorState, 'read_write')
            ]
          : [])
      ],
      constants: {...getVolumeDimensions(grid), IMAGE_WIDTH: width, IMAGE_HEIGHT: height},
      declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${ROUNDED_DIFFERENCE_WGSL}
${SPLAT_FRAME_CAMERA_WGSL}
${rangeInput ? GPU_CAMERA_GEOMETRY_WGSL : ''}
${VOLUME_DIMENSIONS_WGSL}
${TSDF_STATE_WGSL}
${hasColor ? BLEND_COLOR_WGSL : ''}
override IMAGE_WIDTH: u32;
override IMAGE_HEIGHT: u32;
const TSDF_MAXIMUM_METRIC: f32 = ${MAXIMUM_METRIC_VALUE}.0;
fn getPreparedVector(word: u32) -> vec3f {
  return vec3f(prepared[preparedOffset + word], prepared[preparedOffset + word + 1u], prepared[preparedOffset + word + 2u]);
}
fn recordInvalidLookup(voxelIndex: u32) {
  atomicAdd(&counters[countersOffset + ${COUNTER_SHARDS}u + (voxelIndex & ${COUNTER_SHARDS - 1}u)], 1u);
}
fn getTSDFPreciseCoordinate(axis: vec3f, centre: vec3f, size: f32) -> FrameDyadic {
  let origin = getPreparedVector(${PREPARED_WORD.worldCorner}u);
  let cameraOrigin = getPreparedVector(${PREPARED_WORD.cameraOrigin}u);
  // Cancel common translation on each world axis before aligning a voxel-sized offset.
  let cornerX = sumFrameTerms(getFrameProduct(axis.x, origin.x), getFrameProduct(axis.x, -cameraOrigin.x),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  let cornerY = sumFrameTerms(getFrameProduct(axis.y, origin.y), getFrameProduct(axis.y, -cameraOrigin.y),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  let cornerZ = sumFrameTerms(getFrameProduct(axis.z, origin.z), getFrameProduct(axis.z, -cameraOrigin.z),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  let corner = sumFrameTerms(cornerX, cornerY, cornerZ, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  let sizeParts = getFrameFloatParts(size);
  let sizeMantissa = vec2u(0u, sizeParts.mantissa);
  let displacement = sumFrameTerms(
    getFrameScaledProduct(axis.x, centre.x, sizeMantissa, sizeParts.exponent),
    getFrameScaledProduct(axis.y, centre.y, sizeMantissa, sizeParts.exponent),
    getFrameScaledProduct(axis.z, centre.z, sizeMantissa, sizeParts.exponent),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return sumFrameTerms(corner, displacement, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
}

fn getTSDFCoordinateWords(coordinate: FrameDyadic) -> vec2f {
  let high = getFrameDyadicValue(coordinate);
  let remainder = sumFrameTerms(coordinate, getFrameProduct(high, -1.0),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return vec2f(high, getFrameDyadicValue(remainder));
}

fn isPixelAtOrAboveBoundary(
  coordinate: FrameDyadic, depth: vec2f, focal: f32, principal: f32, boundary: f32
) -> bool {
  let position = getTSDFCoordinateWords(coordinate);
  // The sign of focal * coordinate + (principal - boundary) * depth determines
  // half-open ownership. Keep principal and boundary separate through cancellation.
  let principalResidual = sumFrameTerms(
    getFrameProduct(depth.x, principal), getFrameProduct(depth.y, principal),
    getFrameProduct(depth.x, -boundary), getFrameProduct(depth.y, -boundary), FRAME_DYADIC_ZERO);
  let delta = sumFrameTerms(getFrameProduct(position.x, focal), getFrameProduct(position.y, focal),
    principalResidual, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return delta.negative == 0u;
}

fn getPreciseTSDFPixel(
  position: FrameDyadic, depth: vec2f, focal: f32, principal: f32, imageSize: u32
) -> i32 {
  var lower = 0u;
  var upper = imageSize + 1u;
  // One search over at most 8193 half-pixel faces, including the image bounds.
  for (var step = 0u; step < 14u && lower < upper; step++) {
    let middle = (lower + upper) / 2u;
    if (isPixelAtOrAboveBoundary(position, depth, focal, principal, f32(middle) - 0.5)) {
      lower = middle + 1u;
    } else {
      upper = middle;
    }
  }
  return i32(lower) - 1;
}

fn compareTSDFResidualToBoundary(difference: FrameDyadic, boundary: f32, divisor: vec2f) -> i32 {
  let delta = sumFrameTerms(difference, getFrameProduct(-boundary, divisor.x),
    getFrameProduct(-boundary, divisor.y), FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  if (delta.words.x == 0u) { return 0; }
  return select(1, -1, delta.negative != 0u);
}

fn subtractTSDFDepth(product: FrameDyadic, offset: FrameDyadic, negativeDepth: FrameDyadic) -> FrameDyadic {
  // Cancel the larger calibration term with the depth before aligning the smaller term.
  var larger = product;
  var smaller = offset;
  if (offset.exponent > product.exponent) {
    larger = offset;
    smaller = product;
  }
  let residual = sumFrameTerms(larger, negativeDepth, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return sumFrameTerms(residual, smaller, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
}
`,
      body: /* wgsl */ `
if (prepared[preparedOffset + ${PREPARED_WORD.invalidParameters}u] != 0.0 ||
    prepared[preparedOffset + ${PREPARED_WORD.inputIncomplete}u] != 0.0) { return; }
let distanceWord = distancesOffset + index;
let weightWord = weightsOffset + index;
${
  reset
    ? `
distances[distanceWord] = 1.0;
weights[weightWord] = 0.0;
${
  hasColor
    ? `
let colorWord = voxelColorOffset + index * 4u;
voxelColor[colorWord] = 0.0;
voxelColor[colorWord + 1u] = 0.0;
voxelColor[colorWord + 2u] = 0.0;
voxelColor[colorWord + 3u] = 0.0;
`
    : ''
}
`
    : ''
}
let cell = vec3u(index % WIDTH, (index / WIDTH) % HEIGHT, index / (WIDTH * HEIGHT));
if (cell.z >= DEPTH) { return; }
let cameraCorner = getPreparedVector(${PREPARED_WORD.cameraCorner}u);
let cornerRemainder = getPreparedVector(${PREPARED_WORD.cornerRemainder}u);
let centre = vec3f(cell) + vec3f(0.5);
let size = prepared[preparedOffset + ${PREPARED_WORD.voxelSize}u];
let voxelOffset = centre * size;
let right = getPreparedVector(${PREPARED_WORD.right}u);
let down = getPreparedVector(${PREPARED_WORD.down}u);
let forward = getPreparedVector(${PREPARED_WORD.forward}u);
let cameraDisplacement = vec3f(dot(voxelOffset, right), dot(voxelOffset, down), dot(voxelOffset, forward));
let cameraPoint = cameraCorner + (cameraDisplacement + cornerRemainder);
let focal = vec2f(prepared[preparedOffset + ${PREPARED_WORD.focalColumn}u], prepared[preparedOffset + ${PREPARED_WORD.focalRow}u]);
let principal = vec2f(prepared[preparedOffset + ${PREPARED_WORD.principalColumn}u], prepared[preparedOffset + ${PREPARED_WORD.principalRow}u]);
let imageSize = vec2u(IMAGE_WIDTH, IMAGE_HEIGHT);
var pixel = vec2f(0.0);
if (cameraPoint.z >= ${MINIMUM_NORMAL}) {
  pixel = vec2f(
    getSplatPerspectivePixelCoordinate(cameraPoint.x, focal.x, cameraPoint.z),
    getSplatPerspectivePixelCoordinate(cameraPoint.y, focal.y, cameraPoint.z)
  ) + principal;
}
let relativeCorner = getPreparedVector(${PREPARED_WORD.worldCorner}u) - getPreparedVector(${PREPARED_WORD.cameraOrigin}u);
let operandMagnitude = abs(relativeCorner) + abs(voxelOffset);
let coordinateError = 0x1p-20f * vec3f(
  dot(operandMagnitude, abs(right)), dot(operandMagnitude, abs(down)), dot(operandMagnitude, abs(forward))
);
let projectedOffset = abs(pixel - principal);
let screenScale = max(vec2f(1.0), max(abs(principal), projectedOffset));
// Bound the propagated camera-coordinate roundoff by the smallest possible positive Z.
// If it spans a pixel boundary, the rounded voxel centre cannot decide the sample alone.
let smallestDepth = cameraPoint.z - coordinateError.z;
var pixelError = vec2f(1.0);
let finitePixel = isFiniteValue(pixel.x) && isFiniteValue(pixel.y);
if (smallestDepth >= ${MINIMUM_NORMAL} && finitePixel) {
  pixelError = (focal * coordinateError.xy + projectedOffset * coordinateError.z) / smallestDepth +
    screenScale * 0x1p-21f;
  if (any(pixel + pixelError < vec2f(-0.5)) ||
      any(pixel - pixelError >= vec2f(imageSize) - vec2f(0.5))) { return; }
}
let lower = floor(pixel);
let boundary = lower + vec2f(0.5);
let uncertain = abs(pixel - boundary) <= pixelError;
var pixelAddress: vec2i;
if (smallestDepth < ${MINIMUM_NORMAL} || !finitePixel || any(pixelError >= vec2f(0.5))) {
  let preciseDepth = getTSDFCoordinateWords(getTSDFPreciseCoordinate(forward, centre, size));
  if (preciseDepth.x < ${MINIMUM_NORMAL}) { return; }
  pixelAddress = vec2i(
    getPreciseTSDFPixel(getTSDFPreciseCoordinate(right, centre, size), preciseDepth, focal.x, principal.x, IMAGE_WIDTH),
    getPreciseTSDFPixel(getTSDFPreciseCoordinate(down, centre, size), preciseDepth, focal.y, principal.y, IMAGE_HEIGHT)
  );
} else {
  if (any(pixel < vec2f(-1.0)) || any(pixel >= vec2f(imageSize))) { return; }
  var upper = pixel >= boundary;
  if (any(uncertain)) {
    let preciseDepth = getTSDFCoordinateWords(getTSDFPreciseCoordinate(forward, centre, size));
    if (uncertain.x) {
      upper.x = isPixelAtOrAboveBoundary(getTSDFPreciseCoordinate(right, centre, size),
        preciseDepth, focal.x, principal.x, boundary.x);
    }
    if (uncertain.y) {
      upper.y = isPixelAtOrAboveBoundary(getTSDFPreciseCoordinate(down, centre, size),
        preciseDepth, focal.y, principal.y, boundary.y);
    }
  }
  pixelAddress = vec2i(lower) + select(vec2i(0), vec2i(1), upper);
}
if (any(pixelAddress < vec2i(0)) || any(pixelAddress >= vec2i(imageSize))) { return; }
let address = vec2u(pixelAddress);
let pixelIndex = address.x + IMAGE_WIDTH * address.y;
${depthValidity === undefined ? '' : 'if (depthValidity[depthValidityOffset + pixelIndex] == 0u) { return; }'}
let rawDepth = depthValues[depthValuesOffset + pixelIndex];
let rawBits = bitcast<u32>(rawDepth);
let magnitude = rawBits & 0x7fffffffu;
if (magnitude > 0x7f800000u) { return; } // NaN is missing.
let bandWord = preparedOffset + ${PREPARED_WORD.band}u;
let sentinelBits = bitcast<u32>(prepared[bandWord + 3u]);
if (prepared[bandWord + 2u] != 0.0 &&
    (rawBits == sentinelBits || (magnitude == 0u && (sentinelBits & 0x7fffffffu) == 0u))) { return; }
if (magnitude == 0x7f800000u) {
  recordInvalidLookup(index);
  return;
}
var measuredDepth = rawDepth * prepared[bandWord] + prepared[bandWord + 1u];
if (!isFiniteValue(measuredDepth) || measuredDepth < ${MINIMUM_NORMAL} ||
    measuredDepth > TSDF_MAXIMUM_METRIC) {
  recordInvalidLookup(index);
  return;
}
${
  rangeInput
    ? `
let sourceRay = unprojectPinhole(vec2f(address), 1.0,
  array<f32, 4>(focal.x, focal.y, principal.x, principal.y));
let rayLength = length(sourceRay);
// With both slopes at most 2^-12, length - 1 is at most 2^-24,
// half a binary32 ulp at one. Only this regime needs the small-length correction.
let nearAxialRange = max(abs(sourceRay.x), abs(sourceRay.y)) <= 0x1p-12f;
measuredDepth /= rayLength;
if (measuredDepth < ${MINIMUM_NORMAL}) {
  recordInvalidLookup(index);
  return;
}
`
    : ''
}
let truncation = prepared[preparedOffset + ${PREPARED_WORD.truncation}u];
// A separate GPU-written zero pins the first subtraction against reassociation.
let runtimeZero = bitcast<u32>(prepared[preparedOffset + ${PREPARED_WORD.roundingGuard}u]);
let cornerResidual = getRoundedDifference(measuredDepth, cameraCorner.z, runtimeZero);
var difference = cornerResidual - (cameraDisplacement.z + cornerRemainder.z);
let residualScale = max(max(abs(measuredDepth), abs(cameraCorner.z)),
  max(max(abs(cameraDisplacement.z), abs(cornerRemainder.z)), truncation));
let roundingBand = residualScale * 0x1p-21f;
var insideBackBand = difference >= -truncation;
${hasColor ? 'var insideColorBand = difference <= truncation;' : ''}
if (abs(difference + truncation) <= roundingBand || abs(difference) <= roundingBand
    ${hasColor ? '|| abs(difference - truncation) <= roundingBand' : ''}) {
  let preciseDepth = getTSDFPreciseCoordinate(forward, centre, size);
  let negativeDepth = FrameDyadic(preciseDepth.words, preciseDepth.exponent, preciseDepth.negative ^ 1u);
  let calibratedProduct = getFrameProduct(rawDepth, prepared[bandWord]);
  let calibratedOffset = getFrameProduct(prepared[bandWord + 1u], 1.0);
  ${
    rangeInput
      ? `
  // Keep the ordinary rounded axial conversion. Squaring the rounded ray slopes
  // to refine that conversion can move a Pythagorean surface away from zero.
  var divisor = vec2f(1.0, 0.0);
  var preciseDifference = subtractTSDFDepth(getFrameProduct(measuredDepth, 1.0),
    FRAME_DYADIC_ZERO, negativeDepth);
  if (nearAxialRange) {
    // Rationalize length - 1 so the sub-ulp term survives a rounded unit length.
    let transverseSquare = sumFrameTerms(getFrameProduct(sourceRay.x, sourceRay.x),
      getFrameProduct(sourceRay.y, sourceRay.y), FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
    divisor.y = getScaledQuotient(getFrameDyadicValue(transverseSquare), rayLength + 1.0, 1.0, 0);
    let depthWords = getTSDFCoordinateWords(preciseDepth);
    let depthRemainder = sumFrameTerms(getFrameProduct(-depthWords.x, divisor.y),
      getFrameProduct(-depthWords.y, 1.0), getFrameProduct(-depthWords.y, divisor.y),
      FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
    let calibratedResidual = subtractTSDFDepth(calibratedProduct, calibratedOffset,
      getFrameProduct(-depthWords.x, 1.0));
    preciseDifference = sumFrameTerms(calibratedResidual, depthRemainder,
      FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  }
`
      : `
  let divisor = vec2f(1.0, 0.0);
  let preciseDifference = subtractTSDFDepth(calibratedProduct, calibratedOffset, negativeDepth);
`
  }
  insideBackBand = compareTSDFResidualToBoundary(preciseDifference, -truncation, divisor) >= 0;
  ${hasColor ? 'insideColorBand = compareTSDFResidualToBoundary(preciseDifference, truncation, divisor) <= 0;' : ''}
  // Resolve zero before normalizing: the ESDF treats an observed zero as a surface seed.
  if (abs(difference) <= roundingBand ${rangeInput ? '&& nearAxialRange' : ''}) {
    difference = getScaledQuotient(getFrameDyadicValue(preciseDifference), divisor.x, 1.0, 0);
  }
}
if (!insideBackBand) { return; }
var observation = 1.0;
if (difference < truncation) {
  observation = clamp(getScaledQuotient(difference, truncation, 1.0, 0), -1.0, 1.0);
}
let maximumWeight = prepared[preparedOffset + ${PREPARED_WORD.maximumWeight}u];
let previousWeight = weights[weightWord];
var nextDistance = observation;
var nextWeight = 1.0;
if ((bitcast<u32>(previousWeight) & 0x7fffffffu) != 0u) {
  let previousDistance = distances[distanceWord];
  if (!isObservedTSDF(previousDistance, previousWeight)) {
    recordInvalidLookup(index);
    return;
  }
  nextWeight = previousWeight + 1.0;
  nextDistance = clamp((previousWeight * previousDistance + observation) / nextWeight, -1.0, 1.0);
}
distances[distanceWord] = nextDistance;
weights[weightWord] = min(nextWeight, maximumWeight);
${
  hasColor
    ? `
if (insideColorBand) {
  accumulateTSDFColor(index, pixelIndex, maximumWeight);
}
`
    : ''
}
atomicAdd(&counters[countersOffset + (index & ${COUNTER_SHARDS - 1}u)], 1u);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-validity`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('distances', distances),
        getWGSLKernelBinding('weights', weights),
        getWGSLKernelBinding('validity', validity, 'read_write')
      ],
      declarations: TSDF_STATE_WGSL,
      body: /* wgsl */ `
validity[validityOffset + index] = select(0u, 1u,
  isObservedTSDF(distances[distancesOffset + index], weights[weightsOffset + index]));
`
    }),
    ...new GPUReduction({
      id: `${internalId}-updated`,
      input: updated,
      output: status.count,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${internalId}-invalid`,
      input: invalid,
      output: status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('prepared', prepared),
        getWGSLKernelBinding('invalidCount', status.invalidCount),
        getWGSLKernelBinding('invalidParameters', status.invalidParameters, 'read_write'),
        getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      body: /* wgsl */ `
let badParameters = u32(prepared[preparedOffset + ${PREPARED_WORD.invalidParameters}u]);
let incomplete = u32(prepared[preparedOffset + ${PREPARED_WORD.inputIncomplete}u]);
invalidParameters[invalidParametersOffset] = badParameters;
inputIncomplete[inputIncompleteOffset] = incomplete;
complete[completeOffset] = select(1u, 0u, (badParameters | incomplete | invalidCount[invalidCountOffset]) != 0u);
`
    })
  ];
}
