// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, type GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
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
  cornerRemainder: 26
} as const;
export const DEPTH_TSDF_PREPARED_LENGTH = PREPARED_WORD.cornerRemainder + 3;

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
fn compareTSDFBand(
  measured: f32, corner: f32, displacement: f32, correction: f32, residual: f32, boundary: f32
) -> i32 {
  // Near a band edge, compare the split terms with the splat projection's dyadic accumulator.
  let largest = max(max(abs(measured), abs(corner)),
    max(max(abs(displacement), abs(correction)), abs(boundary)));
  if (abs(residual - boundary) > largest * 0x1p-21f) {
    return select(1, -1, residual < boundary);
  }
  let delta = sumFrameTerms(getFrameProduct(measured, 1.0), getFrameProduct(corner, -1.0),
    getFrameProduct(displacement, -1.0), getFrameProduct(boundary, -1.0),
    getFrameProduct(correction, -1.0));
  if (delta.words.x == 0u) { return 0; }
  return select(1, -1, delta.negative != 0u);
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
let voxelOffset = (vec3f(cell) + vec3f(0.5)) * prepared[preparedOffset + ${PREPARED_WORD.voxelSize}u];
let cameraDisplacement = vec3f(
  dot(voxelOffset, getPreparedVector(${PREPARED_WORD.right}u)),
  dot(voxelOffset, getPreparedVector(${PREPARED_WORD.down}u)),
  dot(voxelOffset, getPreparedVector(${PREPARED_WORD.forward}u))
);
let cameraPoint = cameraCorner + (cameraDisplacement + cornerRemainder);
if (cameraPoint.z < ${MINIMUM_NORMAL}) { return; }
let focal = vec2f(prepared[preparedOffset + ${PREPARED_WORD.focalColumn}u], prepared[preparedOffset + ${PREPARED_WORD.focalRow}u]);
let principal = vec2f(prepared[preparedOffset + ${PREPARED_WORD.principalColumn}u], prepared[preparedOffset + ${PREPARED_WORD.principalRow}u]);
let pixel = vec2f(
  getSplatPerspectivePixelCoordinate(cameraPoint.x, focal.x, cameraPoint.z),
  getSplatPerspectivePixelCoordinate(cameraPoint.y, focal.y, cameraPoint.z)
) + principal;
if (!isFiniteValue(pixel.x) || !isFiniteValue(pixel.y) || any(pixel < vec2f(-0.5)) ||
    any(pixel >= vec2f(f32(IMAGE_WIDTH), f32(IMAGE_HEIGHT)) - vec2f(0.5))) { return; }
let lower = floor(pixel);
let address = vec2u(lower + select(vec2f(0.0), vec2f(1.0), pixel >= lower + vec2f(0.5)));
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
measuredDepth /= length(sourceRay);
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
let difference = cornerResidual - (cameraDisplacement.z + cornerRemainder.z);
if (compareTSDFBand(measuredDepth, cameraCorner.z, cameraDisplacement.z, cornerRemainder.z,
    difference, -truncation) < 0) {
  return;
}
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
if (compareTSDFBand(measuredDepth, cameraCorner.z, cameraDisplacement.z, cornerRemainder.z,
    difference, truncation) <= 0) {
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
