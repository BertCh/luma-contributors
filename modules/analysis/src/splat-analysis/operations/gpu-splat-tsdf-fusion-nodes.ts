// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatTSDFFusionProps} from './gpu-splat-tsdf-fusion';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {SPLAT_FRAME_CAMERA_WGSL} from './splat-frame-projection-wgsl';
import {GPU_SPLAT_CAMERA_PARAMETER_LENGTH} from './splat-limits';
import type {GPUSplatVoxelGrid} from './splat-voxel-grid';

/** Smallest normal float32, permitting portable positive divisors. @internal */
export const SPLAT_TSDF_MINIMUM_NORMAL = 2 ** -126;

/** Two fusion settings and four grid affine words. @internal */
export const SPLAT_TSDF_PARAMETER_WORDS = 6;

const OPERATION = 'GPUSplatTSDFFusion';
const TRANSLATION_WORD = 12;
const PACKED_PARAMETER_WORDS = GPU_SPLAT_CAMERA_PARAMETER_LENGTH + SPLAT_TSDF_PARAMETER_WORDS;
const TRUNCATION_WORD = GPU_SPLAT_CAMERA_PARAMETER_LENGTH;
const MAXIMUM_WEIGHT_WORD = TRUNCATION_WORD + 1;
const ORIGIN_WORD = MAXIMUM_WEIGHT_WORD + 1;
const CELL_SIZE_WORD = ORIGIN_WORD + 3;
const CAMERA_ORIGIN_WORD = PACKED_PARAMETER_WORDS;
const ROTATED_ORIGIN_DEPTH_WORD = CAMERA_ORIGIN_WORD + 3;
const OBSERVATION_LOSS_WORD = ROTATED_ORIGIN_DEPTH_WORD + 1;

/** Private parameters including the camera origin, rotated origin z and observation gate. @internal */
export const SPLAT_TSDF_PREPARED_PARAMETER_WORDS = OBSERVATION_LOSS_WORD + 1;

const FUSION_PARAMETER_WGSL = /* wgsl */ `
fn readFusionVector(word: u32) -> vec3f {
  let offset = parametersOffset + word;
  return vec3f(parameters[offset], parameters[offset + 1u], parameters[offset + 2u]);
}

fn readFusionRotation() -> mat3x3f {
  return mat3x3f(readFusionVector(0u), readFusionVector(4u), readFusionVector(8u));
}`;

const FUSION_SETTINGS_WGSL = /* wgsl */ `
fn isPositiveNormalFusionSetting(offset: u32) -> bool {
  let word = bitcast<u32>(settings[settingsOffset + offset]);
  return word >= 0x00800000u && word < 0x7f800000u;
}
fn hasValidFusionSettings(origin: vec3f) -> bool {
  let originWords = bitcast<vec3u>(origin) & vec3u(0x7fffffffu);
  return all(originWords < vec3u(0x7f800000u)) &&
    isPositiveNormalFusionSetting(${TRUNCATION_WORD - GPU_SPLAT_CAMERA_PARAMETER_LENGTH}u) &&
    isPositiveNormalFusionSetting(${MAXIMUM_WEIGHT_WORD - GPU_SPLAT_CAMERA_PARAMETER_LENGTH}u) &&
    isPositiveNormalFusionSetting(${CELL_SIZE_WORD - GPU_SPLAT_CAMERA_PARAMETER_LENGTH}u);
}`;

// The prepared gate word holds 1 for upstream loss and adds 2 for invalid live settings.
const INVALID_SETTINGS_GATE = '2.0';

const FUSION_EXACT_CENTRE_WGSL = /* wgsl */ `
fn isExactFusionCentre(origin: f32, coordinate: f32, cellSize: f32, centre: f32) -> bool {
  if (!isSplatFinite(centre)) { return false; }
  let base = getFrameProduct(origin, 1.0);
  let step = getFrameProduct(coordinate, cellSize);
  let negativeCentre = getFrameProduct(centre, -1.0);
  let exponent = max(base.exponent, max(step.exponent, negativeCentre.exponent));
  // Each term has at most 48 significant bits. This alignment preserves all of them.
  if ((base.words.x != 0u && exponent - base.exponent > 73) ||
      exponent - step.exponent > 73 ||
      (negativeCentre.words.x != 0u && exponent - negativeCentre.exponent > 73)) { return false; }
  let residual = sumFrameTerms(base, step, negativeCentre, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return residual.words.x == 0u;
}`;

/** Validated shape, frame defaults and graph view identities. @internal */
export type SplatTSDFFusionNodeProps = Pick<
  GPUSplatTSDFFusionProps,
  'pixelWeights' | 'parameters' | 'output' | 'reset'
> & {
  id: string;
  width: number;
  height: number;
  depth: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  cameraSource: GraphDataView<'float32'> | Float32Array;
  observationStatus: readonly {view: GraphDataView<'uint32'>; capacityLoss: boolean}[];
  precisionCounts: readonly GraphDataView<'uint32'>[];
  cameraKind: 'perspective' | 'orthographic';
  dimensions: GPUSplatVoxelGrid['dimensions'];
  cellCount: number;
  initialValues: Float32Array;
};

/** Declares parameter preparation, optional reset, voxel integration and status. @internal */
export function getSplatTSDFFusionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SplatTSDFFusionNodeProps
): GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    cellCount,
    dimensions,
    depth,
    validity,
    pixelWeights,
    observationStatus,
    precisionCounts,
    output
  } = props;
  const {distances, weights, status} = output;
  const {parameters: camera, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-camera`,
    props.cameraSource
  );
  const {parameters: settings, nodes: settingsNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    props.parameters ?? props.initialValues
  );
  const integrationParameters = createTransientView(
    graph,
    `${id}-prepared-parameters`,
    'float32',
    SPLAT_TSDF_PREPARED_PARAMETER_WORDS
  );
  const lossBindings = observationStatus.map(({view}, index) =>
    getWGSLKernelBinding(`upstreamStatus${index}`, view)
  );
  const capacityLoss = lossBindings.flatMap(({name}, index) =>
    observationStatus[index].capacityLoss ? [`${name}[${name}Offset] != 0u`] : []
  );
  const incomplete = lossBindings.flatMap(({name}, index) =>
    observationStatus[index].capacityLoss ? [] : [`${name}[${name}Offset] == 0u`]
  );
  nodes.push(
    ...settingsNodes,
    createWGSLKernelNode(graph, {
      id: `${id}-observation-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        ...lossBindings,
        getWGSLKernelBinding('candidateOverflow', status.candidateOverflow, 'read_write'),
        getWGSLKernelBinding('preparedParameters', integrationParameters, 'read_write')
      ],
      body: /* wgsl */ `
let capacityLoss = ${capacityLoss.join(' || ') || 'false'};
candidateOverflow[candidateOverflowOffset] = select(0u, 1u, capacityLoss);
preparedParameters[preparedParametersOffset + ${OBSERVATION_LOSS_WORD}u] =
  select(0.0, 1.0, ${['capacityLoss', ...incomplete].join(' || ')});`
    })
  );
  if (precisionCounts.length || status.precisionCullCount) {
    const precisionBindings = precisionCounts.map((view, index) =>
      getWGSLKernelBinding(`upstreamPrecisionCount${index}`, view)
    );
    const sum = precisionBindings.map(
      ({name}) => `total += min(${name}[${name}Offset], 0xffffffffu - total);`
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-projection-precision`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          ...precisionBindings,
          getWGSLKernelBinding('preparedParameters', integrationParameters, 'read_write'),
          ...(status.precisionCullCount
            ? [getWGSLKernelBinding('precisionCullCount', status.precisionCullCount, 'read_write')]
            : [])
        ],
        body: [
          'var total = 0u;',
          ...sum,
          `if (total != 0u) { preparedParameters[preparedParametersOffset + ${OBSERVATION_LOSS_WORD}u] = 1.0; }`,
          status.precisionCullCount ? 'precisionCullCount[precisionCullCountOffset] = total;' : ''
        ].join('\n')
      })
    );
  }
  // Publish the translated origin in a separate dispatch. Metal can reassociate the
  // translation with a per-voxel add in the same shader and round away fine-grid offsets.
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-parameters`,
      operation: OPERATION,
      invocationCount: PACKED_PARAMETER_WORDS + 1,
      bindings: [
        getWGSLKernelBinding('parameters', camera),
        getWGSLKernelBinding('settings', settings),
        getWGSLKernelBinding('preparedParameters', integrationParameters, 'read_write'),
        getWGSLKernelBinding('invalidParameters', status.invalidParameters, 'read_write')
      ],
      declarations: `${SPLAT_FRAME_CAMERA_WGSL}
${FUSION_PARAMETER_WGSL}
${props.parameters ? FUSION_SETTINGS_WGSL : ''}`,
      body: /* wgsl */ `
if (index < ${GPU_SPLAT_CAMERA_PARAMETER_LENGTH}u) {
  preparedParameters[preparedParametersOffset + index] = parameters[parametersOffset + index];
  return;
}
if (index < ${PACKED_PARAMETER_WORDS}u) {
  let word = index - ${GPU_SPLAT_CAMERA_PARAMETER_LENGTH}u;
  preparedParameters[preparedParametersOffset + index] = settings[settingsOffset + word];
  return;
}
let originIndex = settingsOffset + ${ORIGIN_WORD - GPU_SPLAT_CAMERA_PARAMETER_LENGTH}u;
let origin = vec3f(settings[originIndex], settings[originIndex + 1u], settings[originIndex + 2u]);
let invalid = ${props.parameters ? '!hasValidFusionSettings(origin)' : 'false'};
invalidParameters[invalidParametersOffset] = select(0u, 1u, invalid);
if (invalid) {
  preparedParameters[preparedParametersOffset + ${OBSERVATION_LOSS_WORD}u] += ${INVALID_SETTINGS_GATE};
  return;
}
let rotation = readFusionRotation();
let rotatedOrigin = rotation * origin;
let cameraOrigin = getSplatCameraSpacePoint(origin, rotation, readFusionVector(${TRANSLATION_WORD}u));
preparedParameters[preparedParametersOffset + ${CAMERA_ORIGIN_WORD}u] = cameraOrigin.x;
preparedParameters[preparedParametersOffset + ${CAMERA_ORIGIN_WORD + 1}u] = cameraOrigin.y;
preparedParameters[preparedParametersOffset + ${CAMERA_ORIGIN_WORD + 2}u] = cameraOrigin.z;
preparedParameters[preparedParametersOffset + ${ROTATED_ORIGIN_DEPTH_WORD}u] = rotatedOrigin.z;`
    })
  );
  const updated = createTransientView(graph, `${id}-updated`, 'uint32', cellCount);
  const invalid = createTransientView(graph, `${id}-invalid`, 'uint32', cellCount);
  if (props.reset) {
    for (const [name, view, value] of [
      ['distances', distances, '1.0'],
      ['weights', weights, '0.0']
    ] as const) {
      const resetId = `${id}-reset-${name}`;
      nodes.push(
        props.parameters
          ? createWGSLKernelNode(graph, {
              id: resetId,
              operation: OPERATION,
              invocationCount: cellCount,
              bindings: [
                getWGSLKernelBinding('parameters', integrationParameters),
                getWGSLKernelBinding('fillTarget', view, 'read_write')
              ],
              body: /* wgsl */ `
if (parameters[parametersOffset + ${OBSERVATION_LOSS_WORD}u] < ${INVALID_SETTINGS_GATE}) {
  fillTarget[fillTargetOffset + index] = ${value};
}`
            })
          : createFillNode(graph, {id: resetId, operation: OPERATION, view, type: 'f32', value})
      );
    }
  }
  const [columns, rows] = dimensions;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-integrate`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('depth', depth),
        getWGSLKernelBinding('validity', validity),
        getWGSLKernelBinding('parameters', integrationParameters),
        ...(pixelWeights ? [getWGSLKernelBinding('pixelWeights', pixelWeights)] : []),
        getWGSLKernelBinding('distances', distances, 'read_write'),
        getWGSLKernelBinding('weights', weights, 'read_write'),
        getWGSLKernelBinding('updated', updated, 'read_write'),
        getWGSLKernelBinding('invalid', invalid, 'read_write')
      ],
      constants: {
        RASTER_WIDTH: width,
        RASTER_HEIGHT: height,
        VOXEL_COLUMNS: columns,
        VOXEL_ROWS: rows
      },
      declarations: /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${SPLAT_FRAME_CAMERA_WGSL}
const TSDF_MINIMUM_NORMAL: f32 = 0x1p-126;
override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;
override VOXEL_COLUMNS: u32;
override VOXEL_ROWS: u32;

${FUSION_PARAMETER_WGSL}
${props.cameraKind === 'perspective' ? FUSION_EXACT_CENTRE_WGSL : ''}
`,
      body: /* wgsl */ `
updated[updatedOffset + index] = 0u;
invalid[invalidOffset + index] = 0u;
if (parameters[parametersOffset + ${OBSERVATION_LOSS_WORD}u] != 0.0) { return; }

let planeIndex = index / VOXEL_COLUMNS;
let voxel = vec3u(index % VOXEL_COLUMNS, planeIndex % VOXEL_ROWS, planeIndex / VOXEL_ROWS);
let cellSize = parameters[parametersOffset + ${CELL_SIZE_WORD}u];
let voxelCoordinate = vec3f(voxel) + vec3f(0.5);
let voxelOffset = voxelCoordinate * cellSize;
let cameraOrigin = readFusionVector(${CAMERA_ORIGIN_WORD}u);
let rotation = readFusionRotation();
let cameraOffset = rotation * voxelOffset;
var cameraCentre = cameraOrigin + cameraOffset;
${
  props.cameraKind === 'perspective'
    ? `var recoveredCentre = false;
// Re-evaluate only a split transform that canceled to zero at the camera plane.
// Require an exactly representable scene centre so a fine-grid offset cannot be lost.
if (cameraCentre.z == 0.0 && cameraOrigin.z != 0.0 && cameraOrigin.z == -cameraOffset.z) {
  let origin = readFusionVector(${ORIGIN_WORD}u);
  let sceneCentre = origin + voxelOffset;
  if (isExactFusionCentre(origin.x, voxelCoordinate.x, cellSize, sceneCentre.x) &&
      isExactFusionCentre(origin.y, voxelCoordinate.y, cellSize, sceneCentre.y) &&
      isExactFusionCentre(origin.z, voxelCoordinate.z, cellSize, sceneCentre.z)) {
    cameraCentre = getSplatCameraSpacePoint(sceneCentre, rotation, readFusionVector(${TRANSLATION_WORD}u));
    recoveredCentre = true;
  }
}`
    : ''
}
if (!isSplatFinite(cameraCentre.x) || !isSplatFinite(cameraCentre.y) || !isSplatFinite(cameraCentre.z)) {
  return;
}
let pixelScale = vec2f(parameters[parametersOffset + 16u], parameters[parametersOffset + 17u]);
let principal = vec2f(parameters[parametersOffset + 18u], parameters[parametersOffset + 19u]);
${
  props.cameraKind === 'perspective'
    ? `if (cameraCentre.z < TSDF_MINIMUM_NORMAL) { return; }
let pixel = vec2f(
  getSplatPerspectivePixelCoordinate(cameraCentre.x, pixelScale.x, cameraCentre.z),
  getSplatPerspectivePixelCoordinate(cameraCentre.y, pixelScale.y, cameraCentre.z)
) + principal;`
    : 'let pixel = fma(cameraCentre.xy, pixelScale, principal);'
}
if (!isSplatFinite(pixel.x) || !isSplatFinite(pixel.y)
    || any(pixel < vec2f(0.0)) || any(pixel >= vec2f(f32(RASTER_WIDTH), f32(RASTER_HEIGHT)))) {
  return;
}
let coordinates = vec2u(floor(pixel));
let pixelIndex = coordinates.x + RASTER_WIDTH * coordinates.y;
if (validity[validityOffset + pixelIndex] == 0u) { return; }
let measured = depth[depthOffset + pixelIndex];
if (!isSplatFinite(measured)) {
  invalid[invalidOffset + index] = 1u;
  return;
}
${props.cameraKind === 'perspective' ? 'if (measured <= 0.0) { return; }' : ''}

let truncation = parameters[parametersOffset + ${TRUNCATION_WORD}u];
let maximumWeight = parameters[parametersOffset + ${MAXIMUM_WEIGHT_WORD}u];
let observationWeight = ${pixelWeights ? 'pixelWeights[pixelWeightsOffset + pixelIndex]' : '1.0'};
if (!isSplatFinite(truncation) || truncation < TSDF_MINIMUM_NORMAL
    || !isSplatFinite(maximumWeight) || maximumWeight < TSDF_MINIMUM_NORMAL
    || !isSplatFinite(observationWeight) || observationWeight < TSDF_MINIMUM_NORMAL) {
  return;
}
// Cancel the largest matching depth terms before subtracting the small voxel displacement.
// The alternate pairings also handle a large translation canceled by the grid origin.
let translationDepth = parameters[parametersOffset + ${TRANSLATION_WORD + 2}u];
let rotatedOriginDepth = parameters[parametersOffset + ${ROTATED_ORIGIN_DEPTH_WORD}u];
let translatedResidual = measured - translationDepth;
let rotatedResidual = measured - rotatedOriginDepth;
var originResidual = measured - cameraOrigin.z;
// Reordering the subtraction is useful only when it preserves the shared compensated origin.
if (cameraOrigin.z == rotatedOriginDepth + translationDepth) {
  if (abs(translatedResidual) < abs(cameraOrigin.z) && abs(translatedResidual) <= abs(rotatedResidual)) {
    originResidual = translatedResidual - rotatedOriginDepth;
  } else if (abs(rotatedResidual) < abs(cameraOrigin.z)) {
    originResidual = rotatedResidual - translationDepth;
  }
}
var difference = originResidual - cameraOffset.z;
${props.cameraKind === 'perspective' ? 'if (recoveredCentre) { difference = measured - cameraCentre.z; }' : ''}
if (!isSplatFinite(difference)) { difference = measured - cameraCentre.z; }
var sample = 1.0;
if (isSplatFinite(difference)) {
  if (difference < -truncation) { return; }
  if (difference < truncation) {
    sample = clamp(getScaledQuotient(difference, truncation, 1.0, 0), -1.0, 1.0);
  }
} else if (measured < cameraCentre.z) {
  return;
}

let distanceIndex = distancesOffset + index;
let weightIndex = weightsOffset + index;
let previousWeight = weights[weightIndex];
if (!isSplatFinite(previousWeight) || previousWeight < 0.0) { return; }
var nextDistance = sample;
var nextWeight = min(observationWeight, maximumWeight);
if (previousWeight >= TSDF_MINIMUM_NORMAL) {
  let previousDistance = distances[distanceIndex];
  if (!isSplatFinite(previousDistance) || abs(previousDistance) > 1.0) { return; }
  // Scale both weights by the same power of two so their sum and its reciprocal are normal.
  let exponent = frexp(max(previousWeight, observationWeight)).exp;
  let oldScaled = ldexp(previousWeight, -exponent);
  let newScaled = ldexp(observationWeight, -exponent);
  let scaledTotal = oldScaled + newScaled;
  nextDistance = clamp((oldScaled * previousDistance + newScaled * sample) / scaledTotal, -1.0, 1.0);
  // At exponent 128, a scaled sum of 1 or more rounds outside finite float32.
  nextWeight = maximumWeight;
  if (exponent < 128 || scaledTotal < 1.0) {
    nextWeight = min(previousWeight + observationWeight, maximumWeight);
  }
}
distances[distanceIndex] = nextDistance;
weights[weightIndex] = nextWeight;
updated[updatedOffset + index] = 1u;
`
    }),
    ...new GPUReduction({
      id: `${id}-count`,
      input: updated,
      output: status.count,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-nonfinite-depth-count`,
      input: invalid,
      output: status.nonfiniteDepthCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-complete`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('parameters', integrationParameters),
        getWGSLKernelBinding('nonfiniteDepthCount', status.nonfiniteDepthCount),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      body: /* wgsl */ `
complete[completeOffset] = select(0u, 1u,
  parameters[parametersOffset + ${OBSERVATION_LOSS_WORD}u] == 0.0 &&
  nonfiniteDepthCount[nonfiniteDepthCountOffset] == 0u);`
    })
  );
  return nodes;
}
