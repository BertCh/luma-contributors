// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  createFixedPointClearNode,
  getFixedPointAtomicAddWGSL
} from '../../../analysis-core/kernels/fixed-point-accumulator';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLFloatLiteral
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {GPUSplatDepthToPointCloud} from '../../../splat-analysis/operations/gpu-splat-depth-to-point-cloud';
import {SPLAT_CAMERA_LAYOUT} from '../../../splat-analysis/operations/splat-camera-layout';
import {
  getVolumeDimensions,
  VOLUME_DIMENSIONS_WGSL,
  VOLUME_GRID_WGSL
} from '../voxelization-kernels';
import {VOXEL_GRID_COMPARISON_WGSL} from '../voxelization-predicates-wgsl';
import type {GPUSemanticVoxelFusionProps} from './gpu-semantic-voxel-fusion';
import {
  GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_ABSOLUTE_FEATURE,
  GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_WEIGHT,
  GPU_SEMANTIC_VOXEL_FUSION_MINIMUM_WEIGHT
} from './semantic-voxel-fusion-parameters';
import {getSemanticVoxelPointQueryNodes} from './semantic-voxel-point-query-kernels';

const OPERATION = 'GPUSemanticVoxelFusion';
// Keep the submission header aligned to the shared fixed-point word count.
const HEADER_WORD_COUNT = 6;
const READY_WORD = 0;
const RESET_WORD = 1;
const INVALID_COUNT_WORD = 2;
const INPUT_INCOMPLETE_WORD = 3;
const APPROXIMATION_WORD = 4;
const NADIR_BOTTOM_WORD = 5;
const NO_NADIR_BOTTOM = '0x7fc00000u';
const VOXEL_METADATA_WORD_COUNT = 3;
const MAXIMUM_FEATURE = getWGSLFloatLiteral(GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_ABSOLUTE_FEATURE);
const MINIMUM_WEIGHT = getWGSLFloatLiteral(GPU_SEMANTIC_VOXEL_FUSION_MINIMUM_WEIGHT);
const MAXIMUM_WEIGHT = getWGSLFloatLiteral(GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_WEIGHT);

export function getSemanticVoxelFusionScratchLayout(cellCount: number, featureCount: number) {
  // Three metadata words per voxel (count, representative pixel and numerical loss).
  // One three-word fixed-point number for the weight and for each weighted component.
  const metadataWords = HEADER_WORD_COUNT + cellCount * VOXEL_METADATA_WORD_COUNT;
  return {
    firstSumCell: metadataWords / FIXED_POINT_WORD_COUNT,
    wordCount: metadataWords + cellCount * (featureCount + 1) * FIXED_POINT_WORD_COUNT
  };
}

export type SemanticVoxelFusionPlan = Omit<GPUSemanticVoxelFusionProps, 'depth' | 'imageGrid'> & {
  id: string;
  depthValues: GraphDataView<'float32'>;
  depthValidity?: GraphDataView<'uint32'>;
  width: number;
  height: number;
  pixelCount: number;
  cellCount: number;
  scratch: ReturnType<typeof getSemanticVoxelFusionScratchLayout>;
  weightUnit: number;
  featureUnit: number;
};

const SCRATCH_ADDRESS_WGSL = /* wgsl */ `
override FEATURE_COUNT: u32;
override FIRST_SUM_CELL: u32;
override WEIGHT_UNIT: i32;
override FEATURE_UNIT: i32;
fn getMetadataWord(voxel: u32) -> u32 {
  return scratchOffset + ${HEADER_WORD_COUNT}u + voxel * ${VOXEL_METADATA_WORD_COUNT}u;
}
fn getWeightCell(voxel: u32) -> u32 {
  return FIRST_SUM_CELL + voxel * (FEATURE_COUNT + 1u);
}
`;

const CAMERA_CHECK_WGSL = /* wgsl */ `
fn readCameraVector(word: u32) -> vec3f {
  return vec3f(camera[cameraOffset + word], camera[cameraOffset + word + 1u],
    camera[cameraOffset + word + 2u]);
}
fn isPositiveNormal(value: f32) -> bool {
  let word = bitcast<u32>(value);
  return word >= 0x00800000u && word < 0x7f800000u;
}
fn hasValidCamera() -> bool {
  let first = readCameraVector(0u);
  let second = readCameraVector(4u);
  let third = readCameraVector(8u);
  let translation = readCameraVector(12u);
  if (!isFinitePosition(first) || !isFinitePosition(second) ||
      !isFinitePosition(third) || !isFinitePosition(translation)) { return false; }
  if (any(abs(first) > vec3f(1.001)) || any(abs(second) > vec3f(1.001)) ||
      any(abs(third) > vec3f(1.001))) { return false; }
  let tolerance = 0.0001;
  let diagonal = vec3f(dot(first, first), dot(second, second), dot(third, third));
  let offDiagonal = vec3f(dot(first, second), dot(first, third), dot(second, third));
  let bottom = vec4f(camera[cameraOffset + 3u], camera[cameraOffset + 7u],
    camera[cameraOffset + 11u], camera[cameraOffset + 15u]);
  let bottomWords = bitcast<vec4u>(bottom);
  let nearDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.near}u];
  let farDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.far}u];
  return all(abs(diagonal - vec3f(1.0)) <= vec3f(tolerance)) &&
    all(abs(offDiagonal) <= vec3f(tolerance)) &&
    determinant(mat3x3f(first, second, third)) > 0.0 &&
    all((bottomWords.xyz & vec3u(0x7fffffffu)) == vec3u(0u)) &&
    bottomWords.w == 0x3f800000u &&
    isPositiveNormal(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleX}u]) &&
    isPositiveNormal(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleY}u]) &&
    isFiniteValue(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointX}u]) &&
    isFiniteValue(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointY}u]) &&
    isFiniteValue(nearDepth) && isFiniteValue(farDepth) && nearDepth < farDepth;
}
`;

export function getSemanticVoxelFusionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SemanticVoxelFusionPlan
): GPUCommandNode<Parameters>[] {
  const {
    id,
    grid,
    cameraKind,
    splatCameraParameters,
    depthValues,
    depthValidity,
    width,
    height,
    featureCount,
    cellCount,
    pixelCount,
    output,
    mask,
    pixelWeights,
    inputComplete,
    occupancy,
    occupancyComplete,
    parameters
  } = plan;
  const internalId = `${id}-internal`;
  const createScratchWords = (name: string, length: number) =>
    createContributorTransientView(graph, `${internalId}-${name}`, 'uint32', length);
  const scratch = createScratchWords('scratch', plan.scratch.wordCount);
  const preparedValidity = createScratchWords('prepared-validity', pixelCount);
  const positionWords = createScratchWords('positions', pixelCount * 3);
  const positions = graph.createDataView(positionWords.buffer, {
    format: 'float32x3',
    length: pixelCount
  });
  const pointValidity = createScratchWords('point-validity', pixelCount);
  const invalidDepthCount = createScratchWords('depth-invalid-count', 1);
  const depthUnprojection = new GPUSplatDepthToPointCloud({
    id: `${internalId}-depth`,
    spatialContext: plan.spatialContext,
    cameraKind,
    cameraParameters: splatCameraParameters,
    width,
    height,
    depth: depthValues,
    depthKind: 'z',
    validity: preparedValidity,
    output: {positions, validity: pointValidity, status: {invalidDepthCount}}
  });
  const constants = {
    FEATURE_COUNT: featureCount,
    FIRST_SUM_CELL: plan.scratch.firstSumCell,
    WEIGHT_UNIT: plan.weightUnit,
    FEATURE_UNIT: plan.featureUnit
  };
  const observationWeight = pixelWeights ? 'pixelWeights[pixelWeightsOffset + pixel]' : '1.0';
  const weightBinding = pixelWeights ? [getWGSLKernelBinding('pixelWeights', pixelWeights)] : [];
  // Read and copy feature payloads as words even when the graph view declares float32.
  const valuesBinding = {...getWGSLKernelBinding('pixelValues', plan.values), type: 'u32'} as const;
  const meanBinding = {
    ...getWGSLKernelBinding('mean', output.mean, 'read_write'),
    type: 'u32'
  } as const;

  return [
    createFixedPointClearNode(graph, {
      id: `${id}-clear-scratch`,
      operation: OPERATION,
      words: scratch
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-frame`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('parameters', grid.parameters),
        getWGSLKernelBinding('camera', splatCameraParameters),
        ...(parameters ? [getWGSLKernelBinding('settings', parameters)] : []),
        ...(inputComplete ? [getWGSLKernelBinding('inputComplete', inputComplete)] : []),
        ...(occupancyComplete
          ? [getWGSLKernelBinding('occupancyComplete', occupancyComplete)]
          : []),
        getWGSLKernelBinding('scratch', scratch, 'read_write')
      ],
      declarations: `${VOLUME_GRID_WGSL}\n${CAMERA_CHECK_WGSL}`,
      body: /* wgsl */ `
let resetWord = ${parameters ? 'bitcast<u32>(settings[settingsOffset])' : '0u'};
let upstreamLoss = ${inputComplete ? 'inputComplete[inputCompleteOffset] != 1u' : 'false'} ||
  ${occupancyComplete ? 'occupancyComplete[occupancyCompleteOffset] != 1u' : 'false'};
let validGrid = isFinitePosition(getOrigin()) && isPositiveNormal(getVoxelSize());
var nadirBottomWord = ${NO_NADIR_BOTTOM};
var validCamera = hasValidCamera()${
        cameraKind === 'perspective'
          ? ` && isPositiveNormal(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.near}u])`
          : ''
      };
${
  cameraKind === 'orthographic'
    ? `let nadirFlag = bitcast<u32>(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.hasNadirBottomElevation}u]);
if (nadirFlag != 0u) {
  let bottomElevation = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.nadirBottomElevation}u];
  let topElevation = camera[cameraOffset + 14u];
  let nearDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.near}u];
  let farDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.far}u];
  validCamera = validCamera && nadirFlag == 0x3f800000u &&
    (bitcast<u32>(camera[cameraOffset + 2u]) & 0x7fffffffu) == 0u &&
    (bitcast<u32>(camera[cameraOffset + 6u]) & 0x7fffffffu) == 0u &&
    camera[cameraOffset + 10u] == -1.0 && nearDepth == 0.0 &&
    isFiniteValue(bottomElevation) && bottomElevation < topElevation &&
    farDepth == topElevation - bottomElevation;
  nadirBottomWord = bitcast<u32>(bottomElevation);
}`
    : ''
}
scratch[scratchOffset + ${READY_WORD}u] =
  u32(!upstreamLoss && validGrid && validCamera && (resetWord == 0u || resetWord == 0x3f800000u));
scratch[scratchOffset + ${RESET_WORD}u] = u32(resetWord == 0x3f800000u);
scratch[scratchOffset + ${INPUT_INCOMPLETE_WORD}u] = u32(upstreamLoss);
scratch[scratchOffset + ${NADIR_BOTTOM_WORD}u] = nadirBottomWord;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-pixels`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('depthValues', depthValues),
        getWGSLKernelBinding('camera', splatCameraParameters),
        ...(depthValidity ? [getWGSLKernelBinding('depthValidity', depthValidity)] : []),
        ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
        ...weightBinding,
        getWGSLKernelBinding('preparedValidity', preparedValidity, 'read_write'),
        getWGSLKernelBinding('scratch', scratch, 'atomic')
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
preparedValidity[preparedValidityOffset + index] = 0u;
if (atomicLoad(&scratch[scratchOffset + ${READY_WORD}u]) == 0u) { return; }
${depthValidity ? 'if (depthValidity[depthValidityOffset + index] == 0u) { return; }' : ''}
${mask ? 'if (mask[maskOffset + index] == 0u) { return; }' : ''}
${pixelWeights ? 'if ((bitcast<u32>(pixelWeights[pixelWeightsOffset + index]) & 0x7fffffffu) == 0u) { return; }' : ''}
let measured = depthValues[depthValuesOffset + index];
if (!isFiniteValue(measured)${
        cameraKind === 'perspective'
          ? ' || bitcast<u32>(measured) == 0u || bitcast<u32>(measured) >= 0x80000000u'
          : ''
      }) {
  atomicAdd(&scratch[scratchOffset + ${INVALID_COUNT_WORD}u], 1u);
  return;
}
let nearDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.near}u];
let farDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.far}u];
preparedValidity[preparedValidityOffset + index] = u32(measured >= nearDepth && measured <= farDepth);`
    }),
    ...depthUnprojection.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-accumulate`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('parameters', grid.parameters),
        getWGSLKernelBinding('positions', positions),
        getWGSLKernelBinding('preparedValidity', preparedValidity),
        getWGSLKernelBinding('pointValidity', pointValidity),
        ...(occupancy ? [getWGSLKernelBinding('occupancy', occupancy)] : []),
        valuesBinding,
        ...weightBinding,
        getWGSLKernelBinding('scratch', scratch, 'atomic')
      ],
      constants: {...constants, ...getVolumeDimensions(grid)},
      declarations: /* wgsl */ `
${VOLUME_GRID_WGSL}
${VOLUME_DIMENSIONS_WGSL}
${VOXEL_GRID_COMPARISON_WGSL}
${SCRATCH_ADDRESS_WGSL}
${FIXED_POINT_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}
${getFixedPointAtomicAddWGSL('scratch')}
fn countInvalidPixel() {
  atomicAdd(&scratch[scratchOffset + ${INVALID_COUNT_WORD}u], 1u);
}`,
      body: /* wgsl */ `
let pixel = index;
if (preparedValidity[preparedValidityOffset + pixel] == 0u) { return; }
if (pointValidity[pointValidityOffset + pixel] == 0u) {
  countInvalidPixel();
  return;
}
let positionWord = positionsOffset + pixel * 3u;
let elevation = positions[positionWord + 2u];
${
  cameraKind === 'orthographic'
    ? `let nadirBottomWord = atomicLoad(&scratch[scratchOffset + ${NADIR_BOTTOM_WORD}u]);
if (nadirBottomWord != ${NO_NADIR_BOTTOM} &&
    compareVoxelCoordinates(elevation, bitcast<f32>(nadirBottomWord)) < 0) { return; }`
    : ''
}
let origin = getOrigin();
let size = getVoxelSize();
let coordinates = vec3i(
  getPointVoxelAxis(positions[positionWord], origin.x, size, WIDTH),
  getPointVoxelAxis(positions[positionWord + 1u], origin.y, size, HEIGHT),
  getPointVoxelAxis(elevation, origin.z, size, DEPTH)
);
if (any(coordinates < vec3i(0))) { return; }
let voxel = getVolumeIndex(vec3u(coordinates));
${occupancy ? 'if ((occupancy[occupancyOffset + voxel / 32u] & (1u << (voxel % 32u))) == 0u) { return; }' : ''}
let weight = ${observationWeight};
if (!isFiniteValue(weight) || weight < ${MINIMUM_WEIGHT} || weight > ${MAXIMUM_WEIGHT}) {
  countInvalidPixel();
  return;
}
let featureBase = pixelValuesOffset + pixel * FEATURE_COUNT;
let maximumFeatureBits = bitcast<u32>(f32(${MAXIMUM_FEATURE}));
for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
  if ((pixelValues[featureBase + feature] & 0x7fffffffu) > maximumFeatureBits) {
    countInvalidPixel();
    return;
  }
}
let metadata = getMetadataWord(voxel);
let weightCell = getWeightCell(voxel);
atomicAdd(&scratch[metadata], 1u);
atomicMax(&scratch[metadata + 1u], pixel);
addFixedPointToScratch(weightCell, quantizeFixedPoint(weight, WEIGHT_UNIT));
var lostTerm = false;
for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
  let valueBits = pixelValues[featureBase + feature];
  let value = bitcast<f32>(valueBits);
  let product = weight * value;
  let residual = getMultiplicationRoundingError(weight, value, product);
  let quantized = quantizeFixedPoint(product, FEATURE_UNIT);
  let quantizedResidual = quantizeFixedPoint(residual, FEATURE_UNIT);
  let productBits = bitcast<u32>(product);
  let decodedBits = bitcast<u32>(getFixedPointFloat(quantized, FEATURE_UNIT));
  lostTerm = lostTerm ||
    ((valueBits & 0x7fffffffu) != 0u &&
      ((decodedBits & 0x7fffffffu) == 0u || decodedBits != productBits)) ||
    getFixedPointFloat(quantizedResidual, FEATURE_UNIT) != residual;
  // Combine in integer units so a floating-point sum cannot round away the residual again.
  addFixedPointToScratch(weightCell + 1u + feature, addFixedPoint(quantized, quantizedResidual));
}
if (lostTerm) { atomicOr(&scratch[metadata + 2u], 1u); }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-integrate`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('scratch', scratch, 'atomic'),
        valuesBinding,
        ...weightBinding,
        meanBinding,
        getWGSLKernelBinding('weightSum', output.weightSum, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      constants,
      declarations: /* wgsl */ `
${SCRATCH_ADDRESS_WGSL}
${FIXED_POINT_WGSL}
fn readSum(cell: u32, unitExponent: i32) -> f32 {
  let word = scratchOffset + cell * ${FIXED_POINT_WORD_COUNT}u;
  return getFixedPointFloat(vec3u(atomicLoad(&scratch[word]),
    atomicLoad(&scratch[word + 1u]), atomicLoad(&scratch[word + 2u])), unitExponent);
}`,
      body: /* wgsl */ `
if (atomicLoad(&scratch[scratchOffset + ${READY_WORD}u]) == 0u) { return; }
let reset = atomicLoad(&scratch[scratchOffset + ${RESET_WORD}u]) != 0u;
let metadata = getMetadataWord(index);
let observationCount = atomicLoad(&scratch[metadata]);
let meanBase = meanOffset + index * FEATURE_COUNT;
let weightWord = weightSumOffset + index;
let validityWord = validityOffset + index;
if (observationCount == 0u) {
  if (reset) {
    for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
      mean[meanBase + feature] = 0x7fc00000u;
    }
    weightSum[weightWord] = 0.0;
    validity[validityWord] = 0u;
  }
  return;
}

let pixel = atomicLoad(&scratch[metadata + 1u]);
let weightCell = getWeightCell(index);
var frameWeight = ${observationWeight};
if (observationCount > 1u) {
  frameWeight = readSum(weightCell, WEIGHT_UNIT);
  if (atomicLoad(&scratch[metadata + 2u]) != 0u) {
    atomicOr(&scratch[scratchOffset + ${APPROXIMATION_WORD}u], 1u);
  }
}
var previousWeight = 0.0;
if (!reset) { previousWeight = weightSum[weightWord]; }
let totalWeight = previousWeight + frameWeight;
if (bitcast<u32>(totalWeight) == bitcast<u32>(previousWeight)) {
  atomicOr(&scratch[scratchOffset + ${APPROXIMATION_WORD}u], 1u);
}
for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
  var frameBits = pixelValues[pixelValuesOffset + pixel * FEATURE_COUNT + feature];
  if (observationCount > 1u) {
    let numerator = readSum(weightCell + 1u + feature, FEATURE_UNIT);
    frameBits = bitcast<u32>(clamp(numerator / frameWeight, -${MAXIMUM_FEATURE}, ${MAXIMUM_FEATURE}));
  }
  let destination = meanBase + feature;
  if (previousWeight == 0.0) {
    mean[destination] = frameBits;
  } else if (mean[destination] != frameBits) {
    let previousValue = bitcast<f32>(mean[destination]);
    let frameValue = bitcast<f32>(frameBits);
    let blended = fma(previousValue, previousWeight / totalWeight,
      frameValue * (frameWeight / totalWeight));
    mean[destination] = bitcast<u32>(clamp(blended,
      min(previousValue, frameValue), max(previousValue, frameValue)));
  }
}
weightSum[weightWord] = totalWeight;
validity[validityWord] = 1u;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('scratch', scratch),
        getWGSLKernelBinding('invalidCount', output.status.invalidCount, 'read_write'),
        getWGSLKernelBinding('inputIncomplete', output.status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('approximation', output.status.approximation, 'read_write'),
        getWGSLKernelBinding('complete', output.status.complete, 'read_write')
      ],
      body: /* wgsl */ `
let invalid = scratch[scratchOffset + ${INVALID_COUNT_WORD}u];
let lostPrecision = scratch[scratchOffset + ${APPROXIMATION_WORD}u];
invalidCount[invalidCountOffset] = invalid;
inputIncomplete[inputIncompleteOffset] = scratch[scratchOffset + ${INPUT_INCOMPLETE_WORD}u];
approximation[approximationOffset] = lostPrecision;
complete[completeOffset] = u32(scratch[scratchOffset + ${READY_WORD}u] == 1u &&
  invalid == 0u && lostPrecision == 0u);`
    }),
    ...getSemanticVoxelPointQueryNodes(graph, plan, scratch, READY_WORD)
  ];
}
