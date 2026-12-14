// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {GPURasterRowDirection} from '../../analysis-core/contracts/raster-grid';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {TERRAIN_ILLUMINATION_WGSL_CONSTANTS} from '../terrain-illumination/terrain-illumination-utils';
import {
  TERRAIN_SWEEP_SAMPLE_WGSL,
  TERRAIN_SWEEP_SLOPE_SCALE
} from '../terrain-illumination/terrain-horizon-sweep';
import {
  GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_MAXIMUM_RADIUS,
  INCREMENTAL_TERRAIN_CAST_SHADOW_OPERATION,
  SHADOW_PLAN_WORDS
} from './incremental-terrain-cast-shadow-parameters';

const SHADOW_SLOPE_SCALE_WGSL = `const SLOPE_SCALE: i32 = ${TERRAIN_SWEEP_SLOPE_SCALE};`;
const SHADOW_PLAN_BISECTION_COUNT = Math.ceil(
  Math.log2(GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_MAXIMUM_RADIUS + 1)
);

const SHADOW_PLAN_WGSL = /* wgsl */ `
override SHADOW_WIDTH: u32;
override SHADOW_HEIGHT: u32;
override MAXIMUM_RADIUS: u32;
override ROWS_ADVANCE_NORTH: u32;
override GRID_CELL_WIDTH: f32;
override GRID_CELL_HEIGHT: f32;

fn isShadowPacketLineConsistent(xMajor: bool, packedSlope: f32, packedTravel: f32,
                                pixelStep: f32, groundDirection: vec2<f32>) -> bool {
  let major = select(groundDirection.y, groundDirection.x, xMajor);
  let minor = select(groundDirection.x, groundDirection.y, xMajor);
  if (major == 0.0 || sign(major) != packedTravel) { return false; }
  let slope = packedSlope / f32(SLOPE_SCALE);
  // Ground direction was rounded to float32 after the packer chose the fixed-point slope.
  let matchingSlope = abs(minor / major - slope) <= 1.0 / f32(SLOPE_SCALE);
  let expectedStep = length(vec2<f32>(1.0, slope));
  // CPU hypot and GPU length can round differently. Cardinal steps are exact.
  let matchingStep = select(abs(pixelStep - expectedStep) <= 0.000001,
    pixelStep == 1.0, packedSlope == 0.0);
  return matchingSlope && matchingStep;
}

fn writeShadowDirtyBounds(bounds: vec4<u32>, firstStage: u32) {
  rayPlan[rayPlanOffset] = bounds.x;
  rayPlan[rayPlanOffset + 1u] = bounds.y;
  rayPlan[rayPlanOffset + 2u] = bounds.z;
  rayPlan[rayPlanOffset + 3u] = bounds.w;
  rayPlan[rayPlanOffset + 4u] = firstStage;
}

fn getShadowMajorStepLimit(majorExtent: u32, pixelStep: f32, groundStep: f32,
                           maximumDistance: f32) -> u32 {
  // The two distance predicates are monotone and include equality. The first step outside the
  // initial bracket is either outside the raster or larger than the pixel-radius cap.
  var included = 0u;
  var excluded = min(majorExtent - 1u, MAXIMUM_RADIUS) + 1u;
  // contract-allow: single-invocation At most nine bisections for a 256-pixel radius.
  for (var bisection = 0u; bisection < ${SHADOW_PLAN_BISECTION_COUNT}u; bisection++) {
    if (excluded - included <= 1u) { break; }
    let middle = (included + excluded) / 2u;
    let step = f32(middle);
    if (step * pixelStep <= f32(MAXIMUM_RADIUS) &&
        (maximumDistance <= 0.0 || step * groundStep <= maximumDistance)) {
      included = middle;
    } else {
      excluded = middle;
    }
  }
  return included;
}
`;

export function createShadowFootprintNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    width: number;
    height: number;
    maximumRadius: number;
    rowDirection: GPURasterRowDirection;
    cellSize: readonly [number, number];
    editBounds: GraphDataView<'uint32'>;
    parameters: GraphDataView<'float32'>;
    rayPlan: GraphDataView<'uint32'>;
  }
) {
  const {
    id,
    width,
    height,
    maximumRadius,
    rowDirection,
    cellSize,
    editBounds,
    parameters,
    rayPlan
  } = options;
  return createWGSLKernelNode(graph, {
    id: `${id}-footprint`,
    operation: INCREMENTAL_TERRAIN_CAST_SHADOW_OPERATION,
    variant: 'reverse-solar-ray-bounds',
    // contract-allow: single-invocation One edit rectangle with a fixed nine-step bisection.
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('editBounds', editBounds),
      getWGSLKernelBinding('solarParameters', parameters),
      getWGSLKernelBinding('rayPlan', rayPlan, 'read_write')
    ],
    declarations: `${TERRAIN_ILLUMINATION_WGSL_CONSTANTS}
${TERRAIN_SWEEP_SAMPLE_WGSL}
${SHADOW_SLOPE_SCALE_WGSL}
${SHADOW_PLAN_WGSL}`,
    constants: {
      SHADOW_WIDTH: width,
      SHADOW_HEIGHT: height,
      MAXIMUM_RADIUS: maximumRadius,
      ROWS_ADVANCE_NORTH: Number(rowDirection === 'north'),
      GRID_CELL_WIDTH: Math.fround(cellSize[0]),
      GRID_CELL_HEIGHT: Math.fround(cellSize[1])
    },
    body: /* wgsl */ `
  let minimum = vec2<u32>(editBounds[editBoundsOffset], editBounds[editBoundsOffset + 1u]);
  let maximum = vec2<u32>(editBounds[editBoundsOffset + 2u], editBounds[editBoundsOffset + 3u]);
  let groundCell = vec2<f32>(solarParameters[solarParametersOffset],
    solarParameters[solarParametersOffset + 1u]);
  let zFactor = solarParameters[solarParametersOffset + 2u];
  let curvature = solarParameters[solarParametersOffset + 3u];
  let maximumDistance = solarParameters[solarParametersOffset + 6u];
  let altitude = solarParameters[solarParametersOffset + 8u];
  let angularRadius = solarParameters[solarParametersOffset + 9u];
  let majorAxis = solarParameters[solarParametersOffset + 10u];
  let packedSlope = solarParameters[solarParametersOffset + 11u];
  let packedTravel = solarParameters[solarParametersOffset + 12u];
  var pixelStep = solarParameters[solarParametersOffset + 13u];
  var groundDirection = vec2<f32>(solarParameters[solarParametersOffset + 14u],
    solarParameters[solarParametersOffset + 15u]);

  // First stage 1 is invalid for this one-stage plan. The shared dirty-region producer resets
  // its diagnostics and disarms dispatch, leaving both caches untouched.
  if (any(minimum > maximum) || any(groundCell != vec2<f32>(GRID_CELL_WIDTH, GRID_CELL_HEIGHT)) ||
      any(groundCell <= vec2<f32>(0.0)) ||
      !isFiniteValue(groundCell.x + groundCell.y) || !isFiniteValue(zFactor) ||
      !isFiniteValue(curvature) || !isFiniteValue(maximumDistance) ||
      !isFiniteValue(altitude) || !isFiniteValue(angularRadius) || angularRadius != 0.0 ||
      !isFiniteValue(majorAxis) || (majorAxis != 0.0 && majorAxis != 1.0) ||
      !isFiniteValue(packedSlope) ||
      abs(packedSlope) > f32(SLOPE_SCALE) || packedSlope != floor(packedSlope) ||
      !isFiniteValue(packedTravel) || (packedTravel != -1.0 && packedTravel != 1.0) ||
      !isFiniteValue(pixelStep) || !(pixelStep >= 1.0 && pixelStep <= 2.0) ||
      !isFiniteValue(groundDirection.x) || !isFiniteValue(groundDirection.y) ||
      !isShadowPacketLineConsistent(majorAxis == 1.0, packedSlope, packedTravel, pixelStep, groundDirection)) {
    writeShadowDirtyBounds(vec4<u32>(0u), 1u);
    return;
  }

  // Same pixel-axis mapping as the standard GPUTerrainCastShadow uniform sweep.
  var xMajor = majorAxis == 1.0;
  var slopeFixed = i32(packedSlope);
  var travelSign = i32(packedTravel);
  if (ROWS_ADVANCE_NORTH != 0u) {
    groundDirection.y = -groundDirection.y;
    slopeFixed = -slopeFixed;
    if (!xMajor) { travelSign = -travelSign; }
  }
  if (groundCell.x != groundCell.y) {
    let pixelDirection = groundDirection / groundCell;
    xMajor = abs(pixelDirection.x) >= abs(pixelDirection.y);
    let majorComponent = select(pixelDirection.y, pixelDirection.x, xMajor);
    let minorComponent = select(pixelDirection.x, pixelDirection.y, xMajor);
    if (!isFiniteValue(majorComponent) || !isFiniteValue(minorComponent) || majorComponent == 0.0) {
      writeShadowDirtyBounds(vec4<u32>(0u), 1u);
      return;
    }
    slopeFixed = i32(round((minorComponent / majorComponent) * f32(SLOPE_SCALE)));
    travelSign = select(-1, 1, majorComponent > 0.0);
    pixelStep = length(vec2<f32>(1.0, f32(slopeFixed) / f32(SLOPE_SCALE)));
  }
  let groundStep = getTerrainSweepGroundStep(groundCell, xMajor, slopeFixed);
  if (!(groundStep > 0.0) || !isFiniteValue(groundStep)) {
    writeShadowDirtyBounds(vec4<u32>(0u), 1u);
    return;
  }

  let extent = vec2<u32>(SHADOW_WIDTH, SHADOW_HEIGHT);
  let clippedMinimum = min(minimum, extent);
  let clippedMaximum = min(maximum, extent);
  if (any(clippedMinimum >= clippedMaximum)) {
    writeShadowDirtyBounds(vec4<u32>(0u), 0u);
    return;
  }

  let majorExtent = select(SHADOW_HEIGHT, SHADOW_WIDTH, xMajor);
  var maximumMajorSteps = 0u;
  if (altitude > 0.0) {
    maximumMajorSteps = getShadowMajorStepLimit(majorExtent, pixelStep, groundStep, maximumDistance);
  }
  // For F(major) = floor(slope * major + 1/2), the change over k major steps is monotone
  // and its magnitude is at most ceil(abs(slope) * k), including the digital line phase.
  let majorReach = -travelSign * i32(maximumMajorSteps);
  let minorMagnitude = (abs(slopeFixed) * i32(maximumMajorSteps) + SLOPE_SCALE - 1) / SLOPE_SCALE;
  let minorReach = -travelSign * select(1, -1, slopeFixed < 0) * minorMagnitude;
  let reach = select(vec2<i32>(minorReach, majorReach), vec2<i32>(majorReach, minorReach), xMajor);
  let affectedMinimum = max(vec2<i32>(clippedMinimum) + min(reach, vec2<i32>(0)), vec2<i32>(0));
  let affectedMaximum = min(vec2<i32>(clippedMaximum) + max(reach, vec2<i32>(0)), vec2<i32>(extent));
  writeShadowDirtyBounds(vec4<u32>(vec2<u32>(affectedMinimum), vec2<u32>(affectedMaximum)), 0u);
  rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.xMajor}u] = select(0u, 1u, xMajor);
  rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.slopeFixed}u] = bitcast<u32>(slopeFixed);
  rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.travelSign}u] = bitcast<u32>(travelSign);
  rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.maximumMajorSteps}u] = maximumMajorSteps;
  rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.groundStep}u] = bitcast<u32>(groundStep);
  // Round the shared ranking coefficient before the cell shader multiplies it by step².
  // Keeping it in the plan prevents fast math from regrouping the product as a metric distance.
  rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.referenceCurvature}u] =
    bitcast<u32>(getTerrainSweepReferenceCurvature(curvature, groundStep));`
  });
}

export function getShadowCellWGSL(elevation: GPURasterBufferBand<'float32'>): string {
  const {validity, noDataValue, scale = 1, offset = 0} = elevation;
  const validityCheck = validity
    ? 'if (elevationValidity[elevationValidityOffset + cellIndex] == 0u) { return getQuietNaN(cellIndex); }'
    : '';
  const noDataCheck =
    noDataValue !== undefined && Number.isFinite(noDataValue)
      ? `if (rawElevation == ${getWGSLFloatLiteral(noDataValue)}) { return getQuietNaN(cellIndex); }`
      : '';
  return /* wgsl */ `${TERRAIN_ILLUMINATION_WGSL_CONSTANTS}
${TERRAIN_SWEEP_SAMPLE_WGSL}
${SHADOW_SLOPE_SCALE_WGSL}
// Standard terrain sweep phase at raster origin. All rays use the same global line family.
fn getShadowLineOffset(slopeFixed: i32, major: i32) -> i32 {
  return (slopeFixed * major + SLOPE_SCALE / 2) >> 16u;
}

fn readShadowElevation(cellIndex: u32) -> f32 {
  ${validityCheck}
  let rawElevation = elevationValues[elevationValuesOffset + cellIndex];
  ${noDataCheck}
  if (!isFiniteValue(rawElevation)) { return getQuietNaN(cellIndex); }
  return rawElevation * ${getWGSLFloatLiteral(scale)} + ${getWGSLFloatLiteral(offset)};
}

fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  let centerElevation = readShadowElevation(cellIndex);
  if (!isFiniteValue(centerElevation)) {
    visibilityValues[visibilityValuesOffset + cellIndex] = getQuietNaN(cellIndex);
    validityValues[validityValuesOffset + cellIndex] = 0u;
    return;
  }
  validityValues[validityValuesOffset + cellIndex] = 1u;
  let altitude = solarParameters[solarParametersOffset + 8u];
  if (altitude <= 0.0) {
    visibilityValues[visibilityValuesOffset + cellIndex] = 0.0;
    return;
  }
  let xMajor = rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.xMajor}u] != 0u;
  let slopeFixed = bitcast<i32>(rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.slopeFixed}u]);
  let travelSign = bitcast<i32>(rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.travelSign}u]);
  let maximumMajorSteps = rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.maximumMajorSteps}u];
  let groundStep = bitcast<f32>(rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.groundStep}u]);
  let majorExtent = i32(select(RASTER_HEIGHT, RASTER_WIDTH, xMajor));
  let centerMajor = i32(select(row, column, xMajor));
  let centerMinor = i32(select(column, row, xMajor));
  let line = centerMinor - getShadowLineOffset(slopeFixed, centerMajor);
  let zFactor = solarParameters[solarParametersOffset + 2u];
  let curvature = solarParameters[solarParametersOffset + 3u];
  let referenceCurvature = bitcast<f32>(rayPlan[rayPlanOffset + ${SHADOW_PLAN_WORDS.referenceCurvature}u]);
  var bestSteps = 0.0;
  var bestRise = 0.0;
  var bestElevation = 0.0;
  // contract-allow: single-invocation maximumMajorSteps is capped at 256 by the footprint planner.
  for (var stepIndex = 1u; stepIndex <= ${GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_MAXIMUM_RADIUS}u; stepIndex++) {
    if (stepIndex > maximumMajorSteps) { break; }
    let rayMajor = centerMajor + travelSign * i32(stepIndex);
    // Check before the fixed-point product, whose signed range assumes an in-raster major.
    if (rayMajor < 0 || rayMajor >= majorExtent) { break; }
    let rayMinor = line + getShadowLineOffset(slopeFixed, rayMajor);
    let rayColumn = select(rayMinor, rayMajor, xMajor);
    let rayRow = select(rayMajor, rayMinor, xMajor);
    if (rayColumn < 0 || rayColumn >= i32(RASTER_WIDTH) ||
        rayRow < 0 || rayRow >= i32(RASTER_HEIGHT)) { break; }
    let rayElevation = readShadowElevation(u32(rayRow) * RASTER_WIDTH + u32(rayColumn));
    if (!isFiniteValue(rayElevation)) { continue; }
    let candidateSteps = f32(stepIndex);
    let candidateRise = getTerrainSweepRankRise(rayElevation, centerElevation, zFactor,
      referenceCurvature, candidateSteps);
    // Visit nearer candidates first and keep their place when tangents tie.
    if (bestSteps == 0.0 ||
        isTerrainSweepTangentGreater(candidateRise, candidateSteps, bestRise, bestSteps)) {
      bestSteps = candidateSteps;
      bestRise = candidateRise;
      bestElevation = rayElevation;
    }
  }
  var horizonAngle = 0.0;
  if (bestSteps > 0.0) {
    horizonAngle = getTerrainSweepHorizonAngle(bestElevation, centerElevation, zFactor,
      curvature, bestSteps * groundStep);
  }
  visibilityValues[visibilityValuesOffset + cellIndex] = select(0.0, 1.0, altitude > horizonAngle);
}`;
}
