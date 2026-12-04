// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {POINT_CLOUD_FINITE_POSITION_TEST} from '../operations/pointcloud-grid-index';
import {
  getPointCloudCellSource,
  type PointCloudRasterGrid
} from '../operations/gpu-pointcloud-surfaces';
import {
  CLOTH_SETTINGS,
  GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ELEVATION_MAGNITUDE,
  MAXIMUM_STIFFNESS,
  MINIMUM_GRAVITY_STEP
} from './cloth-ground-parameters';

// No finite elevation has this ordered key. It is also outside the accepted cell index range.
export const CLOTH_MISSING = '0xffffffffu';

const ELEVATION_LIMIT = getWGSLFloatLiteral(
  GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ELEVATION_MAGNITUDE
);
// Half the largest finite float32. Halving before adding magnitudes avoids overflow in the guard.
const HALF_MAXIMUM_FLOAT32 = getWGSLFloatLiteral(2 ** 127 - 2 ** 103);

export const CLOTH_CONTROL_WGSL = /* wgsl */ `
const PHASE_WORD: u32 = 0u;
const ITERATION_WORD: u32 = 1u;
const ELEVATION_ORIGIN_WORD: u32 = 2u;
const OPAQUE_ZERO_WORD: u32 = 3u;
const INVALID_SETTINGS: u32 = 0u;
const EMPTY_CLOTH: u32 = 1u;
const RUNNING_CLOTH: u32 = 2u;
const CONVERGED_CLOTH: u32 = 3u;

fn getClothElevationOrigin() -> f32 {
  return bitcast<f32>(control[controlOffset + ELEVATION_ORIGIN_WORD]);
}

// XOR with the always-zero control word: the compiler cannot fold it, so fast math cannot
// reassociate a rounded difference into a different grouping of its three operands.
fn pinCloth(value: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ control[controlOffset + OPAQUE_ZERO_WORD]);
}
`;

const CLOTH_GRID_CHECK_WGSL =
  IS_FINITE_VALUE_WGSL +
  /* wgsl */ `
fn gridIsUsable() -> bool {
  let cellSize = gridParameters[gridParametersOffset + 3u];
  return isFiniteValue(gridParameters[gridParametersOffset]) &&
    isFiniteValue(gridParameters[gridParametersOffset + 1u]) &&
    isFiniteValue(cellSize) && cellSize > 0.0;
}
`;

const CLOTH_SETTINGS_CHECK_WGSL =
  CLOTH_GRID_CHECK_WGSL +
  /* wgsl */ `
fn settingsAreUsable() -> bool {
  let gravityStep = settings[settingsOffset + ${CLOTH_SETTINGS.gravityStep}u];
  let stiffness = settings[settingsOffset + ${CLOTH_SETTINGS.stiffness}u];
  let tolerance = settings[settingsOffset + ${CLOTH_SETTINGS.convergenceTolerance}u];
  let threshold = settings[settingsOffset + ${CLOTH_SETTINGS.threshold}u];
  return isFiniteValue(gravityStep) &&
    gravityStep >= ${getWGSLFloatLiteral(MINIMUM_GRAVITY_STEP)} &&
    gravityStep <= ${ELEVATION_LIMIT} &&
    isFiniteValue(stiffness) && stiffness >= 0.0 && stiffness <= ${MAXIMUM_STIFFNESS} &&
    isFiniteValue(tolerance) && tolerance >= 0.0 && tolerance <= gravityStep * 0.5 &&
    isFiniteValue(threshold) && threshold >= 0.0 && threshold <= ${ELEVATION_LIMIT};
}
`;

export const CLOTH_SCATTER_WGSL =
  GET_ORDERED_KEY_WGSL +
  CLOTH_GRID_CHECK_WGSL +
  /* wgsl */ `
fn offsetFitsFloat32(value: f32, origin: f32) -> bool {
  if ((value < 0.0) == (origin < 0.0)) { return true; }
  return abs(value) * 0.5 + abs(origin) * 0.5 <= ${HALF_MAXIMUM_FLOAT32};
}
`;

export function getClothScatterBody(
  grid: Pick<PointCloudRasterGrid, 'width' | 'height' | 'rowDirection'>,
  hasMask: boolean
): string {
  return /* wgsl */ `
  pointCells[pointCellsOffset + index] = ${CLOTH_MISSING};
  ${hasMask ? 'if (readMask(index) == 0u) { return; }' : ''}
  let position = readPositions(index);
  if (!gridIsUsable() || !(${POINT_CLOUD_FINITE_POSITION_TEST}) ||
      abs(position.z) > ${ELEVATION_LIMIT}) {
    return;
  }
  // A quotient below the lower face can underflow to negative zero.
  let gridOrigin = vec2f(readGridParameters(0u), readGridParameters(1u));
  if (any(position.xy < gridOrigin)) { return; }
  if (!offsetFitsFloat32(position.x, gridOrigin.x) ||
      !offsetFitsFloat32(position.y, gridOrigin.y)) {
    return;
  }
  ${getPointCloudCellSource({...grid, origin: [0, 0], cellSize: 1}, 'position', true)}
  if (!inside) { return; }
  pointCells[pointCellsOffset + index] = cellIndex;
  atomicMin(&minima[minimaOffset + cellIndex], getOrderedKey(position.z));`;
}

export const CLOTH_INITIALIZE_WGSL =
  CLOTH_CONTROL_WGSL + CLOTH_SETTINGS_CHECK_WGSL + DECODE_ORDERED_KEY_WGSL;

export function getClothInitializeControlBody(arm: string, disarm: string): string {
  return /* wgsl */ `
  let hasSupport = extent[extentOffset] != 0u;
  var phase = select(EMPTY_CLOTH, RUNNING_CLOTH, hasSupport);
  if (!settingsAreUsable() || !gridIsUsable()) { phase = INVALID_SETTINGS; }
  control[controlOffset + PHASE_WORD] = phase;
  control[controlOffset + ITERATION_WORD] = 0u;
  control[controlOffset + ELEVATION_ORIGIN_WORD] = 0u;
  control[controlOffset + OPAQUE_ZERO_WORD] = 0u;
  if (phase == RUNNING_CLOTH) {
    control[controlOffset + ELEVATION_ORIGIN_WORD] = bitcast<u32>(decodeOrderedKey(extent[extentOffset]));
    ${arm}
  } else {
    ${disarm}
  }`;
}

export const CLOTH_RELAX_WGSL =
  DECODE_ORDERED_KEY_WGSL +
  /* wgsl */ `
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
override DECISION_SLOT: u32;
`;

// Unit mass, overdamped update. The springs act on height differences on an axial grid;
// absent neighbors add zero force. Contact clips the proposed fall at the inverted minimum
// return, or at the deepest observed collision for a cell with no return.
export const CLOTH_RELAX_BODY = /* wgsl */ `
  let elevation = previousCloth[previousClothOffset + index];
  let column = index % GRID_WIDTH;
  let row = index / GRID_WIDTH;
  var spring = 0.0;
  if (column > 0u) {
    spring += previousCloth[previousClothOffset + index - 1u] - elevation;
  }
  if (column + 1u < GRID_WIDTH) {
    spring += previousCloth[previousClothOffset + index + 1u] - elevation;
  }
  if (row > 0u) {
    spring += previousCloth[previousClothOffset + index - GRID_WIDTH] - elevation;
  }
  if (row + 1u < GRID_HEIGHT) {
    spring += previousCloth[previousClothOffset + index + GRID_WIDTH] - elevation;
  }
  let key = minima[minimaOffset + index];
  let originElevation = decodeOrderedKey(extent[extentOffset]);
  let cellMinimum = decodeOrderedKey(select(key, extent[extentOffset + 1u], key == ${CLOTH_MISSING}));
  let collision = originElevation - cellMinimum;
  let stiffness = settings[settingsOffset + ${CLOTH_SETTINGS.stiffness}u];
  let gravityStep = settings[settingsOffset + ${CLOTH_SETTINGS.gravityStep}u];
  let tolerance = settings[settingsOffset + ${CLOTH_SETTINGS.convergenceTolerance}u];
  let proposed = elevation + (stiffness * spring - gravityStep);
  // From the highest collision plane the exact-arithmetic sweeps are monotone. The upper
  // bound also prevents a rounding error from lifting an already lowered particle.
  let nextElevation = clamp(proposed, collision, elevation);
  nextCloth[nextClothOffset + index] = nextElevation;
  changed[changedOffset + index] = u32(elevation - nextElevation > tolerance);
  if (index == 0u) {
    let dispatchWord = decisionDispatchOffset + DECISION_SLOT * 3u;
    decisionDispatch[dispatchWord] = 1u;
    decisionDispatch[dispatchWord + 1u] = 1u;
    decisionDispatch[dispatchWord + 2u] = 1u;
  }`;

export function getClothAcceptBody(disarm: string): string {
  return /* wgsl */ `
  control[controlOffset + ITERATION_WORD] += 1u;
  if (anyChanged[anyChangedOffset] == 0u) {
    control[controlOffset + PHASE_WORD] = CONVERGED_CLOTH;
    ${disarm}
  }`;
}

export function getClothSurfaceBody(hasSecondCloth: boolean, hasPointRows: boolean): string {
  const selectCloth = hasSecondCloth
    ? /* wgsl */ `
      if ((control[controlOffset + ITERATION_WORD] & 1u) != 0u) {
        elevation = secondCloth[secondClothOffset + index];
      }`
    : '';
  return /* wgsl */ `
    var elevation = firstCloth[firstClothOffset + index];
    ${selectCloth}
    ${hasPointRows ? 'localSurface[localSurfaceOffset + index] = elevation;' : ''}
    groundSurface[groundSurfaceOffset + index] = getClothElevationOrigin() - elevation + 0.0;`;
}

export const CLOTH_CLASSIFY_BODY = /* wgsl */ `
  let cellIndex = pointCells[pointCellsOffset + index];
  let phase = control[controlOffset + PHASE_WORD];
  groundMask[groundMaskOffset + index] = 0u;
  validity[validityOffset + index] = 0u;
  if (cellIndex == ${CLOTH_MISSING} || phase < RUNNING_CLOTH) { return; }
  // Pin the rounded local elevation so (origin - z) - surface keeps its grouping: with a large
  // datum, regrouping as (origin - surface) - z rounds the surface and loses sub-ulp distances.
  let elevation = pinCloth(getClothElevationOrigin() - positions[positionsOffset + 3u * index + 2u]);
  let distance = abs(elevation - localSurface[localSurfaceOffset + cellIndex]);
  let threshold = settings[settingsOffset + ${CLOTH_SETTINGS.threshold}u];
  groundMask[groundMaskOffset + index] = u32(distance <= threshold);
  validity[validityOffset + index] = 1u;`;

export const CLOTH_STATUS_BODY = /* wgsl */ `
  let phase = control[controlOffset + PHASE_WORD];
  let finished = u32(phase == EMPTY_CLOTH || phase == CONVERGED_CLOTH);
  iterationCount[iterationCountOffset] = control[controlOffset + ITERATION_WORD];
  converged[convergedOffset] = finished;
  iterationLimitReached[iterationLimitReachedOffset] = u32(phase == RUNNING_CLOTH);
  complete[completeOffset] = finished;
  approximation[approximationOffset] = u32(phase >= RUNNING_CLOTH);`;
