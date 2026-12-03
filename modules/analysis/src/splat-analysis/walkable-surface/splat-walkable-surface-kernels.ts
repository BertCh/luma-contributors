// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_CELL_METERS,
  MAXIMUM_LOCAL_METERS,
  MAXIMUM_SLOWNESS,
  MAXIMUM_SUPPORT_SIGMA,
  MINIMUM_CELL_METERS,
  MINIMUM_NORMAL_COSINE,
  MINIMUM_RADIUS_METERS,
  MINIMUM_SLOWNESS,
  MINIMUM_SUPPORT_SIGMA,
  PREPARED_SPLAT_WORD_COUNT,
  WALKABLE_VOXEL_WORD_COUNT
} from './splat-walkable-surface-parameters';

const WALKABLE_FRAME_LAYOUT_WGSL = /* wgsl */ `
const FRAME_SIGMA: u32 = 0u;
const FRAME_MINIMUM_OPACITY: u32 = 1u;
const FRAME_MINIMUM_COSINE: u32 = 2u;
const FRAME_MAXIMUM_STEP: u32 = 3u;
const FRAME_MINIMUM_HEADROOM: u32 = 4u;
const FRAME_FLAT_SLOWNESS: u32 = 5u;
const FRAME_MINIMUM_FLOOR: u32 = 6u;
const FRAME_MAXIMUM_FLOOR: u32 = 7u;
`;

const WALKABLE_RANGE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_LOCAL_DISTANCE: f32 = ${getWGSLFloatLiteral(MAXIMUM_LOCAL_METERS)};
fn isNavScalarInRange(value: f32, minimumValue: f32, maximumValue: f32) -> bool {
  return isFiniteValue(value) && value >= minimumValue && value <= maximumValue;
}
`;

export const WALKABLE_FRAME_WGSL = /* wgsl */ `
${WALKABLE_RANGE_WGSL}
${WALKABLE_FRAME_LAYOUT_WGSL}
const MINIMUM_BODY_RADIUS: f32 = ${getWGSLFloatLiteral(MINIMUM_RADIUS_METERS)};
fn isNavFrameValid() -> bool {
  let minimumFloor = frame[frameOffset + FRAME_MINIMUM_FLOOR];
  let maximumFloor = frame[frameOffset + FRAME_MAXIMUM_FLOOR];
  let opacityWord = bitcast<u32>(frame[frameOffset + FRAME_MINIMUM_OPACITY]);
  // Refuse subnormal thresholds even on adapters that flush them in float comparisons.
  let opacityValid = (opacityWord & 0x7fffffffu) == 0u ||
    (opacityWord >= 0x00800000u && opacityWord <= 0x3f800000u);
  return isNavScalarInRange(frame[frameOffset + FRAME_SIGMA],
      ${getWGSLFloatLiteral(MINIMUM_SUPPORT_SIGMA)}, ${getWGSLFloatLiteral(MAXIMUM_SUPPORT_SIGMA)}) &&
    opacityValid &&
    isNavScalarInRange(frame[frameOffset + FRAME_MINIMUM_COSINE],
      ${getWGSLFloatLiteral(MINIMUM_NORMAL_COSINE)}, 1.0) &&
    isNavScalarInRange(frame[frameOffset + FRAME_MAXIMUM_STEP], 0.0, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(frame[frameOffset + FRAME_MINIMUM_HEADROOM],
      ${getWGSLFloatLiteral(MINIMUM_CELL_METERS)}, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(frame[frameOffset + FRAME_FLAT_SLOWNESS],
      ${getWGSLFloatLiteral(MINIMUM_SLOWNESS)}, ${getWGSLFloatLiteral(MAXIMUM_SLOWNESS)}) &&
    isNavScalarInRange(minimumFloor, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(maximumFloor, minimumFloor, MAXIMUM_LOCAL_DISTANCE);
}
`;

const WALKABLE_GRID_WGSL = /* wgsl */ `
const GRID_ORIGIN_X: u32 = 0u;
const GRID_ORIGIN_Y: u32 = 1u;
const GRID_COLUMN_SIZE: u32 = 2u;
const GRID_ROW_SIZE: u32 = 3u;
const GRID_PIXEL_OFFSET: u32 = 4u;
const GRID_MINIMUM_ELEVATION: u32 = 5u;
const GRID_LAYER_HEIGHT: u32 = 6u;
`;

export const WALKABLE_SHAPE_WGSL = /* wgsl */ `
const SHAPE_WORDS: u32 = ${PREPARED_SPLAT_WORD_COUNT}u;
const SHAPE_SKIPPED: u32 = 0u;
const SHAPE_READY: u32 = 1u;
const SHAPE_INVALID: u32 = 2u;
const SHAPE_UNRESOLVED: u32 = 3u;
const SHAPE_STATE: u32 = 3u;
`;

export const WALKABLE_SHAPE_READER_WGSL = /* wgsl */ `
${WALKABLE_SHAPE_WGSL}
struct NavEllipsoid {
  center: vec3f,
  axes: mat3x3f,
  radii: vec3f,
}
fn getNavPreparedGroup(base: u32) -> vec4u {
  return vec4u(prepared[base], prepared[base + 1u], prepared[base + 2u], prepared[base + 3u]);
}
fn readNavEllipsoid(base: u32) -> NavEllipsoid {
  let center = getNavPreparedGroup(base);
  let first = getNavPreparedGroup(base + 4u);
  let second = getNavPreparedGroup(base + 8u);
  let third = getNavPreparedGroup(base + 12u);
  return NavEllipsoid(bitcast<vec3f>(center.xyz), mat3x3f(
    bitcast<vec3f>(first.xyz), bitcast<vec3f>(second.xyz), bitcast<vec3f>(third.xyz)),
    bitcast<vec3f>(vec3u(first.w, second.w, third.w)));
}
fn getNavMaximumRadius(radii: vec3f) -> f32 {
  return max(radii.x, max(radii.y, radii.z));
}
`;

const LAYER_ENCODING_WGSL = /* wgsl */ `
const FRACTION_STEPS: u32 = 65535u;
fn getNavFraction(value: f32) -> f32 {
  return clamp(value, 0.0, 1.0) * f32(FRACTION_STEPS);
}
`;

const WALKABLE_RASTER_SHAPE_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override LAYERS: u32;
`;

export const WALKABLE_LATTICE_VALIDATION_WGSL = /* wgsl */ `
${WALKABLE_RANGE_WGSL}
${WALKABLE_GRID_WGSL}
${WALKABLE_RASTER_SHAPE_WGSL}
const MINIMUM_CELL_SIZE: f32 = ${getWGSLFloatLiteral(MINIMUM_CELL_METERS)};
const MAXIMUM_CELL_SIZE: f32 = ${getWGSLFloatLiteral(MAXIMUM_CELL_METERS)};
fn isNavLatticeValid() -> bool {
  let originX = lattice[latticeOffset + GRID_ORIGIN_X];
  let originY = lattice[latticeOffset + GRID_ORIGIN_Y];
  let columnSize = lattice[latticeOffset + GRID_COLUMN_SIZE];
  let rowSize = lattice[latticeOffset + GRID_ROW_SIZE];
  let pixelOffset = lattice[latticeOffset + GRID_PIXEL_OFFSET];
  let minimumElevation = lattice[latticeOffset + GRID_MINIMUM_ELEVATION];
  let layerHeight = lattice[latticeOffset + GRID_LAYER_HEIGHT];
  let offsetWord = bitcast<u32>(pixelOffset) & 0x7fffffffu;
  if ((offsetWord != 0u && bitcast<u32>(pixelOffset) != 0x3f000000u) ||
      !isNavScalarInRange(originX, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) ||
      !isNavScalarInRange(originY, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) ||
      !isNavScalarInRange(abs(columnSize), MINIMUM_CELL_SIZE, MAXIMUM_CELL_SIZE) ||
      !isNavScalarInRange(abs(rowSize), MINIMUM_CELL_SIZE, MAXIMUM_CELL_SIZE) ||
      !isNavScalarInRange(minimumElevation, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) ||
      !isNavScalarInRange(layerHeight, MINIMUM_CELL_SIZE, MAXIMUM_CELL_SIZE)) { return false; }
  let lastX = fma(f32(WIDTH - 1u) + pixelOffset, columnSize, originX);
  let lastY = fma(f32(HEIGHT - 1u) + pixelOffset, rowSize, originY);
  let gridTop = fma(f32(LAYERS), layerHeight, minimumElevation);
  return isNavScalarInRange(lastX, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(lastY, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(gridTop, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE);
}
`;

export const WALKABLE_SCATTER_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${WALKABLE_GRID_WGSL}
${WALKABLE_RASTER_SHAPE_WGSL}
${WALKABLE_SHAPE_READER_WGSL}
${LAYER_ENCODING_WGSL}
override MAXIMUM_REACH: u32;

// The center and axes are kept in a local frame; offsets in this function are relative to
// the ellipsoid center. Whiten the line, project its origin onto the line's normal plane,
// and solve the remaining one-dimensional intersection with the unit sphere.
fn scatterNavColumn(shape: NavEllipsoid, column: u32, row: u32, displacement: vec2f,
    heightAboveBottom: f32, heightRemainder: f32) {
  let radiusScale = getNavMaximumRadius(shape.radii);
  let inverseAxes = transpose(shape.axes);
  let relativeRadii = shape.radii / radiusScale;
  let vertical = inverseAxes[2] / relativeRadii;
  let verticalLength = length(vertical);
  let direction = vertical / verticalLength;
  let displaced = (inverseAxes * vec3f(displacement / radiusScale, 0.0)) / relativeRadii;
  let projection = dot(displaced, direction);
  let nearest = fma(vec3f(-projection), direction, displaced);
  let remaining = 1.0 - dot(nearest, nearest);
  if (remaining < 0.0) { return; }
  let radial = sqrt(remaining);
  let layerHeight = lattice[latticeOffset + GRID_LAYER_HEIGHT];
  let verticalMetersPerUnit = radiusScale / verticalLength;
  let bottomMeters = fma(-projection - radial, verticalMetersPerUnit, heightAboveBottom) + heightRemainder;
  let topMeters = fma(-projection + radial, verticalMetersPerUnit, heightAboveBottom) + heightRemainder;
  if (topMeters < 0.0 || bottomMeters >= f32(LAYERS) * layerHeight) { return; }
  let bottom = bottomMeters / layerHeight;
  let top = topMeters / layerHeight;

  let gradient = shape.axes * (fma(vec3f(radial), direction, nearest) / relativeRadii);
  let cosine = clamp(gradient.z / length(gradient), 0.0, 1.0);
  let firstLayer = u32(clamp(floor(bottom), 0.0, f32(LAYERS - 1u)));
  let lastLayer = u32(clamp(floor(top), 0.0, f32(LAYERS - 1u)));
  let horizontalIndex = column + WIDTH * row;
  for (var layer = firstLayer; layer <= lastLayer; layer += 1u) {
    let voxelIndex = horizontalIndex + WIDTH * HEIGHT * layer;
    let base = voxelsOffset + ${WALKABLE_VOXEL_WORD_COUNT}u * voxelIndex;
    // Round the obstruction bottom downward and its top upward. Inverted bottom keys make
    // atomicMax select the lowest bottom; the extra one reserves zero for an empty voxel.
    let bottomKey = FRACTION_STEPS + 1u - u32(floor(getNavFraction(bottom - f32(layer))));
    let heightKey = u32(ceil(getNavFraction(top - f32(layer))));
    // Material continuing through a layer wins the top test and supplies no floor normal.
    // The same tie rule selects the steeper cosine when quantized top heights agree.
    let passesThrough = topMeters >= f32(layer + 1u) * layerHeight;
    let cosineKey = select(u32(floor(getNavFraction(cosine))), 0u, passesThrough);
    let topKey = (heightKey << 16u) | (FRACTION_STEPS - cosineKey);
    atomicMax(&voxels[base], bottomKey);
    atomicMax(&voxels[base + 1u], topKey);
    if (!passesThrough) {
      // Positive float32 words have the same order as their heights. Reserve +0 for
      // either signed zero, and keep full precision for step heights.
      atomicMax(&voxels[base + 2u], select(0u, bitcast<u32>(topMeters), topMeters > 0.0));
    }
  }
}
`;

export const WALKABLE_SCATTER_BODY_WGSL = /* wgsl */ `
  let base = preparedOffset + SHAPE_WORDS * index;
  let shapeState = prepared[base + SHAPE_STATE];
  invalidFlags[invalidFlagsOffset + index] = u32(shapeState == SHAPE_INVALID);
  unresolvedFlags[unresolvedFlagsOffset + index] = u32(shapeState == SHAPE_UNRESOLVED);
  reachFlags[reachFlagsOffset + index] = 0u;
  if (shapeState != SHAPE_READY || latticeReady[latticeReadyOffset] == 0u) { return; }
  let shape = readNavEllipsoid(base);
  let origin = vec2f(lattice[latticeOffset + GRID_ORIGIN_X], lattice[latticeOffset + GRID_ORIGIN_Y]);
  let spacing = vec2f(lattice[latticeOffset + GRID_COLUMN_SIZE], lattice[latticeOffset + GRID_ROW_SIZE]);
  let pixelOffset = lattice[latticeOffset + GRID_PIXEL_OFFSET];
  let inverseAxes = transpose(shape.axes);
  let halfWidth = length(inverseAxes[0] * shape.radii);
  let halfDepth = length(inverseAxes[1] * shape.radii);
  let halfHeight = length(inverseAxes[2] * shape.radii);

  let gridBottom = lattice[latticeOffset + GRID_MINIMUM_ELEVATION];
  let gridHeight = lattice[latticeOffset + GRID_LAYER_HEIGHT] * f32(LAYERS);
  let heightAboveBottom = shape.center.z - gridBottom;
  let heightRemainder = getAdditionRoundingError(shape.center.z, -gridBottom, heightAboveBottom);
  if ((heightAboveBottom + halfHeight) + heightRemainder < 0.0 ||
      (heightAboveBottom - halfHeight) + heightRemainder >= gridHeight) { return; }

  let relativeCenter = shape.center.xy - origin;
  // Keep the low word of (center - origin). A sampled world coordinate may cancel
  // the high word while leaving a residual comparable to a small ellipsoid's radius.
  let centerRemainder = vec2f(
    getAdditionRoundingError(shape.center.x, -origin.x, relativeCenter.x),
    getAdditionRoundingError(shape.center.y, -origin.y, relativeCenter.y));
  let pixelCenter = relativeCenter / spacing - vec2f(pixelOffset);
  // Form the footprint endpoints in meters so the subtraction can retain a small
  // difference between a distant center and a wide ellipsoid's extent. Pad outward
  // for rounding in the projected radii and near integer pixel centers.
  let spacingMagnitude = abs(spacing);
  let axisSigns = sign(spacing);
  let signedCenter = relativeCenter * axisSigns;
  let signedRemainder = centerRemainder * axisSigns;
  let extents = vec2f(halfWidth, halfDepth);
  let padding = max(spacingMagnitude * 0.002, extents * 0.000000954);
  let lowerMeters = (signedCenter - extents) + signedRemainder - padding;
  let upperMeters = (signedCenter + extents) + signedRemainder + padding;
  let lowerBound = max(ceil(lowerMeters / spacingMagnitude - vec2f(pixelOffset)), vec2f(0.0));
  let upperBound = min(floor(upperMeters / spacingMagnitude - vec2f(pixelOffset)),
    vec2f(f32(WIDTH - 1u), f32(HEIGHT - 1u)));
  if (any(lowerBound > upperBound)) { return; }
  let nearestPixel = vec2i(floor(pixelCenter + vec2f(0.5)));
  let lower = max(vec2i(lowerBound), nearestPixel - vec2i(i32(MAXIMUM_REACH)));
  let upper = min(vec2i(upperBound), nearestPixel + vec2i(i32(MAXIMUM_REACH)));
  if (any(lower > vec2i(lowerBound)) || any(upper < vec2i(upperBound))) {
    reachFlags[reachFlagsOffset + index] = 1u;
  }
  for (var row = lower.y; row <= upper.y; row += 1) {
    for (var column = lower.x; column <= upper.x; column += 1) {
      let pixel = vec2f(f32(column), f32(row)) + vec2f(pixelOffset);
      let displacement = fma(pixel, spacing, -relativeCenter) - centerRemainder;
      scatterNavColumn(shape, u32(column), u32(row), displacement, heightAboveBottom, heightRemainder);
    }
  }
`;

export const WALKABLE_FLOOR_WGSL = /* wgsl */ `
${WALKABLE_FRAME_LAYOUT_WGSL}
${WALKABLE_GRID_WGSL}
${WALKABLE_RASTER_SHAPE_WGSL}
${LAYER_ENCODING_WGSL}
`;

export const WALKABLE_FLOOR_BODY_WGSL = /* wgsl */ `
  // Scratch rows contain meters above the base and cosine; zero cosine is no floor.
  let result = floorsOffset + 2u * index;
  floors[result] = 0.0;
  floors[result + 1u] = 0.0;
  if (ready[readyOffset] == 0u) { return; }
  let minimumElevation = lattice[latticeOffset + GRID_MINIMUM_ELEVATION];
  let layerHeight = lattice[latticeOffset + GRID_LAYER_HEIGHT];
  let minimumFloor = frame[frameOffset + FRAME_MINIMUM_FLOOR];
  let maximumFloor = frame[frameOffset + FRAME_MAXIMUM_FLOOR];
  let minimumCosine = frame[frameOffset + FRAME_MINIMUM_COSINE];
  let headroom = frame[frameOffset + FRAME_MINIMUM_HEADROOM];
  var nearestObstruction = f32(LAYERS);
  // Descend once. Each candidate sees the bottom of the nearest occupied layer above
  // it. A lower qualifying candidate replaces any higher one already written.
  for (var layer = LAYERS; layer > 0u; layer -= 1u) {
    let layerIndex = layer - 1u;
    let voxel = voxelsOffset + ${WALKABLE_VOXEL_WORD_COUNT}u * (index + layerIndex * WIDTH * HEIGHT);
    let bottomKey = voxels[voxel];
    if (bottomKey == 0u) { continue; }
    let topKey = voxels[voxel + 1u];
    let headroomTop = f32(layerIndex) + f32(topKey >> 16u) / f32(FRACTION_STEPS);
    let cosine = f32(FRACTION_STEPS - (topKey & FRACTION_STEPS)) / f32(FRACTION_STEPS);
    let height = bitcast<f32>(voxels[voxel + 2u]);
    let elevation = height + minimumElevation;
    if (cosine >= minimumCosine && (nearestObstruction - headroomTop) * layerHeight >= headroom &&
        elevation >= minimumFloor && elevation <= maximumFloor) {
      floors[result] = height;
      floors[result + 1u] = cosine;
    }
    nearestObstruction = f32(layerIndex) + f32(FRACTION_STEPS + 1u - bottomKey) / f32(FRACTION_STEPS);
  }
`;

export const WALKABLE_COST_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${WALKABLE_FRAME_LAYOUT_WGSL}
${WALKABLE_GRID_WGSL}
override WIDTH: u32;
override HEIGHT: u32;
fn isNavCliff(neighbor: u32, height: f32, maximumStep: f32) -> bool {
  let base = floorsOffset + 2u * neighbor;
  if (floors[base + 1u] <= 0.0) { return false; }
  let lower = min(floors[base], height);
  let higher = max(floors[base], height);
  let difference = higher - lower;
  return difference > maximumStep ||
    (difference == maximumStep && getAdditionRoundingError(higher, -lower, difference) > 0.0);
}
`;

export const WALKABLE_COST_BODY_WGSL = /* wgsl */ `
  let base = floorsOffset + 2u * index;
  let height = floors[base];
  let cosine = floors[base + 1u];
  let column = index % WIDTH;
  let row = index / WIDTH;
  let maximumStep = frame[frameOffset + FRAME_MAXIMUM_STEP];
  var walkable = cosine > 0.0;
  if (walkable && column > 0u) {
    walkable = !isNavCliff(index - 1u, height, maximumStep);
  }
  if (walkable && column + 1u < WIDTH) {
    walkable = !isNavCliff(index + 1u, height, maximumStep);
  }
  if (walkable && row > 0u) {
    walkable = !isNavCliff(index - WIDTH, height, maximumStep);
  }
  if (walkable && row + 1u < HEIGHT) {
    walkable = !isNavCliff(index + WIDTH, height, maximumStep);
  }
  validity[validityOffset + index] = u32(walkable);
  if (walkable) {
    elevation[elevationOffset + index] =
      bitcast<u32>(height + lattice[latticeOffset + GRID_MINIMUM_ELEVATION]);
    slowness[slownessOffset + index] = bitcast<u32>(frame[frameOffset + FRAME_FLAT_SLOWNESS] / cosine);
  } else {
    // Write quiet NaN through u32 bindings to preserve the missing value on every adapter.
    elevation[elevationOffset + index] = 0x7fc00000u;
    slowness[slownessOffset + index] = 0x7fc00000u;
  }
`;

/**
 * At each tested point on the capsule axis, project to the solid ellipsoid in its principal
 * frame. Any feasible ellipsoid point provides an upper bound; an enclosing support plane
 * gives a lower bound for the whole segment. A sign from the approximate point projection
 * only steers the search. It is never used as evidence to certify a miss.
 */
export const WALKABLE_CAPSULE_WGSL = /* wgsl */ `
${WALKABLE_SHAPE_READER_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
const CONTACT_ROUNDING_PAD: f32 = 0.00001;
const CONTACT_TOLERANCE: f32 = 4.0 * CONTACT_ROUNDING_PAD;

fn getNavCapsuleContact(shape: NavEllipsoid, position: vec3f, radius: f32, halfLength: f32) -> u32 {
  let largestRadius = getNavMaximumRadius(shape.radii);
  let scale = max(largestRadius, radius);
  let delta = position - shape.center;
  // Restore the part lost in the center subtraction when a long capsule endpoint nearly
  // cancels it. Near cancellation the subsequent sum or difference is exact.
  let axialRemainder = getAdditionRoundingError(position.z, -shape.center.z, delta.z);
  let originalLower = (delta.z - halfLength) + axialRemainder;
  let originalUpper = (delta.z + halfLength) + axialRemainder;
  let broadReach = largestRadius + radius + 5.0 * CONTACT_ROUNDING_PAD * scale;
  if (any(abs(delta.xy) > vec2f(broadReach)) ||
      originalLower > broadReach || originalUpper < -broadReach) { return 0u; }

  let inverseAxes = transpose(shape.axes);
  let relativeRadii = shape.radii / scale;
  let squareRadii = relativeRadii * relativeRadii;
  let horizontal = delta.xy / scale;
  // Any nearest axis point is a clamp of an ellipsoid point's Z to the original segment.
  // Restrict the search to those Z intervals, with padding for float32 axis rotation.
  let axialReach = largestRadius + CONTACT_ROUNDING_PAD * scale;
  let segmentLower = clamp(-axialReach, originalLower, originalUpper) / scale;
  let segmentUpper = clamp(axialReach, originalLower, originalUpper) / scale;
  let contactLimit = radius / scale + CONTACT_TOLERANCE;
  var lower = segmentLower;
  var upper = segmentUpper;
  for (var round = 0u; round < 22u; round += 1u) {
    let height = 0.5 * (lower + upper);
    let axisPoint = vec3f(horizontal, height);
    let pointInAxes = inverseAxes * axisPoint;
    let unitPoint = pointInAxes / relativeRadii;
    if (dot(unitPoint, unitPoint) <= 1.0) { return 1u; }

    // The stationary projection has u_i = r_i p_i / (r_i^2 + lambda) in unit-sphere
    // coordinates. Its length decreases with lambda. The norm of the numerator is
    // an upper bound because replacing all denominators by lambda increases the norm.
    let numerator = relativeRadii * pointInAxes;
    var lambdaLower = 0.0;
    var lambdaUpper = length(numerator);
    for (var refinement = 0u; refinement < 28u; refinement += 1u) {
      let lambda = 0.5 * (lambdaLower + lambdaUpper);
      let unitCandidate = numerator / (squareRadii + vec3f(lambda));
      if (dot(unitCandidate, unitCandidate) > 1.0) {
        lambdaLower = lambda;
      } else {
        lambdaUpper = lambda;
      }
    }
    let projected = numerator / (squareRadii + vec3f(lambdaUpper));
    let ellipsoidPoint = shape.axes * (relativeRadii * normalize(projected));
    let nearestAxisPoint = vec3f(horizontal, clamp(ellipsoidPoint.z, segmentLower, segmentUpper));
    if (length(nearestAxisPoint - ellipsoidPoint) + CONTACT_ROUNDING_PAD <= contactLimit) {
      return 1u;
    }
    let difference = axisPoint - ellipsoidPoint;
    let separation = length(difference);
    if (separation > 0.0) {
      let normal = difference / separation;
      let support = length(relativeRadii * (inverseAxes * normal));
      let endpoint = select(segmentUpper, segmentLower, normal.z >= 0.0);
      let lowerBound = dot(normal, vec3f(horizontal, endpoint)) - support;
      if (lowerBound - CONTACT_ROUNDING_PAD > contactLimit) { return 0u; }
    }
    if (difference.z > 0.0) {
      upper = height;
    } else {
      lower = height;
    }
    if (upper - lower <= 0.0000005) { break; }
  }
  return 2u;
}
`;
