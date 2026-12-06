// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_BACKGROUND_LABEL} from '../../analysis-core/contracts/camera-geometry';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  GET_NAN_WGSL,
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_OBJECT_BOX_AXES_WGSL,
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS,
  OBJECT_BOX_YAW_MAXIMUM,
  OBJECT_BOX_YAW_MINIMUM
} from './object-box-record';
import {
  GPU_OBJECT_BOXES_3D_MAXIMUM_CHAIN_VERTICES,
  GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS,
  OBJECT_BOXES_3D_MAXIMUM_COMPONENT,
  OBJECT_BOXES_3D_MINIMUM_EXTENT,
  OBJECT_BOXES_3D_MINIMUM_NORMAL_COMPONENT
} from './object-boxes-3d-parameters';

// Labeled count, valid count, retained anchor rank/pixel, border flag, retained count, anchor mask.
export const OBJECT_DIAGNOSTIC_WORDS = 6;
export const FRAME_WORDS = 16;
export const TRIM_WORDS = 6;
export const CHAIN_CAPACITY = GPU_OBJECT_BOXES_3D_MAXIMUM_CHAIN_VERTICES;
export const HULL_TILE_PIXELS = CHAIN_CAPACITY;
// Chain lengths, retained count, projected height endpoints and their source pixels.
const HULL_TILE_HEADER_WORDS = 7;
export const HULL_TILE_WORDS = HULL_TILE_HEADER_WORDS + 2 * CHAIN_CAPACITY;
export const RECTANGLE_SLOTS = 2 * (CHAIN_CAPACITY - 1);
export const RECTANGLE_WORDS = 7;

const NORMAL_STRIPE_COUNT = 256;
const NORMAL_SCALE = 1023;
export const NORMAL_SUM_WORDS = 3 * NORMAL_STRIPE_COUNT;

export function getObjectMetadataBody(useObjectIds: boolean, useClasses: boolean): string {
  return /* wgsl */ `
var valid = true;
${
  useObjectIds
    ? /* wgsl */ `
var previous = 0u;
for (var slot = 0u; slot < OBJECT_COUNT; slot++) {
  let objectId = objectIds[objectIdsOffset + slot];
  if (objectId == ${GPU_BACKGROUND_LABEL}u || (slot > 0u && objectId <= previous)) {
    valid = false;
  }
  previous = objectId;
}
`
    : ''
}
objectMetadata[objectMetadataOffset] = select(0u, 1u, valid);
for (var slot = 0u; slot < OBJECT_COUNT; slot++) {
  let row = objectMetadataOffset + 1u + 2u * slot;
  objectMetadata[row] = ${
    useObjectIds
      ? `select(${GPU_BACKGROUND_LABEL}u, objectIds[objectIdsOffset + slot], valid)`
      : 'slot'
  };
  objectMetadata[row + 1u] = ${useClasses ? 'classIds[classIdsOffset + slot]' : `${GPU_BACKGROUND_LABEL}u`};
}
`;
}

export const MAP_LABEL_IDS_DECLARATIONS = getBinarySearchWGSL('objectIds');
export const MAP_LABEL_IDS_BODY = /* wgsl */ `
let label = inputLabels[inputLabelsOffset + index];
var slot = ${GPU_BACKGROUND_LABEL}u;
if (objectMetadata[objectMetadataOffset] != 0u && label != ${GPU_BACKGROUND_LABEL}u) {
  let candidate = lowerBoundObjectIds(0u, OBJECT_COUNT, label);
  if (candidate < OBJECT_COUNT && objectIds[objectIdsOffset + candidate] == label) {
    slot = candidate;
  }
}
labels[labelsOffset + index] = slot;
`;

const FINITE_COMPONENTS_WGSL = /* wgsl */ `
const MAXIMUM_COMPONENT: f32 = ${OBJECT_BOXES_3D_MAXIMUM_COMPONENT}.0;
const MINIMUM_NORMAL_COMPONENT: f32 = ${OBJECT_BOXES_3D_MINIMUM_NORMAL_COMPONENT};
${IS_FINITE_VALUE_WGSL}

fn withinComponentLimit(vector: vec3f) -> bool {
  return isFiniteValue(vector.x) && isFiniteValue(vector.y) && isFiniteValue(vector.z) &&
    all(abs(vector) <= vec3f(MAXIMUM_COMPONENT));
}

fn maximumMagnitude(vector: vec3f) -> f32 {
  let magnitude = abs(vector);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn unitDirection(vector: vec3f) -> vec3f {
  return normalize(vector / maximumMagnitude(vector));
}
`;

const CAMERA_POINTS_WGSL = /* wgsl */ `
fn readPoint(pixel: u32) -> vec3f {
  let base = pointMapOffset + 3u * pixel;
  return vec3f(pointMap[base], pointMap[base + 1u], pointMap[base + 2u]);
}
`;

export const CLASSIFY_DECLARATIONS = /* wgsl */ `
${FINITE_COMPONENTS_WGSL}
${CAMERA_POINTS_WGSL}
fn usablePoint(pixel: u32, position: vec3f) -> bool {
  return validity[validityOffset + pixel] != 0u && withinComponentLimit(position);
}
`;

export function getClassifyBody(useNormals: boolean): string {
  return /* wgsl */ `
let object = labels[labelsOffset + index];
let position = readPoint(index);
let usable = usablePoint(index, position);
if (object < OBJECT_COUNT) {
  let base = diagnosticsOffset + object * ${OBJECT_DIAGNOSTIC_WORDS}u;
  atomicAdd(&diagnostics[base], 1u);
  if (usable) {
    atomicAdd(&diagnostics[base + 1u], 1u);
  }
  let column = index % IMAGE_WIDTH;
  if (column == 0u || column + 1u == IMAGE_WIDTH || index < IMAGE_WIDTH ||
      index >= PIXEL_COUNT - IMAGE_WIDTH) {
    atomicOr(&diagnostics[base + 3u], 1u);
  }
}
${
  useNormals
    ? /* wgsl */ `
if (usable) {
  let base = normalsOffset + 3u * index;
  let normal = vec3f(normals[base], normals[base + 1u], normals[base + 2u]);
  let upBase = parametersOffset;
  let reference = vec3f(parameters[upBase], parameters[upBase + 1u], parameters[upBase + 2u]);
  if (withinComponentLimit(normal) && maximumMagnitude(normal) >= MINIMUM_NORMAL_COMPONENT &&
      withinComponentLimit(reference) && maximumMagnitude(reference) >= MINIMUM_NORMAL_COMPONENT) {
    let direction = unitDirection(normal);
    let oriented = select(direction, -direction, dot(direction, unitDirection(reference)) < 0.0);
    let quantized = vec3i(round(clamp(oriented, vec3f(-1.0), vec3f(1.0)) * ${NORMAL_SCALE}.0));
    let stripe = normalSumsOffset + (index % ${NORMAL_STRIPE_COUNT}u) * 3u;
    atomicAdd(&normalSums[stripe], quantized.x);
    atomicAdd(&normalSums[stripe + 1u], quantized.y);
    atomicAdd(&normalSums[stripe + 2u], quantized.z);
  }
}
`
    : ''
}
`;
}

export const FRAME_DECLARATIONS = `${FINITE_COMPONENTS_WGSL}${GPU_OBJECT_BOX_AXES_WGSL}`;

export function getFrameBody(upSource: 'vector' | 'plane' | 'normals'): string {
  return /* wgsl */ `
let base = parametersOffset;
let rawReference = vec3f(parameters[base], parameters[base + 1u], parameters[base + 2u]);
let lower = parameters[base + 3u];
let upper = parameters[base + 4u];
let invalidThreshold = parameters[base + 5u];
let minimumPoints = parameters[base + 6u];
let minimumExtent = parameters[base + 7u];
let referenceUsable = withinComponentLimit(rawReference) &&
  maximumMagnitude(rawReference) >= MINIMUM_NORMAL_COMPONENT;
let thresholdUsable = isFiniteValue(invalidThreshold) && invalidThreshold >= 0.0 &&
  invalidThreshold <= 1.0;
let settingsUsable = referenceUsable &&
  isFiniteValue(lower) && isFiniteValue(upper) && lower >= 0.0 && upper <= 1.0 && lower < upper &&
  thresholdUsable &&
  isFiniteValue(minimumPoints) && minimumPoints >= 3.0 &&
  minimumPoints <= ${GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS}.0 && floor(minimumPoints) == minimumPoints &&
  isFiniteValue(minimumExtent) && minimumExtent >= ${OBJECT_BOXES_3D_MINIMUM_EXTENT} &&
  minimumExtent <= MAXIMUM_COMPONENT;
var reference = vec3f(0.0, -1.0, 0.0);
if (referenceUsable) { reference = unitDirection(rawReference); }
var up = reference;
var upAvailable = referenceUsable;
${
  upSource === 'plane'
    ? /* wgsl */ `
let coefficients = planeCoefficientsOffset;
let normal = vec3f(planeCoefficients[coefficients], planeCoefficients[coefficients + 1u],
  planeCoefficients[coefficients + 2u]);
upAvailable = planeValidity[planeValidityOffset] != 0u && withinComponentLimit(normal) &&
  maximumMagnitude(normal) >= MINIMUM_NORMAL_COMPONENT;
if (upAvailable) {
  // An exactly perpendicular reference leaves the supplied plane's sign unchanged.
  up = unitDirection(normal);
  up = select(up, -up, dot(up, reference) < 0.0);
}
`
    : upSource === 'normals'
      ? /* wgsl */ `
var sum = vec3i(0);
for (var stripe = 0u; stripe < ${NORMAL_STRIPE_COUNT}u; stripe++) {
  let word = normalSumsOffset + stripe * 3u;
  sum += vec3i(normalSums[word], normalSums[word + 1u], normalSums[word + 2u]);
}
upAvailable = any(sum != vec3i(0));
if (upAvailable) { up = unitDirection(vec3f(sum)); }
`
      : ''
}
let axes = getObjectBoxAxes(up, 0.0);
let heading = axes[0];
let across = axes[2];
frame[frameOffset] = up.x;
frame[frameOffset + 1u] = up.y;
frame[frameOffset + 2u] = up.z;
frame[frameOffset + 3u] = heading.x;
frame[frameOffset + 4u] = heading.y;
frame[frameOffset + 5u] = heading.z;
frame[frameOffset + 6u] = across.x;
frame[frameOffset + 7u] = across.y;
frame[frameOffset + 8u] = across.z;
frame[frameOffset + 9u] = select(0.0, 1.0, settingsUsable);
frame[frameOffset + 10u] = select(0.0, 1.0, upAvailable);
frame[frameOffset + 11u] = select(0.0, lower, settingsUsable);
frame[frameOffset + 12u] = select(1.0, upper, settingsUsable);
frame[frameOffset + 13u] = select(0.25, invalidThreshold, thresholdUsable);
frame[frameOffset + 14u] = select(4.0, minimumPoints, settingsUsable);
frame[frameOffset + 15u] = select(1e-5, minimumExtent, settingsUsable);
`;
}

const READ_FRAME_WGSL = /* wgsl */ `
fn readFrameVector(word: u32) -> vec3f {
  let base = frameOffset + word;
  return vec3f(frame[base], frame[base + 1u], frame[base + 2u]);
}
fn projectPoint(position: vec3f) -> vec3f {
  return vec3f(dot(position, readFrameVector(3u)), dot(position, readFrameVector(6u)),
    dot(position, readFrameVector(0u)));
}
`;

const READ_PROJECTION_WGSL = /* wgsl */ `
fn readProjection(pixel: u32) -> vec3f {
  let base = projectedOffset + 3u * pixel;
  return vec3f(projected[base], projected[base + 1u], projected[base + 2u]);
}
`;

export const PROJECT_DECLARATIONS = `${CLASSIFY_DECLARATIONS}${READ_FRAME_WGSL}`;
export const PROJECT_BODY = /* wgsl */ `
let object = labels[labelsOffset + index];
let position = readPoint(index);
var projection = vec3f(0.0);
var member = OBJECT_COUNT;
if (object < OBJECT_COUNT && usablePoint(index, position)) {
  member = object;
  projection = projectPoint(position);
}
memberships[membershipsOffset + index] = member;
let destination = projectedOffset + index * 3u;
projected[destination] = projection.x;
projected[destination + 1u] = projection.y;
projected[destination + 2u] = projection.z;
`;

const ORDERED_KEYS_WGSL = /* wgsl */ `
${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
fn writeHorizontalKeys(pixel: u32, projection: vec2f) {
  firstKeys[firstKeysOffset + pixel] = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(projection.x));
  secondKeys[secondKeysOffset + pixel] = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(projection.y));
}
`;
export const KEY_DECLARATIONS = `${READ_PROJECTION_WGSL}${ORDERED_KEYS_WGSL}`;
export const KEY_BODY = /* wgsl */ `
let projection = readProjection(index);
writeHorizontalKeys(index, projection.xy);
heightKeys[heightKeysOffset + index] = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(projection.z));
identity[identityOffset + index] = index;
`;

const PACKED_FRACTION_PRODUCT_WGSL = /* wgsl */ `
${UINT64_WGSL}
// The packed fraction is in [0,1] and count <= 2^21. Its significand times
// count fits in 45 bits. Return (floor, ceil) without rounding to binary32.
fn exactFractionRanks(fraction: f32, count: u32) -> vec2u {
  let bits = bitcast<u32>(fraction);
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = 150u - max(exponent, 1u);
  let product = multiplyUint32Wide(significand, count);
  let integral = shiftRightUint64(product, shift);
  let remainder = any(shiftLeftUint64(integral, shift) != product);
  return vec2u(integral.y, integral.y + select(0u, 1u, remainder));
}
`;

export const TRIM_BODY = /* wgsl */ `
let count = counts[countsOffset + index];
let first = starts[startsOffset + index];
let extentBase = trimBoundsOffset + index * ${TRIM_WORDS}u;
if (count == 0u) {
  for (var word = 0u; word < ${TRIM_WORDS}u; word++) { trimBounds[extentBase + word] = 0.0; }
  return;
}
// Outward-rounded order statistic indices preserve small supports and all quantile ties.
let lower = first + exactFractionRanks(frame[frameOffset + 11u], count - 1u).x;
let upper = first + exactFractionRanks(frame[frameOffset + 12u], count - 1u).y;
trimBounds[extentBase] = readProjection(firstOrder[firstOrderOffset + lower]).x;
trimBounds[extentBase + 1u] = readProjection(firstOrder[firstOrderOffset + upper]).x;
trimBounds[extentBase + 2u] = readProjection(secondOrder[secondOrderOffset + lower]).y;
trimBounds[extentBase + 3u] = readProjection(secondOrder[secondOrderOffset + upper]).y;
trimBounds[extentBase + 4u] = readProjection(heightOrder[heightOrderOffset + lower]).z;
trimBounds[extentBase + 5u] = readProjection(heightOrder[heightOrderOffset + upper]).z;
`;
export const TRIM_DECLARATIONS = `${READ_PROJECTION_WGSL}${PACKED_FRACTION_PRODUCT_WGSL}`;

export const RETAIN_DECLARATIONS = READ_PROJECTION_WGSL;
export const RETAIN_BODY = /* wgsl */ `
let pixel = firstOrder[firstOrderOffset + index];
let object = memberships[membershipsOffset + pixel];
var member = OBJECT_COUNT;
if (object < OBJECT_COUNT) {
  let position = readProjection(pixel);
  let base = trimBoundsOffset + object * ${TRIM_WORDS}u;
  if (position.x >= trimBounds[base] && position.x <= trimBounds[base + 1u] &&
      position.y >= trimBounds[base + 2u] && position.y <= trimBounds[base + 3u] &&
      position.z >= trimBounds[base + 4u] && position.z <= trimBounds[base + 5u]) {
    member = object;
    let diagnosticBase = diagnosticsOffset + object * ${OBJECT_DIAGNOSTIC_WORDS}u;
    atomicMin(&diagnostics[diagnosticBase + 2u], index);
    atomicAdd(&diagnostics[diagnosticBase + 4u], 1u);
  }
}
retainedLabels[retainedLabelsOffset + pixel] = member;
`;

export const RESOLVE_RETAINED_BODY = /* wgsl */ `
let diagnosticBase = diagnosticsOffset + index * ${OBJECT_DIAGNOSTIC_WORDS}u;
let rank = diagnostics[diagnosticBase + 2u];
if (rank != 0xffffffffu) {
  diagnostics[diagnosticBase + 2u] = firstOrder[firstOrderOffset + rank];
}
counts[countsOffset + index] = diagnostics[diagnosticBase + 4u];
`;

const CARDINAL_FIT_AXIS_WGSL = /* wgsl */ `
fn isCardinalFitAxis(axis: vec3f) -> bool {
  let nonzero = u32(axis.x != 0.0) + u32(axis.y != 0.0) + u32(axis.z != 0.0);
  return nonzero == 1u && max(abs(axis.x), max(abs(axis.y), abs(axis.z))) == 1.0;
}
`;

export const CHECK_FIT_ORIGIN_DECLARATIONS = `${CAMERA_POINTS_WGSL}${READ_FRAME_WGSL}${CARDINAL_FIT_AXIS_WGSL}${ADDITION_ROUNDING_ERROR_WGSL}`;
export const CHECK_FIT_ORIGIN_BODY = /* wgsl */ `
let object = retainedLabels[retainedLabelsOffset + index];
if (object >= OBJECT_COUNT) { return; }
// Recover detail only in the planar projection of a signed axis permutation.
// Keep the original height anchor so midpoint rounding stays in the same frame.
// In a tilted basis, a zero anchor can drown out a different component's variation.
let up = readFrameVector(0u);
if (!isCardinalFitAxis(up)) { return; }
let base = diagnosticsOffset + object * ${OBJECT_DIAGNOSTIC_WORDS}u;
let anchor = readPoint(atomicLoad(&diagnostics[base + 2u]));
let point = readPoint(index);
let delta = point - anchor;
var mask = 0u;
for (var axis = 0u; axis < 3u; axis++) {
  if (up[axis] != 0.0) { continue; }
  let lost = getAdditionRoundingError(point[axis], -anchor[axis], delta[axis]);
  // Retain the relative origin for errors less than 1/256 of the usable extent.
  if (abs(lost) >= frame[frameOffset + 15u] * 0x1p-8f) { mask |= 1u << axis; }
}
if (mask != 0u) { atomicOr(&diagnostics[base + 5u], mask); }
`;

const FIT_ORIGIN_WGSL = /* wgsl */ `
fn getFitOrigin(base: u32) -> vec3f {
  let mask = diagnostics[base + 5u];
  let keep = (vec3u(mask) & vec3u(1u, 2u, 4u)) == vec3u(0u);
  return select(vec3f(0.0), readPoint(diagnostics[base + 2u]), keep);
}
`;

export const FIT_PROJECTION_DECLARATIONS = `${CAMERA_POINTS_WGSL}${READ_FRAME_WGSL}${FIT_ORIGIN_WGSL}${ORDERED_KEYS_WGSL}`;
export const FIT_PROJECTION_BODY = /* wgsl */ `
let object = retainedLabels[retainedLabelsOffset + index];
var projection = vec3f(0.0);
if (object < OBJECT_COUNT) {
  let origin = getFitOrigin(diagnosticsOffset + object * ${OBJECT_DIAGNOSTIC_WORDS}u);
  projection = projectPoint(readPoint(index) - origin);
}
let destination = projectedOffset + 3u * index;
projected[destination] = projection.x;
projected[destination + 1u] = projection.y;
projected[destination + 2u] = projection.z;
writeHorizontalKeys(index, projection.xy);
`;

export const TILE_LAYOUT_BODY = /* wgsl */ `
let first = starts[startsOffset + index];
tileStarts[tileStartsOffset + index] = first / ${HULL_TILE_PIXELS}u + index;
`;

const TILE_OWNERSHIP_WGSL = /* wgsl */ `
${getBinarySearchWGSL('tileStarts')}
const TILE_PIXELS: u32 = ${HULL_TILE_PIXELS}u;
const TILE_WORDS: u32 = ${HULL_TILE_WORDS}u;
const CHAIN_CAPACITY: u32 = ${CHAIN_CAPACITY}u;
const NO_CHAIN: u32 = 0xffffffffu;
const UNCERTIFIED_CHAIN: u32 = 0xfffffffeu;
fn tileBase(slot: u32) -> u32 { return hullTilesOffset + slot * TILE_WORDS; }
fn chainBase(base: u32, side: u32) -> u32 { return base + ${HULL_TILE_HEADER_WORDS}u + side * CHAIN_CAPACITY; }
fn slotsForPoints(count: u32) -> u32 { return (count + TILE_PIXELS - 1u) / TILE_PIXELS; }
`;
const TILE_OWNER_BODY = /* wgsl */ `
// The first tile start is zero and every subsequent start is strictly greater.
let object = upperBoundTileStarts(0u, OBJECT_COUNT, index) - 1u;
let slot = index - tileStarts[tileStartsOffset + object];
let count = counts[countsOffset + object];
let slotCount = slotsForPoints(count);
if (slot >= slotCount) { return; }
let base = tileBase(index);
`;

// A tile appends at most 128 rows. A merge appends at most 256 vertices per chain.
// The private stack may grow to that bound even when the surviving chain is short.
const HULL_STACK_WGSL = /* wgsl */ `
alias HullStack = array<u32, ${2 * CHAIN_CAPACITY}>;
fn appendHullPoint(stack: ptr<function, HullStack>, count: u32, pixel: u32) -> u32 {
  let next = readProjection(pixel).xy;
  if (count != 0u && all(readProjection((*stack)[count - 1u]).xy == next)) { return count; }
  var length = count;
  for (var pop = 0u; pop < ${2 * CHAIN_CAPACITY}u; pop++) {
    if (length < 2u) { break; }
    let first = readProjection((*stack)[length - 2u]).xy;
    let second = readProjection((*stack)[length - 1u]).xy;
    let turn = orientSign(first, second, next);
    if (turn == 2) { return UNCERTIFIED_CHAIN; }
    if (turn > 0) { break; }
    length -= 1u;
  }
  (*stack)[length] = pixel;
  return length + 1u;
}

fn writeHullChain(base: u32, side: u32, stack: ptr<function, HullStack>, count: u32) {
  hullTiles[base + side] = select(count, NO_CHAIN, count > CHAIN_CAPACITY && count != UNCERTIFIED_CHAIN);
  if (count > CHAIN_CAPACITY) { return; }
  for (var vertex = 0u; vertex < CHAIN_CAPACITY; vertex++) {
    if (vertex >= count) { break; }
    hullTiles[chainBase(base, side) + vertex] = (*stack)[vertex];
  }
}
`;

export const TILE_HULL_DECLARATIONS = /* wgsl */ `
${READ_PROJECTION_WGSL}
${TILE_OWNERSHIP_WGSL}
${EXACT_ORIENTATION_WGSL}
${HULL_STACK_WGSL}
`;

export const TILE_HULL_BODY = /* wgsl */ `
${TILE_OWNER_BODY}
let first = starts[startsOffset + object] + slot * TILE_PIXELS;
let tileCount = min(TILE_PIXELS, count - slot * TILE_PIXELS);
var retainedCount = 0u;
var lowHeight = 0.0;
var highHeight = 0.0;
var lowPixel = 0u;
var highPixel = 0u;
var stack: HullStack;
for (var side = 0u; side < 2u; side++) {
  var chainLength = 0u;
  for (var rank = 0u; rank < TILE_PIXELS; rank++) {
    if (rank >= tileCount) { break; }
    let offset = select(rank, tileCount - rank - 1u, side == 1u);
    let pixel = firstOrder[firstOrderOffset + first + offset];
    let projection = readProjection(pixel);
    if (chainLength != UNCERTIFIED_CHAIN) {
      chainLength = appendHullPoint(&stack, chainLength, pixel);
    }
    if (side == 0u) {
      if (retainedCount == 0u || projection.z < lowHeight) { lowPixel = pixel; }
      if (retainedCount == 0u || projection.z > highHeight) { highPixel = pixel; }
      lowHeight = select(min(lowHeight, projection.z), projection.z, retainedCount == 0u);
      highHeight = select(max(highHeight, projection.z), projection.z, retainedCount == 0u);
      retainedCount += 1u;
    }
  }
  writeHullChain(base, side, &stack, chainLength);
}
hullTiles[base + 2u] = retainedCount;
hullTiles[base + 3u] = bitcast<u32>(lowHeight);
hullTiles[base + 4u] = bitcast<u32>(highHeight);
hullTiles[base + 5u] = lowPixel;
hullTiles[base + 6u] = highPixel;
`;

export const MERGE_HULL_DECLARATIONS = /* wgsl */ `
${READ_PROJECTION_WGSL}
${TILE_OWNERSHIP_WGSL}
${EXACT_ORIENTATION_WGSL}
${HULL_STACK_WGSL}
override TILE_SPAN: u32;
`;

export const MERGE_HULL_BODY = /* wgsl */ `
${TILE_OWNER_BODY}
if (slot % (2u * TILE_SPAN) != 0u || slot + TILE_SPAN >= slotCount) { return; }
let right = tileBase(index + TILE_SPAN);
let leftCount = hullTiles[base + 2u];
let rightCount = hullTiles[right + 2u];
if (rightCount == 0u) { return; }
let rightLow = bitcast<f32>(hullTiles[right + 3u]);
let rightHigh = bitcast<f32>(hullTiles[right + 4u]);
let leftLow = bitcast<f32>(hullTiles[base + 3u]);
let leftHigh = bitcast<f32>(hullTiles[base + 4u]);
hullTiles[base + 2u] = leftCount + rightCount;
hullTiles[base + 3u] = bitcast<u32>(select(min(leftLow, rightLow), rightLow, leftCount == 0u));
hullTiles[base + 4u] = bitcast<u32>(select(max(leftHigh, rightHigh), rightHigh, leftCount == 0u));
if (leftCount == 0u || rightLow < leftLow) { hullTiles[base + 5u] = hullTiles[right + 5u]; }
if (leftCount == 0u || rightHigh > leftHigh) { hullTiles[base + 6u] = hullTiles[right + 6u]; }
var stack: HullStack;
// A vertex off a child's lower (upper) chain cannot become exposed on that
// same chain of the union. The child runs are already ordered by projected X/Y.
for (var side = 0u; side < 2u; side++) {
  let leftLength = hullTiles[base + side];
  let rightLength = hullTiles[right + side];
  if (leftLength > CHAIN_CAPACITY || rightLength > CHAIN_CAPACITY) {
    let uncertified = leftLength == UNCERTIFIED_CHAIN || rightLength == UNCERTIFIED_CHAIN;
    hullTiles[base + side] = select(NO_CHAIN, UNCERTIFIED_CHAIN, uncertified);
    continue;
  }
  var chainLength = 0u;
  for (var child = 0u; child < 2u; child++) {
    let useRight = child != side;
    let childBase = chainBase(select(base, right, useRight), side);
    let childLength = select(leftLength, rightLength, useRight);
    for (var vertex = 0u; vertex < CHAIN_CAPACITY; vertex++) {
      if (vertex >= childLength || chainLength == UNCERTIFIED_CHAIN) { break; }
      chainLength = appendHullPoint(&stack, chainLength, hullTiles[childBase + vertex]);
    }
  }
  writeHullChain(base, side, &stack, chainLength);
}
`;

export const RECTANGLE_DECLARATIONS = /* wgsl */ `
${READ_PROJECTION_WGSL}
${TILE_OWNERSHIP_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
const EDGE_SLOTS: u32 = ${RECTANGLE_SLOTS}u;
const RECTANGLE_WORDS: u32 = ${RECTANGLE_WORDS}u;
fn readHullPoint(base: u32, side: u32, vertex: u32) -> vec2f {
  return readProjection(hullTiles[chainBase(base, side) + vertex]).xy;
}
fn getEdgeDeterminant(first: vec2f, second: vec2f, position: vec2f) -> f32 {
  if (all(position == first) || all(position == second)) { return 0.0; }
  let left = (first.x - position.x) * (second.y - position.y);
  let right = (first.y - position.y) * (second.x - position.x);
  let determinant = left - right;
  if (abs(determinant) > 3e-7 * (abs(left) + abs(right))) { return determinant; }
  return orientExactDeterminant(first, second, position);
}
`;

export const RECTANGLE_BODY = /* wgsl */ `
let object = index / EDGE_SLOTS;
let destination = rectanglesOffset + index * RECTANGLE_WORDS;
rectangles[destination] = -1.0;
if (counts[countsOffset + object] == 0u) { return; }
let base = tileBase(tileStarts[tileStartsOffset + object]);
let lowerCount = hullTiles[base];
let upperCount = hullTiles[base + 1u];
if (lowerCount > CHAIN_CAPACITY || upperCount > CHAIN_CAPACITY) { return; }
// A point or line has no planar area. Test vertex count without duplicating endpoints.
if (lowerCount + upperCount < 5u) { return; }
let candidate = index % EDGE_SLOTS;
let side = candidate / (CHAIN_CAPACITY - 1u);
let vertex = candidate % (CHAIN_CAPACITY - 1u);
if (vertex + 1u >= hullTiles[base + side]) { return; }
let origin = readHullPoint(base, side, vertex);
let endpoint = readHullPoint(base, side, vertex + 1u);
let difference = endpoint - origin;
let scale = max(abs(difference.x), abs(difference.y));
if (scale < 0x1p-120) {
  rectangles[destination] = -2.0;
  return;
}
let scaledEdge = difference / scale;
let scaledLength = length(scaledEdge);
var heading = scaledEdge / scaledLength;
let across = vec2f(-heading.y, heading.x);
var lower = vec2f(0.0);
var upper = vec2f(0.0);
for (var chainSide = 0u; chainSide < 2u; chainSide++) {
  let length = hullTiles[base + chainSide];
  for (var row = 0u; row < CHAIN_CAPACITY; row++) {
    if (row >= length) { break; }
    let position = readHullPoint(base, chainSide, row);
    let determinant = getEdgeDeterminant(origin, endpoint, position);
    if (!orientIsFinite(determinant)) {
      rectangles[destination] = -2.0;
      return;
    }
    let local = vec2f(dot(position - origin, heading), (determinant / scale) / scaledLength);
    lower = min(lower, local);
    upper = max(upper, local);
  }
}
let span = upper - lower;
let midpoint = origin + heading * (0.5 * (lower.x + upper.x)) +
  across * (0.5 * (lower.y + upper.y));
let equalSides = abs(span.x - span.y) <= max(span.x, span.y) * 8e-7;
let swapSides = select(span.y > span.x, abs(across.x) > abs(heading.x), equalSides);
let size = select(span, span.yx, swapSides);
heading = select(heading, across, swapSides);
if (heading.x < 0.0 || (heading.x == 0.0 && heading.y > 0.0)) { heading = -heading; }
rectangles[destination] = span.x * span.y;
rectangles[destination + 1u] = heading.x;
rectangles[destination + 2u] = heading.y;
rectangles[destination + 3u] = midpoint.x;
rectangles[destination + 4u] = midpoint.y;
rectangles[destination + 5u] = size.x;
rectangles[destination + 6u] = size.y;
`;

const RECORD = GPU_OBJECT_BOX_RECORD_LAYOUT;
const STATUS = GPU_OBJECT_BOX_STATUS;
const FLAGS = GPU_OBJECT_BOX_FLAGS;

export const PUBLISH_DECLARATIONS = /* wgsl */ `
${CAMERA_POINTS_WGSL}
${READ_FRAME_WGSL}
${CARDINAL_FIT_AXIS_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${FIT_ORIGIN_WGSL}
${GPU_OBJECT_BOX_AXES_WGSL}
${TILE_OWNERSHIP_WGSL}
${PACKED_FRACTION_PRODUCT_WGSL}
${GUARDED_ATAN2_WGSL}
${GET_NAN_WGSL}
fn getCardinalAxisIndex(axis: vec3f) -> u32 {
  return select(select(2u, 1u, axis.y != 0.0), 0u, axis.x != 0.0);
}

fn getOutwardAxisDistance(position: f32, center: f32) -> f32 {
  let difference = position - center;
  let error = getAdditionRoundingError(position, -center, difference);
  let outward = select(error, -error, difference < 0.0) > 0.0;
  return bitcast<f32>(bitcast<u32>(abs(difference)) + u32(outward));
}

fn getEncodedFaceRadius(point: vec3f, center: vec3f, axes: mat3x3f, candidate: vec3f) -> vec3f {
  let delta = point - center;
  // Eight float32 ulps per component cover subtraction, basis construction, trig and dot rounding.
  let rounding = 0x1p-20f * (abs(delta.x) + abs(delta.y) + abs(delta.z));
  var radius = candidate;
  for (var axis = 0u; axis < 3u; axis++) {
    if (isCardinalFitAxis(axes[axis])) {
      let component = getCardinalAxisIndex(axes[axis]);
      radius[axis] = max(radius[axis], getOutwardAxisDistance(point[component], center[component]));
    } else {
      radius[axis] = max(radius[axis], abs(dot(delta, axes[axis])) + rounding);
    }
  }
  return radius;
}

fn storeBoxVector(base: u32, vector: vec3f) {
  boxes[base] = bitcast<u32>(vector.x);
  boxes[base + 1u] = bitcast<u32>(vector.y);
  boxes[base + 2u] = bitcast<u32>(vector.z);
}
`;

export function getPublishBody(useMetadata: boolean, useMeanNormals: boolean): string {
  return /* wgsl */ `
let base = boxesOffset + index * ${RECORD.strideWords}u;
let diagnosticBase = diagnosticsOffset + index * ${OBJECT_DIAGNOSTIC_WORDS}u;
let labeled = diagnostics[diagnosticBase];
let support = diagnostics[diagnosticBase + 1u];
let anchorPixel = diagnostics[diagnosticBase + 2u];
let border = diagnostics[diagnosticBase + 3u] != 0u;
let invalidFractionExceeded =
  labeled - support > exactFractionRanks(frame[frameOffset + 13u], labeled).x;
let inputValid = frame[frameOffset + 9u] != 0.0;
let upAvailable = frame[frameOffset + 10u] != 0.0;
let idsValid = ${useMetadata ? 'objectMetadata[objectMetadataOffset] != 0u' : 'true'};
let inferredUp = ${useMeanNormals ? 'upAvailable' : 'false'};
var flags = select(0u, ${FLAGS.touchesImageBorder}u, border) |
  select(0u, ${FLAGS.invalidFractionExceeded}u, invalidFractionExceeded) |
  select(0u, ${FLAGS.upUnavailable}u, !upAvailable) |
  select(0u, ${FLAGS.invalidParameters}u, !inputValid) |
  select(0u, ${FLAGS.approximation}u, inferredUp) |
  select(0u, ${FLAGS.invalidObjectIds}u, !idsValid) |
  select(0u, ${FLAGS.occupied}u, labeled > 0u);
let missing = getNaN();
var center = vec3f(missing);
var size = vec3f(missing);
var yaw = missing;
var confidence = 0.0;
var status = ${STATUS.tooFewPoints}u;
let minimumPoints = u32(frame[frameOffset + 14u]);
if (!inputValid || !upAvailable || !idsValid) { status = ${STATUS.degenerate}u; }
if (anchorPixel != 0xffffffffu) {
  let hullBase = tileBase(tileStarts[tileStartsOffset + index]);
  let overflow = hullTiles[hullBase] == NO_CHAIN || hullTiles[hullBase + 1u] == NO_CHAIN;
  let uncertified =
    hullTiles[hullBase] == UNCERTIFIED_CHAIN || hullTiles[hullBase + 1u] == UNCERTIFIED_CHAIN;
  let retained = hullTiles[hullBase + 2u];
  if (overflow) { flags |= ${FLAGS.candidateOverflow}u; status = ${STATUS.degenerate}u; }
  if (uncertified) { flags |= ${FLAGS.uncertifiedGeometry}u; status = ${STATUS.degenerate}u; }
  if (inputValid && upAvailable && idsValid && !overflow && !uncertified && retained >= minimumPoints) {
    status = ${STATUS.degenerate}u;
    let lowHeight = bitcast<f32>(hullTiles[hullBase + 3u]);
    let highHeight = bitcast<f32>(hullTiles[hullBase + 4u]);
    let height = highHeight - lowHeight;
    var bestArea = -1.0;
    var bestHeading = vec2f(0.0);
    var best = 0u;
    let first = index * ${RECTANGLE_SLOTS}u;
    for (var candidate = 0u; candidate < ${RECTANGLE_SLOTS}u; candidate++) {
      let word = rectanglesOffset + (first + candidate) * ${RECTANGLE_WORDS}u;
      let area = rectangles[word];
      if (area == -2.0) { flags |= ${FLAGS.uncertifiedGeometry}u; }
      if (area < 0.0) { continue; }
      let heading = vec2f(rectangles[word + 1u], rectangles[word + 2u]);
      // Prefer heading closest to the reference on an exact area tie.
      let preferred = heading.x > bestHeading.x ||
        (heading.x == bestHeading.x && heading.y < bestHeading.y);
      if (bestArea < 0.0 || area < bestArea || (area == bestArea && preferred)) {
        bestArea = area;
        bestHeading = heading;
        best = word;
      }
    }
    if (bestArea >= 0.0 && (flags & ${FLAGS.uncertifiedGeometry}u) == 0u) {
      let extents = vec3f(rectangles[best + 5u], height, rectangles[best + 6u]);
      if (all(extents >= vec3f(frame[frameOffset + 15u]))) {
        let anchor = getFitOrigin(diagnosticBase);
        let midpoint = vec2f(rectangles[best + 3u], rectangles[best + 4u]);
        center = anchor + midpoint.x * readFrameVector(3u) + midpoint.y * readFrameVector(6u) +
          (lowHeight + 0.5 * height) * readFrameVector(0u);
        size = extents;
        yaw = clamp(guardedAtan2(bestHeading.y, bestHeading.x), ${OBJECT_BOX_YAW_MINIMUM}, ${OBJECT_BOX_YAW_MAXIMUM});
        let storedUp = readFrameVector(0u);
        let cardinalUp = isCardinalFitAxis(storedUp);
        let cardinalPlanar = cardinalUp && yaw == 0.0;
        let thin = min(extents.x, extents.z) < max(extents.x, extents.z) * 0x1p-18f;
        // Cardinal faces are checked without any contribution from orthogonal coordinates.
        // Thin oblique faces need a rounding bound for their encoded frame.
        if (cardinalPlanar || thin) {
          let axes = getObjectBoxAxes(storedUp, yaw);
          var radius = 0.5 * extents;
          for (var side = 0u; side < 2u; side++) {
            let count = hullTiles[hullBase + side];
            for (var vertex = 0u; vertex < CHAIN_CAPACITY && vertex < count; vertex++) {
              let point = readPoint(hullTiles[chainBase(hullBase, side) + vertex]);
              radius = getEncodedFaceRadius(point, center, axes, radius);
            }
            // Height extrema need not be vertices of the planar hull.
            let heightPoint = readPoint(hullTiles[hullBase + 5u + side]);
            radius = getEncodedFaceRadius(heightPoint, center, axes, radius);
          }
          size = 2.0 * radius;
        }
        confidence = f32(retained) / f32(labeled) * select(1.0, 0.5, border);
        status = select(${STATUS.ok}u, ${STATUS.partial}u, border || invalidFractionExceeded || inferredUp);
      }
    }
  }
}
storeBoxVector(base + ${RECORD.center}u, center);
storeBoxVector(base + ${RECORD.size}u, size);
boxes[base + ${RECORD.yaw}u] = bitcast<u32>(yaw);
storeBoxVector(base + ${RECORD.up}u, select(vec3f(missing), readFrameVector(0u), upAvailable));
boxes[base + ${RECORD.supportPixelCount}u] = support;
boxes[base + ${RECORD.status}u] = status;
boxes[base + ${RECORD.confidence}u] = bitcast<u32>(confidence);
boxes[base + ${RECORD.classId}u] = ${
    useMetadata
      ? 'objectMetadata[objectMetadataOffset + 2u + 2u * index]'
      : `${GPU_BACKGROUND_LABEL}u`
  };
boxes[base + ${RECORD.objectId}u] = ${
    useMetadata ? 'objectMetadata[objectMetadataOffset + 1u + 2u * index]' : 'index'
  };
boxes[base + ${RECORD.flags}u] = flags;
`;
}
