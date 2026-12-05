// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_OBJECT_BOX_AXES_WGSL,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS
} from '../object-boxes-3d/object-box-record';
import {
  GPU_OBJECT_RELATION_FLAGS as RELATION,
  GPU_OBJECT_RELATIONS_MISSING_ROW,
  OBJECT_RELATIONS_FRAME_TOLERANCE,
  OBJECT_RELATIONS_MAXIMUM_COORDINATE,
  OBJECT_RELATIONS_MAXIMUM_GRAVITY_EXTENT_RATIO,
  OBJECT_RELATIONS_MAXIMUM_UP_SINE_SQUARED,
  OBJECT_RELATIONS_MINIMUM_EXTENT,
  OBJECT_RELATIONS_MINIMUM_FRAME_LENGTH,
  OBJECT_RELATIONS_PARAMETER_LAYOUT as PARAMETER
} from './object-relations-parameters';

export const OBJECT_RELATIONS_CLASS_WGSL = /* wgsl */ `
const BOX_WORDS: u32 = ${BOX.strideWords}u;
const MISSING_ROW: u32 = ${GPU_OBJECT_RELATIONS_MISSING_ROW}u;

fn getClassId(row: u32) -> u32 {
  return boxes[boxesOffset + row * BOX_WORDS + ${BOX.classId}u];
}
`;

export const OBJECT_RELATIONS_PARAMETERS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_COORDINATE: f32 = ${OBJECT_RELATIONS_MAXIMUM_COORDINATE}.0;
const MINIMUM_EXTENT: f32 = ${OBJECT_RELATIONS_MINIMUM_EXTENT};
const MINIMUM_FRAME_LENGTH: f32 = ${OBJECT_RELATIONS_MINIMUM_FRAME_LENGTH};

fn getSetting(word: u32) -> f32 {
  return parameters[parametersOffset + word];
}

fn getSettingVector(word: u32) -> vec3f {
  return vec3f(getSetting(word), getSetting(word + 1u), getSetting(word + 2u));
}

fn isBoundedVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z) &&
    all(abs(value) <= vec3f(MAXIMUM_COORDINATE));
}

fn isThreshold(value: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 && value <= maximum;
}

fn haveUsableSettings() -> bool {
  let rightward = getSettingVector(${PARAMETER.cameraRight}u);
  let forward = getSettingVector(${PARAMETER.cameraForward}u);
  let tolerance = ${OBJECT_RELATIONS_FRAME_TOLERANCE};
  return isBoundedVector(getSettingVector(${PARAMETER.viewpoint}u)) &&
    isBoundedVector(rightward) && isBoundedVector(forward) &&
    abs(dot(rightward, rightward) - 1.0) <= tolerance &&
    abs(dot(forward, forward) - 1.0) <= tolerance && abs(dot(rightward, forward)) <= tolerance &&
    isThreshold(getSetting(${PARAMETER.verticalGapThreshold}u), MAXIMUM_COORDINATE) &&
    isThreshold(getSetting(${PARAMETER.contactTolerance}u), MAXIMUM_COORDINATE) &&
    isThreshold(getSetting(${PARAMETER.minimumSupportFraction}u), 1.0) &&
    isThreshold(getSetting(${PARAMETER.minimumContainmentFraction}u), 1.0) &&
    isThreshold(getSetting(${PARAMETER.directionTolerance}u), MAXIMUM_COORDINATE) &&
    isThreshold(getSetting(${PARAMETER.visibilityTolerance}u), MAXIMUM_COORDINATE) &&
    isThreshold(getSetting(${PARAMETER.maximumUpSineSquared}u), ${OBJECT_RELATIONS_MAXIMUM_UP_SINE_SQUARED});
}
`;

export const OBJECT_RELATIONS_BOX_WGSL = /* wgsl */ `
${OBJECT_RELATIONS_CLASS_WGSL}
${GPU_OBJECT_BOX_AXES_WGSL}

struct ObjectBox {
  center: vec3f,
  halfSize: vec3f,
  up: vec3f,
  horizontalReference: vec3f,
  heading: vec3f,
  yaw: f32,
  usable: bool,
  partial: bool,
}

fn readBoxVector(base: u32, word: u32) -> vec3f {
  return vec3f(bitcast<f32>(boxes[base + word]), bitcast<f32>(boxes[base + word + 1u]),
    bitcast<f32>(boxes[base + word + 2u]));
}

fn getObjectBox(row: u32) -> ObjectBox {
  let base = boxesOffset + row * BOX_WORDS;
  let center = readBoxVector(base, ${BOX.center}u);
  let size = readBoxVector(base, ${BOX.size}u);
  let rawUp = readBoxVector(base, ${BOX.up}u);
  let yaw = bitcast<f32>(boxes[base + ${BOX.yaw}u]);
  let status = boxes[base + ${BOX.status}u];
  var result: ObjectBox;
  if ((status != ${BOX_STATUS.ok}u && status != ${BOX_STATUS.partial}u) ||
      !isBoundedVector(center) || !isBoundedVector(size) ||
      any(size < vec3f(MINIMUM_EXTENT)) || !isBoundedVector(rawUp) ||
      !isFiniteValue(yaw) || abs(yaw) > 3.1415928) { return result; }
  let minimumFrameLengthSquared = MINIMUM_FRAME_LENGTH * MINIMUM_FRAME_LENGTH;
  let upSquaredLength = dot(rawUp, rawUp);
  if (upSquaredLength < minimumFrameLengthSquared) { return result; }
  // The projected unit seed has length |rawUp × seed| / |rawUp|. Guard before normalization.
  let perpendicular = cross(rawUp, getObjectBoxYawSeed(rawUp));
  if (dot(perpendicular, perpendicular) < minimumFrameLengthSquared * upSquaredLength) { return result; }
  let basis = getObjectBoxAxes(rawUp, 0.0);
  let axes = getObjectBoxAxes(rawUp, yaw);
  return ObjectBox(center, size * 0.5, basis[1], basis[0], axes[0], yaw, true,
    status == ${BOX_STATUS.partial}u || boxes[base + ${BOX.flags}u] != 0u);
}

fn getBoxAxes(box: ObjectBox) -> mat3x3f {
  return mat3x3f(box.heading, box.up, cross(box.up, box.heading));
}

// Exact product distance requires identical axes of extrusion and a shared yaw reference.
fn haveIdenticalUpBasis(subject: ObjectBox, reference: ObjectBox) -> bool {
  return all(subject.up == reference.up) && all(subject.horizontalReference == reference.horizontalReference);
}

fn haveCompatibleUp(subject: ObjectBox, reference: ObjectBox) -> bool {
  if (all(subject.up == reference.up)) { return true; }
  let sine = cross(subject.up, reference.up);
  let maximumSineSquared = getSetting(${PARAMETER.maximumUpSineSquared}u);
  // The sine retains resolution for very small angles. The positive dot excludes opposite up.
  return isThreshold(maximumSineSquared, ${OBJECT_RELATIONS_MAXIMUM_UP_SINE_SQUARED}) && maximumSineSquared > 0.0 &&
    dot(subject.up, reference.up) > 0.0 && dot(sine, sine) <= maximumSineSquared;
}

fn canResolveGravity(subject: ObjectBox, reference: ObjectBox) -> bool {
  if (!haveCompatibleUp(subject, reference)) { return false; }
  let largest = max(subject.halfSize, reference.halfSize);
  let smallest = min(subject.halfSize, reference.halfSize);
  return max(largest.x, max(largest.y, largest.z)) <=
    ${OBJECT_RELATIONS_MAXIMUM_GRAVITY_EXTENT_RATIO}.0 * min(smallest.x, min(smallest.y, smallest.z));
}
`;

export const OBJECT_RELATIONS_RAY_WGSL = /* wgsl */ `
// Intersect the closed viewpoint-to-center segment with the box's three local slabs.
// A quotient is evaluated only for a crossing, so every computed parameter is in [0, 1].
fn getRayBoxEntry(origin: vec3f, endpoint: vec3f, box: ObjectBox) -> f32 {
  let localAxes = transpose(getBoxAxes(box));
  let localOrigin = localAxes * (origin - box.center);
  let localEnd = localAxes * (endpoint - box.center);
  var entry = 0.0;
  var exit = 1.0;
  for (var axis = 0u; axis < 3u; axis++) {
    let start = localOrigin[axis];
    let end = localEnd[axis];
    let radius = box.halfSize[axis];
    if (min(start, end) > radius || max(start, end) < -radius) { return 2.0; }
    if (abs(start) > radius) {
      entry = max(entry, (clamp(start, -radius, radius) - start) / (end - start));
    }
    if (abs(end) > radius) {
      exit = min(exit, (clamp(end, -radius, radius) - start) / (end - start));
    }
    if (entry > exit) { return 2.0; }
  }
  return entry;
}

fn isRayBlocked(subject: ObjectBox, blocker: ObjectBox) -> bool {
  let viewpoint = getSettingVector(${PARAMETER.viewpoint}u);
  let subjectEntry = getRayBoxEntry(viewpoint, subject.center, subject);
  let blockerEntry = getRayBoxEntry(viewpoint, subject.center, blocker);
  return blockerEntry < subjectEntry &&
    (subjectEntry - blockerEntry) * length(subject.center - viewpoint) >
      getSetting(${PARAMETER.visibilityTolerance}u);
}
`;

export const OBJECT_RELATIONS_GEOMETRY_WGSL = /* wgsl */ `
struct Footprint {
  axes: mat2x2f,
  halfSize: vec2f,
}

fn getFootprint(box: ObjectBox) -> Footprint {
  let heading = vec2f(cos(box.yaw), sin(box.yaw));
  return getFootprintFromHeading(heading, box.halfSize.xz);
}

fn getFootprintFromHeading(heading: vec2f, halfSize: vec2f) -> Footprint {
  return Footprint(mat2x2f(heading, vec2f(-heading.y, heading.x)), halfSize);
}

fn getProjectedRadius(footprint: Footprint, axis: vec2f) -> f32 {
  return dot(abs(transpose(footprint.axes) * axis), footprint.halfSize);
}

fn separatesFootprints(first: Footprint, second: Footprint, centerDelta: vec2f, axis: vec2f) -> bool {
  return abs(dot(centerDelta, axis)) > getProjectedRadius(first, axis) + getProjectedRadius(second, axis);
}

fn footprintsIntersect(first: Footprint, second: Footprint, centerDelta: vec2f) -> bool {
  return !separatesFootprints(first, second, centerDelta, first.axes[0]) &&
    !separatesFootprints(first, second, centerDelta, first.axes[1]) &&
    !separatesFootprints(first, second, centerDelta, second.axes[0]) &&
    !separatesFootprints(first, second, centerDelta, second.axes[1]);
}

fn getPointFootprintSquaredDistance(point: vec2f, footprint: Footprint) -> f32 {
  let excess = max(abs(transpose(footprint.axes) * point) - footprint.halfSize, vec2f(0.0));
  return dot(excess, excess);
}

// For disjoint rectangles, a closest pair includes a corner of at least one rectangle.
fn getSeparatedFootprintSquaredDistance(first: Footprint, second: Footprint, centerDelta: vec2f) -> f32 {
  var squaredDistance = 3.402823e38;
  for (var corner = 0u; corner < 4u; corner++) {
    let signs = vec2f(select(-1.0, 1.0, (corner & 1u) != 0u), select(-1.0, 1.0, (corner & 2u) != 0u));
    let firstPoint = first.axes * (signs * first.halfSize);
    let secondPoint = second.axes * (signs * second.halfSize);
    squaredDistance = min(squaredDistance, getPointFootprintSquaredDistance(firstPoint - centerDelta, second));
    squaredDistance = min(squaredDistance, getPointFootprintSquaredDistance(secondPoint + centerDelta, first));
  }
  return squaredDistance;
}

const MAXIMUM_FOOTPRINT_VERTICES: u32 = 20u;

struct FootprintPolygon {
  // A rectangle clipped by four half-planes has at most eight vertices in exact arithmetic.
  // Even if rounding disturbs convexity, one pass emits no more than floor(1.5 * count).
  points: array<vec2f, MAXIMUM_FOOTPRINT_VERTICES>,
  count: u32,
}

fn clipFootprint(polygon: FootprintPolygon, axis: vec2f, center: vec2f, radius: f32) -> FootprintPolygon {
  var clipped: FootprintPolygon;
  if (polygon.count == 0u) { return clipped; }
  var previous = polygon.points[polygon.count - 1u];
  var previousSide = dot(previous - center, axis) - radius;
  for (var vertex = 0u; vertex < MAXIMUM_FOOTPRINT_VERTICES && vertex < polygon.count; vertex++) {
    let current = polygon.points[vertex];
    let currentSide = dot(current - center, axis) - radius;
    if ((previousSide < 0.0 && currentSide > 0.0) || (previousSide > 0.0 && currentSide < 0.0)) {
      clipped.points[clipped.count] = mix(previous, current, previousSide / (previousSide - currentSide));
      clipped.count++;
    }
    if (currentSide <= 0.0) {
      clipped.points[clipped.count] = current;
      clipped.count++;
    }
    previous = current;
    previousSide = currentSide;
  }
  return clipped;
}

fn getFootprintOverlapFraction(subject: Footprint, reference: Footprint, centerDelta: vec2f) -> f32 {
  let toSubject = transpose(subject.axes);
  let localCenter = toSubject * centerDelta;
  let halfSize = subject.halfSize;
  if (all(subject.axes[0] == reference.axes[0])) {
    let overlap = max(vec2f(0.0), min(min(2.0 * halfSize, 2.0 * reference.halfSize),
      halfSize + reference.halfSize - abs(localCenter)));
    let fractions = overlap / (2.0 * halfSize);
    return fractions.x * fractions.y;
  }
  let referenceFirstAxis = reference.axes[0];
  let referenceSecondAxis = reference.axes[1];
  if (abs(dot(centerDelta, referenceFirstAxis)) + getProjectedRadius(subject, referenceFirstAxis) <= reference.halfSize.x &&
      abs(dot(centerDelta, referenceSecondAxis)) + getProjectedRadius(subject, referenceSecondAxis) <= reference.halfSize.y) {
    return 1.0;
  }
  let firstAxis = toSubject * referenceFirstAxis;
  let secondAxis = toSubject * referenceSecondAxis;
  var polygon: FootprintPolygon;
  polygon.count = 4u;
  polygon.points[0] = -halfSize;
  polygon.points[1] = vec2f(halfSize.x, -halfSize.y);
  polygon.points[2] = halfSize;
  polygon.points[3] = vec2f(-halfSize.x, halfSize.y);
  polygon = clipFootprint(polygon, firstAxis, localCenter, reference.halfSize.x);
  polygon = clipFootprint(polygon, -firstAxis, localCenter, reference.halfSize.x);
  polygon = clipFootprint(polygon, secondAxis, localCenter, reference.halfSize.y);
  polygon = clipFootprint(polygon, -secondAxis, localCenter, reference.halfSize.y);
  if (polygon.count < 3u) { return 0.0; }
  // Fan area about the first clipped vertex, scaled so the subject has area 4.
  let anchor = polygon.points[0];
  var twiceArea = 0.0;
  for (var vertex = 1u; vertex < MAXIMUM_FOOTPRINT_VERTICES && vertex + 1u < polygon.count; vertex++) {
    let first = (polygon.points[vertex] - anchor) / halfSize;
    let second = (polygon.points[vertex + 1u] - anchor) / halfSize;
    twiceArea += first.x * second.y - first.y * second.x;
  }
  return clamp(twiceArea / 8.0, 0.0, 1.0);
}

struct BoxRelation {
  flags: u32,
  distance: f32,
}

fn getSharedUpRelation(subject: ObjectBox, reference: ObjectBox) -> BoxRelation {
  let subjectFootprint = getFootprint(subject);
  let referenceFootprint = getFootprint(reference);
  let centerDelta = reference.center - subject.center;
  let horizontalReference = subject.horizontalReference;
  let horizontalDelta = vec2f(dot(centerDelta, horizontalReference), dot(centerDelta, cross(subject.up, horizontalReference)));
  let height = -dot(centerDelta, subject.up);
  let signedGap = abs(height) - (subject.halfSize.y + reference.halfSize.y);
  let verticalDistance = max(0.0, signedGap);
  let horizontalIntersection = footprintsIntersect(subjectFootprint, referenceFootprint, horizontalDelta);
  var horizontalSquared = 0.0;
  if (!horizontalIntersection) {
    horizontalSquared = getSeparatedFootprintSquaredDistance(subjectFootprint, referenceFootprint, horizontalDelta);
  }
  let minimumDistance = sqrt(horizontalSquared + verticalDistance * verticalDistance);
  if (!canResolveGravity(subject, reference)) { return BoxRelation(0u, minimumDistance); }
  let flags = getGravityFlags(subjectFootprint, referenceFootprint, subject.halfSize.y,
    reference.halfSize.y, horizontalDelta, height, horizontalIntersection);
  return BoxRelation(flags, minimumDistance);
}

fn getGravityFlags(subjectFootprint: Footprint, referenceFootprint: Footprint, subjectHalfHeight: f32,
    referenceHalfHeight: f32, horizontalDelta: vec2f, height: f32, horizontalIntersection: bool) -> u32 {
  let signedGap = abs(height) - (subjectHalfHeight + referenceHalfHeight);
  var flags = 0u;
  if (signedGap > getSetting(${PARAMETER.verticalGapThreshold}u)) {
    flags |= select(${RELATION.below}u, ${RELATION.above}u, height > 0.0);
  }
  let canBeOn = height > 0.0 && abs(signedGap) <= getSetting(${PARAMETER.contactTolerance}u);
  let overlapHeight = max(0.0, min(min(2.0 * subjectHalfHeight, 2.0 * referenceHalfHeight), -signedGap));
  if (horizontalIntersection && (canBeOn || overlapHeight > 0.0)) {
    let footprintFraction = getFootprintOverlapFraction(subjectFootprint, referenceFootprint, horizontalDelta);
    if (footprintFraction > 0.0) {
      if (canBeOn && footprintFraction >= getSetting(${PARAMETER.minimumSupportFraction}u)) {
        flags |= ${RELATION.on}u;
      }
      let volumeFraction = footprintFraction * (overlapHeight / (2.0 * subjectHalfHeight));
      if (volumeFraction > 0.0 && volumeFraction >= getSetting(${PARAMETER.minimumContainmentFraction}u)) {
        flags |= ${RELATION.inside}u;
      }
    }
  }
  return flags;
}

fn getLeveledHeading(box: ObjectBox, pairUp: vec3f) -> vec3f {
  // Shortest-arc rotation from box.up to pairUp, simplified for a tangent vector.
  return normalize(box.heading - (dot(box.heading, pairUp) / (1.0 + dot(box.up, pairUp))) * (box.up + pairUp));
}

fn getLeveledGravityFlags(subject: ObjectBox, reference: ObjectBox) -> u32 {
  let pairUp = normalize(subject.up + reference.up);
  let subjectHeading = getLeveledHeading(subject, pairUp);
  let subjectSide = cross(pairUp, subjectHeading);
  let referenceHeading = getLeveledHeading(reference, pairUp);
  let relativeHeading = normalize(vec2f(dot(referenceHeading, subjectHeading), dot(referenceHeading, subjectSide)));
  let subjectFootprint = getFootprintFromHeading(vec2f(1.0, 0.0), subject.halfSize.xz);
  let referenceFootprint = getFootprintFromHeading(relativeHeading, reference.halfSize.xz);
  let centerDelta = reference.center - subject.center;
  let horizontalDelta = vec2f(dot(centerDelta, subjectHeading), dot(centerDelta, subjectSide));
  let intersection = footprintsIntersect(subjectFootprint, referenceFootprint, horizontalDelta);
  let flags = getGravityFlags(subjectFootprint, referenceFootprint, subject.halfSize.y,
    reference.halfSize.y, horizontalDelta, -dot(centerDelta, pairUp), intersection);
  return flags | select(${RELATION.approximation}u, 0u, all(subject.up == reference.up));
}

fn getCameraFlags(subjectDelta: vec3f) -> u32 {
  let lateral = dot(subjectDelta, getSettingVector(${PARAMETER.cameraRight}u));
  let depth = dot(subjectDelta, getSettingVector(${PARAMETER.cameraForward}u));
  let directionTolerance = getSetting(${PARAMETER.directionTolerance}u);
  var flags = 0u;
  if (abs(lateral) > directionTolerance) {
    flags |= select(${RELATION.left}u, ${RELATION.right}u, lateral > 0.0);
  }
  if (abs(depth) > directionTolerance) {
    flags |= select(${RELATION.inFront}u, ${RELATION.behind}u, depth > 0.0);
  }
  return flags;
}
`;
