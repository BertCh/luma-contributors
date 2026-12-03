// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {GUARDED_ATAN2_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  MAXIMUM_EXACT_SKYLINE_COUNT,
  MAXIMUM_SKYLINE_CROSSING_SEGMENTS,
  MAXIMUM_SKYLINE_FIELD_OF_VIEW,
  MAXIMUM_SKYLINE_PITCH,
  MINIMUM_SKYLINE_COLUMNS,
  MINIMUM_SKYLINE_FIELD_OF_VIEW,
  MINIMUM_SKYLINE_HORIZONTAL_LENGTH_SQUARED,
  MINIMUM_SKYLINE_ROW_SENSITIVITY,
  SKYLINE_CROSSING_BISECTION_STEPS,
  SKYLINE_PARAMETER_SLOTS
} from './skyline-camera-pose-parameters';

/** One fixed-order tree of cooperating lanes per candidate/column tile. */
export const SKYLINE_WORKGROUP_SIZE = 64;
export const SKYLINE_PARTIAL_WIDTH = 3;
const slots = SKYLINE_PARAMETER_SLOTS;

export const SKYLINE_REDUCTION_WGSL = /* wgsl */ `
var<workgroup> partial: array<vec3f, ${SKYLINE_WORKGROUP_SIZE}>;

fn writePartial(row: u32, value: vec3f) {
  let base = partialOutputOffset + row * ${SKYLINE_PARTIAL_WIDTH}u;
  partialOutput[base] = value.x;
  partialOutput[base + 1u] = value.y;
  partialOutput[base + 2u] = value.z;
}

fn reducePartial(lane: u32, value: vec3f) {
  partial[lane] = value;
  workgroupBarrier();
  for (var span = ${SKYLINE_WORKGROUP_SIZE / 2}u; span > 0u; span /= 2u) {
    if (lane < span) {
      partial[lane] += partial[lane + span];
    }
    workgroupBarrier();
  }
}
`;

export function getSkylineScoreDeclarations(preciseAzimuth: boolean): string {
  return /* wgsl */ `
${SKYLINE_REDUCTION_WGSL}
${IS_FINITE_VALUE_WGSL}
${GUARDED_ATAN2_WGSL}

override COLUMN_COUNT: u32;
override TILE_COUNT: u32;
override YAW_COUNT: u32;
override PITCH_COUNT: u32;
override ROLL_COUNT: u32;
override FIELD_OF_VIEW_COUNT: u32;
override AZIMUTH_COUNT: u32;
override BIN_COUNT: u32;

const RADIANS_PER_DEGREE: f32 = 0.017453292519943295;

var<workgroup> camera: Camera;

struct Camera {
  yawBin: i32,
  yawFraction: f32,
  firstAzimuthIndex: i32,
  pitchSine: f32,
  pitchCosine: f32,
  rollSine: f32,
  rollCosine: f32,
  inverseFocalLength: f32,
  halfHeight: f32,
  truncation: f32,
  ${
    preciseAzimuth
      ? `precisePitchSine: vec2f,
  precisePitchCosine: vec2f,
  preciseRollSine: vec2f,
  preciseRollCosine: vec2f,
  preciseInverseFocalLength: vec2f,
  preciseBinRadians: vec2f,`
      : ''
  }
  valid: bool
}

fn validAxis(slot: u32, count: u32, minimum: f32, maximum: f32, circular: bool) -> bool {
  let start = settings[settingsOffset + slot];
  let step = settings[settingsOffset + slot + 1u];
  let span = f32(count - 1u) * step;
  let end = start + span;
  return isFiniteValue(start) && isFiniteValue(step) && start >= minimum &&
    select(start <= maximum, start < maximum, circular) &&
    select(step > 0.0, step == 0.0, count == 1u) &&
    select(end <= maximum, span < 360.0, circular);
}


// Keep the whole-degree product exact in integer arithmetic. The largest remainder
// product is 359 * 359. Split start and displacement before adding either bin phase.
fn splitYawBins(degrees: f32) -> vec2f {
  let whole = u32(floor(degrees));
  let remainder = whole * (AZIMUTH_COUNT % 360u);
  let base = whole * (AZIMUTH_COUNT / 360u) + remainder / 360u;
  ${
    preciseAzimuth
      ? `
  let numerator = sum_fp64(vec2f(f32(remainder % 360u), 0.0),
    mul_fp64(vec2f(fract(degrees), 0.0), vec2f(f32(AZIMUTH_COUNT), 0.0)));
  let offset = div_fp64(numerator, vec2f(360.0, 0.0));
  let wholeOffset = floor(offset.x);
  let phase = (offset.x - wholeOffset) + offset.y;
  let carry = floor(phase);
  return vec2f(f32(base) + wholeOffset + carry, phase - carry);
  `
      : `
  let offset = f32(remainder % 360u) / 360.0 +
    fract(degrees) * (f32(AZIMUTH_COUNT) / 360.0);
  return vec2f(f32(base) + floor(offset), fract(offset));`
  }
}

fn cameraForCell(cell: u32) -> Camera {
  let yawStart = ${slots.yawStart}u;
  let pitchStart = ${slots.pitchStart}u;
  let rollStart = ${slots.rollStart}u;
  let fieldOfViewStart = ${slots.fieldOfViewStart}u;
  let height = settings[settingsOffset + ${slots.imageHeight}u];
  let truncation = settings[settingsOffset + ${slots.truncation}u];
  let overlap = settings[settingsOffset + ${slots.minimumOverlap}u];
  let firstAzimuthIndex = settings[settingsOffset + ${slots.firstAzimuthIndex}u];
  var result: Camera;
  result.valid = validAxis(yawStart, YAW_COUNT, 0.0, 360.0, true) &&
    validAxis(pitchStart, PITCH_COUNT, -${MAXIMUM_SKYLINE_PITCH}.0, ${MAXIMUM_SKYLINE_PITCH}.0, false) &&
    validAxis(rollStart, ROLL_COUNT, -180.0, 180.0, false) &&
    validAxis(fieldOfViewStart, FIELD_OF_VIEW_COUNT, ${MINIMUM_SKYLINE_FIELD_OF_VIEW}.0,
      ${MAXIMUM_SKYLINE_FIELD_OF_VIEW}.0, false) &&
    isFiniteValue(height) && height >= 1.0 && height <= ${MAXIMUM_EXACT_SKYLINE_COUNT}.0 &&
    floor(height) == height && isFiniteValue(truncation) && truncation > 0.0 &&
    truncation <= ${MAXIMUM_EXACT_SKYLINE_COUNT}.0 && isFiniteValue(overlap) && overlap > 0.0 && overlap <= 1.0;
  result.valid = result.valid && isFiniteValue(firstAzimuthIndex) && firstAzimuthIndex >= 0.0 &&
    firstAzimuthIndex < f32(AZIMUTH_COUNT) && floor(firstAzimuthIndex) == firstAzimuthIndex;
  if (!result.valid) { return result; }
  result.firstAzimuthIndex = i32(firstAzimuthIndex);
  let yawIndex = cell % YAW_COUNT;
  let pitchIndex = (cell / YAW_COUNT) % PITCH_COUNT;
  let rollIndex = (cell / YAW_COUNT / PITCH_COUNT) % ROLL_COUNT;
  let fieldOfViewIndex = cell / YAW_COUNT / PITCH_COUNT / ROLL_COUNT;
  let yawOrigin = splitYawBins(settings[settingsOffset + yawStart]);
  let yawDisplacement = splitYawBins(f32(yawIndex) * settings[settingsOffset + yawStart + 1u]);
  let pitch = settings[settingsOffset + pitchStart] + f32(pitchIndex) * settings[settingsOffset + pitchStart + 1u];
  let roll = settings[settingsOffset + rollStart] + f32(rollIndex) * settings[settingsOffset + rollStart + 1u];
  let fieldOfView = settings[settingsOffset + fieldOfViewStart] +
    f32(fieldOfViewIndex) * settings[settingsOffset + fieldOfViewStart + 1u];
  let yawPhase = yawOrigin.y + yawDisplacement.y;
  result.yawBin = (i32(yawOrigin.x) + i32(yawDisplacement.x) + i32(yawPhase)) % i32(AZIMUTH_COUNT);
  result.yawFraction = fract(yawPhase);
  ${
    preciseAzimuth
      ? `
  let pitchBasis = fp64_sincos(radians_fp64(vec2f(pitch, 0.0)));
  let rollBasis = fp64_sincos(radians_fp64(vec2f(roll, 0.0)));
  result.preciseBinRadians = div_fp64(radians_fp64(vec2f(360.0, 0.0)), vec2f(f32(AZIMUTH_COUNT), 0.0));
  result.precisePitchSine = pitchBasis.sine;
  result.precisePitchCosine = pitchBasis.cosine;
  result.preciseRollSine = rollBasis.sine;
  result.preciseRollCosine = rollBasis.cosine;
  result.preciseInverseFocalLength = div_fp64(tan_fp64(radians_fp64(vec2f(fieldOfView * 0.5, 0.0))),
    vec2f(f32(COLUMN_COUNT) * 0.5, 0.0));
  result.pitchSine = pitchBasis.sine.x;
  result.pitchCosine = pitchBasis.cosine.x;
  result.rollSine = rollBasis.sine.x;
  result.rollCosine = rollBasis.cosine.x;
  result.inverseFocalLength = result.preciseInverseFocalLength.x;
  `
      : `
  result.pitchSine = sin(pitch * RADIANS_PER_DEGREE);
  result.pitchCosine = cos(pitch * RADIANS_PER_DEGREE);
  result.rollSine = sin(roll * RADIANS_PER_DEGREE);
  result.rollCosine = cos(roll * RADIANS_PER_DEGREE);
  result.inverseFocalLength = tan(fieldOfView * (0.5 * RADIANS_PER_DEGREE)) * (2.0 / f32(COLUMN_COUNT));`
  }
  result.halfHeight = 0.5 * height;
  result.truncation = truncation;
  return result;
}

fn binsPerRadian() -> f32 {
  return f32(AZIMUTH_COUNT) / 6.283185307179586;
}

fn horizonAngle(index: i32) -> f32 {
  let count = i32(AZIMUTH_COUNT);
  let offset = u32((index % count + count) % count);
  if (offset >= BIN_COUNT) { return 90.0; }
  let angle = horizon[horizonOffset + offset];
  // PointHorizonProfile writes -90 degrees when no DEM sample exists.
  if (!isFiniteValue(angle) || abs(angle) >= 90.0) { return 90.0; }
  return angle;
}

struct ColumnRay {
  direction: vec3f, // right, down, forward
  rowDerivative: vec3f,
  along: f32,
  across: f32,
}

fn phaseAtStep(ray: ColumnRay, fraction: f32, rowStep: f32) -> f32 {
  return fraction + guardedAtan2(ray.across * rowStep, 1.0 + ray.along * rowStep) * binsPerRadian();
}

fn crossingGap(ray: ColumnRay, fraction: f32, segment: i32, angles: vec2f, rowStep: f32) -> f32 {
  let direction = ray.direction + ray.rowDerivative * rowStep;
  let elevation = guardedAtan2(-direction.y, length(direction.xz));
  let phase = clamp(phaseAtStep(ray, fraction, rowStep) - f32(segment), 0.0, 1.0);
  return elevation - mix(angles.x, angles.y, phase) * RADIANS_PER_DEGREE;
}

// Only visit a bounded neighborhood. A valid crossing brackets sky above and terrain below
// on a supplied DEM segment. Otherwise the column pays the cutoff.
fn searchCrossing(ray: ColumnRay, lower: i32, fraction: f32, firstAngles: vec2f, gap: f32) -> f32 {
  let direction = sign(gap);
  let binStep = i32(sign(direction * ray.across));
  if (binStep == 0) { return camera.truncation; }
  let stepPerPixel = direction * camera.inverseFocalLength;
  var angles = firstAngles;
  var startDistance = 0.0;
  var startGap = abs(gap);
  for (var visit = 0; visit < ${MAXIMUM_SKYLINE_CROSSING_SEGMENTS}; visit++) {
    let segment = visit * binStep;
    let boundary = segment + select(0, 1, binStep > 0);
    let delta = (f32(boundary) - fraction) / binsPerRadian();
    let sine = sin(delta);
    let denominator = stepPerPixel * (ray.across * cos(delta) - ray.along * sine);
    var boundaryDistance = -1.0;
    if (denominator != 0.0) { boundaryDistance = sine / denominator; }
    let reachesBoundary = abs(delta) < 3.141592653589793 &&
      boundaryDistance >= startDistance && boundaryDistance < camera.truncation;
    let endDistance = select(camera.truncation, boundaryDistance, reachesBoundary);
    let endGap = direction * crossingGap(ray, fraction, segment, angles, stepPerPixel * endDistance);
    if (endGap <= 0.0) {
      var near = startDistance;
      var far = endDistance;
      var farGap = endGap;
      for (var stepIndex = 0; stepIndex < ${SKYLINE_CROSSING_BISECTION_STEPS}; stepIndex++) {
        let middle = (near + far) * 0.5;
        let middleGap = direction * crossingGap(ray, fraction, segment, angles, stepPerPixel * middle);
        if (middleGap > 0.0) {
          near = middle;
          startGap = middleGap;
        } else {
          far = middle;
          farGap = middleGap;
        }
      }
      if (startGap == 0.0) { return near; }
      return near + (far - near) * startGap / (startGap - farGap);
    }
    if (!reachesBoundary) { break; }
    let next = lower + segment + binStep;
    angles = vec2f(horizonAngle(next), horizonAngle(next + 1));
    if (any(angles == vec2f(90.0))) { break; }
    startDistance = endDistance;
    startGap = endGap;
  }
  return camera.truncation;
}

fn columnPartial(column: u32) -> vec3f {
  if (!camera.valid || column >= COLUMN_COUNT) { return vec3f(0.0); }
  let row = skyline[skylineOffset + column];
  if (!isFiniteValue(row) || row < 0.0 || row >= 2.0 * camera.halfHeight) { return vec3f(0.0); }
  let columnOffset = 0.5 * f32(i32(column) * 2 + 1 - i32(COLUMN_COUNT));
  ${
    preciseAzimuth
      ? `
  let horizontal = mul_fp64(vec2f(columnOffset, 0.0), camera.preciseInverseFocalLength);
  let vertical = mul_fp64(sub_fp64(vec2f(row, 0.0), vec2f(camera.halfHeight, 0.0)),
    camera.preciseInverseFocalLength);
  let preciseRight = sub_fp64(mul_fp64(camera.preciseRollCosine, horizontal),
    mul_fp64(camera.preciseRollSine, vertical));
  let preciseDown = sum_fp64(mul_fp64(camera.preciseRollSine, horizontal),
    mul_fp64(camera.preciseRollCosine, vertical));
  let preciseForward = sum_fp64(mul_fp64(camera.precisePitchSine, preciseDown), camera.precisePitchCosine);
  let levelRight = preciseRight.x;
  let rayDown = sub_fp64(mul_fp64(camera.precisePitchCosine, preciseDown), camera.precisePitchSine).x;
  let rayForward = preciseForward.x;
  `
      : `
  let horizontal = columnOffset * camera.inverseFocalLength;
  let vertical = (row - camera.halfHeight) * camera.inverseFocalLength;
  let levelRight = camera.rollCosine * horizontal - camera.rollSine * vertical;
  let levelDown = camera.rollSine * horizontal + camera.rollCosine * vertical;
  let rayDown = camera.pitchCosine * levelDown - camera.pitchSine;
  let rayForward = camera.pitchSine * levelDown + camera.pitchCosine;`
  }
  let horizontalLengthSquared = levelRight * levelRight + rayForward * rayForward;
  let missing = vec3f(camera.truncation, 1.0, 0.0);
  if (horizontalLengthSquared <= ${MINIMUM_SKYLINE_HORIZONTAL_LENGTH_SQUARED}) { return missing; }

  let relativeBin = guardedAtan2(levelRight, rayForward) * binsPerRadian();
  ${
    preciseAzimuth
      ? `
  // The coarse angle only picks a nearby bin. Recover the fractional displacement
  // from the small angle between its direction and the original high/low ray.
  let nearbyBin = round(relativeBin);
  let binRadians = mul_fp64(camera.preciseBinRadians, vec2f(nearbyBin, 0.0));
  let direction = fp64_sincos(binRadians);
  let cross = sub_fp64(mul_fp64(preciseRight, direction.cosine), mul_fp64(preciseForward, direction.sine));
  let along = sum_fp64(mul_fp64(preciseRight, direction.sine), mul_fp64(preciseForward, direction.cosine));
  let tangent = cross.x / along.x;
  // The cubic small-angle atan approximation preserves the local phase even if the
  // coarse atan2 picked a bin several samples away.
  let localAngle = tangent * (1.0 - tangent * tangent / 3.0);
  let phase = camera.yawFraction + localAngle * binsPerRadian();
  let wholeBin = i32(nearbyBin) + i32(floor(phase));
  `
      : `
  let phase = camera.yawFraction + fract(relativeBin);
  let wholeBin = i32(floor(relativeBin)) + i32(phase);`
  }
  var lower = camera.yawBin + wholeBin - camera.firstAzimuthIndex;
  var fraction = fract(phase);
  var angles = vec2f(horizonAngle(lower), horizonAngle(lower + 1));
  if (fraction == 0.0 && angles.x != 90.0 && angles.y == 90.0) {
    lower -= 1;
    fraction = 1.0;
    angles = vec2f(horizonAngle(lower), angles.x);
  }
  if (any(angles == vec2f(90.0))) { return missing; }
  let horizonElevation = mix(angles.x, angles.y, fraction) * RADIANS_PER_DEGREE;
  let horizontalLength = sqrt(horizontalLengthSquared);
  let elevation = guardedAtan2(-rayDown, horizontalLength);
  let rightPerRow = -camera.rollSine;
  let downPerRow = camera.pitchCosine * camera.rollCosine;
  let forwardPerRow = camera.pitchSine * camera.rollCosine;
  let horizontalPerRow = (levelRight * rightPerRow + rayForward * forwardPerRow) / horizontalLength;
  let elevationPerRow = (rayDown * horizontalPerRow - horizontalLength * downPerRow) /
    (horizontalLengthSquared + rayDown * rayDown);
  let azimuthPerRow = (rayForward * rightPerRow - levelRight * forwardPerRow) /
    horizontalLengthSquared;
  let sensitivity = elevationPerRow - (angles.y - angles.x) * RADIANS_PER_DEGREE *
    binsPerRadian() * azimuthPerRow;
  if (sensitivity >= -${MINIMUM_SKYLINE_ROW_SENSITIVITY}) { return missing; }

  let gap = elevation - horizonElevation;
  let normalizedStep = gap / -sensitivity;
  let ray = ColumnRay(vec3f(levelRight, rayDown, rayForward),
    vec3f(rightPerRow, downPerRow, forwardPerRow), horizontalPerRow / horizontalLength, azimuthPerRow);
  let predictedPhase = phaseAtStep(ray, fraction, normalizedStep);
  var pixelResidual = abs(normalizedStep) / camera.inverseFocalLength;
  if (predictedPhase < 0.0 || predictedPhase > 1.0) {
    pixelResidual = searchCrossing(ray, lower, fraction, angles, gap);
  }
  return vec3f(min(pixelResidual, camera.truncation), 1.0, 1.0);
}
`;
}

export const SKYLINE_SCORE_BODY = /* wgsl */ `
  if (workgroupIndex >= INVOCATION_COUNT / ${SKYLINE_WORKGROUP_SIZE}u) { return; }
  let cell = workgroupIndex / TILE_COUNT;
  let tile = workgroupIndex % TILE_COUNT;
  if (localInvocationIndex == 0u) { camera = cameraForCell(cell); }
  workgroupBarrier();
  let column = tile * ${SKYLINE_WORKGROUP_SIZE}u + localInvocationIndex;
  reducePartial(localInvocationIndex, columnPartial(column));
  if (localInvocationIndex == 0u) { writePartial(workgroupIndex, partial[0]); }
`;

export const SKYLINE_MERGE_DECLARATIONS = /* wgsl */ `
${SKYLINE_REDUCTION_WGSL}
override INPUT_TILE_COUNT: u32;
override OUTPUT_TILE_COUNT: u32;
`;

export const SKYLINE_MERGE_BODY = /* wgsl */ `
  if (workgroupIndex >= INVOCATION_COUNT / ${SKYLINE_WORKGROUP_SIZE}u) { return; }
  let cell = workgroupIndex / OUTPUT_TILE_COUNT;
  let tile = (workgroupIndex % OUTPUT_TILE_COUNT) * ${SKYLINE_WORKGROUP_SIZE}u + localInvocationIndex;
  var value = vec3f(0.0);
  if (tile < INPUT_TILE_COUNT) {
    let base = partialInputOffset + (cell * INPUT_TILE_COUNT + tile) * ${SKYLINE_PARTIAL_WIDTH}u;
    value = vec3f(partialInput[base], partialInput[base + 1u], partialInput[base + 2u]);
  }
  reducePartial(localInvocationIndex, value);
  if (localInvocationIndex == 0u) { writePartial(workgroupIndex, partial[0]); }
`;

export const SKYLINE_RANK_DECLARATIONS = /* wgsl */ `
override YAW_COUNT: u32;

// Multiply two 24-bit significands with 12-bit limbs and compare against the exact
// ceiling of observed * overlap. The counts themselves are exact float32 integers.
fn meetsSkylineOverlap(observed: u32, matched: u32, overlap: f32) -> bool {
  if (overlap == 1.0) { return matched == observed; }
  if (overlap <= 0.0000002384185791015625) { return true; } // Four matches suffice at 2^24 columns.
  let bits = bitcast<u32>(overlap);
  let shift = 150u - (bits >> 23u);
  let mantissa = (bits & 0x7fffffu) | 0x800000u;
  let low = (observed & 0xfffu) * (mantissa & 0xfffu);
  let middle = (observed >> 12u) * (mantissa & 0xfffu) +
    (observed & 0xfffu) * (mantissa >> 12u) + (low >> 12u);
  let high = (observed >> 12u) * (mantissa >> 12u) + (middle >> 12u);
  let floorProduct = high >> (shift - 24u);
  let hasRemainder = ((high & ((1u << (shift - 24u)) - 1u)) |
    (middle & 0xfffu) | (low & 0xfffu)) != 0u;
  return matched >= floorProduct + u32(hasRemainder);
}
`;

export function getSkylineRankBody(writeScores: boolean): string {
  return /* wgsl */ `
  let base = partialInputOffset + index * ${SKYLINE_PARTIAL_WIDTH}u;
  let observed = partialInput[base + 1u];
  let matched = partialInput[base + 2u];
  let overlap = settings[settingsOffset + ${slots.minimumOverlap}u];
  var key = 0xffffffffu;
  if (matched >= ${MINIMUM_SKYLINE_COLUMNS}.0 && meetsSkylineOverlap(u32(observed), u32(matched), overlap)) {
    let cost = partialInput[base] / observed;
    key = bitcast<u32>(cost);
    atomicMin(&yawKeys[yawKeysOffset + index % YAW_COUNT], key);
  }
  rankKeys[rankKeysOffset + index] = key;
  rankValues[rankValuesOffset + index] = index;
  ${writeScores ? 'scores[scoresOffset + index] = bitcast<f32>(select(key, 0x7fc00000u, key == 0xffffffffu));' : ''}
`;
}

export const SKYLINE_PUBLISH_DECLARATIONS = /* wgsl */ `
override CAPACITY: u32;
`;

export const SKYLINE_PUBLISH_BODY = /* wgsl */ `
  let valid = sortedKeys[sortedKeysOffset + index] != 0xffffffffu;
  if (valid && index < CAPACITY) {
    candidates[candidatesOffset + index] = sortedValues[sortedValuesOffset + index];
  }
  // Exactly one writer: the first invalid rank, or the last requested rank if all are valid.
  var boundary = valid && index + 1u == INVOCATION_COUNT;
  if (!valid) {
    boundary = index == 0u;
    if (index != 0u) { boundary = sortedKeys[sortedKeysOffset + index - 1u] != 0xffffffffu; }
  }
  if (boundary) {
    let required = index + select(0u, 1u, valid);
    requiredCount[requiredCountOffset] = required;
    count[countOffset] = min(required, CAPACITY);
    overflow[overflowOffset] = select(0u, 1u, required > CAPACITY);
  }
`;
