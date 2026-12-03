// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS,
  GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH,
  PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER,
  PARTICLE_FOOTPRINT_COMPOSITION_ROWS_PER_PARTICLE
} from './particle-footprint-parameters';

/** @internal The same interior midpoint step used to build short maps and to check queries. */
export const PARTICLE_FOOTPRINT_STEP_PREVIEW_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
struct FootprintStepPreview {
  landing: ParticlePosition,
  offset: vec2<f32>,
  valid: bool,
}

fn previewFootprintStep(
  position: ParticlePosition, step: u32, startTime: f32, duration: f32, spacing: f32
) -> FootprintStepPreview {
  let stepTime = max(0.0, startTime - f32(step) * duration);
  let velocity = sampleVelocity(position, stepTime, spacing);
  var preview: FootprintStepPreview;
  if (!velocityIsUsable(velocity)) { return preview; }
  let predictor = getDisplacement(velocity.xy, 0.5 * duration);
  let midpoint = displace(position, predictor.offset);
  if (!inside(midpoint.cell)) { return preview; }
  let middleTime = max(0.0, startTime - (f32(step) + 0.5) * duration);
  let midpointVelocity = sampleVelocity(midpoint, middleTime, spacing);
  if (!velocityIsUsable(midpointVelocity)) { return preview; }
  let movement = getDisplacement(midpointVelocity.xy, duration);
  preview.offset = movement.offset;
  preview.landing = displace(position, movement.offset);
  if (movement.durationFraction != 1.0 || !inside(preview.landing.cell)) { return preview; }
  let landingTime = max(0.0, startTime - f32(step + 1u) * duration);
  preview.valid = velocityIsUsable(sampleVelocity(preview.landing, landingTime, spacing));
  return preview;
}
`;

/** @internal One invocation per (step, lattice center), with no raster writes. */
export const BUILD_PARTICLE_FOOTPRINT_SHORT_MAP_BODY = /* wgsl */ `
  let word = compositionStateOffset + SHORT_MAP_WORD_OFFSET + 2u * index;
  compositionState[word] = getNaN();
  compositionState[word + 1u] = getNaN();
  if (!parametersAreValid()) { return; }
  let cellCount = FIELD_WIDTH * FIELD_HEIGHT;
  let step = index / cellCount;
  let cell = index % cellCount;
  let position = ParticlePosition(vec2<i32>(i32(cell % FIELD_WIDTH), i32(cell / FIELD_WIDTH)),
    vec2<f32>(0.5));
  let duration = parameters[parametersOffset];
  let startTime = max(0.0, parameters[parametersOffset + 1u]);
  let spacing = parameters[parametersOffset + 2u];
  let preview = previewFootprintStep(position, step, startTime, duration, spacing);
  if (!preview.valid) { return; }
  let stepTime = startTime - f32(step) * duration;
  let movement = ParticleDisplacement(preview.offset, 1.0);
  if (accumulateChord(position, movement, step, 1.0, duration, stepTime, spacing) != CHORD_RESOLVED) {
    return;
  }
  compositionState[word] = preview.offset.x;
  compositionState[word + 1u] = preview.offset.y;
`;

/** @internal */
export const COMPOSE_PARTICLE_FOOTPRINT_WGSL = /* wgsl */ `
${PARTICLE_FOOTPRINT_STEP_PREVIEW_WGSL}
const COMPOSITION_FALLBACK: u32 = ${PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER}u;
const COMPOSITION_ROW_WORDS: u32 = ${2 * PARTICLE_FOOTPRINT_COMPOSITION_ROWS_PER_PARTICLE}u;

struct FootprintShortMapSample {
  offset: vec2<f32>,
  jacobian: mat2x2<f32>,
  valid: bool,
}

struct FootprintComposition {
  position: vec2<f32>,
  jacobian: mat2x2<f32>,
  errorEstimate: f32,
  valid: bool,
}

fn pixelAnchor(position: ParticlePosition) -> vec2<i32> {
  return position.cell + vec2<i32>(i32(position.fraction.x < 0.0), i32(position.fraction.y < 0.0));
}

fn isFiniteFootprintVector(value: vec2<f32>) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}

fn readFootprintShortMap(cell: vec2<i32>, step: u32) -> vec2<f32> {
  let row = (step * FIELD_HEIGHT + u32(cell.y)) * FIELD_WIDTH + u32(cell.x);
  let word = compositionStateOffset + SHORT_MAP_WORD_OFFSET + 2u * row;
  return vec2<f32>(compositionState[word], compositionState[word + 1u]);
}

fn sampleFootprintShortMap(position: ParticlePosition, step: u32) -> FootprintShortMapSample {
  let lower = stencilAtStart(position, vec2<f32>(0.0));
  let last = vec2<i32>(i32(FIELD_WIDTH) - 1, i32(FIELD_HEIGHT) - 1);
  let firstCell = clamp(lower, vec2<i32>(0), last);
  let secondCell = clamp(lower + vec2<i32>(1), vec2<i32>(0), last);
  let local = select(position.fraction + vec2<f32>(0.5), vec2<f32>(0.0),
    position.fraction == vec2<f32>(0.5));
  let fraction = select(local, vec2<f32>(0.0), firstCell == secondCell);
  let lowerLeft = readFootprintShortMap(firstCell, step);
  let lowerRight = readFootprintShortMap(vec2<i32>(secondCell.x, firstCell.y), step);
  let upperLeft = readFootprintShortMap(vec2<i32>(firstCell.x, secondCell.y), step);
  let upperRight = readFootprintShortMap(secondCell, step);
  var result: FootprintShortMapSample;
  if (!isFiniteFootprintVector(lowerLeft) || !isFiniteFootprintVector(lowerRight) ||
      !isFiniteFootprintVector(upperLeft) || !isFiniteFootprintVector(upperRight)) {
    return result;
  }
  let lowerDelta = lowerRight - lowerLeft;
  let upperDelta = upperRight - upperLeft;
  let leftDelta = upperLeft - lowerLeft;
  let rightDelta = upperRight - lowerRight;
  let lowerOffset = lowerLeft + fraction.x * lowerDelta;
  let upperOffset = upperLeft + fraction.x * upperDelta;
  result.offset = lowerOffset + fraction.y * (upperOffset - lowerOffset);
  // F(p) = p + displacement(p). A clamped axis has equal corners and zero displacement
  // derivative. At center lines the stencil chooses the polynomial on the increasing side.
  let column = vec2<f32>(1.0, 0.0) + lowerDelta + fraction.y * (upperDelta - lowerDelta);
  let row = vec2<f32>(0.0, 1.0) + leftDelta + fraction.x * (rightDelta - leftDelta);
  result.jacobian = mat2x2<f32>(column, row);
  result.valid = isFiniteFootprintVector(result.offset);
  return result;
}

fn footprintPositionDiscrepancy(
  candidate: ParticlePosition, direct: ParticlePosition,
  candidateOffset: vec2<f32>, directOffset: vec2<f32>
) -> f32 {
  let anchorGap = vec2<f32>(pixelAnchor(candidate) - pixelAnchor(direct));
  let localGap = candidate.fraction - direct.fraction;
  let offsetGap = candidateOffset - directOffset;
  // The integer difference is exactly representable. Allow for the float differences,
  // additions and the final guard addition, preserving zero when all inputs coincide.
  let guard = (abs(anchorGap) + abs(offsetGap) + vec2<f32>(1.0)) * 4.76837158203125e-7;
  let equal = vec2<bool>(
    anchorGap.x == 0.0 && candidate.fraction.x == direct.fraction.x &&
      candidateOffset.x == directOffset.x,
    anchorGap.y == 0.0 && candidate.fraction.y == direct.fraction.y &&
      candidateOffset.y == directOffset.y);
  let component = select(abs(anchorGap + (localGap + offsetGap)) + guard, vec2<f32>(0.0), equal);
  return max(component.x, component.y);
}

fn composeFootprint(
  seed: ParticlePosition, startTime: f32, duration: f32, spacing: f32
) -> FootprintComposition {
  var result = FootprintComposition(vec2<f32>(getNaN()),
    mat2x2<f32>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0)), getNaN(), false);
  let maximumError = parameters[parametersOffset + ${GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH}u];
  let errorMagnitude = bitcast<u32>(maximumError) & 0x7fffffffu;
  if (!isFiniteValue(maximumError) ||
      (errorMagnitude != 0u && errorMagnitude < 0x00800000u) ||
      maximumError < 0.0 || maximumError > ${GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS}.0) {
    return result;
  }
  var position = seed;
  var directPosition = seed;
  var peakError = 0.0;
  // contract-allow: single-invocation MAXIMUM_STEPS is limited by GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS.
  for (var step = 0u; step < MAXIMUM_STEPS; step += 1u) {
    let shortMap = sampleFootprintShortMap(position, step);
    if (!shortMap.valid) { return result; }
    let landing = displace(position, shortMap.offset);
    let directStep = previewFootprintStep(directPosition, step, startTime, duration, spacing);
    if (!inside(landing.cell) || !directStep.valid) { return result; }

    // Both numerical chords are linear over the same full step. Their max-norm gap
    // cannot exceed the larger endpoint gap. Check the endpoint used by the chord walker
    // and the rounded landing inherited by the next step's sampler.
    let chordError = footprintPositionDiscrepancy(
      position, directPosition, shortMap.offset, directStep.offset);
    let landingError = footprintPositionDiscrepancy(
      landing, directStep.landing, vec2<f32>(0.0), vec2<f32>(0.0));
    peakError = max(peakError, max(chordError, landingError));
    result.errorEstimate = peakError;
    if (peakError > maximumError) { return result; }

    let stepTime = startTime - f32(step) * duration;
    let candidateMovement = ParticleDisplacement(shortMap.offset, 1.0);
    let directMovement = ParticleDisplacement(directStep.offset, 1.0);
    let landingTime = max(0.0, startTime - f32(step + 1u) * duration);
    if (!velocityIsUsable(sampleVelocity(landing, landingTime, spacing)) ||
        accumulateChord(position, candidateMovement, step, 1.0, duration, stepTime, spacing, false) != CHORD_RESOLVED ||
        accumulateChord(directPosition, directMovement, step, 1.0, duration, stepTime, spacing, false) != CHORD_RESOLVED) {
      return result;
    }
    let jacobian = shortMap.jacobian * result.jacobian;
    if (!isFiniteFootprintVector(jacobian[0]) || !isFiniteFootprintVector(jacobian[1])) {
      return result;
    }
    result.jacobian = jacobian;
    position = landing;
    directPosition = directStep.landing;
  }
  // Validate the exact float32 pair that will be published before the query deposits any dwell.
  let anchor = vec2<f32>(pixelAnchor(position));
  let encodedPosition = anchor + position.fraction;
  let encodingError = max(
    abs(getAdditionRoundingError(anchor.x, position.fraction.x, encodedPosition.x)),
    abs(getAdditionRoundingError(anchor.y, position.fraction.y, encodedPosition.y)));
  let combinedError = peakError + encodingError;
  // Round the bound outward if adding the encoding error rounded it down.
  let sumResidual = getAdditionRoundingError(peakError, encodingError, combinedError);
  result.errorEstimate = select(combinedError,
    bitcast<f32>(bitcast<u32>(combinedError) + 1u), sumResidual > 0.0);
  if (result.errorEstimate > maximumError ||
      any(vec2<i32>(floor(encodedPosition)) != position.cell)) {
    return result;
  }
  result.position = encodedPosition;
  result.valid = true;
  return result;
}

fn initializeFootprintComposition(query: u32) {
  let word = compositionStateOffset + COMPOSITION_ROW_WORDS * query;
  compositionState[word] = getNaN();
  compositionState[word + 1u] = getNaN();
  compositionState[word + 2u] = getNaN();
  compositionState[word + 3u] = getNaN();
  compositionState[word + 4u] = getNaN();
  compositionState[word + 5u] = getNaN();
  compositionState[word + 6u] = getNaN();
  compositionState[word + 7u] = 0.0;
}

fn storeFootprintComposition(query: u32, result: FootprintComposition) {
  let word = compositionStateOffset + COMPOSITION_ROW_WORDS * query;
  compositionState[word + 6u] = result.errorEstimate;
  if (result.valid) {
    compositionState[word] = result.position.x;
    compositionState[word + 1u] = result.position.y;
    compositionState[word + 2u] = result.jacobian[0].x;
    compositionState[word + 3u] = result.jacobian[0].y;
    compositionState[word + 4u] = result.jacobian[1].x;
    compositionState[word + 5u] = result.jacobian[1].y;
    compositionState[word + 7u] = 1.0;
  }
}
`;
