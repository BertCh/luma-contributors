// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getFieldSamplingWGSL} from '../vector-field-common/vector-field-sampling';
import {
  getParticleFootprintParameterValidationWGSL,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_CELLS_PER_STEP,
  PARTICLE_FOOTPRINT_TIME_QUANTA
} from './particle-footprint-parameters';

/** @internal */
export function getParticleFootprintIntegrationWGSL(
  width: number,
  height: number,
  mode: 'direct' | 'composition' | 'map' = 'direct'
): string {
  // Retain the shared four-corner reads, conservative no-data rule and interpolation. The inputs
  // to those reads are derived locally so the float never carries the absolute cell index.
  const sampling = getFieldSamplingWGSL('velocities', width, height)
    .replace(/\bvelocitiesOffset\b/g, 'velocitySliceOffset')
    .replace(
      /fn sampleField\([\s\S]*?(?=  let v00)/,
      /* wgsl */ `
fn sampleField(position: ParticlePosition) -> vec3<f32> {
  let lower = stencilAtStart(position, vec2<f32>(0.0));
  let stencil = getStencilCells(lower);
  let local = vec2<f32>(
    select(position.fraction.x + 0.5, 0.0, position.fraction.x == 0.5),
    select(position.fraction.y + 0.5, 0.0, position.fraction.y == 0.5));
  let fraction = vec2<f32>(
    select(0.0, local.x, lower.x == i32(stencil.x) && stencil.x != stencil.z),
    select(0.0, local.y, lower.y == i32(stencil.y) && stencil.y != stencil.w));
  let column0 = stencil.x;
  let row0 = stencil.y;
  let column1 = stencil.z;
  let row1 = stencil.w;
`
    );
  const dwellWrites = /* wgsl */ `      let exitQuanta = u32(floor(leftAt * durationQuanta + 0.5));
      let bin = binsAt(currentCell);
      addDwell(bin, exitQuanta - entryQuanta);
      if (HAS_FIRST_ARRIVAL) {
        atomicMin(&accumulators[bin + 3u], step * TIME_QUANTA + entryQuanta);
      }
      entryQuanta = exitQuanta;`;
  const chordWrites =
    mode === 'map'
      ? ''
      : mode === 'composition'
        ? /* wgsl */ `      if (deposit) {
${dwellWrites.replace(/^/gm, '  ')}
      }`
        : dwellWrites;
  return /* wgsl */ `
${mode === 'map' ? '' : 'override MAXIMUM_STEPS: u32;\n'}override SLICE_COUNT: u32;
${mode === 'map' ? '' : 'override HAS_FIRST_ARRIVAL: bool;\n'}const TIME_QUANTA: u32 = ${PARTICLE_FOOTPRINT_TIME_QUANTA}u;
const MAXIMUM_CELLS_PER_STEP: u32 = ${GPU_PARTICLE_FOOTPRINT_MAXIMUM_CELLS_PER_STEP}u;
const RELEASED: u32 = 0u;
const ESCAPED: u32 = 1u;
const INVALID: u32 = 2u;
const STEPS: u32 = 3u;
const UNRESOLVED: u32 = 4u;
const CHORD_RESOLVED: u32 = 0u;
var<private> velocitySliceOffset: u32;

struct ParticlePosition {
  cell: vec2<i32>,
  // Signed distance to the nearest face. Negative values are relative to the upper face.
  fraction: vec2<f32>,
}

struct AxisDisplacement {
  shift: i32,
  fraction: f32,
}

struct ParticleDisplacement {
  offset: vec2<f32>,
  // Fraction of the attempted duration used by this offset.
  durationFraction: f32,
}

${sampling}
${IS_FINITE_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${getParticleFootprintParameterValidationWGSL()}

fn getStencilCells(lower: vec2<i32>) -> vec4<u32> {
  let maximum = vec2<i32>(i32(FIELD_WIDTH) - 1, i32(FIELD_HEIGHT) - 1);
  let lowerCell = clamp(lower, vec2<i32>(0), maximum);
  let upperCell = min(lowerCell + vec2<i32>(1), maximum);
  return vec4<u32>(vec2<u32>(lowerCell), vec2<u32>(upperCell));
}

fn stencilAtStart(position: ParticlePosition, offset: vec2<f32>) -> vec2<i32> {
  let fraction = position.fraction;
  let usePreviousColumn = fraction.x >= 0.0 &&
    (fraction.x < 0.5 || offset.x < 0.0);
  let usePreviousRow = fraction.y >= 0.0 &&
    (fraction.y < 0.5 || offset.y < 0.0);
  return position.cell - vec2<i32>(i32(usePreviousColumn), i32(usePreviousRow));
}

fn setVelocitySlice(sliceIndex: u32) {
  velocitySliceOffset = velocitiesOffset + 2u * FIELD_WIDTH * FIELD_HEIGHT * sliceIndex;
}

fn stencilIsUsable(stencil: vec4<u32>, sliceIndex: u32) -> bool {
  setVelocitySlice(sliceIndex);
  return !isNanVelocity(readFieldVelocity(stencil.x, stencil.y)) &&
    !isNanVelocity(readFieldVelocity(stencil.z, stencil.y)) &&
    !isNanVelocity(readFieldVelocity(stencil.x, stencil.w)) &&
    !isNanVelocity(readFieldVelocity(stencil.z, stencil.w));
}

fn sampleSlice(position: ParticlePosition, sliceIndex: u32) -> vec3<f32> {
  setVelocitySlice(sliceIndex);
  return sampleField(position);
}

fn sliceTime(sliceIndex: u32, spacing: f32) -> f32 {
  return f32(sliceIndex) * spacing;
}

fn nearestSlice(time: f32, spacing: f32) -> u32 {
  return min(u32(floor(time / spacing + 0.5)), SLICE_COUNT - 1u);
}

// The interval immediately before time uses this upper slice. SLICE_COUNT denotes the
// hold after the newest timestamp. Zero denotes the hold before the oldest timestamp.
fn chordUpperSlice(time: f32, spacing: f32) -> u32 {
  if (SLICE_COUNT == 1u || time <= 0.0) { return 0u; }
  if (time > sliceTime(SLICE_COUNT - 1u, spacing)) { return SLICE_COUNT; }
  let nearest = nearestSlice(time, spacing);
  return select(nearest, nearest + 1u, time > sliceTime(nearest, spacing));
}

fn sampleVelocity(position: ParticlePosition, time: f32, spacing: f32) -> vec3<f32> {
  if (SLICE_COUNT == 1u || time <= 0.0) {
    return sampleSlice(position, 0u);
  }
  let lastSlice = SLICE_COUNT - 1u;
  if (time >= sliceTime(lastSlice, spacing)) {
    return sampleSlice(position, lastSlice);
  }
  let nearest = nearestSlice(time, spacing);
  let nearestTime = sliceTime(nearest, spacing);
  if (time == nearestTime) {
    return sampleSlice(position, nearest);
  }
  var lower = nearest;
  if (time < nearestTime) {
    lower -= 1u;
  }
  let earlierTime = sliceTime(lower, spacing);
  let laterTime = sliceTime(lower + 1u, spacing);
  let fraction = (time - earlierTime) / (laterTime - earlierTime);
  let earlier = sampleSlice(position, lower);
  let later = sampleSlice(position, lower + 1u);
  if (earlier.z == 0.0 || later.z == 0.0) {
    return vec3<f32>(0.0);
  }
  let velocity = earlier.xy * (1.0 - fraction) + later.xy * fraction;
  return vec3<f32>(velocity.x, velocity.y, 1.0);
}

fn inside(cell: vec2<i32>) -> bool {
  return all(cell >= vec2<i32>(0)) &&
    cell.x < i32(FIELD_WIDTH) && cell.y < i32(FIELD_HEIGHT);
}

fn velocityIsUsable(velocity: vec3<f32>) -> bool {
  return velocity.z != 0.0 && isFiniteValue(velocity.x) && isFiniteValue(velocity.y);
}

fn getDisplacement(velocity: vec2<f32>, duration: f32) -> ParticleDisplacement {
  // Limit the major-axis displacement to a distance strictly beyond any possible in-grid
  // landing. Scale its duration with it so clipping keeps the same time at each crossed face.
  // Eight pixels keep distance/speed normal even for the largest finite float32 velocity.
  let distance = f32(max(8u, max(FIELD_WIDTH, FIELD_HEIGHT) + 1u));
  let speed = max(abs(velocity.x), abs(velocity.y));
  if (speed > 1.0) {
    let outsideDuration = distance / speed;
    if (duration > outsideDuration) {
      return ParticleDisplacement((-velocity / speed) * distance, outsideDuration / duration);
    }
  } else if (duration > distance && speed > distance / duration) {
    let outsideDuration = distance / speed;
    return ParticleDisplacement((-velocity / speed) * distance, outsideDuration / duration);
  }
  return ParticleDisplacement(-duration * velocity, 1.0);
}

fn displaceAxis(fraction: f32, offset: f32) -> AxisDisplacement {
  // Subtract the truncated part first. Both this subtraction and removing a signed unit from
  // a remainder above half a cell are exact for these bounded offsets.
  let whole = trunc(offset);
  let remainderFromWhole = offset - whole;
  let nearestUnit = select(0.0, sign(remainderFromWhole), abs(remainderFromWhole) > 0.5);
  let remainder = remainderFromWhole - nearestUnit;
  var anchor = i32(whole) + i32(nearestUnit) + i32(fraction < 0.0);
  let rounded = fraction + remainder;
  var local = rounded;
  // A sum rounded to an integer face can hide the side of the actual landing. Recover the
  // discarded residual from the float bits so GPU reassociation cannot erase it.
  if (rounded > 0.5) {
    anchor += 1;
    let residual = getAdditionRoundingError(fraction, remainder, rounded);
    local = select(rounded - 1.0 + residual, residual, rounded == 1.0);
  } else if (rounded <= -0.5) {
    anchor -= 1;
    let residual = getAdditionRoundingError(fraction, remainder, rounded);
    local = select(rounded + 1.0 + residual, residual, rounded == -1.0);
  }
  if (local == -0.5) {
    anchor -= 1;
    local = 0.5;
  }
  return AxisDisplacement(anchor - i32(local < 0.0), local);
}

fn displace(position: ParticlePosition, offset: vec2<f32>) -> ParticlePosition {
  let column = displaceAxis(position.fraction.x, offset.x);
  let row = displaceAxis(position.fraction.y, offset.y);
  return ParticlePosition(position.cell + vec2<i32>(column.shift, row.shift),
    vec2<f32>(column.fraction, row.fraction));
}

${
  mode !== 'map'
    ? /* wgsl */ `fn binsAt(cell: vec2<i32>) -> u32 {
  return accumulatorsOffset + (u32(cell.y) * FIELD_WIDTH + u32(cell.x)) *
    select(3u, 4u, HAS_FIRST_ARRIVAL);
}

fn recordVisit(cell: vec2<i32>, arrivalStep: u32) {
  let bin = binsAt(cell);
  atomicAdd(&accumulators[bin], 1u);
  if (HAS_FIRST_ARRIVAL) {
    atomicMin(&accumulators[bin + 3u], arrivalStep * TIME_QUANTA);
  }
}`
    : ''
}

fn faceTime(distance: f32, displacement: f32) -> f32 {
  let magnitude = abs(displacement);
  if (magnitude == 0.0 || distance > magnitude) {
    return 2.0;
  }
  return distance / magnitude;
}

${
  mode !== 'map'
    ? /* wgsl */ `fn addDwell(bin: u32, quanta: u32) {
  if (quanta != 0u) {
    // uint32 visit budget times TIME_QUANTA needs at most 48 bits. Each wrapped low-word
    // addition identifies its own carry. The two atomic words are read only after this pass.
    let previous = atomicAdd(&accumulators[bin + 1u], quanta);
    if (previous > 0xffffffffu - quanta) {
      atomicAdd(&accumulators[bin + 2u], 1u);
    }
  }
}`
    : ''
}

fn accumulateChord(
  position: ParticlePosition, movement: ParticleDisplacement, step: u32,
  attemptedFraction: f32, duration: f32, stepTime: f32, spacing: f32${mode === 'composition' ? ', deposit: bool' : ''}
) -> u32 {
  let offset = movement.offset;
  let durationFraction = attemptedFraction * movement.durationFraction;
  let durationQuanta = f32(TIME_QUANTA) * durationFraction;
  let chordDuration = duration * durationFraction;
  let forward = vec2<i32>(i32(offset.x > 0.0), i32(offset.y > 0.0));
  let direction = vec2<i32>(select(-1, 1, offset.x > 0.0), select(-1, 1, offset.y > 0.0));
  let fraction = position.fraction;
  let anchor = position.cell + vec2<i32>(i32(fraction.x < 0.0), i32(fraction.y < 0.0));
  // At a face, choose the cell entered by the open chord interval.
  var currentCell = position.cell - vec2<i32>(
    i32(fraction.x == 0.0 && offset.x < 0.0), i32(fraction.y == 0.0 && offset.y < 0.0));
  var lowerStencil = stencilAtStart(position, offset);
  var upperSlice = chordUpperSlice(stepTime, spacing);
  var enteredAt = 0.0;
  var entryQuanta = 0u;
  var cellIntervals = 0u;
  var countedCell = false;
  // Each cell adds at most two center planes, and the chord can cross each slice time once.
  // contract-allow: single-invocation chord traversal is limited by MAXIMUM_CELLS_PER_STEP and SLICE_COUNT.
  for (var interval = 0u; interval < 3u * MAXIMUM_CELLS_PER_STEP + SLICE_COUNT; interval += 1u) {
    if (!inside(currentCell)) { return CHORD_RESOLVED; }
    let faceOffset = vec2<f32>(currentCell - anchor + forward) - fraction;
    let columnTime = faceTime(abs(faceOffset.x), offset.x);
    let rowTime = faceTime(abs(faceOffset.y), offset.y);
    let centerOffset = (vec2<f32>(lowerStencil - anchor + forward) +
      vec2<f32>(0.5)) - fraction;
    let columnCenterTime = faceTime(abs(centerOffset.x), offset.x);
    let rowCenterTime = faceTime(abs(centerOffset.y), offset.y);
    let lowerSlice = max(upperSlice, 1u) - 1u;
    var sliceBoundary = 2.0;
    if (upperSlice != 0u) {
      sliceBoundary = faceTime(stepTime - sliceTime(lowerSlice, spacing), chordDuration);
    }
    let nextFace = min(columnTime, rowTime);
    let nextCenter = min(columnCenterTime, rowCenterTime);
    let leftAt = min(1.0, min(nextFace, min(nextCenter, sliceBoundary)));
    if (leftAt > enteredAt) {
      if (!countedCell) {
        if (cellIntervals == MAXIMUM_CELLS_PER_STEP) { return UNRESOLVED; }
        cellIntervals += 1u;
        countedCell = true;
      }
      let laterSlice = min(upperSlice, SLICE_COUNT - 1u);
      let stencil = getStencilCells(lowerStencil);
      if (!stencilIsUsable(stencil, lowerSlice) ||
          (laterSlice != lowerSlice && !stencilIsUsable(stencil, laterSlice))) {
        return INVALID;
      }
${chordWrites}
      enteredAt = leftAt;
    }
    if (leftAt >= 1.0) { return CHORD_RESOLVED; }
    if (leftAt == nextFace) {
      currentCell += vec2<i32>(
        select(0, direction.x, columnTime == leftAt),
        select(0, direction.y, rowTime == leftAt));
      countedCell = false;
      if (!inside(currentCell)) { return CHORD_RESOLVED; }
    }
    lowerStencil += vec2<i32>(
      select(0, direction.x, columnCenterTime == leftAt),
      select(0, direction.y, rowCenterTime == leftAt));
    if (leftAt == sliceBoundary) { upperSlice -= 1u; }
  }
  return UNRESOLVED;
}

${
  mode !== 'map'
    ? /* wgsl */ `fn publishChordResult(result: u32, exitsGrid: bool) {
  if (exitsGrid && result != INVALID) {
    atomicAdd(&counters[countersOffset + ESCAPED], 1u);
  }
  if (result != CHORD_RESOLVED) {
    atomicAdd(&counters[countersOffset + result], 1u);
  }
}`
    : ''
}
`;
}

/** @internal */
export function getParticleFootprintIntegrationBody(
  fromMask: boolean,
  hasOriginAttribution = false,
  hasComposition = false
): string {
  return /* wgsl */ `
  ${hasOriginAttribution ? 'endpoints[endpointsOffset + index] = ENDPOINT_NO_RELEASE;' : ''}
${hasComposition ? '  initializeFootprintComposition(index);\n' : ''}  if (!parametersAreValid()) { return; }
  let duration = parameters[parametersOffset];
  let startTime = max(0.0, parameters[parametersOffset + 1u]);
  let sliceSpacing = parameters[parametersOffset + 2u];
  ${
    fromMask
      ? /* wgsl */ `
  let selectedCount = maskCount[maskCountOffset];
  if (selectedCount == 0u) { return; }
  let receptorCell = receptors[receptorsOffset + index % selectedCount];`
      : /* wgsl */ `
  let receptorCell = receptors[receptorsOffset + index];`
  }
  if (receptorCell >= FIELD_WIDTH * FIELD_HEIGHT) {
    atomicAdd(&counters[countersOffset + INVALID], 1u);
    return;
  }
  atomicAdd(&counters[countersOffset + RELEASED], 1u);
  ${hasOriginAttribution ? 'endpoints[endpointsOffset + index] = ENDPOINT_UNKNOWN;' : ''}

  let seedColumn = receptorCell % FIELD_WIDTH;
  let seedRow = (receptorCell - seedColumn) / FIELD_WIDTH;
  var position = ParticlePosition(vec2<i32>(i32(seedColumn), i32(seedRow)), vec2<f32>(0.5));
  var velocity = sampleVelocity(position, startTime, sliceSpacing);
  if (!velocityIsUsable(velocity)) {
    atomicAdd(&counters[countersOffset + INVALID], 1u);
    return;
  }

  var steps = 0u;
  recordVisit(position.cell, 0u);
  ${
    hasOriginAttribution
      ? /* wgsl */ `
  if (MAXIMUM_STEPS == 0u) {
    endpoints[endpointsOffset + index] = receptorCell;
  }`
      : ''
  }
  ${
    hasComposition
      ? /* wgsl */ `
  var composition = composeFootprint(position, startTime, duration, sliceSpacing);
  var fallbackResolved = !composition.valid && MAXIMUM_STEPS == 0u;`
      : ''
  }
  // contract-allow: single-invocation MAXIMUM_STEPS is limited by GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS.
  for (var step = 0u; step < MAXIMUM_STEPS; step += 1u) {
    steps = step + 1u;
    let stepTime = startTime - f32(step) * duration;
${
  hasComposition
    ? /* wgsl */ `    if (composition.valid) {
      let mapStep = sampleFootprintShortMap(position, step);
      let movement = ParticleDisplacement(mapStep.offset, 1.0);
      let landing = displace(position, movement.offset);
      let result = accumulateChord(position, movement, step, 1.0, duration, stepTime, sliceSpacing, true);
      if (result != CHORD_RESOLVED || !inside(landing.cell)) {
        composition.valid = false;
        atomicAdd(&counters[countersOffset + UNRESOLVED], 1u);
        break;
      }
      recordVisit(landing.cell, steps);
      position = landing;
      ${
        hasOriginAttribution
          ? /* wgsl */ `
      if (steps == MAXIMUM_STEPS) {
        endpoints[endpointsOffset + index] = u32(landing.cell.y) * FIELD_WIDTH + u32(landing.cell.x);
      }`
          : ''
      }
      continue;
    }
`
    : ''
}    let predictor = getDisplacement(velocity.xy, 0.5 * duration);
    let midpoint = displace(position, predictor.offset);
    if (!inside(midpoint.cell)) {
      let result = accumulateChord(position, predictor, step, 0.5, duration, stepTime, sliceSpacing${hasComposition ? ', true' : ''});
      publishChordResult(result, true);
${hasComposition ? '      fallbackResolved = result == CHORD_RESOLVED;\n' : ''}      ${
    hasOriginAttribution
      ? /* wgsl */ `
      if (result == CHORD_RESOLVED) {
        endpoints[endpointsOffset + index] = ENDPOINT_OUTSIDE;
      }`
      : ''
  }
      break;
    }
    let middleTime = max(0.0, startTime - (f32(step) + 0.5) * duration);
    let midpointVelocity = sampleVelocity(midpoint, middleTime, sliceSpacing);
    if (!velocityIsUsable(midpointVelocity)) {
      atomicAdd(&counters[countersOffset + INVALID], 1u);
      break;
    }
    let movement = getDisplacement(midpointVelocity.xy, duration);
    let landing = displace(position, movement.offset);
    let exitsGrid = !inside(landing.cell);
    let result = accumulateChord(position, movement, step, 1.0, duration, stepTime, sliceSpacing${hasComposition ? ', true' : ''});
    publishChordResult(result, exitsGrid);
    if (exitsGrid || result != CHORD_RESOLVED) {
${hasComposition ? '      fallbackResolved = exitsGrid && result == CHORD_RESOLVED;\n' : ''}      ${
    hasOriginAttribution
      ? /* wgsl */ `
      if (exitsGrid && result == CHORD_RESOLVED) {
        endpoints[endpointsOffset + index] = ENDPOINT_OUTSIDE;
      }`
      : ''
  }
      break;
    }
    let landingTime = max(0.0, startTime - f32(steps) * duration);
    velocity = sampleVelocity(landing, landingTime, sliceSpacing);
    if (!velocityIsUsable(velocity)) {
      atomicAdd(&counters[countersOffset + INVALID], 1u);
      break;
    }
    recordVisit(landing.cell, steps);
    position = landing;
${hasComposition ? '    fallbackResolved = steps == MAXIMUM_STEPS;\n' : ''}    ${
    hasOriginAttribution
      ? /* wgsl */ `
    if (steps == MAXIMUM_STEPS) {
      endpoints[endpointsOffset + index] = u32(landing.cell.y) * FIELD_WIDTH + u32(landing.cell.x);
    }`
      : ''
  }
  }
  atomicMax(&counters[countersOffset + STEPS], steps);
${
  hasComposition
    ? /* wgsl */ `  if (fallbackResolved) {
    atomicAdd(&counters[countersOffset + COMPOSITION_FALLBACK], 1u);
  }
  storeFootprintComposition(index, composition);
`
    : ''
}`;
}
