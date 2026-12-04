import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,c as n,d as r,i,l as a,n as o,o as s,r as c,s as l,t as u,u as d}from"./particle-footprint-parameters-B5MvDCHV.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{n as p}from"./temporal-context-xddVhAJD.js";import{d as m,l as h,n as g,r as _}from"./construction-snapshot-DoJVhTks.js";import{D as v,N as y,O as b,P as x,_ as S,j as C,o as w,v as T,w as E}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as D}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as ee}from"./raster-grid-metadata-DO6MhI3g.js";import{r as te}from"./raster-storage-preflight-7PdhsIKy.js";import{t as O}from"./gpu-compaction-By9Qv3eQ.js";import{p as k,r as A}from"./wgsl-common-BKrfDSni.js";import{s as j,u as M}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as ne}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as N}from"./vector-field-sampling-KzXxZj8z.js";import{t as P}from"./gpu-histogram-DnBGJTMB.js";import{n as F}from"./define-run-CmSjKmXo.js";import{M as re,N as I,V as L}from"./pointer-overlay-BrluZLp7.js";import{os as R}from"./entry-preview-BpX85BBF.js";function z(e,t){return 4*e+t}function ie(t,n,r,i,a){e(t,n&&typeof n==`object`,`output.composition must contain caller-owned per-release destinations`);let o=g(n,[`positions`,`jacobian`,`errorEstimate`,`validity`,`status`]);e(t,r.length>=8,`parameters must hold at least 8 float32 rows with output.composition`),b(t,`grid cell count * maximumSteps + 4 * release particle count with output.composition`,z(i,a),u);let s={};for(let[e,n]of[[`positions`,`float32x2`],[`jacobian`,`float32x4`],[`errorEstimate`,`float32`],[`validity`,`uint32`]]){let r=`output.composition.${e}`,a=o[e];C(a,[n],t,r),y(t,r,a,i),s[r]=a}e(t,o.status&&typeof o.status==`object`,`output.composition.status must contain the one-row uint32 uncertainCount destination`);let c=_(t,o.status,[`uncertainCount`],`output.composition.status`),l=`output.composition.status.uncertainCount`;return C(c.uncertainCount,[`uint32`],t,l),y(t,l,c.uncertainCount,1),s[l]=c.uncertainCount,{output:Object.freeze({...o,status:c}),views:s}}var B=`
${A}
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
`,V=`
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
`,H=`
${B}
const COMPOSITION_FALLBACK: u32 = 5u;
const COMPOSITION_ROW_WORDS: u32 = 8u;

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
  let maximumError = parameters[parametersOffset + 7u];
  let errorMagnitude = bitcast<u32>(maximumError) & 0x7fffffffu;
  if (!isFiniteValue(maximumError) ||
      (errorMagnitude != 0u && errorMagnitude < 0x00800000u) ||
      maximumError < 0.0 || maximumError > ${o}.0) {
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
`;function U(e,t,n=`direct`){let r=N(`velocities`,e,t).replace(/\bvelocitiesOffset\b/g,`velocitySliceOffset`).replace(/fn sampleField\([\s\S]*?(?=  let v00)/,`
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
`),i=`      let exitQuanta = u32(floor(leftAt * durationQuanta + 0.5));
      let bin = binsAt(currentCell);
      addDwell(bin, exitQuanta - entryQuanta);
      if (HAS_FIRST_ARRIVAL) {
        atomicMin(&accumulators[bin + 3u], step * TIME_QUANTA + entryQuanta);
      }
      entryQuanta = exitQuanta;`,a=n===`map`?``:n===`composition`?`      if (deposit) {
${i.replace(/^/gm,`  `)}
      }`:i;return`
${n===`map`?``:`override MAXIMUM_STEPS: u32;
`}override SLICE_COUNT: u32;
${n===`map`?``:`override HAS_FIRST_ARRIVAL: bool;
`}const TIME_QUANTA: u32 = ${l}u;
const MAXIMUM_CELLS_PER_STEP: u32 = 256u;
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

${r}
${k}
${ne}
${d()}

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

${n===`map`?``:`fn binsAt(cell: vec2<i32>) -> u32 {
  return accumulatorsOffset + (u32(cell.y) * FIELD_WIDTH + u32(cell.x)) *
    select(3u, 4u, HAS_FIRST_ARRIVAL);
}

fn recordVisit(cell: vec2<i32>, arrivalStep: u32) {
  let bin = binsAt(cell);
  atomicAdd(&accumulators[bin], 1u);
  if (HAS_FIRST_ARRIVAL) {
    atomicMin(&accumulators[bin + 3u], arrivalStep * TIME_QUANTA);
  }
}`}

fn faceTime(distance: f32, displacement: f32) -> f32 {
  let magnitude = abs(displacement);
  if (magnitude == 0.0 || distance > magnitude) {
    return 2.0;
  }
  return distance / magnitude;
}

${n===`map`?``:`fn addDwell(bin: u32, quanta: u32) {
  if (quanta != 0u) {
    // uint32 visit budget times TIME_QUANTA needs at most 48 bits. Each wrapped low-word
    // addition identifies its own carry. The two atomic words are read only after this pass.
    let previous = atomicAdd(&accumulators[bin + 1u], quanta);
    if (previous > 0xffffffffu - quanta) {
      atomicAdd(&accumulators[bin + 2u], 1u);
    }
  }
}`}

fn accumulateChord(
  position: ParticlePosition, movement: ParticleDisplacement, step: u32,
  attemptedFraction: f32, duration: f32, stepTime: f32, spacing: f32${n===`composition`?`, deposit: bool`:``}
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
${a}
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

${n===`map`?``:`fn publishChordResult(result: u32, exitsGrid: bool) {
  if (exitsGrid && result != INVALID) {
    atomicAdd(&counters[countersOffset + ESCAPED], 1u);
  }
  if (result != CHORD_RESOLVED) {
    atomicAdd(&counters[countersOffset + result], 1u);
  }
}`}
`}function W(e,t=!1,n=!1){return`
  ${t?`endpoints[endpointsOffset + index] = ENDPOINT_NO_RELEASE;`:``}
${n?`  initializeFootprintComposition(index);
`:``}  if (!parametersAreValid()) { return; }
  let duration = parameters[parametersOffset];
  let startTime = max(0.0, parameters[parametersOffset + 1u]);
  let sliceSpacing = parameters[parametersOffset + 2u];
  ${e?`
  let selectedCount = maskCount[maskCountOffset];
  if (selectedCount == 0u) { return; }
  let receptorCell = receptors[receptorsOffset + index % selectedCount];`:`
  let receptorCell = receptors[receptorsOffset + index];`}
  if (receptorCell >= FIELD_WIDTH * FIELD_HEIGHT) {
    atomicAdd(&counters[countersOffset + INVALID], 1u);
    return;
  }
  atomicAdd(&counters[countersOffset + RELEASED], 1u);
  ${t?`endpoints[endpointsOffset + index] = ENDPOINT_UNKNOWN;`:``}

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
  ${t?`
  if (MAXIMUM_STEPS == 0u) {
    endpoints[endpointsOffset + index] = receptorCell;
  }`:``}
  ${n?`
  var composition = composeFootprint(position, startTime, duration, sliceSpacing);
  var fallbackResolved = !composition.valid && MAXIMUM_STEPS == 0u;`:``}
  // contract-allow: single-invocation MAXIMUM_STEPS is limited by GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS.
  for (var step = 0u; step < MAXIMUM_STEPS; step += 1u) {
    steps = step + 1u;
    let stepTime = startTime - f32(step) * duration;
${n?`    if (composition.valid) {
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
      ${t?`
      if (steps == MAXIMUM_STEPS) {
        endpoints[endpointsOffset + index] = u32(landing.cell.y) * FIELD_WIDTH + u32(landing.cell.x);
      }`:``}
      continue;
    }
`:``}    let predictor = getDisplacement(velocity.xy, 0.5 * duration);
    let midpoint = displace(position, predictor.offset);
    if (!inside(midpoint.cell)) {
      let result = accumulateChord(position, predictor, step, 0.5, duration, stepTime, sliceSpacing${n?`, true`:``});
      publishChordResult(result, true);
${n?`      fallbackResolved = result == CHORD_RESOLVED;
`:``}      ${t?`
      if (result == CHORD_RESOLVED) {
        endpoints[endpointsOffset + index] = ENDPOINT_OUTSIDE;
      }`:``}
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
    let result = accumulateChord(position, movement, step, 1.0, duration, stepTime, sliceSpacing${n?`, true`:``});
    publishChordResult(result, exitsGrid);
    if (exitsGrid || result != CHORD_RESOLVED) {
${n?`      fallbackResolved = exitsGrid && result == CHORD_RESOLVED;
`:``}      ${t?`
      if (exitsGrid && result == CHORD_RESOLVED) {
        endpoints[endpointsOffset + index] = ENDPOINT_OUTSIDE;
      }`:``}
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
${n?`    fallbackResolved = steps == MAXIMUM_STEPS;
`:``}    ${t?`
    if (steps == MAXIMUM_STEPS) {
      endpoints[endpointsOffset + index] = u32(landing.cell.y) * FIELD_WIDTH + u32(landing.cell.x);
    }`:``}
  }
  atomicMax(&counters[countersOffset + STEPS], steps);
${n?`  if (fallbackResolved) {
    atomicAdd(&counters[countersOffset + COMPOSITION_FALLBACK], 1u);
  }
  storeFootprintComposition(index, composition);
`:``}`}function G(e,t,n,r,i,a,o,c){return j(e,{id:`${t}-build-short-maps`,operation:s,invocationCount:n*r*c.MAXIMUM_STEPS,bindings:[{name:`velocities`,view:i,type:`f32`,access:`read`},{name:`parameters`,view:a,type:`f32`,access:`read`},{name:`compositionState`,view:o,type:`f32`,access:`read_write`}],declarations:U(n,r,`map`)+`override SHORT_MAP_WORD_OFFSET: u32;
`+B,constants:{SLICE_COUNT:c.SLICE_COUNT,SHORT_MAP_WORD_OFFSET:c.SHORT_MAP_WORD_OFFSET},body:V})}function K(e,t,n,r,i,a){return j(e,{id:`${t}-publish-composition`,operation:s,invocationCount:r,bindings:[{name:`compositionState`,view:i,type:`f32`,access:`read`},{name:`counters`,view:a,type:`u32`,access:`read`},{name:`positions`,view:n.positions,type:`f32`,access:`read_write`},{name:`jacobian`,view:n.jacobian,type:`f32`,access:`read_write`},{name:`errorEstimate`,view:n.errorEstimate,type:`f32`,access:`read_write`},{name:`validity`,view:n.validity,type:`u32`,access:`read_write`},{name:`uncertainCount`,view:n.status.uncertainCount,type:`u32`,access:`read_write`}],body:`
  let word = compositionStateOffset + 8u * index;
  let positionWord = positionsOffset + 2u * index;
  positions[positionWord] = compositionState[word];
  positions[positionWord + 1u] = compositionState[word + 1u];
  let jacobianWord = jacobianOffset + 4u * index;
  jacobian[jacobianWord] = compositionState[word + 2u];
  jacobian[jacobianWord + 1u] = compositionState[word + 3u];
  jacobian[jacobianWord + 2u] = compositionState[word + 4u];
  jacobian[jacobianWord + 3u] = compositionState[word + 5u];
  errorEstimate[errorEstimateOffset + index] = compositionState[word + 6u];
  validity[validityOffset + index] = u32(compositionState[word + 7u]);
  if (index == 0u) {
    uncertainCount[uncertainCountOffset] = counters[countersOffset + 5u];
  }`})}var ae=2,oe=Math.floor(Math.sqrt(w(4,ae))),se=[`unknownCount`,`outOfDomainCount`,`complete`];function ce(e){return e**2+ae}function le(t,n,r){e(t,n&&typeof n==`object`,`originAttribution must contain regionLabels and regionCount`);let{regionLabels:i,regionCount:a}=g(n,[`regionLabels`,`regionCount`]);S(t,`originAttribution.regionCount`,a,1,oe),e(t,i&&typeof i==`object`,`originAttribution.regionLabels must be a named uint32 buffer raster band`);let o=g(i,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);e(t,typeof o.id==`string`&&o.id.length>0&&o.format===`uint32`&&o.storage&&typeof o.storage==`object`,`originAttribution.regionLabels must be a named uint32 buffer raster band`);let s=g(o.storage,[`kind`,`values`]);return e(t,s.kind===`buffer`,`originAttribution.regionLabels.storage.kind must be buffer`),e(t,(o.scale===void 0||o.scale===1)&&(o.offset===void 0||o.offset===0),`originAttribution.regionLabels.scale and offset must be 1 and 0`),o.noDataValue!==void 0&&S(t,`originAttribution.regionLabels.noDataValue`,o.noDataValue,0),q(t,`originAttribution.regionLabels.storage.values`,s.values,r),o.validity!==void 0&&q(t,`originAttribution.regionLabels.validity`,o.validity,r),Object.freeze({regionCount:a,regionLabels:Object.freeze({...o,storage:s})})}function ue(t,n,r,i){let a=`output.originAttribution`;e(t,n&&typeof n==`object`,`${a} must contain caller-owned attribution destinations`);let o=g(n,[`transitionCounts`,`originRegionId`,`status`]);e(t,o.status&&typeof o.status==`object`,`${a}.status must contain the named one-row uint32 destinations`);let s=_(t,o.status,se,`${a}.status`);q(t,`${a}.transitionCounts`,o.transitionCounts,r**2),o.originRegionId!==void 0&&q(t,`${a}.originRegionId`,o.originRegionId,i);let c={[`${a}.transitionCounts`]:o.transitionCounts};for(let e of se){let n=`${a}.status.${e}`;q(t,n,s[e],1),c[n]=s[e]}return{output:Object.freeze({...o,status:s}),publishOutputs:c}}function q(e,t,n,r){C(n,[`uint32`],e,t),y(e,t,n,r)}var de=`
const ENDPOINT_UNKNOWN: u32 = 0xffffffffu;
const ENDPOINT_OUTSIDE: u32 = 0xfffffffeu;
const ENDPOINT_NO_RELEASE: u32 = 0xfffffffdu;
`;function fe(e,t,n,r){let{attribution:i,endpoints:a,receptors:o,maskCount:c,footprintComplete:l}=n,{regionCount:u,regionLabels:d}=i,{validity:f,noDataValue:p}=d,{originRegionId:h,status:g,transitionCounts:_}=r,v=u**2,y=ce(u),b=s,x=m(e,`${t}-origin-counts`,`uint32`,y);return[j(e,{id:`${t}-attribute-origins`,operation:b,invocationCount:a.length,bindings:[{name:`endpoints`,view:a,type:`u32`,access:`read_write`},{name:`receptors`,view:o,type:`u32`,access:`read`},...c?[{name:`maskCount`,view:c,type:`u32`,access:`read`}]:[],{name:`regionLabels`,view:d.storage.values,type:`u32`,access:`read`},...f?[{name:`labelValidity`,view:f,type:`u32`,access:`read`}]:[],...h?[{name:`originRegionId`,view:h,type:`u32`,access:`read_write`}]:[]],declarations:`
${de}
override REGION_COUNT: u32;
override MATRIX_LENGTH: u32;

fn readRegionLabel(cell: u32) -> u32 {
  ${f?`if (labelValidity[labelValidityOffset + cell] == 0u) { return ENDPOINT_UNKNOWN; }`:``}
  let label = regionLabels[regionLabelsOffset + cell];
  ${p===void 0?``:`if (label == ${p}u) { return ENDPOINT_UNKNOWN; }`}
  return select(ENDPOINT_UNKNOWN, label, label < REGION_COUNT);
}`,constants:{REGION_COUNT:u,MATRIX_LENGTH:v},body:`
  let particleSlot = endpointsOffset + index;
  let endpoint = endpoints[particleSlot];
  var label = ENDPOINT_UNKNOWN;
  if (endpoint < ENDPOINT_NO_RELEASE) {
    label = readRegionLabel(endpoint);
  }
  ${h?`originRegionId[originRegionIdOffset + index] = label;`:``}
  // Each invocation replaces only its own endpoint with its histogram key.
  var binKey = ENDPOINT_UNKNOWN;
  if (endpoint == ENDPOINT_OUTSIDE) {
    binKey = MATRIX_LENGTH + 1u;
  } else if (endpoint != ENDPOINT_NO_RELEASE) {
    binKey = MATRIX_LENGTH;
    if (label != ENDPOINT_UNKNOWN) {
      // A usable endpoint implies a valid receptor index and a nonempty mask on the mask route.
      let releaseIndex = ${c?`index % maskCount[maskCountOffset]`:`index`};
      let releaseLabel = readRegionLabel(receptors[receptorsOffset + releaseIndex]);
      if (releaseLabel != ENDPOINT_UNKNOWN) {
        binKey = releaseLabel * REGION_COUNT + label;
      }
    }
  }
  endpoints[particleSlot] = binKey;`}),...new P({id:`${t}-origin-histogram`,input:a,output:x,domain:[0,y-1]}).getCommandNodes(e),j(e,{id:`${t}-publish-origins`,operation:b,invocationCount:v,bindings:[{name:`originCounts`,view:x,type:`u32`,access:`read`},{name:`footprintComplete`,view:l,type:`u32`,access:`read`},{name:`transitionCounts`,view:_,type:`u32`,access:`read_write`},{name:`unknownCount`,view:g.unknownCount,type:`u32`,access:`read_write`},{name:`outOfDomainCount`,view:g.outOfDomainCount,type:`u32`,access:`read_write`},{name:`complete`,view:g.complete,type:`u32`,access:`read_write`}],declarations:`override MATRIX_LENGTH: u32;`,constants:{MATRIX_LENGTH:v},body:`
  transitionCounts[transitionCountsOffset + index] = originCounts[originCountsOffset + index];
  if (index == 0u) {
    let unknown = originCounts[originCountsOffset + MATRIX_LENGTH];
    unknownCount[unknownCountOffset] = unknown;
    outOfDomainCount[outOfDomainCountOffset] = originCounts[originCountsOffset + MATRIX_LENGTH + 1u];
    complete[completeOffset] = u32(footprintComplete[footprintCompleteOffset] == 1u && unknown == 0u);
  }`})]}function pe(e,t,n,r){let{grid:i,velocitySlices:a,parameters:o,output:c,release:u,maximumSteps:d,originAttribution:f}=n,p=s,h=i.width*i.height,g=c.firstArrivalTime!==void 0,_=g?4:3,v=c.composition?m(e,`${t}-composition-state`,`float32x2`,z(r,h*d)):void 0,y={MAXIMUM_STEPS:d,SLICE_COUNT:a.length,HAS_FIRST_ARRIVAL:Number(g)},b={SHORT_MAP_WORD_OFFSET:8*r},x=m(e,`${t}-accumulators`,g?`uint32x4`:`uint32x3`,h),S=m(e,`${t}-counters`,`uint32`,5+Number(!!v)),C=m(e,`${t}-velocity-slices`,`float32x2`,h*a.length),w=f?m(e,`${t}-endpoints`,`uint32`,r):void 0,T=[j(e,{id:`${t}-initialize`,operation:p,invocationCount:h,bindings:[{name:`accumulators`,view:x,type:`u32`,access:`read_write`},{name:`counters`,view:S,type:`u32`,access:`read_write`}],body:`
  let bin = accumulatorsOffset + index * ${_}u;
  accumulators[bin] = 0u;
  accumulators[bin + 1u] = 0u;
  accumulators[bin + 2u] = 0u;
  ${g?`accumulators[bin + 3u] = 0xffffffffu;`:``}
  if (index == 0u) {
    counters[countersOffset] = 0u;
    counters[countersOffset + 1u] = 0u;
    counters[countersOffset + 2u] = 0u;
    counters[countersOffset + 3u] = 0u;
    counters[countersOffset + 4u] = 0u;${v?`
    counters[countersOffset + 5u] = 0u;`:``}
  }`})];for(let[n,r]of a.entries()){let i=`${t}-slice-${n}`,{horizontal:a,vertical:s}=r,c=a.validity,l=s.validity;T.push(j(e,{id:`${i}-pack`,operation:p,invocationCount:h,bindings:[{name:`horizontal`,view:a.storage.values,type:`f32`,access:`read`},{name:`vertical`,view:s.storage.values,type:`f32`,access:`read`},...c?[{name:`horizontalValidity`,view:c,type:`u32`,access:`read`}]:[],...l?[{name:`verticalValidity`,view:l,type:`u32`,access:`read`}]:[],{name:`parameters`,view:o,type:`f32`,access:`read`},{name:`velocities`,view:C,type:`f32`,access:`read_write`}],declarations:`${A}${k}override SLICE_WORD_OFFSET: u32;`,constants:{SLICE_WORD_OFFSET:2*h*n},body:`
  let base = velocitiesOffset + SLICE_WORD_OFFSET + 2u * index;
  let rawHorizontal = horizontal[horizontalOffset + index];
  let rawVertical = vertical[verticalOffset + index];
  let valid = isFiniteValue(rawHorizontal) && isFiniteValue(rawVertical)
    ${me(`rawHorizontal`,a.noDataValue)}
    ${me(`rawVertical`,s.noDataValue)}
    ${c?`&& horizontalValidity[horizontalValidityOffset + index] != 0u`:``}
    ${l?`&& verticalValidity[verticalValidityOffset + index] != 0u`:``};
  if (valid) {
    let worldHorizontal = rawHorizontal * ${M(a.scale??1)} + ${M(a.offset??0)};
    let worldVertical = rawVertical * ${M(s.scale??1)} + ${M(s.offset??0)};
    let inverseColumn = vec2<f32>(
      parameters[parametersOffset + 3u], parameters[parametersOffset + 4u]);
    let inverseRow = vec2<f32>(
      parameters[parametersOffset + 5u], parameters[parametersOffset + 6u]);
    let worldVelocity = vec2<f32>(worldHorizontal, worldVertical);
    let column = dot(inverseColumn, worldVelocity);
    let row = dot(inverseRow, worldVelocity);
    if (isFiniteValue(column) && isFiniteValue(row)) {
      velocities[base] = column;
      velocities[base + 1u] = row;
      return;
    }
  }
  velocities[base] = getNaN();
  velocities[base + 1u] = getNaN();`}))}v&&d>0&&T.push(G(e,t,i.width,i.height,C,o,v,{...y,...b}));let E=u.kind===`cells`?u.receptorCells:m(e,`${t}-receptors`,`uint32`,h),D=u.kind===`mask`?m(e,`${t}-mask-count`,`uint32`,1):void 0;if(u.kind===`mask`&&D){let n=m(e,`${t}-cell-ids`,`uint32`,h);T.push(j(e,{id:`${t}-enumerate-cells`,operation:p,invocationCount:h,bindings:[{name:`cellIds`,view:n,type:`u32`,access:`read_write`}],body:`cellIds[cellIdsOffset + index] = index;`}),...new O({id:`${t}-compact-mask`,input:n,flags:u.mask,output:E,count:D}).getCommandNodes(e))}return T.push(j(e,{id:`${t}-integrate`,operation:p,invocationCount:r,bindings:[{name:`velocities`,view:C,type:`f32`,access:`read`},{name:`parameters`,view:o,type:`f32`,access:`read`},{name:`receptors`,view:E,type:`u32`,access:`read`},...D?[{name:`maskCount`,view:D,type:`u32`,access:`read`}]:[],{name:`accumulators`,view:x,type:`atomic<u32>`,access:`read_write`},{name:`counters`,view:S,type:`atomic<u32>`,access:`read_write`},...v?[{name:`compositionState`,view:v,type:`f32`,access:`read_write`}]:[],...w?[{name:`endpoints`,view:w,type:`u32`,access:`read_write`}]:[]],declarations:U(i.width,i.height,v?`composition`:`direct`)+(v?`override SHORT_MAP_WORD_OFFSET: u32;
`+H:``)+(w?de:``),constants:{...y,...v?b:{}},body:W(D!==void 0,w!==void 0,v!==void 0)}),j(e,{id:`${t}-publish`,operation:p,invocationCount:h,bindings:[{name:`accumulators`,view:x,type:`u32`,access:`read`},{name:`counters`,view:S,type:`u32`,access:`read`},{name:`parameters`,view:o,type:`f32`,access:`read`},{name:`dwellTime`,view:c.dwellTime,type:`f32`,access:`read_write`},{name:`visitDensity`,view:c.visitDensity,type:`f32`,access:`read_write`},{name:`sensitivity`,view:c.sensitivity,type:`f32`,access:`read_write`},...c.firstArrivalTime?[{name:`firstArrivalTime`,view:c.firstArrivalTime,type:`f32`,access:`read_write`}]:[]],declarations:g?A:``,body:`
  let bin = accumulatorsOffset + index * ${_}u;
  let visits = accumulators[bin];
  let releases = counters[countersOffset];
  let divisor = f32(max(releases, 1u));
  var dwell = 0.0;
  if (releases != 0u) {
    let steps = f32(accumulators[bin + 1u]) / ${l}.0 +
      f32(accumulators[bin + 2u]) * ${2**32/l}.0;
    dwell = steps * parameters[parametersOffset];
  }
  dwellTime[dwellTimeOffset + index] = dwell;
  visitDensity[visitDensityOffset + index] = f32(visits) / divisor;
  sensitivity[sensitivityOffset + index] = dwell / divisor;
  ${g?`
  var firstTime = getNaN();
  let firstQuanta = accumulators[bin + 3u];
  if (firstQuanta != 0xffffffffu) {
    firstTime = (f32(firstQuanta) / ${l}.0) * parameters[parametersOffset];
  }
  firstArrivalTime[firstArrivalTimeOffset + index] = firstTime;`:``}`}),j(e,{id:`${t}-publish-status`,operation:p,invocationCount:1,bindings:[{name:`counters`,view:S,type:`u32`,access:`read`},{name:`particleCount`,view:c.status.particleCount,type:`u32`,access:`read_write`},{name:`escapedCount`,view:c.status.escapedCount,type:`u32`,access:`read_write`},{name:`invalidCount`,view:c.status.invalidCount,type:`u32`,access:`read_write`},{name:`stepCount`,view:c.status.stepCount,type:`u32`,access:`read_write`},{name:`unresolvedCount`,view:c.status.unresolvedCount,type:`u32`,access:`read_write`},{name:`complete`,view:c.status.complete,type:`u32`,access:`read_write`},{name:`approximation`,view:c.status.approximation,type:`u32`,access:`read_write`}],body:`
  let releases = counters[countersOffset];
  let invalid = counters[countersOffset + 2u];
  particleCount[particleCountOffset] = releases;
  escapedCount[escapedCountOffset] = counters[countersOffset + 1u];
  invalidCount[invalidCountOffset] = invalid;
  stepCount[stepCountOffset] = counters[countersOffset + 3u];
  let unresolved = counters[countersOffset + 4u];
  unresolvedCount[unresolvedCountOffset] = unresolved;
  complete[completeOffset] = u32(releases != 0u && invalid == 0u && unresolved == 0u);
  approximation[approximationOffset] = 1u;`})),v&&c.composition&&T.push(K(e,t,c.composition,r,v,S)),f&&c.originAttribution&&w&&T.push(...fe(e,t,{attribution:f,endpoints:w,receptors:E,maskCount:D,footprintComplete:c.status.complete},c.originAttribution)),T}function me(e,t){return t!==void 0&&Number.isFinite(t)?`&& ${e} != ${M(t)}`:``}var J=[`particleCount`,`escapedCount`,`invalidCount`,`stepCount`,`unresolvedCount`,`complete`,`approximation`],he=16,ge=w(4),_e=w(12),ve=w(16);function ye(t,n,r){e(t,r&&typeof r==`object`,`${n} must be a named float32 buffer raster band`);let i=g(r,[`id`,`format`,`validity`,`noDataValue`,`offset`,`scale`,`storage`]);return e(t,!!i.id&&i.format===`float32`&&i.storage?.kind===`buffer`,`${n} must be a named float32 buffer raster band`),Object.freeze({...i,storage:g(i.storage,[`kind`,`values`])})}var be=class{id;estimatedCommandNodeCount;props;particleCount;cellCount;inputs;outputs;constructor(n){let l=g(n,[`id`,`grid`,`spatialContext`,`temporalContext`,`velocitySlices`,`release`,`maximumSteps`,`parameters`,`originAttribution`,`output`]),u=l.id??`particle-footprint`,d={id:u,contributor:s},m=f(`${u} spatialContext`,l.spatialContext);e(d,l.temporalContext&&typeof l.temporalContext==`object`,`temporalContext must describe a fixed regular float32-relative axis`);let _=g(l.temporalContext,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`]),v=_.axis,w=v?.kind,te=w===`regular`?{kind:w,step:v.step}:{kind:w},O=p(`${u} temporalContext`,Object.freeze({..._,axis:Object.freeze(te)}),{encodings:[`float32-relative`],axisKinds:[`regular`]});e(d,O.axis.kind===`regular`&&typeof O.axis.step==`number`,`temporalContext.axis.step must be a fixed numeric interval`),e(d,l.grid&&Array.isArray(l.grid.affine),`grid.affine must contain six finite values`);let k=ee(l.grid);S(d,`grid.width`,k.width,1,o),S(d,`grid.height`,k.height,1,o);let A=k.width*k.height;e(d,k.pixelInterpretation===`area`||k.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),a(d,k.affine),e(d,Array.isArray(l.velocitySlices),`velocitySlices must be an array of raster velocity slices`);let j=Array.from(l.velocitySlices);S(d,`velocitySlices.length`,j.length,1,64),b(d,`grid cell count * velocitySlices.length`,A*j.length,i),r(d,`temporalContext.axis.step`,O.axis.step,j.length),b(d,`grid cell count for dwell accumulators`,A,_e);let M=[],ne=Object.freeze(j.map((t,n)=>{let r=`velocitySlices[${n}]`;e(d,t&&typeof t==`object`,`${r} must contain horizontal and vertical bands`);let i=g(t,[`horizontal`,`vertical`]),a=ye(d,`${r}.horizontal`,i.horizontal),o=ye(d,`${r}.vertical`,i.vertical);for(let[t,n]of[[`horizontal`,a],[`vertical`,o]]){let i=`${r}.${t}`;e(d,Number.isFinite(Math.fround(n.scale??1))&&Number.isFinite(Math.fround(n.offset??0)),`${i}.scale and offset must be finite in float32`),e(d,n.noDataValue===void 0||Number.isNaN(n.noDataValue)||Number.isFinite(Math.fround(n.noDataValue)),`${i}.noDataValue must be NaN or finite in float32`),C(n.storage.values,[`float32`],d,`${i}.storage.values`),y(d,`${i}.storage.values`,n.storage.values,A),M.push(n.storage.values),n.validity&&(C(n.validity,[`uint32`],d,`${i}.validity`),y(d,`${i}.validity`,n.validity,A),M.push(n.validity))}return Object.freeze({horizontal:a,vertical:o})})),N=l.release?.kind;e(d,N===`cells`||N===`mask`,`release.kind must be cells or mask`);let P=Object.freeze(N===`cells`?{kind:N,...g(l.release,[`receptorCells`])}:{kind:N,...g(l.release,[`mask`,`particleCount`])}),F=P.kind===`cells`?P.receptorCells:P.mask,re=P.kind===`cells`?`release.receptorCells`:`release.mask`;C(F,[`uint32`],d,re),P.kind===`mask`&&y(d,re,P.mask,A);let I=P.kind===`cells`?P.receptorCells.length:P.particleCount;S(d,P.kind===`cells`?`release.receptorCells.length`:`release.particleCount`,I,1,ge),S(d,`maximumSteps`,l.maximumSteps,0,c),b(d,`release particle count * (maximumSteps + 1)`,I*(l.maximumSteps+1),t),C(l.parameters,[`float32`],d,`parameters`),e(d,l.parameters.length>=7,`parameters must hold at least 7 float32 rows`),M.push(F,l.parameters),e(d,l.output&&typeof l.output==`object`,`output must contain caller-owned footprint destinations`);let L=g(l.output,[`dwellTime`,`visitDensity`,`sensitivity`,`firstArrivalTime`,`composition`,`status`,`originAttribution`]);e(d,l.originAttribution===void 0==(L.originAttribution===void 0),`originAttribution and output.originAttribution must be supplied together`);let R=l.originAttribution===void 0?void 0:le(d,l.originAttribution,A),z=R&&L.originAttribution!==void 0?ue(d,L.originAttribution,R.regionCount,I):void 0;if(R){let{storage:e,validity:t}=R.regionLabels;M.push(e.values),t&&M.push(t)}e(d,L.status&&typeof L.status==`object`,`output.status must contain the named one-row uint32 destinations`),h(d,L.status,J);let B=g(L.status,J),V=L.composition===void 0?void 0:ie(d,L.composition,l.parameters,I,A*l.maximumSteps),H=Object.freeze({...L,status:B,originAttribution:z?.output,composition:V?.output});H.firstArrivalTime&&b(d,`grid cell count with output.firstArrivalTime`,A,ve);let U={};for(let e of[`dwellTime`,`visitDensity`,`sensitivity`,`firstArrivalTime`]){let t=H[e];if(t===void 0&&e===`firstArrivalTime`)continue;let n=`output.${e}`;C(t,[`float32`],d,n),y(d,n,t,A),U[n]=t}let W={};for(let e of J){let t=`output.status.${e}`,n=B[e];C(n,[`uint32`],d,t),y(d,t,n,1),W[t]=n}let G={...U,...W,...z?.publishOutputs,...V?.views},K=z?.output.originRegionId;K&&(G[`output.originAttribution.originRegionId`]=K),E(u,G,M),D(u,G,{separateDispatches:!0}),D(u,U),D(u,W),V&&D(u,V.views),z&&(D(u,z.publishOutputs),x(d,z.publishOutputs,{"output.status.complete":B.complete})),this.id=u,this.cellCount=A,this.particleCount=I,this.inputs=M,this.outputs=Object.values(G),this.props=Object.freeze({...l,grid:k,spatialContext:m,temporalContext:O,velocitySlices:ne,release:P,originAttribution:R,output:H}),this.estimatedCommandNodeCount=4+j.length+(V?1+Number(l.maximumSteps>0):0)+(P.kind===`mask`?he:0)+(R?4:0),T(u,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,cellCount:r,particleCount:i}=this,a=[...this.inputs,...this.outputs];return v(t,e,a),te(e,t,a,{"packed velocity slices":r*n.velocitySlices.length*8,"visit and dwell accumulators":r*(n.output.firstArrivalTime?16:12),"mask compaction view":n.release.kind===`mask`?r*4:0,"particle counters":4*(5+Number(!!n.output.composition)),...n.output.composition?{"short maps and composition diagnostics":8*z(i,r*n.maximumSteps)}:{},...n.originAttribution?{"particle endpoints":i*4,"origin transition counts":ce(n.originAttribution.regionCount)*4}:{}}),pe(e,t,n,i)}},Y=72,X=48,Z=3456,xe={width:Y,height:X,affine:[1,0,0,0,-1,X],pixelInterpretation:`area`},Se=24,Ce=40,Q=2,we=5,$=[52.5/Y,28.5/X],Te=F({parameters:R,caption:`Color shows backward dwell per release in a synthetic rotating current.`,createInputs({world:e}){let t=[0,0,e.width,e.height],n=new Float32Array(2*Z).fill(NaN),r=new Float32Array(Z),i=[.035,.13].map(e=>({angularSpeed:e,horizontal:new Float32Array(Z),vertical:new Float32Array(Z)}));for(let e=0;e<X;e++)for(let a=0;a<Y;a++){let o=e*Y+a,s=a+.5-Y/2,c=X/2-e-.5;for(let{angularSpeed:e,horizontal:t,vertical:n}of i)t[o]=-e*c,n[o]=e*s;r[o]=i[1].angularSpeed*Math.hypot(s,c),a>=Q&&a<70&&e>=Q&&e<46&&n.set(L(Y,X,t,a,e),2*o)}let a=I(n);return{bounds:t,receptorIndex:a,slices:i,speed:r,receptor:a.nearest($[0]*e.width,(1-$[1])*e.height)}},build(e,t){let r=e.upload(`late-slice-speed`,`float32`,t.speed),i=e.allocate(`receptor-cells`,`uint32`,we**2),a=new Uint32Array(i.length),o=e.allocate(`footprint-timing`,`float32`,7),s=e.allocate(`sensitivity`,`float32`,Z),c=(t,n)=>({id:t,format:`float32`,storage:{kind:`buffer`,values:e.upload(t,`float32`,n).view}}),l=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new be({grid:xe,temporalContext:{epoch:0n,unit:`second`,encoding:`float32-relative`,axis:{kind:`regular`,step:Se}},velocitySlices:t.slices.map(({horizontal:e,vertical:t},n)=>({horizontal:c(`horizontal-${n}`,e),vertical:c(`vertical-${n}`,t)})),release:{kind:`cells`,receptorCells:i.view},maximumSteps:Ce,parameters:o.view,output:{dwellTime:e.allocate(`dwell-time`,`float32`,Z).view,visitDensity:e.allocate(`visit-density`,`float32`,Z).view,sensitivity:s.view,status:{particleCount:l(`particle-count`),escapedCount:l(`escaped-count`),invalidCount:l(`invalid-count`),stepCount:l(`step-count`),unresolvedCount:l(`unresolved-count`),complete:l(`complete`),approximation:l(`approximation`)}}})),{outputs:{sensitivity:s,speed:r},update({timeStep:e,releaseTime:r}){o.write(n({timeStep:e,releaseTime:r,affine:xe.affine,sliceSpacing:Se}));let s=0;for(let e=-2;e<=Q;e++)for(let n=-2;n<=Q;n++)a[s++]=t.receptor+e*Y+n;i.write(a)}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.speed,columns:Y,rows:X,ramp:`grey`,range:[0,6],alpha:.25},{layer:`raster`,values:e.sensitivity,columns:Y,rows:X,range:[0,.18],fade:!0}],interaction:{kind:`place`,hint:`move the receptor`,rest:$,resolve(e,{inputs:t,values:n}){let r=re(t.receptorIndex,e.x,e.y,t.receptor),i=r!==t.receptor;t.receptor=r;let a=r%Y,o=Math.floor(r/Y),[s,c]=L(Y,X,t.bounds,a,o),l=we/144*t.bounds[2],u=we/96*t.bounds[3];return{rerun:i,glyphs:[{shape:`box`,minimum:[s-l,c-u],maximum:[s+l,c+u]}],readout:`Receptor ${a}, ${o} · up to ${(Ce*n.timeStep).toFixed(0)} s back`}}}});export{Te as default};