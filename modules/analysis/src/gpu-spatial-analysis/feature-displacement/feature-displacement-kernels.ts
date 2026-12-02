// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  MAXIMUM_FEATURE_DISPLACEMENT_ANCHOR_WEIGHT,
  MAXIMUM_FEATURE_DISPLACEMENT_DISTANCE,
  MAXIMUM_FEATURE_DISPLACEMENT_PADDING_RATIO,
  MINIMUM_FEATURE_DISPLACEMENT_ANCHOR_WEIGHT,
  MINIMUM_FEATURE_DISPLACEMENT_DISTANCE
} from './feature-displacement-parameters';

/** A point at this scaled distance still has enough fractional precision to index close pairs. */
const MAXIMUM_SCALED_GRID_COORDINATE = 2 ** 18;

export const DISPLACEMENT_SETTINGS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
struct Settings {
  separation: f32,
  cap: f32,
  anchorWeight: f32,
  movementTolerance: f32,
  paddingRatio: f32,
}

fn loadSettings() -> Settings {
  return Settings(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u], parameters[parametersOffset + 3u],
    parameters[parametersOffset + 4u]);
}

fn inRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

fn validSettings(settings: Settings) -> bool {
  let minimumDistance = ${getWGSLFloatLiteral(MINIMUM_FEATURE_DISPLACEMENT_DISTANCE)};
  let maximumDistance = ${getWGSLFloatLiteral(MAXIMUM_FEATURE_DISPLACEMENT_DISTANCE)};
  return inRange(settings.separation, minimumDistance, maximumDistance)
    && (settings.cap == 0.0 || inRange(settings.cap, minimumDistance, maximumDistance))
    && inRange(settings.anchorWeight, ${getWGSLFloatLiteral(MINIMUM_FEATURE_DISPLACEMENT_ANCHOR_WEIGHT)},
      ${getWGSLFloatLiteral(MAXIMUM_FEATURE_DISPLACEMENT_ANCHOR_WEIGHT)})
    && inRange(settings.movementTolerance, minimumDistance, maximumDistance)
    && inRange(settings.paddingRatio, 0.0, ${getWGSLFloatLiteral(MAXIMUM_FEATURE_DISPLACEMENT_PADDING_RATIO)});
}
`;

export const DISPLACEMENT_POSITION_WGSL = /* wgsl */ `
fn loadPosition(row: u32) -> vec2f {
  let start = positionsOffset + row * 2u;
  return vec2f(positions[start], positions[start + 1u]);
}
`;

// At most 2^20 rows are admitted. The high bit stores the original conflict predicate once.
export const DISPLACEMENT_CANDIDATE_ENCODING_WGSL = /* wgsl */ `
const DISPLACEMENT_CONFLICT_BIT: u32 = 0x80000000u;

fn getDisplacementCandidateRow(entry: u32) -> u32 {
  return entry & ~DISPLACEMENT_CONFLICT_BIT;
}
`;

export const DISPLACEMENT_DIRECTION_WGSL = /* wgsl */ `
const DISPLACEMENT_MIN_NORMAL: f32 = ${getWGSLFloatLiteral(2 ** -126)};
const DISPLACEMENT_TINY_SCALE: f32 = ${getWGSLFloatLiteral(2 ** 64)};

fn isAxisAlignedDisplacement(delta: vec2f) -> bool {
  return any((bitcast<vec2u>(delta) & vec2u(DISPLACEMENT_MAGNITUDE_BITS)) == vec2u(0u));
}

fn scaleTinyDisplacementCoordinate(value: f32, bits: u32) -> f32 {
  let magnitude = bits & DISPLACEMENT_MAGNITUDE_BITS;
  if (magnitude >= 0x00800000u) { return value * DISPLACEMENT_TINY_SCALE; }
  // Decode denormals as integers so a backend cannot flush them before scaling.
  let scaled = f32(magnitude) * ${getWGSLFloatLiteral(2 ** -85)};
  return select(scaled, -scaled, (bits & DISPLACEMENT_SIGN_BIT) != 0u);
}

fn scaleTinyDisplacementDifference(first: f32, second: f32) -> f32 {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  if (equalDisplacementCoordinateBits(firstBits, secondBits)) { return 0.0; }
  return scaleTinyDisplacementCoordinate(first, firstBits)
    - scaleTinyDisplacementCoordinate(second, secondBits);
}

// xy is the direction; z is the approximate distance used in the least-squares target.
fn getDisplacementDirection(first: vec2f, second: vec2f, coincident: vec2f) -> vec3f {
  if (equalDisplacementPositions(first, second)) { return vec3f(coincident, 0.0); }
  var delta = first - second;
  var largest = max(abs(delta.x), abs(delta.y));
  var distanceScale = 1.0;
  if (largest < DISPLACEMENT_MIN_NORMAL) {
    // An unequal axis here can only have tiny or closely spaced tiny endpoints.
    delta = vec2f(scaleTinyDisplacementDifference(first.x, second.x),
      scaleTinyDisplacementDifference(first.y, second.y));
    largest = max(abs(delta.x), abs(delta.y));
    distanceScale = 1.0 / DISPLACEMENT_TINY_SCALE;
  }
  if (isAxisAlignedDisplacement(delta)) {
    return vec3f(sign(delta), largest * distanceScale);
  }
  let scaled = delta / largest;
  let scaledLength = length(scaled);
  return vec3f(scaled / scaledLength, largest * scaledLength * distanceScale);
}
`;

export const DISPLACEMENT_GRID_WGSL = /* wgsl */ `
fn getCellKey(position: vec2f, settings: Settings) -> u32 {
  if (!validSettings(settings) || !isFiniteValue(position.x) || !isFiniteValue(position.y)) {
    return CELL_COUNT;
  }
  // Any potential output conflict has original distance at most separation + 2 * cap.
  // Double that radius for bucket width to leave a precision margin at cell boundaries.
  let width = 2.0 * (settings.separation + 2.0 * settings.cap);
  let scaled = position / width;
  if (any(abs(scaled) > vec2f(${getWGSLFloatLiteral(MAXIMUM_SCALED_GRID_COORDINATE)}))) {
    return CELL_COUNT;
  }
  let cell = vec2i(floor(scaled));
  let side = vec2i(i32(GRID_SIDE));
  let wrapped = vec2u((cell % side + side) % side);
  return wrapped.x + GRID_SIDE * wrapped.y;
}
`;

export const DISPLACEMENT_INITIALIZE_WGSL = /* wgsl */ `
keys[keysOffset + index] = getCellKey(loadPosition(index), loadSettings());
sourceRows[sourceRowsOffset + index] = index;
let element = index * 2u;
firstState[firstStateOffset + element] = 0.0;
firstState[firstStateOffset + element + 1u] = 0.0;
secondState[secondStateOffset + element] = 0.0;
secondState[secondStateOffset + element + 1u] = 0.0;
if (index == 0u) {
  executedIterations[executedIterationsOffset] = 0u;
  approximation[approximationOffset] = 1u;
}
`;

export const DISPLACEMENT_CANDIDATES_WGSL = /* wgsl */ `
let key = keys[keysOffset + index];
let base = candidatesOffset + index * (CANDIDATE_CAPACITY + 1u);
candidates[base] = 0u;
overflowRows[overflowRowsOffset + index] = 0u;
activeRows[activeRowsOffset + index] = 0u;
if (key == CELL_COUNT) { return; }
let origin = loadPosition(index);
let separation = loadSettings().separation;
var stored = 0u;
var occupants = 0u;
var hasConflict = 0u;
for (var bucket = 0u; bucket < 9u; bucket++) {
  let column = (key % GRID_SIDE + GRID_SIDE + bucket % 3u - 1u) % GRID_SIDE;
  let row = (key / GRID_SIDE + GRID_SIDE + bucket / 3u - 1u) % GRID_SIDE;
  let cell = column + row * GRID_SIDE;
  let start = cellOffsets[cellOffsetsOffset + cell];
  let end = cellOffsets[cellOffsetsOffset + cell + 1u];
  occupants += end - start;
  // Only the stored prefix is read, even when this bucket contains most of the dataset.
  for (var slot = 0u; slot < CANDIDATE_CAPACITY + 1u; slot++) {
    if (start + slot >= end || stored == CANDIDATE_CAPACITY) { break; }
    let other = sortedRows[sortedRowsOffset + start + slot];
    if (other == index) { continue; }
    stored++;
    let conflict = compareDisplacementToRadius(origin, loadPosition(other), separation) < 0i;
    candidates[base + stored] = other | select(0u, DISPLACEMENT_CONFLICT_BIT, conflict);
    if (conflict) { hasConflict = 1u; }
  }
}
candidates[base] = stored;
overflowRows[overflowRowsOffset + index] = select(0u, 1u, occupants > CANDIDATE_CAPACITY + 1u);
activeRows[activeRowsOffset + index] = hasConflict;
`;

export const DISPLACEMENT_ITERATE_WGSL = /* wgsl */ `
if (index < INVOCATION_COUNT) {
  let base = candidatesOffset + index * (CANDIDATE_CAPACITY + 1u);
  let origin = loadPosition(index);
  let settings = loadSettings();
  let current = loadDisplacement(index);
  var gradient = settings.anchorWeight * current;
  var degree = 0u;
  for (var slot = 1u; slot <= min(CANDIDATE_CAPACITY, candidates[base]); slot++) {
    let entry = candidates[base + slot];
    if ((entry & DISPLACEMENT_CONFLICT_BIT) == 0u) { continue; }
    let other = getDisplacementCandidateRow(entry);
    let neighbor = loadPosition(other);
    // Coincident rows use the same axis with opposite signs at opposite ends of the pair.
    let coincident = vec2f(select(1.0, -1.0, index < other), 0.0);
    let direction = getDisplacementDirection(origin, neighbor, coincident);
    let normal = direction.xy;
    let shortfall = getDisplacementSeparationShortfall(origin, neighbor, settings.separation, direction.z);
    let targetGap = shortfall + settings.separation * settings.paddingRatio;
    let residual = dot(normal, current - loadDisplacement(other)) - targetGap;
    gradient += residual * normal;
    degree++;
  }
  // Each pair Hessian is bounded by twice its two endpoint blocks. This diagonal majorizer
  // damps the simultaneous updates, including rows with high degree or nonorthogonal normals.
  var next = current - gradient / (settings.anchorWeight + 2.0 * f32(degree));
  if (isAxisAlignedDisplacement(next)) {
    // A one-axis projection reaches the represented cap without a round trip through a norm.
    next = clamp(next, vec2f(-settings.cap), vec2f(settings.cap));
  } else {
    let movement = length(next);
    if (movement > settings.cap) { next *= settings.cap / movement; }
  }
  let element = index * 2u;
  nextDisplacement[nextDisplacementOffset + element] = next.x;
  nextDisplacement[nextDisplacementOffset + element + 1u] = next.y;
  if (!equalDisplacementPositions(next, current)) { atomicStore(&workgroupChanged, 1u); }
}
// Report at most one change to storage per workgroup, including a partial final group.
workgroupBarrier();
if (localInvocationIndex == 0u && atomicLoad(&workgroupChanged) != 0u) {
  atomicStore(&changed[changedOffset], 1u);
}
`;

export const DISPLACEMENT_LOAD_STATE_WGSL = /* wgsl */ `
fn loadDisplacement(row: u32) -> vec2f {
  let start = displacementOffset + row * 2u;
  return vec2f(displacement[start], displacement[start + 1u]);
}
`;

export const DISPLACEMENT_LOAD_FINAL_STATE_WGSL = /* wgsl */ `
fn loadDisplacementState(row: u32, useSecondState: bool) -> vec2f {
  let element = row * 2u;
  if (useSecondState) {
    let start = secondStateOffset + element;
    return vec2f(secondState[start], secondState[start + 1u]);
  }
  let start = firstStateOffset + element;
  return vec2f(firstState[start], firstState[start + 1u]);
}

fn hasOddIterationCount() -> bool {
  return (executedIterations[executedIterationsOffset] & 1u) != 0u;
}

fn loadDisplacement(row: u32) -> vec2f {
  return loadDisplacementState(row, hasOddIterationCount());
}
`;

export const DISPLACEMENT_PROPOSAL_WGSL = /* wgsl */ `
fn getOrderedDisplacementBits(bits: u32) -> u32 {
  return select(bits ^ DISPLACEMENT_SIGN_BIT, ~bits, (bits & DISPLACEMENT_SIGN_BIT) != 0u);
}

fn stepDisplacementTowardOriginal(value: f32, original: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let originalBits = bitcast<u32>(original);
  if (equalDisplacementCoordinateBits(bits, originalBits)) { return original; }
  let ordered = getOrderedDisplacementBits(bits);
  let next = select(ordered - 1u, ordered + 1u,
    ordered < getOrderedDisplacementBits(originalBits));
  return bitcast<f32>(select(~next, next ^ DISPLACEMENT_SIGN_BIT,
    (next & DISPLACEMENT_SIGN_BIT) != 0u));
}

fn proposePosition(row: u32, cap: f32) -> vec2f {
  let original = loadPosition(row);
  let movement = loadDisplacement(row);
  if (cap == 0.0 || equalDisplacementPositions(movement, vec2f(0.0))) { return original; }
  var proposed = original + movement;
  if (compareDisplacementToRadius(original, proposed, cap) <= 0i) { return proposed; }
  // Retreat by representable values only on axes which actually moved. A distant origin
  // on an unchanged axis cannot reduce movement on the other axis.
  for (var retreat = 0u; retreat < 8u; retreat++) {
    proposed = vec2f(stepDisplacementTowardOriginal(proposed.x, original.x),
      stepDisplacementTowardOriginal(proposed.y, original.y));
    if (compareDisplacementToRadius(original, proposed, cap) <= 0i) { return proposed; }
  }
  // Near cancellation, the ULP of the result can be much smaller than that of the move.
  // Bisect a common scale along the original displacement and keep only certified points.
  var accepted = original;
  var lower = 0.0;
  var upper = 1.0;
  for (var refinement = 0u; refinement < 24u; refinement++) {
    let fraction = (lower + upper) * 0.5;
    let trial = original + movement * fraction;
    if (compareDisplacementToRadius(original, trial, cap) <= 0i) {
      lower = fraction;
      accepted = trial;
    } else {
      upper = fraction;
    }
  }
  return accepted;
}
`;

export const DISPLACEMENT_LOAD_PROPOSAL_WGSL = /* wgsl */ `
fn loadProposedPosition(row: u32) -> vec2f {
  let start = proposedPositionsOffset + row * 2u;
  return vec2f(proposedPositions[start], proposedPositions[start + 1u]);
}
`;

export const DISPLACEMENT_CHECK_PROPOSAL_WGSL = /* wgsl */ `
proposalRows[proposalRowsOffset + index] = 0u;
let base = candidatesOffset + index * (CANDIDATE_CAPACITY + 1u);
if (candidates[base] == 0u) { return; }
let settings = loadSettings();
let original = loadPosition(index);
let proposed = loadProposedPosition(index);
let before = loadDisplacementState(index, !hasOddIterationCount());
var checkResult = select(0u, 1u, distance(before, loadDisplacement(index)) > settings.movementTolerance);
for (var slot = 1u; slot <= min(CANDIDATE_CAPACITY, candidates[base]); slot++) {
  let other = getDisplacementCandidateRow(candidates[base + slot]);
  if (other <= index) { continue; }
  let otherOriginal = loadPosition(other);
  let otherProposed = loadProposedPosition(other);
  if (equalDisplacementPositions(original, proposed)
      && equalDisplacementPositions(otherOriginal, otherProposed)) { continue; }
  if (compareDisplacementToRadius(proposed, otherProposed, settings.separation) < 0i
      && compareDisplacementDistances(proposed, otherProposed, original, otherOriginal) < 0i) {
    checkResult = 2u;
    break;
  }
}
proposalRows[proposalRowsOffset + index] = checkResult;
`;

export const DISPLACEMENT_COUNT_UNRESOLVED_WGSL = /* wgsl */ `
let base = candidatesOffset + index * (CANDIDATE_CAPACITY + 1u);
let position = loadPosition(index);
let separation = loadSettings().separation;
var unresolved = 0u;
for (var slot = 1u; slot <= min(CANDIDATE_CAPACITY, candidates[base]); slot++) {
  let other = getDisplacementCandidateRow(candidates[base + slot]);
  if (other > index && compareDisplacementToRadius(position, loadPosition(other), separation) < 0i) {
    unresolved++;
  }
}
unresolvedRows[unresolvedRowsOffset + index] = unresolved;
`;
