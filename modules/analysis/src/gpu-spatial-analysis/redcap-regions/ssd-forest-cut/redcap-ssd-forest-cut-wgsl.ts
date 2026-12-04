// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Small tiles bound the two fringe walks without storing moments for every row. */
export const REDCAP_SSD_TILE_ROWS = 16;

// The state holds integer diagnostics; selection holds [valid, first cut, count, second cut].
export const REDCAP_SSD_FOREST_DECLARATIONS = /* wgsl */ `
const MISSING: u32 = 0xffffffffu;
const INPUT_INCOMPLETE: u32 = 0u;
const FOREST_COUNT: u32 = 1u;
const FLOOR_VIOLATION: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
const MAXIMUM_MAGNITUDE: u32 = 4u;
const UNRESOLVED_COUNT: u32 = 5u;
const UPSTREAM_UNRESOLVED: u32 = 6u;
const FLOOR_REGION_UPPER_BOUND: u32 = 7u;
const SECOND_CUT: u32 = 3u;
`;
export const REDCAP_SSD_FOREST_STATE_LENGTH = 8;
export const REDCAP_SSD_FOREST_SELECTION_LENGTH = 4;

export const REDCAP_SSD_VALIDATE_FOREST_WGSL = /* wgsl */ `
  let row = rowOrder[rowOrderOffset + index];
  let parentPosition = parentPositions[parentPositionsOffset + index];
  let past = subtreeEnds[subtreeEndsOffset + index];
  let floorSize = parameters[parametersOffset + 1u];
  var malformed = row >= ROWS || parentPosition > index || past <= index || past > ROWS;
  if (row < ROWS) {
    malformed = (atomicExchange(&seen[seenOffset + row], index) != MISSING) || malformed;
  }
  if (!malformed) {
    // Every non-leaf starts its first child immediately after itself.
    if (past > index + 1u && parentPositions[parentPositionsOffset + index + 1u] != index) {
      malformed = true;
    }
    if (parentPosition == index) {
      // Roots tile the complete preorder without overlap or gaps.
      if (past < ROWS && parentPositions[parentPositionsOffset + past] != past) {
        malformed = true;
      }
      atomicAdd(&state[stateOffset + FOREST_COUNT], 1u);
      let componentSize = past - index;
      if (componentSize < floorSize) {
        atomicOr(&state[stateOffset + FLOOR_VIOLATION], 1u);
      } else if (PLAN_PAIRS && floorSize > 1u) {
        atomicAdd(&state[stateOffset + FLOOR_REGION_UPPER_BOUND], componentSize / floorSize);
      }
    } else {
      let parentPast = subtreeEnds[subtreeEndsOffset + parentPosition];
      if (past > parentPast ||
          (past < parentPast && past < ROWS &&
            parentPositions[parentPositionsOffset + past] != parentPosition)) {
        malformed = true;
      }
    }
  }
  if (malformed) { atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u); }
  // Use a safe self pointer even when a successive replay supplies malformed input.
  roots[rootsOffset + index] = select(parentPosition, index, malformed);
`;

export const REDCAP_SSD_EXTENT_WGSL = /* wgsl */ `
  var row = index;
  var originRow = index;
  if (atomicLoad(&state[stateOffset + INPUT_INCOMPLETE]) == 0u) {
    row = rowOrder[rowOrderOffset + index];
    originRow = rowOrder[rowOrderOffset + roots[rootsOffset + index]];
  }
  var invalid = 0u;
  var magnitude = 0u;
  for (var column = 0u; column < COLUMNS; column++) {
    let value = values[valuesOffset + row * COLUMNS + column];
    if (!isFiniteValue(value)) {
      invalid++;
    } else {
      let origin = bitcast<u32>(values[valuesOffset + originRow * COLUMNS + column]);
      let word = bitcast<u32>(value);
      // Constant columns do not dictate the scale of unrelated columns. Ignore both signed zeros.
      if (word != origin && ((word | origin) & 0x7fffffffu) != 0u) {
        magnitude = max(magnitude, max(word & 0x7fffffffu, origin & 0x7fffffffu));
      }
    }
  }
  if (invalid != 0u) { atomicAdd(&state[stateOffset + INVALID_COUNT], invalid); }
  if (magnitude != 0u) { atomicMax(&state[stateOffset + MAXIMUM_MAGNITUDE], magnitude); }
`;

export const REDCAP_SSD_SCALE_WGSL = /* wgsl */ `
fn getScaleShift(magnitude: u32) -> i32 {
  if (magnitude == 0u) { return 0; }
  return clamp(i32(magnitude >> 23u) - 127, -126, 126);
}
`;

export const REDCAP_SSD_NORMALIZE_DECLARATIONS = /* wgsl */ `
${REDCAP_SSD_SCALE_WGSL}
fn scaleAttribute(word: u32, shift: i32) -> f32 {
  let biasedExponent = (word >> 23u) & 255u;
  let exponent = i32(max(biasedExponent, 1u)) - 127;
  let fraction = f32(word & 0x007fffffu) * 0.00000011920928955078125;
  // Decode subnormal attributes from their bits before arithmetic can flush them.
  let significand = fraction + select(0.0, 1.0, biasedExponent != 0u);
  let magnitude = ldexp(significand, exponent - shift);
  return select(magnitude, -magnitude, (word & 0x80000000u) != 0u);
}

fn getScaledDifference(word: u32, origin: u32, shift: i32) -> f32 {
  if (word == origin || ((word | origin) & 0x7fffffffu) == 0u) { return 0.0; }
  let pairShift = getScaleShift(max(word & 0x7fffffffu, origin & 0x7fffffffu));
  return ldexp(scaleAttribute(word, pairShift) - scaleAttribute(origin, pairShift), pairShift - shift);
}
`;

export const REDCAP_SSD_NORMALIZE_WGSL = /* wgsl */ `
  let writable = atomicLoad(&state[stateOffset + INPUT_INCOMPLETE]) == 0u &&
    atomicLoad(&state[stateOffset + INVALID_COUNT]) == 0u;
  let shift = getScaleShift(atomicLoad(&state[stateOffset + MAXIMUM_MAGNITUDE]));
  let row = rowOrder[rowOrderOffset + index];
  let originRow = rowOrder[rowOrderOffset + roots[rootsOffset + index]];
  var unresolved = 0u;
  for (var column = 0u; column < COLUMNS; column++) {
    var difference = 0.0;
    if (writable) {
      let word = bitcast<u32>(values[valuesOffset + row * COLUMNS + column]);
      let origin = bitcast<u32>(values[valuesOffset + originRow * COLUMNS + column]);
      if (word != origin && ((word | origin) & 0x7fffffffu) != 0u) {
        difference = getScaledDifference(word, origin, shift);
        // Refuse observed nonzero deviations below 2^-60 before forming squared terms.
        if ((bitcast<u32>(difference) & 0x7fffffffu) < 0x21800000u) { unresolved++; }
      }
    }
    attributes[attributesOffset + index * COLUMNS + column] = difference;
  }
  if (unresolved != 0u) { atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], unresolved); }
`;

export const REDCAP_SSD_MOMENTS_WGSL = /* wgsl */ `
struct Moments {
  count: u32,
  mean: f32,
  squaredDeviations: f32,
}

fn mergeMoments(first: Moments, second: Moments) -> Moments {
  if (first.count == 0u) { return second; }
  if (second.count == 0u) { return first; }
  let count = first.count + second.count;
  let fraction = f32(second.count) / f32(count);
  let difference = second.mean - first.mean;
  let increase = (difference * difference) * (f32(first.count) * fraction);
  return Moments(count, first.mean + difference * fraction,
    first.squaredDeviations + second.squaredDeviations + increase);
}

fn getTileMoments(tile: u32, column: u32, count: u32) -> Moments {
  let word = tilesOffset + 2u * (tile * COLUMNS + column);
  return Moments(count, tiles[word], tiles[word + 1u]);
}
`;

export const REDCAP_SSD_STORE_MOMENTS_WGSL = /* wgsl */ `
fn storeTileMoments(tile: u32, column: u32, moments: Moments) {
  let word = tilesOffset + 2u * (tile * COLUMNS + column);
  tiles[word] = moments.mean;
  tiles[word + 1u] = moments.squaredDeviations;
}
`;

// The ordered interval uses two bounded fringes and at most two complete tiles per tree level.
export const REDCAP_SSD_RANGE_WGSL = /* wgsl */ `
${REDCAP_SSD_MOMENTS_WGSL}
fn getRowMoments(position: u32, column: u32) -> Moments {
  return Moments(1u, attributes[attributesOffset + position * COLUMNS + column], 0.0);
}

fn getRangeMoments(first: u32, past: u32, column: u32) -> Moments {
  var left = Moments(0u, 0.0, 0.0);
  let firstFull = min(past, ((first + TILE_ROWS - 1u) / TILE_ROWS) * TILE_ROWS);
  for (var fringe = 0u; fringe < TILE_ROWS; fringe++) {
    let position = first + fringe;
    if (position >= firstFull) { break; }
    left = mergeMoments(left, getRowMoments(position, column));
  }
  if (firstFull == past) { return left; }

  let lastFull = (past / TILE_ROWS) * TILE_ROWS;
  var firstTile = TILE_COUNT + firstFull / TILE_ROWS;
  var pastTile = TILE_COUNT + lastFull / TILE_ROWS;
  var tileRows = TILE_ROWS;
  var right = Moments(0u, 0.0, 0.0);
  for (var level = 0u; level <= TILE_LEVELS; level++) {
    if (firstTile >= pastTile) { break; }
    if ((firstTile & 1u) != 0u) {
      left = mergeMoments(left, getTileMoments(firstTile, column, tileRows));
      firstTile++;
    }
    if ((pastTile & 1u) != 0u) {
      pastTile--;
      right = mergeMoments(getTileMoments(pastTile, column, tileRows), right);
    }
    firstTile >>= 1u;
    pastTile >>= 1u;
    tileRows *= 2u;
  }
  var result = mergeMoments(left, right);
  for (var fringe = 0u; fringe < TILE_ROWS; fringe++) {
    let position = lastFull + fringe;
    if (position >= past) { break; }
    result = mergeMoments(result, getRowMoments(position, column));
  }
  return result;
}
`;

export const REDCAP_SSD_CUT_WGSL = /* wgsl */ `
struct CutMoments {
  subtree: Moments,
  remainder: Moments,
}

fn getCutMoments(root: u32, componentPast: u32, cut: u32, cutPast: u32, column: u32) -> CutMoments {
  return CutMoments(getRangeMoments(cut, cutPast, column),
    mergeMoments(getRangeMoments(root, cut, column),
      getRangeMoments(cutPast, componentPast, column)));
}
`;

export const REDCAP_SSD_REQUEST_WGSL = /* wgsl */ `
fn isForestInputUsable() -> bool {
  let count = state[stateOffset + FOREST_COUNT];
  let requested = parameters[parametersOffset];
  let floorSize = parameters[parametersOffset + 1u];
  return state[stateOffset + INPUT_INCOMPLETE] == 0u &&
    state[stateOffset + INVALID_COUNT] == 0u && state[stateOffset + UNRESOLVED_COUNT] == 0u &&
    state[stateOffset + UPSTREAM_UNRESOLVED] == 0u &&
    state[stateOffset + FLOOR_VIOLATION] == 0u && requested >= count &&
    requested <= ROWS && floorSize >= 1u && floorSize <= ROWS;
}

fn isForestUsable() -> bool {
  let count = state[stateOffset + FOREST_COUNT];
  return isForestInputUsable() && parameters[parametersOffset] <= count + 1u;
}
`;
