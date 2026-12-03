// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {SKYLINE_BACKTRACK_COLUMNS} from './image-skyline-parameters';

export const SKYLINE_PREFIX_DECLARATIONS = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override STATES_PER_COLUMN: u32;
override PROBABILITY_SCALE: u32;
`;

/** Transpose into column segments with one extra state for a boundary below all pixels. */
export const SKYLINE_PREFIX_INPUT = /* wgsl */ `
  let column = index / STATES_PER_COLUMN;
  let row = index % STATES_PER_COLUMN;
  var probability = 0u;
  if (row < HEIGHT) {
    probability = u32(floor(clamp(sky[skyOffset + row * WIDTH + column], 0.0, 1.0) *
      f32(PROBABILITY_SCALE) + 0.5));
  }
  probabilityWords[probabilityWordsOffset + index] = probability;
  segmentFlags[segmentFlagsOffset + index] = u32(row == 0u);
`;

/** Transpose the capped edge rewards for a segmented column maximum. */
export const SKYLINE_CAPPED_EDGES = /* wgsl */ `
  let column = index / STATES_PER_COLUMN;
  let row = index % STATES_PER_COLUMN;
  var value = 0.0;
  if (row > 2u && row < HEIGHT) { value = min(edge[edgeOffset + row * WIDTH + column], 0.35); }
  cappedEdges[cappedEdgesOffset + index] = value;
  if (index <= WIDTH) { columnOffsets[columnOffsetsOffset + index] = index * STATES_PER_COLUMN; }
`;

export const SKYLINE_UNARY_COST = /* wgsl */ `
  let columnStart = index - index % STATES_PER_COLUMN;
  let column = columnStart / STATES_PER_COLUMN;
  let row = index - columnStart;
  let belowBand = u32(parameters[parametersOffset + BELOW_BAND]);
  let aboveBand = u32(parameters[parametersOffset + ABOVE_BAND]);
  let aboveRow = row - min(row, aboveBand);
  let belowRow = min(HEIGHT, row + belowBand);
  let prefixStart = prefixOffset + columnStart;
  let skyBefore = prefix[prefixStart + row];
  let skyBelow = prefix[prefixStart + belowRow] - skyBefore;
  let nonSkyBefore = row * PROBABILITY_SCALE - skyBefore;
  let nonSkyFarAbove = aboveRow * PROBABILITY_SCALE - prefix[prefixStart + aboveRow];
  let aboveCost = f32(nonSkyBefore - nonSkyFarAbove) + 0.2 * f32(nonSkyFarAbove);
  // A constant per column cancels for every path. Keep the band and edge terms separate
  // so the recurrence can add each with its own rounding correction.
  let edgeDeficit = peakEdges[peakEdgesOffset + column] - cappedEdges[cappedEdgesOffset + index];
  unary[unaryOffset + 2u * index] = parameters[parametersOffset + EDGE_WEIGHT] * edgeDeficit;
  unary[unaryOffset + 2u * index + 1u] = (aboveCost + f32(skyBelow)) / f32(PROBABILITY_SCALE);
`;

export const SKYLINE_COMPARE_COST = /* wgsl */ `${ADDITION_ROUNDING_ERROR_WGSL}
// Renormalize the leading cost and its signed correction after each scalar addition.
// Normalized pairs can be ordered by the leading word and then the correction.
fn addSkylineCost(cost: vec2<f32>, value: f32) -> vec2<f32> {
  let sum = cost.x + value;
  let correction = cost.y + getAdditionRoundingError(cost.x, value, sum);
  let head = sum + correction;
  return vec2<f32>(head, getAdditionRoundingError(sum, correction, head));
}

fn isCheaper(first: vec2<f32>, second: vec2<f32>) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}

fn previousCost(row: u32) -> vec2<f32> {
  let offset = previousOffset + 2u * row;
  return vec2<f32>(previous[offset], previous[offset + 1u]);
}
`;

export const SKYLINE_STORE_COST = /* wgsl */ `
fn storeCost(row: u32, columnState: u32, priorCost: vec2<f32>) {
  let offset = unaryOffset + 2u * columnState;
  let cost = addSkylineCost(addSkylineCost(priorCost, unary[offset]), unary[offset + 1u]);
  current[currentOffset + 2u * row] = cost.x;
  current[currentOffset + 2u * row + 1u] = cost.y;
}
`;

export const SKYLINE_ADVANCE_DECLARATIONS = /* wgsl */ `
override COLUMN: u32;
override STATES_PER_COLUMN: u32;
override MAXIMUM_ROW_STEP: u32;
`;

/** Solve one whole column in parallel. Strict comparisons prefer same row, then nearer, then above. */
export const SKYLINE_ADVANCE_COLUMN = /* wgsl */ `
  let columnState = COLUMN * STATES_PER_COLUMN + index;
  if (COLUMN == 0u) {
    storeCost(index, columnState, vec2<f32>(0.0));
    return;
  }
  let jumpCost = parameters[parametersOffset + JUMP_COST];
  let jumpCap = parameters[parametersOffset + JUMP_CAP];
  var best = previousCost(index);
  var predecessor = index;
  let above = min(index, MAXIMUM_ROW_STEP);
  let below = min(STATES_PER_COLUMN - 1u - index, MAXIMUM_ROW_STEP);
  for (var distance = 1u; distance <= max(above, below); distance++) {
    let penalty = min(jumpCap, jumpCost * f32(distance));
    if (distance <= above) {
      let candidate = addSkylineCost(previousCost(index - distance), penalty);
      if (isCheaper(candidate, best)) { best = candidate; predecessor = index - distance; }
    }
    if (distance <= below) {
      let candidate = addSkylineCost(previousCost(index + distance), penalty);
      if (isCheaper(candidate, best)) { best = candidate; predecessor = index + distance; }
    }
  }
  storeCost(index, columnState, best);
  backpointers[backpointersOffset + columnState] = predecessor;
`;

export const SKYLINE_RANGE_MINIMUM_DECLARATIONS = /* wgsl */ `
// The rows are on the same side of the eventual destination. Only the farther
// row pays for the difference in distance when comparing directional scores.
fn preferredRangeRow(first: u32, second: u32, slope: f32, preferLargerRow: bool) -> u32 {
  let lower = min(first, second);
  let upper = max(first, second);
  let nearer = select(lower, upper, preferLargerRow);
  let farther = select(upper, lower, preferLargerRow);
  let fartherCost = addSkylineCost(previousCost(farther), slope * f32(upper - lower));
  return select(nearer, farther, isCheaper(fartherCost, previousCost(nearer)));
}

// Each record holds tilted and untilted minima for ranges ending and starting at a row.
fn joinRanges(row: u32, shift: u32, statesPerColumn: u32, slope: f32) -> vec4<u32> {
  let middle = minimaOffset + 4u * row;
  let left = minimaOffset + 4u * (row - min(row, shift));
  let right = minimaOffset + 4u * (row + min(statesPerColumn - 1u - row, shift));
  return vec4<u32>(
    preferredRangeRow(minima[middle], minima[left], slope, true),
    preferredRangeRow(minima[middle + 1u], minima[left + 1u], 0.0, true),
    preferredRangeRow(minima[middle + 2u], minima[right + 2u], slope, false),
    preferredRangeRow(minima[middle + 3u], minima[right + 3u], 0.0, false)
  );
}
`;

/** Two largest power-of-two blocks cover each one-sided admissible window. */
export const SKYLINE_ADVANCE_WIDE_COLUMN = /* wgsl */ `
  let columnState = COLUMN * STATES_PER_COLUMN + index;
  let jumpCost = parameters[parametersOffset + JUMP_COST];
  let jumpCap = parameters[parametersOffset + JUMP_CAP];
  let candidates = joinRanges(index, FINAL_SHIFT, STATES_PER_COLUMN, jumpCost);
  var best = previousCost(index);
  var predecessor = index;
  var bestDistance = 0u;
  for (var option = 0u; option < 4u; option++) {
    let candidate = candidates[option];
    let distance = max(index, candidate) - min(index, candidate);
    let cost = addSkylineCost(previousCost(candidate), min(jumpCap, jumpCost * f32(distance)));
    let earlierTie = distance < bestDistance || (distance == bestDistance && candidate < predecessor);
    if (isCheaper(cost, best) || (all(cost == best) && earlierTie)) {
      best = cost;
      predecessor = candidate;
      bestDistance = distance;
    }
  }
  storeCost(index, columnState, best);
  backpointers[backpointersOffset + columnState] = predecessor;
`;

/** Backtracking is a dependency chain. A single invocation follows at most 64 links per node. */
export const SKYLINE_BACKTRACK_COLUMNS_BODY = /* wgsl */ `
  var row = finalRow[finalRowOffset];
  if (END_COLUMN != WIDTH - 1u) { row = boundary[boundaryOffset + END_COLUMN + 1u]; }
  for (var offset = 0u; offset < ${SKYLINE_BACKTRACK_COLUMNS}u; offset++) {
    if (offset > END_COLUMN - FIRST_COLUMN) { break; }
    let column = END_COLUMN - offset;
    if (column < WIDTH - 1u) {
      row = backpointers[backpointersOffset + (column + 1u) * STATES_PER_COLUMN + row];
    }
    boundary[boundaryOffset + column] = row;
  }
`;

export const SKYLINE_COLUMN_OBSERVATION = /* wgsl */ `
  let row = boundary[boundaryOffset + index];
  let rawOffset = rawColumnsOffset + 2u * index;
  const WINDOW = 12u;
  rawColumns[rawOffset] = -1.0;
  rawColumns[rawOffset + 1u] = 0.0;
  if (row < WINDOW + 2u || row + WINDOW > HEIGHT) { return; }
  let pixel = row * WIDTH + index;
  let edgeAbove = edge[edgeOffset + pixel - WIDTH];
  let edgeAtBoundary = edge[edgeOffset + pixel];
  let edgeBelow = edge[edgeOffset + pixel + WIDTH];
  let concavity = (edgeAtBoundary - edgeAbove) + (edgeAtBoundary - edgeBelow);
  let edgeScale = max(edgeAtBoundary, max(edgeAbove, edgeBelow));
  // Eight float32 epsilons leave a margin for rounding in the three edge samples.
  const CURVATURE_RELATIVE_FLOOR = 1.0 / 1048576.0;
  var displacement = 0.0;
  if (concavity > CURVATURE_RELATIVE_FLOOR * edgeScale) {
    displacement = clamp(0.5 * (edgeBelow - edgeAbove) / concavity, -0.5, 0.5);
  }
  var above = 0.0;
  var below = 0.0;
  for (var distance = 3u; distance < WINDOW + 3u; distance++) {
    above += sky[skyOffset + (row - distance) * WIDTH + index];
    below += sky[skyOffset + min(HEIGHT - 1u, row + distance - 2u) * WIDTH + index];
  }
  let contrast = smoothstep(0.03, 0.15, edgeAtBoundary);
  let darkening = 0.2 + 0.8 * smoothstep(-0.02, 0.03, polarity[polarityOffset + pixel]);
  rawColumns[rawOffset] = f32(row) + displacement;
  rawColumns[rawOffset + 1u] = contrast * darkening *
    smoothstep(0.3, 0.8, above / f32(WINDOW)) * (1.0 - below / f32(WINDOW));
`;

/**
 * Rigi refine/skyline-clean's local upper median. Positive float bits are ordered by row.
 * Binary rank selection keeps each invocation's memory independent of the window width.
 */
export const SKYLINE_SPIKE_DECLARATIONS = /* wgsl */ `
override WIDTH: u32;
override MEDIAN_RADIUS: u32;
override MINIMUM_RISE: f32;
fn hasSpikeEvidence(column: u32) -> bool {
  return rawColumns[rawColumnsOffset + 2u * column + 1u] > 0.05;
}
`;

export const SKYLINE_FLAG_SPIKES = /* wgsl */ `
  spikes[spikesOffset + index] = 0u;
  if (!hasSpikeEvidence(index)) { return; }
  let first = index - min(index, MEDIAN_RADIUS);
  let end = min(WIDTH, index + MEDIAN_RADIUS + 1u);
  var lower = 0xffffffffu;
  var upper = 0u;
  var count = 0u;
  for (var column = first; column < end; column++) {
    if (hasSpikeEvidence(column)) {
      let bits = bitcast<u32>(rawColumns[rawColumnsOffset + 2u * column]);
      lower = min(lower, bits);
      upper = max(upper, bits);
      count++;
    }
  }
  let row = rawColumns[rawColumnsOffset + 2u * index];
  if (bitcast<f32>(upper) - row <= MINIMUM_RISE) { return; }
  for (var step = 0u; step < 32u; step++) {
    if (lower == upper) { break; }
    let pivot = lower + (upper - lower) / 2u;
    var noGreater = 0u;
    for (var column = first; column < end; column++) {
      if (hasSpikeEvidence(column) && bitcast<u32>(rawColumns[rawColumnsOffset + 2u * column]) <= pivot) {
        noGreater++;
      }
    }
    if (noGreater > count / 2u) { upper = pivot; } else { lower = pivot + 1u; }
  }
  spikes[spikesOffset + index] = u32(bitcast<f32>(lower) - row > MINIMUM_RISE);
`;

export const SKYLINE_REJECT_SPIKES = /* wgsl */ `
  var rejectedSpike = false;
  if (spikes[spikesOffset + index] != 0u) {
    var runLength = 1u;
    let left = min(index, MAXIMUM_SPIKE_WIDTH);
    let right = min(WIDTH - 1u - index, MAXIMUM_SPIKE_WIDTH);
    for (var distance = 1u; distance <= left; distance++) {
      if (spikes[spikesOffset + index - distance] == 0u) { break; }
      runLength++;
    }
    for (var distance = 1u; distance <= right; distance++) {
      if (spikes[spikesOffset + index + distance] == 0u) { break; }
      runLength++;
    }
    rejectedSpike = runLength <= MAXIMUM_SPIKE_WIDTH;
  }
`;
