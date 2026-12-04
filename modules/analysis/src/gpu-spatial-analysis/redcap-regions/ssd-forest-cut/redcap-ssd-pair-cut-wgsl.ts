// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Pair plan layout: [pair count to score, candidate overflow, edge count, minimum region size].
export const REDCAP_SSD_PAIR_PLAN_LENGTH = 4;
export const REDCAP_SSD_PAIR_EDGE_COUNT_WORD = 2;
export const REDCAP_SSD_PAIR_PLAN_WGSL = /* wgsl */ `
const PAIR_OVERFLOW: u32 = 1u;
const PAIR_EDGE_COUNT: u32 = ${REDCAP_SSD_PAIR_EDGE_COUNT_WORD}u;
const PAIR_REGION_FLOOR: u32 = 3u;
`;

export const REDCAP_SSD_PLAN_PAIRS_WGSL = /* wgsl */ `
  let componentCount = state[stateOffset + FOREST_COUNT];
  let floorSize = parameters[parametersOffset + 1u];
  plan[planOffset] = 0u;
  plan[planOffset + PAIR_OVERFLOW] = 0u;
  plan[planOffset + PAIR_EDGE_COUNT] = 0u;
  plan[planOffset + PAIR_REGION_FLOOR] = floorSize;
  if (!isForestInputUsable() || parameters[parametersOffset] != componentCount + 2u) { return; }
  if (floorSize > 1u && parameters[parametersOffset] > state[stateOffset + FLOOR_REGION_UPPER_BOUND]) {
    return;
  }

  let edgeCount = ROWS - componentCount;
  // A valid two-cut request necessarily has at least two edges. Check the budget before
  // multiplying: the full forest could have far more pairs than a u32 can represent.
  if (edgeCount > (2u * PAIR_CAPACITY) / (edgeCount - 1u)) {
    plan[planOffset + PAIR_OVERFLOW] = 1u;
    return;
  }
  plan[planOffset] = (edgeCount * (edgeCount - 1u)) / 2u;
`;

export const REDCAP_SSD_PAIR_ORDER_WGSL = /* wgsl */ `
fn getPairPrefix(first: u32, edgeCount: u32) -> u32 {
  // Sum of the partner counts for edges with ordinals less than first.
  return (first * (2u * edgeCount - first - 1u)) / 2u;
}

fn getPairOrdinals(pairIndex: u32) -> vec2<u32> {
  let edgeCount = plan[planOffset + PAIR_EDGE_COUNT];
  var first = 0u;
  var upper = edgeCount - 1u;
  for (var step = 0u; step < PAIR_SEARCH_STEPS; step++) {
    if (first + 1u >= upper) { break; }
    let middle = (first + upper) / 2u;
    if (getPairPrefix(middle, edgeCount) <= pairIndex) {
      first = middle;
    } else {
      upper = middle;
    }
  }
  let second = first + 1u + pairIndex - getPairPrefix(first, edgeCount);
  return vec2<u32>(first, second);
}
`;

export const REDCAP_SSD_PAIR_MOMENTS_WGSL = /* wgsl */ `
struct PairMoments {
  firstRegion: Moments,
  secondRegion: Moments,
  remainder: Moments,
}

// Both cuts lie in the same original component. The later subtree is either
// wholly inside the first or wholly after it in preorder.
fn getPairMoments(
  root: u32, componentPast: u32, first: u32, firstPast: u32, second: u32, secondPast: u32,
  column: u32
) -> PairMoments {
  let secondRegion = getRangeMoments(second, secondPast, column);
  let before = getRangeMoments(root, first, column);
  if (second < firstPast) {
    return PairMoments(
      mergeMoments(getRangeMoments(first, second, column),
        getRangeMoments(secondPast, firstPast, column)),
      secondRegion,
      mergeMoments(before, getRangeMoments(firstPast, componentPast, column))
    );
  }
  return PairMoments(
    getRangeMoments(first, firstPast, column),
    secondRegion,
    mergeMoments(mergeMoments(before, getRangeMoments(firstPast, second, column)),
      getRangeMoments(secondPast, componentPast, column))
  );
}
`;

export const REDCAP_SSD_PAIR_GAIN_WGSL = /* wgsl */ `
fn addPairGain(gain: vec2<f32>, contribution: f32) -> vec2<f32> {
  let sum = gain.x + contribution;
  return vec2<f32>(sum, gain.y + getAdditionRoundingError(gain.x, contribution, sum));
}

fn getBetweenRegionNumerator(first: Moments, second: Moments) -> f32 {
  let gap = first.mean - second.mean;
  let magnitude = bitcast<u32>(gap) & 0x7fffffffu;
  if (magnitude != 0u && magnitude < 0x20000000u) { return -1.0; }
  return (gap * gap) * (f32(first.count) * f32(second.count));
}
`;

export const REDCAP_SSD_SCORE_PAIRS_WGSL = /* wgsl */ `
  candidates[candidatesOffset + index] = 0u;
  candidates[candidatesOffset + PAIR_CAPACITY + index] = 0u;
  if (index >= plan[planOffset]) { return; }
  let ordinals = getPairOrdinals(index);
  let first = edges[edgesOffset + ordinals.x];
  let second = edges[edgesOffset + ordinals.y];
  let firstPast = subtreeEnds[subtreeEndsOffset + first];
  let secondPast = subtreeEnds[subtreeEndsOffset + second];
  let firstRoot = roots[rootsOffset + first];
  let secondRoot = roots[rootsOffset + second];
  let firstComponentPast = subtreeEnds[subtreeEndsOffset + firstRoot];
  let secondComponentPast = subtreeEnds[subtreeEndsOffset + secondRoot];
  let firstComponentCount = firstComponentPast - firstRoot;
  let secondComponentCount = secondComponentPast - secondRoot;
  let secondCount = secondPast - second;
  var firstCount = firstPast - first;
  var remainderCount = firstComponentCount - firstCount;
  let sameComponent = firstRoot == secondRoot;
  let floorSize = plan[planOffset + PAIR_REGION_FLOOR];
  if (sameComponent) {
    if (second < firstPast) {
      firstCount -= secondCount;
    } else {
      remainderCount -= secondCount;
    }
  } else if (secondComponentCount - secondCount < floorSize) {
    return;
  }
  if (firstCount < floorSize || secondCount < floorSize || remainderCount < floorSize) { return; }

  var gain = vec2<f32>(0.0);
  for (var column = 0u; column < COLUMNS; column++) {
    // Between-region SSD equals sum_{i < j} count_i * count_j * (mean_i - mean_j)^2
    // divided by the original component count. Each original component has its own denominator.
    if (sameComponent) {
      let regions = getPairMoments(firstRoot, firstComponentPast, first, firstPast,
        second, secondPast, column);
      let betweenCuts = getBetweenRegionNumerator(regions.firstRegion, regions.secondRegion);
      let firstToRemainder = getBetweenRegionNumerator(regions.firstRegion, regions.remainder);
      let secondToRemainder = getBetweenRegionNumerator(regions.secondRegion, regions.remainder);
      if (min(betweenCuts, min(firstToRemainder, secondToRemainder)) < 0.0) {
        atomicAdd(&gainDiagnostics[gainDiagnosticsOffset], 1u);
        return;
      }
      gain = addPairGain(gain, betweenCuts / f32(firstComponentCount));
      gain = addPairGain(gain, firstToRemainder / f32(firstComponentCount));
      gain = addPairGain(gain, secondToRemainder / f32(firstComponentCount));
    } else {
      let firstSplit = getCutMoments(firstRoot, firstComponentPast, first, firstPast, column);
      let secondSplit = getCutMoments(secondRoot, secondComponentPast, second, secondPast, column);
      let firstGain = getBetweenRegionNumerator(firstSplit.subtree, firstSplit.remainder);
      let secondGain = getBetweenRegionNumerator(secondSplit.subtree, secondSplit.remainder);
      if (min(firstGain, secondGain) < 0.0) {
        atomicAdd(&gainDiagnostics[gainDiagnosticsOffset], 1u);
        return;
      }
      gain = addPairGain(gain, firstGain / f32(firstComponentCount));
      gain = addPairGain(gain, secondGain / f32(secondComponentCount));
    }
  }
  let leading = gain.x + gain.y;
  let trailing = getAdditionRoundingError(gain.x, gain.y, leading);
  candidates[candidatesOffset + index] = bitcast<u32>(leading) + 1u;
  candidates[candidatesOffset + PAIR_CAPACITY + index] =
    getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(trailing));
`;
