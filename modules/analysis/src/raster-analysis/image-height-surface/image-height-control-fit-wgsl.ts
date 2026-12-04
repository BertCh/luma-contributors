// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  HEIGHT_CONTROL_CANDIDATES_PER_TILE,
  MINIMUM_HEIGHT_CONTROL_COUNT
} from './image-height-control-parameters';
import {HEIGHT_CONTROL_TILE_LAYOUT_WGSL} from './image-height-control-visibility-wgsl';
import {
  HEIGHT_SURFACE_FIT_BODY,
  HEIGHT_SURFACE_RELATIVE_INVERSE_WGSL
} from './image-height-surface-kernels';
import {GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT} from './image-height-surface-parameters';

/** One pooled least-squares hypothesis and the unordered pairs of the two candidates per tile. */
export function getHeightControlHypothesisCount(tileCount: number): number {
  const candidateCount = HEIGHT_CONTROL_CANDIDATES_PER_TILE * tileCount;
  return 1 + (candidateCount * (candidateCount - 1)) / 2;
}

function getHeightControlPairWGSL(tileCount: number): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${HEIGHT_CONTROL_TILE_LAYOUT_WGSL}
const ANCHOR_COUNT = ${tileCount}u;
const MAXIMUM_ANCHORS = ${GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT}u;
const MINIMUM_CONTROLS = ${MINIMUM_HEIGHT_CONTROL_COUNT}u;

fn getControlPair(candidate: u32) -> vec2f {
  let word = tileControlsOffset + TILE_CONTROL_WORDS * candidate;
  return vec2f(bitcast<f32>(tileControls[word + 2u]), bitcast<f32>(tileControls[word + 3u]));
}
`;
}

export function getHeightControlSeedWGSL(tileCount: number): string {
  return (
    getHeightControlPairWGSL(tileCount) +
    /* wgsl */ `
fn getAnchor(anchorIndex: u32) -> vec2f {
  return getControlPair(anchorIndex);
}
`
  );
}

export const HEIGHT_CONTROL_SEED_BODY = /* wgsl */ `
state[stateOffset] = 0.0;
${HEIGHT_SURFACE_FIT_BODY}
`;

export function getHeightControlHypothesisWGSL(tileCount: number): string {
  return (
    getHeightControlPairWGSL(tileCount) +
    /* wgsl */ `
const CANDIDATE_COUNT = ${HEIGHT_CONTROL_CANDIDATES_PER_TILE * tileCount}u;
// Up to 2016 pairs and one all-primary least-squares hypothesis fit in eleven bits.
const HYPOTHESIS_INDEX_MASK = 2047u;

struct ControlHypothesis {
  predictorOrigin: f32,
  predictorSpan: f32,
  predictorMean: f32,
  inverseMean: f32,
  slope: f32,
  inverseScale: f32,
}

fn getControlHypothesis(hypothesisIndex: u32) -> ControlHypothesis {
  let invalid = ControlHypothesis(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  if (hypothesisIndex == 0u) {
    if (seedFit[seedFitOffset] != 1.0) { return invalid; }
    return ControlHypothesis(
      seedFit[seedFitOffset + 1u], seedFit[seedFitOffset + 2u],
      seedFit[seedFitOffset + 3u], seedFit[seedFitOffset + 4u],
      seedFit[seedFitOffset + 5u], seedFit[seedFitOffset + 6u]
    );
  }
  // Pairs are ordered by increasing second index, then increasing first index.
  let pairIndex = hypothesisIndex - 1u;
  var lower = 1u;
  var upper = CANDIDATE_COUNT;
  while (upper - lower > 1u) {
    let middle = (lower + upper) / 2u;
    if (middle * (middle - 1u) / 2u <= pairIndex) { lower = middle; } else { upper = middle; }
  }
  let firstIndex = pairIndex - lower * (lower - 1u) / 2u;
  if (firstIndex % ANCHOR_COUNT == lower % ANCHOR_COUNT) { return invalid; }
  let first = getControlPair(firstIndex);
  let second = getControlPair(lower);
  if (first.y <= 0.0 || second.y <= 0.0) { return invalid; }
  let delta = second - first;
  if (!isFiniteValue(delta.x) || abs(delta.x) < 0x1p-126f || delta.y == 0.0 ||
      (delta.x > 0.0) != (delta.y > 0.0)) { return invalid; }
  return ControlHypothesis(first.x, delta.x, 0.0, first.y, delta.y, 1.0);
}

fn getHypothesisResidual(hypothesis: ControlHypothesis, pair: vec2f) -> f32 {
  let scaled = (pair.x - hypothesis.predictorOrigin) / hypothesis.predictorSpan;
  let inverseDepth = (hypothesis.inverseMean +
    (scaled - hypothesis.predictorMean) * hypothesis.slope) * hypothesis.inverseScale;
  return abs(inverseDepth / pair.y - 1.0);
}

// Pick the highest-confidence inlier from the two ranked rows for this tile.
fn getHypothesisInlier(hypothesis: ControlHypothesis, tile: u32, tolerance: f32) -> vec2f {
  for (var candidate = tile; candidate < CANDIDATE_COUNT; candidate += ANCHOR_COUNT) {
    let pair = getControlPair(candidate);
    if (pair.y <= 0.0) { continue; }
    let residual = getHypothesisResidual(hypothesis, pair);
    if (isFiniteValue(residual) && residual <= tolerance) { return vec2f(f32(candidate), residual); }
  }
  return vec2f(-1.0);
}
`
  );
}

export const HEIGHT_CONTROL_HYPOTHESIS_BODY = /* wgsl */ `
winningKeys[winningKeysOffset + index] = 0u;
let hypothesis = getControlHypothesis(index);
if (hypothesis.predictorSpan == 0.0) { return; }
let tolerance = controlParameters[controlParametersOffset + 1u];
var support = 0u;
var squaredResidualSum = 0.0;
for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
  let inlier = getHypothesisInlier(hypothesis, tile, tolerance);
  if (inlier.x >= 0.0) {
    support++;
    let scaledResidual = inlier.y / tolerance;
    squaredResidualSum += scaledResidual * scaledResidual;
  }
}
if (support < MINIMUM_CONTROLS) { return; }
// Valid supports 3–32 map to 1–30, leaving five bits for support and sixteen for quality.
let quality = u32(65535.0 * clamp(1.0 - squaredResidualSum / f32(support), 0.0, 1.0));
winningKeys[winningKeysOffset + index] =
  ((support - MINIMUM_CONTROLS + 1u) << 27u) | (quality << 11u) | (HYPOTHESIS_INDEX_MASK - index);
`;

export const HEIGHT_CONTROL_REFINE_WGSL = /* wgsl */ `
var<private> retainedTiles: u32;
var<private> backupTiles: u32;

fn getRetainedCandidate(tile: u32) -> u32 {
  return tile + select(0u, ANCHOR_COUNT, (backupTiles & (1u << tile)) != 0u);
}

fn getAnchor(anchorIndex: u32) -> vec2f {
  if ((retainedTiles & (1u << anchorIndex)) == 0u) { return vec2f(0.0); }
  return getControlPair(getRetainedCandidate(anchorIndex));
}

fn refitHeightControls() {
  state[stateOffset] = 0.0;
  ${HEIGHT_SURFACE_FIT_BODY}
}
`;

export const HEIGHT_CONTROL_REFINE_BODY = /* wgsl */ `
state[stateOffset] = 0.0;
for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
  let word = anchorsOffset + 2u * tile;
  anchors[word] = 0xffffffffu;
  anchors[word + 1u] = 0xffffffffu;
}
let winningKey = bestHypothesis[bestHypothesisOffset];
if (winningKey == 0u) { return; }
let hypothesis = getControlHypothesis(HYPOTHESIS_INDEX_MASK - (winningKey & HYPOTHESIS_INDEX_MASK));
let tolerance = controlParameters[controlParametersOffset + 1u];
retainedTiles = 0u;
backupTiles = 0u;
var populatedTiles = 0u;
for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
  if (getControlPair(tile).y <= 0.0) { continue; }
  populatedTiles++;
  let inlier = getHypothesisInlier(hypothesis, tile, tolerance);
  if (inlier.x >= 0.0) {
    retainedTiles |= 1u << tile;
    if (u32(inlier.x) >= ANCHOR_COUNT) { backupTiles |= 1u << tile; }
  }
}
let requiredCount = max(MINIMUM_CONTROLS, populatedTiles / 2u + 1u);
// Each unsuccessful check removes at least one tile, so ANCHOR_COUNT refits suffice.
for (var refitIndex = 0u; refitIndex < ANCHOR_COUNT; refitIndex++) {
  state[stateOffset] = 0.0;
  if (countOneBits(retainedTiles) < requiredCount) { return; }
  refitHeightControls();
  if (state[stateOffset] != 1.0) { return; }
  var nextTiles = retainedTiles;
  for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
    if ((retainedTiles & (1u << tile)) == 0u) { continue; }
    let pair = getAnchor(tile);
    let prediction = pair.x;
    ${HEIGHT_SURFACE_RELATIVE_INVERSE_WGSL}
    let residual = abs(inverseDepth / pair.y - 1.0);
    if (!isFiniteValue(residual) || residual > tolerance || inverseDepth < 0x1p-126f) {
      nextTiles &= ~(1u << tile);
    }
  }
  if (nextTiles == retainedTiles) {
    for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
      if ((retainedTiles & (1u << tile)) == 0u) { continue; }
      let inputWord = tileControlsOffset + TILE_CONTROL_WORDS * getRetainedCandidate(tile);
      let outputWord = anchorsOffset + 2u * tile;
      anchors[outputWord] = tileControls[inputWord];
      anchors[outputWord + 1u] = tileControls[inputWord + 1u];
    }
    return;
  }
  retainedTiles = nextTiles;
}
state[stateOffset] = 0.0;
`;
