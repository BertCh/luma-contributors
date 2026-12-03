// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/counter-random-stream-kernels';

export const WAVE_COLLAPSE_RUN_STATE_LENGTH = 8;

export const WAVE_COLLAPSE_STATE_DECLARATIONS = /* wgsl */ `
const ITERATION_COUNT: u32 = 0u;
const RESTART_COUNT: u32 = 1u;
const RESET_DOMAINS: u32 = 2u;
const OBSERVED_CELL: u32 = 3u;
const OBSERVED_MASK: u32 = 4u;
const COMPLETE: u32 = 5u;
const CONTRADICTION: u32 = 6u;
const ITERATION_LIMIT_REACHED: u32 = 7u;
const MISSING_TILE: u32 = 0xffffffffu;
`;

export const WAVE_COLLAPSE_SUMMARY_DECLARATIONS = /* wgsl */ `
const CONTRADICTION_KEY: u32 = 0u;
const CHANGED_KEY: u32 = 1u;
const OBSERVATION_KEY_BASE: u32 = 2u;
const CELL_BITS: u32 = 16u;
const CELL_MASK: u32 = 0xffffu;
`;

const RANDOM_DECLARATIONS = /* wgsl */ `
${COUNTER_RANDOM_STREAM_WGSL}
fn getObservationWords(cell: u32, iteration: u32) -> vec4<u32> {
  // Use the shared counter-addressed stream with attempt number as scenario. One block has
  // separate words for the cell priority and the tile choice, so their addresses stay in sync.
  return counterRandomWords(CounterRandomKey(
    parameters[parametersOffset], runState[runStateOffset + RESTART_COUNT], cell, iteration, 0u
  ));
}
`;

export function getWaveCollapseInitialDomainDeclarations(
  tileCount: number,
  hasInitialDomains: boolean
): string {
  const readDomain = hasInitialDomains
    ? 'return initialDomains[initialDomainsOffset + cell] & FULL_DOMAIN;'
    : '_ = cell; return FULL_DOMAIN;';
  return /* wgsl */ `
const FULL_DOMAIN: u32 = ${2 ** tileCount - 1}u;

fn getInitialDomain(cell: u32) -> u32 {
  ${readDomain}
}
`;
}

export function getWaveCollapsePropagationDeclarations(
  width: number,
  height: number,
  tileCount: number,
  hasInitialDomains: boolean,
  collapse: boolean
): string {
  return /* wgsl */ `
${WAVE_COLLAPSE_STATE_DECLARATIONS}
${WAVE_COLLAPSE_SUMMARY_DECLARATIONS}
${collapse ? RANDOM_DECLARATIONS + getWaveCollapseInitialDomainDeclarations(tileCount, hasInitialDomains) : ''}
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;

fn getSourceDomain(cell: u32) -> u32 {
  ${
    collapse
      ? /* wgsl */ `
  if (runState[runStateOffset + RESET_DOMAINS] != 0u) {
    return getInitialDomain(cell);
  }
  if (cell == runState[runStateOffset + OBSERVED_CELL]) {
    return runState[runStateOffset + OBSERVED_MASK];
  }
  `
      : ''
  }
  return sourceDomains[sourceDomainsOffset + cell];
}

fn getRule(tile: u32, direction: u32) -> u32 {
  return parameters[parametersOffset + 1u + 2u * tile + direction];
}

// For an east or south edge, keep each current tile with some allowed neighbor.
fn getForwardSupport(domain: u32, neighbor: u32, direction: u32) -> u32 {
  var supported = 0u;
  var remaining = domain;
  while (remaining != 0u) {
    let tile = firstTrailingBit(remaining);
    let bit = 1u << tile;
    if ((getRule(tile, direction) & neighbor) != 0u) {
      supported |= bit;
    }
    remaining ^= bit;
  }
  return supported;
}

// For the reverse arc of that same edge, union the rows of the neighbor's possible tiles.
fn getReverseSupport(domain: u32, neighbor: u32, direction: u32) -> u32 {
  var supported = 0u;
  var remaining = neighbor;
  while (remaining != 0u) {
    let tile = firstTrailingBit(remaining);
    supported |= getRule(tile, direction);
    remaining ^= 1u << tile;
  }
  return domain & supported;
}
`;
}

export function getWaveCollapsePropagationBody(collapse: boolean): string {
  const priority = collapse
    ? /* wgsl */ `
let tileCount = countOneBits(domain);
var priorityWord = MISSING_TILE;
if (cellKey == MISSING_TILE && tileCount > 1u) {
  priorityWord = getObservationWords(index, runState[runStateOffset + ITERATION_COUNT]).x;
  // Entropy ranks first. The high priority word selects the eligible bucket for the next minimum.
  cellKey = OBSERVATION_KEY_BASE + (((tileCount - 2u) << CELL_BITS) | (priorityWord >> CELL_BITS));
}
tieKeys[tieKeysOffset + index] = priorityWord;
`
    : '';
  return /* wgsl */ `
let original = getSourceDomain(index);
let column = index % WIDTH;
let row = index / WIDTH;
var domain = original;
if (column + 1u < WIDTH) {
  domain = getForwardSupport(domain, getSourceDomain(index + 1u), 0u);
}
if (column != 0u && domain != 0u) {
  domain = getReverseSupport(domain, getSourceDomain(index - 1u), 0u);
}
if (row + 1u < HEIGHT && domain != 0u) {
  domain = getForwardSupport(domain, getSourceDomain(index + WIDTH), 1u);
}
if (row != 0u && domain != 0u) {
  domain = getReverseSupport(domain, getSourceDomain(index - WIDTH), 1u);
}
destinationDomains[destinationDomainsOffset + index] = domain;

var cellKey = MISSING_TILE;
if (domain == 0u) {
  cellKey = CONTRADICTION_KEY;
} else if (domain != original) {
  cellKey = CHANGED_KEY;
}
${priority}
cellKeys[cellKeysOffset + index] = cellKey;
`;
}

export const WAVE_COLLAPSE_TIE_BODY = /* wgsl */ `
let summary = minimumKey[minimumKeyOffset];
var tieKey = MISSING_TILE;
if (summary >= OBSERVATION_KEY_BASE && summary != MISSING_TILE &&
    cellKeys[cellKeysOffset + index] == summary) {
  tieKey = ((tieKeys[tieKeysOffset + index] & CELL_MASK) << CELL_BITS) | index;
}
tieKeys[tieKeysOffset + index] = tieKey;
`;

export function getWaveCollapseAdvanceDeclarations(collapse: boolean, armNext: string): string {
  return /* wgsl */ `
${WAVE_COLLAPSE_STATE_DECLARATIONS}
${WAVE_COLLAPSE_SUMMARY_DECLARATIONS}
${collapse ? RANDOM_DECLARATIONS + 'override MAXIMUM_RESTARTS: u32;' : ''}
override HAS_NEXT_ROUND: u32;
override NEXT_ROUND_WORD_OFFSET: u32;

fn armNextRound() {
  ${armNext}
}
`;
}

export function getWaveCollapseAdvanceBody(collapse: boolean): string {
  if (!collapse) {
    return /* wgsl */ `
runState[runStateOffset + ITERATION_COUNT] += 1u;
let summary = minimumKey[minimumKeyOffset];
if (summary == CONTRADICTION_KEY) {
  runState[runStateOffset + CONTRADICTION] = 1u;
} else if (summary == MISSING_TILE) {
  runState[runStateOffset + COMPLETE] = 1u;
} else if (HAS_NEXT_ROUND == 0u) {
  runState[runStateOffset + ITERATION_LIMIT_REACHED] = 1u;
} else {
  armNextRound();
}
`;
  }
  return /* wgsl */ `
let iteration = runState[runStateOffset + ITERATION_COUNT];
runState[runStateOffset + ITERATION_COUNT] = iteration + 1u;
runState[runStateOffset + RESET_DOMAINS] = 0u;
runState[runStateOffset + OBSERVED_CELL] = MISSING_TILE;

let summary = minimumKey[minimumKeyOffset];
if (summary == CONTRADICTION_KEY) {
  let canRestart = runState[runStateOffset + RESTART_COUNT] < MAXIMUM_RESTARTS;
  if (canRestart && HAS_NEXT_ROUND != 0u) {
    runState[runStateOffset + RESTART_COUNT] += 1u;
    runState[runStateOffset + RESET_DOMAINS] = 1u;
    armNextRound();
    return;
  }
  runState[runStateOffset + CONTRADICTION] = 1u;
  runState[runStateOffset + ITERATION_LIMIT_REACHED] = u32(canRestart);
} else if (summary == MISSING_TILE) {
  runState[runStateOffset + COMPLETE] = 1u;
} else if (HAS_NEXT_ROUND == 0u) {
  runState[runStateOffset + ITERATION_LIMIT_REACHED] = 1u;
} else {
  if (summary != CHANGED_KEY) {
    // An eligible cell is guaranteed by summary. If the minimum ties the unsigned sentinel,
    // the sole eligible minimum is the final address with all 16 low priority bits set.
    let cell = minimumTieKey[minimumTieKeyOffset] & CELL_MASK;
    var remaining = revisedDomains[revisedDomainsOffset + cell];
    let randomWords = getObservationWords(cell, iteration);
    let ordinal = philoxMulHiLo(randomWords.y, countOneBits(remaining)).x;
    // ordinal is at most 31. Drop that many lower-index members of the domain.
    for (var skipped = 0u; skipped < ordinal; skipped++) {
      remaining &= remaining - 1u;
    }
    runState[runStateOffset + OBSERVED_CELL] = cell;
    runState[runStateOffset + OBSERVED_MASK] = 1u << firstTrailingBit(remaining);
  }
  armNextRound();
}
`;
}
