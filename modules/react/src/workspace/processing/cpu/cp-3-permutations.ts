// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPermutationSeedKey} from '@luma-contributors/analysis/gpu-spatial-analysis';

// Philox4x32-10 constants from Random123. Use the local-permutation counter domain so a
// (source row, permutation) addresses the same donors on both engines.
const FIRST_MULTIPLIER = 0xd2511f53;
const SECOND_MULTIPLIER = 0xcd9e8d57;
const FIRST_KEY_INCREMENT = 0x9e3779b9;
const SECOND_KEY_INCREMENT = 0xbb67ae85;
const LOCAL_PERMUTATION_DOMAIN = 0x10ca1;
const WORD_RANGE = 2 ** 32;
const HALF_WORD_RANGE = 2 ** 16;
const [FIRST_SEED_WORD, SECOND_SEED_WORD] = getPermutationSeedKey(1);

/** High word of an unsigned product, using exact binary64 half-word products. */
function multiplyHigh(first: number, second: number) {
  const lowProduct = first * (second & 0xffff);
  const highProduct = first * (second >>> 16);
  return Math.floor((highProduct + Math.floor(lowProduct / HALF_WORD_RANGE)) / HALF_WORD_RANGE);
}

function fillRandomBlock(words: Uint32Array, block: number, row: number, permutation: number) {
  let first = block;
  let second = row;
  let third = permutation;
  let fourth = LOCAL_PERMUTATION_DOMAIN;
  for (let round = 0; round < 10; round++) {
    const firstKey = (FIRST_SEED_WORD + round * FIRST_KEY_INCREMENT) >>> 0;
    const secondKey = (SECOND_SEED_WORD + round * SECOND_KEY_INCREMENT) >>> 0;
    const nextFirst = (multiplyHigh(SECOND_MULTIPLIER, third) ^ second ^ firstKey) >>> 0;
    const nextThird = (multiplyHigh(FIRST_MULTIPLIER, first) ^ fourth ^ secondKey) >>> 0;
    second = Math.imul(SECOND_MULTIPLIER, third) >>> 0;
    fourth = Math.imul(FIRST_MULTIPLIER, first) >>> 0;
    first = nextFirst;
    third = nextThird;
  }
  words[0] = first;
  words[1] = second;
  words[2] = third;
  words[3] = fourth;
}

/** Two-sided conditional inference, using an ordered sample of other analysis rows per draw. */
export function getPermutationProbability({
  row,
  position,
  neighbors,
  positions,
  values,
  weight,
  permutations,
  hot
}: {
  row: number;
  position: number;
  neighbors: readonly number[];
  positions: Int32Array;
  values: Float32Array;
  weight: number;
  permutations: number;
  hot: boolean;
}) {
  const focus = values[position];
  const term = (lag: number) => Math.fround(hot ? lag + focus : lag * focus);
  const addNeighbor = (lag: number, value: number) =>
    Math.fround(lag + Math.fround(weight * value));
  let observedLag = 0;
  for (const neighbor of neighbors) {
    observedLag = addNeighbor(observedLag, values[positions[neighbor]]);
  }
  const observed = term(observedLag);
  if (!Number.isFinite(observed)) return NaN;
  const others = values.length - 1;
  // Equal-weight draws covering the whole donor population differ only in summation order.
  if (neighbors.length === others || (!hot && focus === 0)) return 1;

  const swaps = new Map<number, number>();
  const words = new Uint32Array(4);
  let greater = 0;
  let lesser = 0;
  for (let permutation = 0; permutation < permutations; permutation++) {
    swaps.clear();
    let block = 0;
    let lane = words.length;
    let lag = 0;
    for (let slot = 0; slot < neighbors.length; slot++) {
      const bound = others - slot;
      const threshold = WORD_RANGE % bound;
      let word: number;
      // Multiply-and-reject yields a uniform offset even when bound does not divide 2^32.
      do {
        if (lane === words.length) {
          fillRandomBlock(words, block++, row, permutation);
          lane = 0;
        }
        word = words[lane++];
      } while (Math.imul(word, bound) >>> 0 < threshold);
      const pick = slot + multiplyHigh(word, bound);
      const donor = swaps.get(pick) ?? pick;
      swaps.set(pick, swaps.get(slot) ?? slot);
      lag = addNeighbor(lag, values[donor < position ? donor : donor + 1]);
    }
    const simulated = term(lag);
    if (simulated >= observed) greater++;
    if (simulated <= observed) lesser++;
  }
  return Math.min(1, (2 * (1 + Math.min(greater, lesser))) / (permutations + 1));
}
