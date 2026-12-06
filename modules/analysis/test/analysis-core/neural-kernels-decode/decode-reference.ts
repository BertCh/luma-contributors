// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Exact integer dot products before the width-four attention scale of one half. */
export const CANCELLING_ATTENTION_CASES = [
  {query: [4096, 4096, 1, 0], first: [0, 0, 0, 0], second: [4096, -4096, 1, 0], dots: [0, 1]},
  {query: [4096, 4096, 1, 0], first: [0, 0, 2, 0], second: [4096, -4096, 3, 0], dots: [2, 3]},
  {query: [4096, 4096, 1, 0], first: [0, 0, 16, 0], second: [4096, -4096, 17, 0], dots: [16, 17]},
  {
    query: [4096, 4096, 1, 0],
    first: [0, 0, 8192, 0],
    second: [4096, -4096, 8193, 0],
    dots: [8192, 8193]
  },
  // 4097 squared exceeds 4096 × 4098 by exactly one.
  {query: [4097, 4096, 0, 0], first: [0, 0, 0, 0], second: [4097, -4098, 0, 0], dots: [0, 1]}
] as const;

/** A test-only cache with one array of key/value rows per head. */
export type DecodeReferenceCache = {
  capacity: number;
  heads: {keys: number[][]; values: number[][]}[];
};

export function appendReferenceCache(
  cache: DecodeReferenceCache,
  perHead: readonly {keys: number[][]; values: number[][]}[]
): boolean {
  if (cache.heads[0].keys.length + perHead[0].keys.length > cache.capacity) return false;
  cache.heads.forEach((head, index) => {
    head.keys.push(...perHead[index].keys);
    head.values.push(...perHead[index].values);
  });
  return true;
}

export function rewindReferenceCache(cache: DecodeReferenceCache, count: number): boolean {
  if (count > cache.heads[0].keys.length || count < 0) return false;
  for (const head of cache.heads) {
    head.keys.length = count;
    head.values.length = count;
  }
  return true;
}

/** Float64 softmax benchmark with the GPU's causal-position and cache-capacity refusal. */
export function referenceDecodeAttention(
  queries: readonly number[][],
  cache: DecodeReferenceCache,
  valueWidth: number,
  queryPosition?: number
): number[] {
  if (
    cache.heads.some(head => head.keys.length > cache.capacity) ||
    (queryPosition !== undefined &&
      (!Number.isInteger(queryPosition) || queryPosition < 0 || queryPosition >= cache.capacity))
  ) {
    return Array<number>(queries.length * valueWidth).fill(NaN);
  }
  return queries.flatMap((query, headIndex) => {
    const groupSize = queries.length / cache.heads.length;
    const {keys, values} = cache.heads[Math.floor(headIndex / groupSize)];
    const liveKeys = queryPosition === undefined ? keys : keys.slice(0, queryPosition + 1);
    if (liveKeys.length === 0) return Array<number>(valueWidth).fill(0);
    const scores = liveKeys.map(key => dot(query, key) / Math.sqrt(query.length));
    const maximum = Math.max(...scores);
    const masses = scores.map(score => Math.exp(score - maximum));
    const total = masses.reduce((sum, mass) => sum + mass, 0);
    return Array.from(
      {length: valueWidth},
      (_, channel) =>
        masses.reduce((sum, mass, index) => sum + mass * values[index][channel], 0) / total
    );
  });
}

function dot(left: readonly number[], right: readonly number[]): number {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

export function referenceMatVec(
  input: readonly number[],
  weights: readonly number[][],
  bias?: readonly number[]
): number[] {
  return weights.map((row, index) => dot(input, row) + (bias?.[index] ?? 0));
}

export function referenceRMSNorm(
  inputs: readonly number[][],
  epsilon: number,
  scale?: readonly number[]
): number[] {
  return inputs.flatMap(row => {
    const denominator = Math.sqrt(dot(row, row) / row.length + epsilon);
    return row.map((value, channel) => (value / denominator) * (scale?.[channel] ?? 1));
  });
}

export function referenceSwiGLU(gate: readonly number[], up: readonly number[]): number[] {
  return gate.map((value, index) => (value / (1 + Math.exp(-value))) * up[index]);
}

/** Philox4x32-10 using exact 64-bit products from the Random123 round definition. */
export function referencePhiloxWord({
  seed,
  scenario,
  cell,
  step,
  draw
}: {
  seed: number;
  scenario: number;
  cell: number;
  step: number;
  draw: number;
}): number {
  const wordMask = (1n << 32n) - 1n;
  let counter = [BigInt(cell), BigInt(step), BigInt(draw), 0x43525331n];
  for (let round = 0n; round < 10n; round++) {
    const keyFirst = (BigInt(seed) + round * 0x9e3779b9n) & wordMask;
    const keySecond = (BigInt(scenario) + round * 0xbb67ae85n) & wordMask;
    const first = 0xd2511f53n * counter[0];
    const second = 0xcd9e8d57n * counter[2];
    counter = [
      (second >> 32n) ^ counter[1] ^ keyFirst,
      second & wordMask,
      (first >> 32n) ^ counter[3] ^ keySecond,
      first & wordMask
    ];
  }
  return Number(counter[0]);
}

export function referenceToken(
  logits: readonly number[],
  options?: {uniform: number; topK?: number; topP?: number; temperature?: number}
): number {
  const ranked = logits
    .map((score, token) => ({score, token}))
    .filter(({score}) => Number.isFinite(score))
    .sort((first, second) => second.score - first.score || first.token - second.token);
  if (ranked.length === 0) return 0xffffffff;
  if (!options) return ranked[0].token;

  const {uniform, topK = 0, topP = 1, temperature = 1} = options;
  if (
    !Number.isInteger(topK) ||
    topK < 0 ||
    topK > logits.length ||
    !(topP >= 2 ** -126 && topP <= 1) ||
    !(temperature >= 2 ** -126 && temperature <= (2 - 2 ** -23) * 2 ** 127)
  ) {
    return 0xffffffff;
  }
  const candidates = topK > 0 ? ranked.slice(0, topK) : ranked;
  const weights = candidates.map(({score}) => Math.exp((score - ranked[0].score) / temperature));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  let retainedMass = 0;
  let count = 0;
  do {
    retainedMass += weights[count++];
  } while (count < weights.length && retainedMass < topP * total);

  const threshold = uniform * retainedMass;
  let prefix = 0;
  for (let index = 0; index < count; index++) {
    prefix += weights[index];
    if (prefix > threshold) return candidates[index].token;
  }
  return candidates[count - 1].token;
}
