// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateRequirement} from '../../kernels/gpu-contributor-utils';
import {BYTE_PAIR_TOKENIZER_LIMITS, readTokenPiece, TOKENIZER_ID} from './byte-pair-config';

type MergeRule = {rank: number; tokenId: number};
type MergeRules = ReadonlyMap<number, ReadonlyMap<number, MergeRule>>;
type Candidate = {left: number; right: number; rule: MergeRule};

export function readMergeRules(
  value: unknown,
  vocabulary: ReadonlyMap<string, number>
): MergeRules {
  validateRequirement(TOKENIZER_ID, Array.isArray(value), 'model.merges must be an ordered array');
  validateCapacity(
    TOKENIZER_ID,
    'model.merges.length',
    value.length,
    0,
    BYTE_PAIR_TOKENIZER_LIMITS.maximumMerges
  );
  const rules = new Map<number, Map<number, MergeRule>>();
  for (const [rank, entry] of value.entries()) {
    const path = `model.merges[${rank}]`;
    const pair: unknown = typeof entry === 'string' ? entry.split(' ') : entry;
    validateRequirement(
      TOKENIZER_ID,
      Array.isArray(pair) && pair.length === 2,
      `${path} must supply two pieces as a pair or a single-space-separated string`
    );
    const left = readTokenPiece(pair[0], `${path}[0]`);
    const right = readTokenPiece(pair[1], `${path}[1]`);
    const leftId = vocabulary.get(left);
    const rightId = vocabulary.get(right);
    const tokenId = vocabulary.get(left + right);
    validateRequirement(
      TOKENIZER_ID,
      leftId !== undefined && rightId !== undefined && tokenId !== undefined,
      `${path} pieces and their concatenation must exist in model.vocab`
    );
    let rightRules = rules.get(leftId);
    if (!rightRules) {
      rightRules = new Map();
      rules.set(leftId, rightRules);
    }
    validateRequirement(TOKENIZER_ID, !rightRules.has(rightId), `${path} must be a unique pair`);
    rightRules.set(rightId, {rank, tokenId});
  }
  return rules;
}

function isEarlier(first: Candidate, second: Candidate): boolean {
  return (
    first.rule.rank < second.rule.rank ||
    (first.rule.rank === second.rule.rank && first.left < second.left)
  );
}

function pushCandidate(queue: Candidate[], candidate: Candidate): void {
  let index = queue.length;
  queue.push(candidate);
  while (index > 0) {
    const parent = (index - 1) >>> 1;
    if (!isEarlier(candidate, queue[parent])) break;
    queue[index] = queue[parent];
    index = parent;
  }
  queue[index] = candidate;
}

function popCandidate(queue: Candidate[]): Candidate {
  const first = queue[0];
  const last = queue.pop()!;
  if (queue.length === 0) return first;
  let index = 0;
  for (let child = 1; child < queue.length; child = index * 2 + 1) {
    if (child + 1 < queue.length && isEarlier(queue[child + 1], queue[child])) child++;
    if (!isEarlier(queue[child], last)) break;
    queue[index] = queue[child];
    index = child;
  }
  queue[index] = last;
  return first;
}

/** Merge one piece at a time by rank and left position. A merge invalidates only nearby pairs. */
export function mergeBytePairPieces(tokenIds: number[], rules: MergeRules, output: number[]): void {
  if (rules.size === 0 || tokenIds.length < 2) {
    for (const tokenId of tokenIds) output.push(tokenId);
    return;
  }
  const previous = Int32Array.from(tokenIds, (_, index) => index - 1);
  const next = Int32Array.from(tokenIds, (_, index) => index + 1);
  next[tokenIds.length - 1] = -1;
  const queue: Candidate[] = [];
  function enqueue(left: number, right: number): void {
    if (left < 0 || right < 0) return;
    const rule = rules.get(tokenIds[left])?.get(tokenIds[right]);
    if (rule) pushCandidate(queue, {left, right, rule});
  }

  for (let index = 0; index + 1 < tokenIds.length; index++) enqueue(index, index + 1);
  while (queue.length > 0) {
    const {left, right, rule} = popCandidate(queue);
    if (next[left] !== right || rules.get(tokenIds[left])?.get(tokenIds[right]) !== rule) continue;
    tokenIds[left] = rule.tokenId;
    const following = next[right];
    next[left] = following;
    next[right] = -1;
    if (following >= 0) previous[following] = left;
    enqueue(previous[left], left);
    enqueue(left, following);
  }
  for (let index = 0; index >= 0; index = next[index]) output.push(tokenIds[index]);
}
