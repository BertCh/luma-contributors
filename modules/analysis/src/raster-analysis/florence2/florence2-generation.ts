// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {FLORENCE2_BASE_TOKEN_IDS} from './florence2-grounding';
import {
  FLORENCE2_ID,
  FLORENCE2_MAXIMUM_POSITION_COUNT,
  FLORENCE2_MAXIMUM_VOCABULARY_SIZE
} from './florence2-parameters';

export type Florence2GenerationOptions = Readonly<{
  /** Maximum emitted tokens, including a caller-forced BOS and any EOS. */
  maximumNewTokens: number;
  /** Zero or omitted permits repeated n-grams. */
  noRepeatNgramSize?: number;
  /** Force EOS at the final available emission slot. */
  forceEndToken?: boolean;
}>;

/**
 * Applies optional single-hypothesis constraints to a certified raw logit row.
 * The prefix includes decoder-start 2 followed by all previously emitted tokens.
 * The caller handles initial forced BOS, EOS termination and cache capacity.
 * Returns the lowest-ID eligible argmax or 0xffffffff when every logit is ineligible.
 */
export function selectFlorence2GenerationToken(
  logits: ArrayLike<number>,
  decoderPrefix: ArrayLike<number>,
  options: Florence2GenerationOptions
): number {
  const {maximumNewTokens, noRepeatNgramSize = 0, forceEndToken = false} = options;
  validateCapacity(
    FLORENCE2_ID,
    'maximumNewTokens',
    maximumNewTokens,
    1,
    FLORENCE2_MAXIMUM_POSITION_COUNT
  );
  validateCapacity(
    FLORENCE2_ID,
    'noRepeatNgramSize',
    noRepeatNgramSize,
    0,
    FLORENCE2_MAXIMUM_POSITION_COUNT
  );
  validateCapacity(FLORENCE2_ID, 'decoderPrefix.length', decoderPrefix.length, 1, maximumNewTokens);
  validateCapacity(
    FLORENCE2_ID,
    'logits.length',
    logits.length,
    3,
    FLORENCE2_MAXIMUM_VOCABULARY_SIZE
  );
  validateRequirement(
    FLORENCE2_ID,
    typeof forceEndToken === 'boolean',
    'forceEndToken must be boolean'
  );
  if (forceEndToken && decoderPrefix.length === maximumNewTokens) {
    return FLORENCE2_BASE_TOKEN_IDS.end;
  }

  const blocked = new Set<number>();
  if (noRepeatNgramSize > 0 && noRepeatNgramSize <= decoderPrefix.length) {
    const suffixLength = noRepeatNgramSize - 1;
    const suffixStart = decoderPrefix.length - suffixLength;
    for (let start = 0; start < suffixStart; start++) {
      let matched = true;
      for (let offset = 0; offset < suffixLength; offset++) {
        if (decoderPrefix[start + offset] !== decoderPrefix[suffixStart + offset]) {
          matched = false;
          break;
        }
      }
      if (matched) blocked.add(decoderPrefix[start + suffixLength]);
    }
  }

  let bestToken = 0xffffffff;
  let bestLogit = -Infinity;
  for (let token = 0; token < logits.length; token++) {
    const logit = logits[token];
    if (Number.isFinite(logit) && logit > bestLogit && !blocked.has(token)) {
      bestLogit = logit;
      bestToken = token;
    }
  }
  return bestToken;
}
