// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {TINYCLIP_LIMITS} from './tinyclip-parameters';

const TOKENIZER_ID = 'tinyclip-tokenizer';
// Bounds the host-side work of lexical splitting and ranked byte-pair merges.
const MAXIMUM_PROMPT_LENGTH = 1024;
const WORD_END = '</w>';
const TOKEN_PATTERN = /'(?:s|t|re|ve|m|ll|d)|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+/gu;

export type TinyCLIPTokenizerProps = {
  contextLength: number;
  vocabularySize: number;
  /** Byte-alphabet pieces, with </w> on word-final pieces, mapped to embedding rows. */
  vocabulary: Readonly<Record<string, number>>;
  /** Pairs from highest to lowest priority. Their concatenation is the merged symbol. */
  merges: readonly (readonly [string, string])[];
  startTokenId: number;
  endTokenId: number;
  /** May also be a vocabulary row. Padding follows the first end token. */
  paddingTokenId: number;
};

export type TinyCLIPTokenizedPrompt = {
  tokenIds: Uint32Array;
  endTokenPosition: Uint32Array;
  /** True when content pieces beyond the configured context were dropped to retain the end token. */
  truncated: boolean;
};

// CLIP's reversible byte alphabet keeps these printable ranges and maps remaining bytes to
// consecutive codepoints from U+0100 in increasing byte order.
const BYTE_ALPHABET = Array.from({length: 256}, (_, byte) => {
  if ((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174) {
    return String.fromCharCode(byte);
  }
  const rank = byte <= 32 ? byte : byte <= 160 ? byte - 94 : byte - 106;
  return String.fromCharCode(256 + rank);
});

/** Host tokenizer for NFC Unicode text. Vocabulary and merge ranks are explicit caller data. */
export class TinyCLIPTokenizer {
  readonly contextLength: number;
  readonly vocabularySize: number;
  readonly startTokenId: number;
  readonly endTokenId: number;
  readonly paddingTokenId: number;
  private readonly vocabulary: ReadonlyMap<string, number>;
  private readonly ranks: ReadonlyMap<string, number>;
  private readonly encoder = new TextEncoder();

  constructor(props: TinyCLIPTokenizerProps) {
    const {
      contextLength,
      vocabularySize,
      startTokenId,
      endTokenId,
      paddingTokenId,
      vocabulary,
      merges
    } = props;
    const id = TOKENIZER_ID;
    validateCapacity(id, 'contextLength', contextLength, 2, TINYCLIP_LIMITS.maximumContextLength);
    validateCapacity(
      id,
      'vocabularySize',
      vocabularySize,
      3,
      TINYCLIP_LIMITS.maximumVocabularySize
    );
    validateCapacity(id, 'startTokenId', startTokenId, 0, vocabularySize - 1);
    validateCapacity(id, 'endTokenId', endTokenId, 0, vocabularySize - 1);
    validateCapacity(id, 'paddingTokenId', paddingTokenId, 0, vocabularySize - 1);
    validateRequirement(
      id,
      new Set([startTokenId, endTokenId, paddingTokenId]).size === 3,
      'startTokenId, endTokenId and paddingTokenId must be distinct'
    );
    validateRequirement(
      id,
      vocabulary && typeof vocabulary === 'object' && !Array.isArray(vocabulary),
      'vocabulary must be a record of byte pieces and token IDs'
    );
    validateRequirement(
      id,
      Array.isArray(merges),
      'merges must be an ordered array of byte-piece pairs'
    );
    const entries = Object.entries(vocabulary);
    validateCapacity(id, 'vocabulary entry count', entries.length, 0, vocabularySize);
    validateCapacity(id, 'merges.length', merges.length, 0, vocabularySize);
    const knownIds = new Set<number>();
    const tokens = new Map<string, number>();
    for (const [piece, tokenId] of entries) {
      validateRequirement(
        id,
        piece.length > 0 && !piece.includes('\0'),
        'vocabulary keys must be nonempty byte pieces without NUL'
      );
      validateCapacity(id, `vocabulary[${piece}]`, tokenId, 0, vocabularySize - 1);
      validateRequirement(
        id,
        !knownIds.has(tokenId),
        `vocabulary[${piece}] must use a unique token ID`
      );
      tokens.set(piece, tokenId);
      knownIds.add(tokenId);
    }
    const ranks = new Map<string, number>();
    for (const [rank, pair] of merges.entries()) {
      validateRequirement(
        id,
        Array.isArray(pair) &&
          pair.length === 2 &&
          pair.every(
            (piece: unknown) =>
              typeof piece === 'string' && piece.length > 0 && !piece.includes('\0')
          ),
        `merges[${rank}] must contain two nonempty byte pieces without NUL`
      );
      const key = pair.join('\0');
      validateRequirement(id, !ranks.has(key), `merges[${rank}] must be a unique pair`);
      ranks.set(key, rank);
    }
    this.contextLength = contextLength;
    this.vocabularySize = vocabularySize;
    this.startTokenId = startTokenId;
    this.endTokenId = endTokenId;
    this.paddingTokenId = paddingTokenId;
    this.vocabulary = tokens;
    this.ranks = ranks;
  }

  tokenize(text: string): TinyCLIPTokenizedPrompt {
    validateRequirement(TOKENIZER_ID, typeof text === 'string', 'text must be a Unicode string');
    validateCapacity(TOKENIZER_ID, 'text.length', text.length, 0, MAXIMUM_PROMPT_LENGTH);
    const tokenIds = new Uint32Array(this.contextLength).fill(this.paddingTokenId);
    tokenIds[0] = this.startTokenId;
    let position = 1;
    let truncated = false;
    content: for (const [word] of text.normalize('NFC').toLowerCase().matchAll(TOKEN_PATTERN)) {
      for (const piece of this.merge(word)) {
        if (position === this.contextLength - 1) {
          truncated = true;
          break content;
        }
        const tokenId = this.vocabulary.get(piece);
        validateRequirement(
          TOKENIZER_ID,
          tokenId !== undefined && tokenId !== this.startTokenId && tokenId !== this.endTokenId,
          `vocabulary must supply a content token ID for ${JSON.stringify(piece)}`
        );
        tokenIds[position++] = tokenId!;
      }
    }
    tokenIds[position] = this.endTokenId;
    return {tokenIds, endTokenPosition: Uint32Array.of(position), truncated};
  }

  private merge(word: string): string[] {
    let pieces = Array.from(this.encoder.encode(word), byte => BYTE_ALPHABET[byte]);
    pieces[pieces.length - 1] += WORD_END;
    while (pieces.length > 1) {
      let bestRank = Infinity;
      let bestPairIndex = -1;
      for (let index = 0; index + 1 < pieces.length; index++) {
        const rank = this.ranks.get(`${pieces[index]}\0${pieces[index + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPairIndex = index;
        }
      }
      if (bestPairIndex < 0) break;
      const first = pieces[bestPairIndex];
      const second = pieces[bestPairIndex + 1];
      const merged: string[] = [];
      for (let index = 0; index < pieces.length; index++) {
        if (pieces[index] === first && pieces[index + 1] === second) {
          merged.push(first + second);
          index++;
        } else {
          merged.push(pieces[index]);
        }
      }
      pieces = merged;
    }
    return pieces;
  }
}
