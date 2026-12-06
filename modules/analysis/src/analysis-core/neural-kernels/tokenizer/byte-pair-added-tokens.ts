// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateRequirement} from '../../kernels/gpu-contributor-utils';
import {
  BYTE_PAIR_TOKENIZER_LIMITS,
  isRecord,
  readBoolean,
  readTokenId,
  readTokenPiece,
  TOKENIZER_ID
} from './byte-pair-config';

type AddedToken = {id: number; singleWord: boolean; leftStrip: boolean; rightStrip: boolean};
type TokenTrie = {children: Map<string, TokenTrie>; token?: AddedToken};
type TextPart = {text: string; start: number} | {id: number; start: number; end: number};

const WORD_CHARACTER = /[\p{Alphabetic}\p{Mark}\p{Nd}\p{Pc}\u200C\u200D]/u;
const WHITESPACE = /\p{White_Space}/u;

/** Word checks inspect one Unicode scalar at each edge without scanning the prefix. */
function touchesWord(text: string, start: number, end: number): boolean {
  const before = text.charCodeAt(start - 1);
  const leftLength = before >= 0xdc00 && before <= 0xdfff && start >= 2 ? 2 : 1;
  const rightCodePoint = text.codePointAt(end);
  return (
    (start > 0 && WORD_CHARACTER.test(text.slice(start - leftLength, start))) ||
    (rightCodePoint !== undefined && WORD_CHARACTER.test(String.fromCodePoint(rightCodePoint)))
  );
}

export function readAddedTokens(
  value: unknown,
  normalize: (text: string) => string,
  modelTokenIds: ReadonlyMap<string, number>,
  modelTokenPieces: ReadonlyMap<number, string>
) {
  const raw: TokenTrie = {children: new Map()};
  const normalized: TokenTrie = {children: new Map()};
  const specialIds = new Set<number>();
  const tokenIds = new Map<string, number>();
  const tokenPieces = new Map<number, string>();
  const normalizedPieces = new Map<number, string>();
  if (value === undefined)
    return {raw, normalized, specialIds, tokenIds, tokenPieces, normalizedPieces};
  validateRequirement(TOKENIZER_ID, Array.isArray(value), 'added_tokens must be an array');
  validateCapacity(
    TOKENIZER_ID,
    'added_tokens.length',
    value.length,
    0,
    BYTE_PAIR_TOKENIZER_LIMITS.maximumAddedTokens
  );
  for (const [index, descriptor] of value.entries()) {
    const path = `added_tokens[${index}]`;
    validateRequirement(TOKENIZER_ID, isRecord(descriptor), `${path} must be a token descriptor`);
    const tokenId = readTokenId(descriptor['id'], `${path}.id`);
    const content = readTokenPiece(descriptor['content'], `${path}.content`);
    const modelId = modelTokenIds.get(content);
    const modelPiece = modelTokenPieces.get(tokenId);
    validateRequirement(
      TOKENIZER_ID,
      !tokenIds.has(content) &&
        !tokenPieces.has(tokenId) &&
        (modelId === undefined || modelId === tokenId) &&
        (modelPiece === undefined || modelPiece === content),
      `${path} must have a unique ID and content, or match the same model.vocab entry`
    );
    const special = readBoolean(descriptor['special'], `${path}.special`, false);
    const useNormalizer = readBoolean(descriptor['normalized'], `${path}.normalized`, !special);
    const token = {
      id: tokenId,
      singleWord: readBoolean(descriptor['single_word'], `${path}.single_word`, false),
      leftStrip: readBoolean(descriptor['lstrip'], `${path}.lstrip`, false),
      rightStrip: readBoolean(descriptor['rstrip'], `${path}.rstrip`, false)
    };
    const spelling = useNormalizer ? normalize(content) : content;
    let node = useNormalizer ? normalized : raw;
    for (let offset = 0; offset < spelling.length; offset++) {
      const character = spelling[offset];
      let child = node.children.get(character);
      if (!child) {
        child = {children: new Map()};
        node.children.set(character, child);
      }
      node = child;
    }
    validateRequirement(
      TOKENIZER_ID,
      !node.token,
      `${path}.content must have a unique normalized spelling`
    );
    node.token = token;
    if (special) specialIds.add(tokenId);
    tokenIds.set(content, tokenId);
    tokenPieces.set(tokenId, content);
    if (spelling !== content) normalizedPieces.set(tokenId, spelling);
  }
  return {raw, normalized, specialIds, tokenIds, tokenPieces, normalizedPieces};
}

/** Take the earliest literal and longest at that position before applying its token flags. */
export function* splitAddedTokens(text: string, trie: TokenTrie): Iterable<TextPart> {
  if (text.length === 0) return;
  if (trie.children.size === 0) {
    yield {text, start: 0};
    return;
  }
  let cursor = 0;
  for (let offset = 0; offset < text.length; ) {
    const start = offset;
    let bestToken: AddedToken | undefined;
    let node: TokenTrie | undefined = trie;
    for (let index = start; index < text.length; index++) {
      node = node.children.get(text[index]);
      if (!node) break;
      if (node.token) {
        bestToken = node.token;
        offset = index + 1;
      }
    }
    if (!bestToken) {
      offset++;
      continue;
    }
    if (bestToken.singleWord && touchesWord(text, start, offset)) continue;
    let strippedStart = start;
    if (bestToken.leftStrip) {
      while (strippedStart > cursor && WHITESPACE.test(text[strippedStart - 1])) strippedStart--;
    }
    // Keep searching from the literal end. Another registered token can start in the stripped space.
    let strippedEnd = offset;
    if (bestToken.rightStrip) {
      while (strippedEnd < text.length && WHITESPACE.test(text[strippedEnd])) strippedEnd++;
    }
    if (cursor < strippedStart) yield {text: text.slice(cursor, strippedStart), start: cursor};
    yield {id: bestToken.id, start, end: offset};
    cursor = strippedEnd;
  }
  if (cursor < text.length) yield {text: text.slice(cursor), start: cursor};
}
