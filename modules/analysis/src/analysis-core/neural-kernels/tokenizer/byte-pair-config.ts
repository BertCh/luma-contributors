// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateRequirement} from '../../kernels/gpu-contributor-utils';

export const TOKENIZER_ID = 'byte-pair-tokenizer';

// Each UTF-16 code unit needs at most three UTF-8 bytes and one optional prefix space.
const MAXIMUM_TEXT_LENGTH = 65_536;

/** Bounds for the copied tables, CPU prompt processing, and byte decoding. */
export const BYTE_PAIR_TOKENIZER_LIMITS = Object.freeze({
  maximumVocabularyEntries: 262_144,
  maximumMerges: 262_144,
  maximumAddedTokens: 8192,
  maximumTokenLength: 1024,
  maximumTextLength: MAXIMUM_TEXT_LENGTH,
  maximumTokenCount: 4 * MAXIMUM_TEXT_LENGTH + 2,
  maximumDecodedBytes: 1_048_576,
  maximumPatternLength: 512,
  maximumPipelineStages: 8
});

export type BytePairAddedToken = {
  id: number;
  content: string;
  single_word?: boolean;
  lstrip?: boolean;
  rstrip?: boolean;
  normalized?: boolean;
  special?: boolean;
};

type Normalize = (text: string) => string;
type Split = (text: string) => string[];

const GPT2_PATTERN = String.raw`'(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`;
const QWEN_CONTRACTIONS = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";
const FOLDED_CONTRACTIONS = "'(?:[sSſ]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])";
const TRAILING_WHITESPACE = String.raw`\s+(?!\S)`;
const UNICODE_SHORTHANDS: Readonly<Record<string, string>> = {
  d: String.raw`\p{Decimal_Number}`,
  D: String.raw`\P{Decimal_Number}`,
  s: String.raw`\p{White_Space}`,
  S: String.raw`\P{White_Space}`
};

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function readBoolean(value: unknown, path: string, fallback: boolean): boolean {
  validateRequirement(
    TOKENIZER_ID,
    value === undefined || typeof value === 'boolean',
    `${path} must be a boolean`
  );
  return value ?? fallback;
}

export function readTokenId(value: unknown, path: string): number {
  validateCapacity(TOKENIZER_ID, path, value as number, 0, 0xffffffff);
  return value as number;
}

export function readTokenPiece(value: unknown, path: string): string {
  validateRequirement(TOKENIZER_ID, typeof value === 'string', `${path} must be a string`);
  validateCapacity(
    TOKENIZER_ID,
    `${path}.length`,
    value.length,
    1,
    BYTE_PAIR_TOKENIZER_LIMITS.maximumTokenLength
  );
  return value;
}

function readStages(value: unknown, path: string): readonly unknown[] {
  validateRequirement(TOKENIZER_ID, Array.isArray(value), `${path} must be an array`);
  validateCapacity(
    TOKENIZER_ID,
    `${path}.length`,
    value.length,
    1,
    BYTE_PAIR_TOKENIZER_LIMITS.maximumPipelineStages
  );
  return value;
}

function readUnicodeNormalizer(value: unknown, path: string): Normalize {
  validateRequirement(TOKENIZER_ID, isRecord(value), `${path} must be a Unicode normalizer object`);
  const form = value['type'];
  validateRequirement(
    TOKENIZER_ID,
    form === 'NFC' || form === 'NFD' || form === 'NFKC' || form === 'NFKD',
    `${path}.type must be NFC, NFD, NFKC or NFKD`
  );
  return text => {
    const normalized = text.normalize(form);
    validateTextLength(normalized, 'normalized text.length');
    return normalized;
  };
}

export function createNormalizer(value: unknown): Normalize {
  if (value == null) return text => text;
  if (isRecord(value) && value['type'] === 'Sequence') {
    const stages = readStages(value['normalizers'], 'normalizer.normalizers').map((stage, index) =>
      readUnicodeNormalizer(stage, `normalizer.normalizers[${index}]`)
    );
    return text => stages.reduce((current, normalize) => normalize(current), text);
  }
  return readUnicodeNormalizer(value, 'normalizer');
}

function translateRegex(source: string, path: string): string {
  const requirement = `${path} must use supported Unicode regex syntax`;
  let pattern = '';
  let inCharacterClass = false;
  for (let offset = 0; offset < source.length; offset++) {
    if (!inCharacterClass && source.startsWith(QWEN_CONTRACTIONS, offset)) {
      pattern += FOLDED_CONTRACTIONS;
      offset += QWEN_CONTRACTIONS.length - 1;
      continue;
    }
    // The only supported assertion is coupled to a consuming whitespace run in GPT-2 and Qwen.
    if (!inCharacterClass && source.startsWith(TRAILING_WHITESPACE, offset)) {
      pattern += String.raw`\p{White_Space}+(?!\P{White_Space})`;
      offset += TRAILING_WHITESPACE.length - 1;
      continue;
    }

    const character = source[offset];
    if (character === '\\') {
      offset++;
      const escapedCharacter = source[offset];
      // Word classes, boundaries and references do not share a portable meaning across engines.
      // Non-ASCII Oniguruma byte escapes may form a UTF-8 sequence. JavaScript reads them
      // as individual code points, so only the equivalent single-byte ASCII escapes are safe.
      const hexEscape = source.slice(offset + 1, offset + 5);
      validateRequirement(
        TOKENIZER_ID,
        escapedCharacter !== undefined &&
          !/[wWbB1-9k]/u.test(escapedCharacter) &&
          (escapedCharacter !== 'x' || /^[0-7][0-9a-f]$/iu.test(hexEscape.slice(0, 2))) &&
          // ECMAScript combines surrogate escapes in Unicode mode. Oniguruma does not.
          (escapedCharacter !== 'u' || !/^d[89a-f][0-9a-f]{2}$/iu.test(hexEscape)),
        requirement
      );
      pattern += UNICODE_SHORTHANDS[escapedCharacter] ?? `\\${escapedCharacter}`;
      continue;
    }
    if (inCharacterClass) {
      // Oniguruma treats class nesting and intersection differently from ECMAScript's u mode.
      validateRequirement(
        TOKENIZER_ID,
        character !== '[' && !source.startsWith('&&', offset),
        requirement
      );
    } else {
      validateRequirement(
        TOKENIZER_ID,
        !'^$.'.includes(character) &&
          (!source.startsWith('(?', offset) || source.startsWith('(?:', offset)),
        requirement
      );
    }
    if (character === '[') inCharacterClass = true;
    else if (character === ']') inCharacterClass = false;
    pattern += character;
  }
  return pattern;
}

function createRegex(source: string, path: string): RegExp {
  validateCapacity(
    TOKENIZER_ID,
    `${path}.length`,
    source.length,
    1,
    BYTE_PAIR_TOKENIZER_LIMITS.maximumPatternLength
  );
  const pattern = translateRegex(source, path);
  let regex: RegExp;
  try {
    regex = new RegExp(pattern, 'gu');
  } catch {
    validateRequirement(TOKENIZER_ID, false, `${path} must use supported Unicode regex syntax`);
  }
  // With no standalone assertions or backreferences, any zero-length path also matches empty text.
  validateRequirement(TOKENIZER_ID, !regex.test(''), `${path} must consume input`);
  return regex;
}

function splitMatches(text: string, pattern: RegExp): string[] {
  const pieces: string[] = [];
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    const [piece] = match;
    if (match.index > cursor) pieces.push(text.slice(cursor, match.index));
    pieces.push(piece);
    cursor = match.index + piece.length;
  }
  if (cursor < text.length) pieces.push(text.slice(cursor));
  return pieces;
}

function readSplitStage(value: unknown, path: string): Split {
  validateRequirement(TOKENIZER_ID, isRecord(value), `${path} must be a pre-tokenizer object`);
  if (value['type'] === 'Digits') {
    const individualDigits = readBoolean(
      value['individual_digits'],
      `${path}.individual_digits`,
      false
    );
    const pattern = individualDigits ? /\p{N}/gu : /\p{N}+/gu;
    return text => splitMatches(text, pattern);
  }
  validateRequirement(
    TOKENIZER_ID,
    value['type'] === 'Split',
    `${path}.type must be Digits or Split`
  );
  validateRequirement(
    TOKENIZER_ID,
    value['behavior'] === 'Isolated' && !readBoolean(value['invert'], `${path}.invert`, false),
    `${path} must use Isolated behavior without inversion`
  );
  const pattern = value['pattern'];
  validateRequirement(
    TOKENIZER_ID,
    isRecord(pattern) && typeof pattern['Regex'] === 'string',
    `${path}.pattern must supply a Regex string`
  );
  const regex = createRegex(pattern['Regex'], `${path}.pattern.Regex`);
  return text => splitMatches(text, regex);
}

export function createPreTokenizer(value: unknown): (text: string, starts?: number[]) => string[] {
  const stages =
    isRecord(value) && value['type'] === 'Sequence'
      ? readStages(value['pretokenizers'], 'pre_tokenizer.pretokenizers')
      : [value === undefined ? {type: 'ByteLevel', add_prefix_space: false} : value];
  const byteLevel = stages[stages.length - 1];
  validateRequirement(
    TOKENIZER_ID,
    isRecord(byteLevel) && byteLevel['type'] === 'ByteLevel',
    'pre_tokenizer final stage must be ByteLevel when supplied'
  );
  const addPrefixSpace = readBoolean(
    byteLevel['add_prefix_space'],
    'pre_tokenizer ByteLevel.add_prefix_space',
    true
  );
  const useRegex = readBoolean(byteLevel['use_regex'], 'pre_tokenizer ByteLevel.use_regex', true);
  const splitters = stages
    .slice(0, -1)
    .map((stage, index) => readSplitStage(stage, `pre_tokenizer.pretokenizers[${index}]`));
  const regex = useRegex ? createRegex(GPT2_PATTERN, 'pre_tokenizer ByteLevel regex') : undefined;
  return (text, starts) => {
    let sourceOffset = 0;
    return applySplitters(text, splitters).flatMap(piece => {
      const prefixed = withPrefixSpace(piece, addPrefixSpace);
      const pieces = regex ? splitMatches(prefixed, regex) : [prefixed];
      if (starts) {
        // A synthetic leading space sits one code unit before this piece's source start.
        let pieceOffset = sourceOffset + piece.length - prefixed.length;
        for (const part of pieces) {
          starts.push(pieceOffset);
          pieceOffset += part.length;
        }
        sourceOffset += piece.length;
      }
      return pieces;
    });
  };
}

function applySplitters(text: string, splitters: readonly Split[]): string[] {
  return text.length === 0
    ? []
    : splitters.reduce((pieces, split) => pieces.flatMap(split), [text]);
}

function withPrefixSpace(piece: string, addPrefixSpace: boolean): string {
  return addPrefixSpace && !piece.startsWith(' ') ? ` ${piece}` : piece;
}

export function validateTextLength(text: string, path: string): void {
  validateCapacity(
    TOKENIZER_ID,
    path,
    text.length,
    0,
    BYTE_PAIR_TOKENIZER_LIMITS.maximumTextLength
  );
}
