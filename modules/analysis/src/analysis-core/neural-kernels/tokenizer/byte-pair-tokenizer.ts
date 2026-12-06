// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateRequirement} from '../../kernels/gpu-contributor-utils';
import {BYTE_ALPHABET} from './byte-alphabet';
import {readAddedTokens, splitAddedTokens} from './byte-pair-added-tokens';
import {
  BYTE_PAIR_TOKENIZER_LIMITS,
  createNormalizer,
  createPreTokenizer,
  isRecord,
  readBoolean,
  readTokenId,
  readTokenPiece,
  TOKENIZER_ID,
  validateTextLength
} from './byte-pair-config';
import {mergeBytePairPieces, readMergeRules} from './byte-pair-merges';

export type BytePairEncodeOptions = {
  /** Apply a supported post-processor's sequence markers, if present. Defaults to true. */
  addSpecialTokens?: boolean;
};

export type BytePairDecodeOptions = {
  /** Remove registered special tokens. Defaults to false so grounding tokens are retained. */
  skipSpecialTokens?: boolean;
};

export type BytePairEncodeResult = {
  tokenIds: Uint32Array;
  status: {
    /** All UTF-8 bytes presented to BPE were covered by the configured model. */
    complete: 0 | 1;
    /** Number of bytes omitted or replaced by the model's unknown token. */
    invalidCount: number;
  };
};

type LiteralTokenTracker = {
  literal: string;
  tokenId: number;
  byteLength: number;
  matchedCount: number;
};

const ALPHABET_BYTES = new Map(BYTE_ALPHABET.map((character, byte) => [character, byte] as const));
let encodeLiteralTokenStatus: typeof encodeWithLiteralTokenStatus;

/** Encodes without post-processing and verifies a reserved token's literal source. @internal */
export function encodeWithLiteralTokenStatus(
  tokenizer: BytePairTokenizer,
  text: string,
  literal: string,
  tokenId: number
): BytePairEncodeResult & {literalTokensMatch: boolean} {
  return encodeLiteralTokenStatus(tokenizer, text, literal, tokenId);
}

function readModel(value: unknown) {
  validateRequirement(TOKENIZER_ID, isRecord(value), 'model must be a BPE object');
  validateRequirement(
    TOKENIZER_ID,
    value['type'] === undefined || value['type'] === 'BPE',
    'model.type must be BPE'
  );
  validateRequirement(
    TOKENIZER_ID,
    value['dropout'] == null || value['dropout'] === 0,
    'model.dropout must be zero or null for deterministic BPE'
  );
  for (const key of ['continuing_subword_prefix', 'end_of_word_suffix']) {
    validateRequirement(
      TOKENIZER_ID,
      value[key] == null || value[key] === '',
      `model.${key} must be empty or null for byte-level BPE`
    );
  }
  validateRequirement(
    TOKENIZER_ID,
    !readBoolean(value['byte_fallback'], 'model.byte_fallback', false),
    'model.byte_fallback must be false for ByteLevel decoding'
  );
  const fuseUnknown = readBoolean(value['fuse_unk'], 'model.fuse_unk', false);
  const ignoreMerges = readBoolean(value['ignore_merges'], 'model.ignore_merges', false);
  const vocabulary = value['vocab'];
  validateRequirement(
    TOKENIZER_ID,
    isRecord(vocabulary),
    'model.vocab must be a piece-to-ID object'
  );
  const entries = Object.entries(vocabulary);
  validateCapacity(
    TOKENIZER_ID,
    'model.vocab entry count',
    entries.length,
    1,
    BYTE_PAIR_TOKENIZER_LIMITS.maximumVocabularyEntries
  );
  const tokenIds = new Map<string, number>();
  const tokenPieces = new Map<number, string>();
  for (const [piece, unvalidatedId] of entries) {
    const path = `model.vocab[${JSON.stringify(piece)}]`;
    readTokenPiece(piece, path);
    const tokenId = readTokenId(unvalidatedId, path);
    validateRequirement(TOKENIZER_ID, !tokenPieces.has(tokenId), `${path} must have a unique ID`);
    tokenIds.set(piece, tokenId);
    tokenPieces.set(tokenId, piece);
  }
  const unknown = value['unk_token'];
  const unknownId = typeof unknown === 'string' ? tokenIds.get(unknown) : undefined;
  validateRequirement(
    TOKENIZER_ID,
    unknown == null || unknownId !== undefined,
    'model.unk_token must be null or a piece in model.vocab'
  );

  return {
    tokenIds,
    tokenPieces,
    rules: readMergeRules(value['merges'], tokenIds),
    alphabetIds: BYTE_ALPHABET.map(piece => tokenIds.get(piece)),
    unknownId,
    fuseUnknown,
    ignoreMerges
  };
}

function readPostProcessor(value: unknown, getTokenId: (piece: string) => number | undefined) {
  if (value == null || (isRecord(value) && value['type'] === 'ByteLevel')) return undefined;
  validateRequirement(
    TOKENIZER_ID,
    isRecord(value) && value['type'] === 'RobertaProcessing',
    'post_processor must be null, ByteLevel or RobertaProcessing'
  );
  const readMarker = (key: string): number => {
    const marker = value[key];
    const path = `post_processor.${key}`;
    validateRequirement(
      TOKENIZER_ID,
      Array.isArray(marker) && marker.length === 2 && typeof marker[0] === 'string',
      `${path} must supply [piece, ID]`
    );
    const tokenId = readTokenId(marker[1], `${path}[1]`);
    validateRequirement(
      TOKENIZER_ID,
      getTokenId(marker[0]) === tokenId,
      `${path} must match a known token and ID`
    );
    return tokenId;
  };
  return {start: readMarker('cls'), end: readMarker('sep')};
}

/** CPU byte-level tokenizer for a caller-loaded Hugging Face tokenizer.json object. */
export class BytePairTokenizer {
  private readonly model: ReturnType<typeof readModel>;
  private readonly added: ReturnType<typeof readAddedTokens>;
  private readonly normalize: ReturnType<typeof createNormalizer>;
  private readonly preTokenize: ReturnType<typeof createPreTokenizer>;
  private readonly markers: ReturnType<typeof readPostProcessor>;
  private readonly encoder = new TextEncoder();
  private readonly decoder = new TextDecoder('utf-8', {ignoreBOM: true});

  static {
    // Share the private encoder with the implementation helper without adding a public method.
    encodeLiteralTokenStatus = (tokenizer, text, literal, tokenId) =>
      tokenizer.encodeWithLiteralTokenStatus(text, literal, tokenId);
  }

  constructor(tokenizerJSON: unknown) {
    validateRequirement(TOKENIZER_ID, isRecord(tokenizerJSON), 'tokenizerJSON must be an object');
    validateRequirement(
      TOKENIZER_ID,
      tokenizerJSON['truncation'] == null,
      'truncation must be null for caller-controlled context length'
    );
    validateRequirement(
      TOKENIZER_ID,
      tokenizerJSON['padding'] == null,
      'padding must be null for caller-controlled padding'
    );
    const decoder = tokenizerJSON['decoder'];
    validateRequirement(
      TOKENIZER_ID,
      decoder === undefined || (isRecord(decoder) && decoder['type'] === 'ByteLevel'),
      'decoder must be ByteLevel when supplied'
    );
    this.model = readModel(tokenizerJSON['model']);
    this.normalize = createNormalizer(tokenizerJSON['normalizer']);
    this.preTokenize = createPreTokenizer(tokenizerJSON['pre_tokenizer']);
    this.added = readAddedTokens(
      tokenizerJSON['added_tokens'],
      this.normalize,
      this.model.tokenIds,
      this.model.tokenPieces
    );
    this.markers = readPostProcessor(
      tokenizerJSON['post_processor'],
      piece => this.added.tokenIds.get(piece) ?? this.model.tokenIds.get(piece)
    );
  }

  /** Looks up an exact stored piece, including added tokens, without running tokenization. */
  getTokenId(piece: string): number | undefined {
    return this.added.tokenIds.get(piece) ?? this.model.tokenIds.get(piece);
  }

  /** Returns the stored piece (byte alphabet for ordinary model tokens). */
  getToken(tokenId: number): string | undefined {
    return this.added.tokenPieces.get(tokenId) ?? this.model.tokenPieces.get(tokenId);
  }

  /** Returns fresh, packed uint32 IDs for one prompt. No truncation or padding is applied. */
  encode(text: string, options: BytePairEncodeOptions = {}): Uint32Array {
    return this.encodeWithStatus(text, options).tokenIds;
  }

  /** Reports vocabulary coverage for inputs containing bytes missing from the model. */
  encodeWithStatus(text: string, options: BytePairEncodeOptions = {}): BytePairEncodeResult {
    return this.encodeText(text, options);
  }

  private encodeWithLiteralTokenStatus(text: string, literal: string, tokenId: number) {
    validateRequirement(
      TOKENIZER_ID,
      literal.length > 0 && !literal.startsWith(' '),
      'literal must be nonempty and must not begin with a ByteLevel prefix space'
    );
    const tracker = {
      literal,
      tokenId,
      byteLength: this.encoder.encode(literal).length,
      matchedCount: 0
    };
    const encoded = this.encodeText(text, {addSpecialTokens: false}, tracker);
    let tokenCount = 0;
    for (const id of encoded.tokenIds) {
      if (id === tokenId) tokenCount++;
    }
    return {
      ...encoded,
      literalTokensMatch:
        tracker.matchedCount === tokenCount && tokenCount === text.split(literal).length - 1
    };
  }

  private encodeText(
    text: string,
    options: BytePairEncodeOptions,
    tracker?: LiteralTokenTracker
  ): BytePairEncodeResult {
    validateRequirement(TOKENIZER_ID, typeof text === 'string', 'text must be a Unicode string');
    validateTextLength(text, 'text.length');
    const markers = (options.addSpecialTokens ?? true) ? this.markers : undefined;
    const output = markers ? [markers.start] : [];
    let normalizedLength = 0;
    let invalidCount = 0;
    for (const raw of splitAddedTokens(text, this.added.raw)) {
      const normalized =
        'id' in raw ? this.added.tokenPieces.get(raw.id)! : this.normalize(raw.text);
      normalizedLength += normalized.length;
      validateCapacity(
        TOKENIZER_ID,
        'normalized text.length',
        normalizedLength,
        0,
        BYTE_PAIR_TOKENIZER_LIMITS.maximumTextLength
      );
      if ('id' in raw) {
        if (
          tracker &&
          raw.id === tracker.tokenId &&
          text.slice(raw.start, raw.end) === tracker.literal
        ) {
          tracker.matchedCount++;
        }
        output.push(raw.id);
        continue;
      }
      const literalStarts =
        tracker && this.getNormalizedLiteralStarts(raw.text, normalized, tracker.literal);
      for (const part of splitAddedTokens(normalized, this.added.normalized)) {
        if ('id' in part) {
          if (
            tracker &&
            part.id === tracker.tokenId &&
            literalStarts?.has(part.start) &&
            part.end - part.start === tracker.literal.length
          ) {
            tracker.matchedCount++;
          }
          output.push(part.id);
        } else {
          const starts: number[] | undefined = literalStarts && [];
          for (const [index, piece] of this.preTokenize(part.text, starts).entries()) {
            const firstToken = output.length;
            const invalidBytes = this.encodePiece(piece, output);
            invalidCount += invalidBytes;
            if (
              tracker &&
              literalStarts &&
              starts &&
              invalidBytes === 0 &&
              output.includes(tracker.tokenId, firstToken)
            ) {
              this.trackLiteralPiece(
                tracker,
                literalStarts,
                piece,
                part.start + starts[index],
                output,
                firstToken
              );
            }
          }
        }
      }
    }
    if (markers) output.push(markers.end);
    return {
      tokenIds: Uint32Array.from(output),
      status: {complete: invalidCount === 0 ? 1 : 0, invalidCount}
    };
  }

  private getNormalizedLiteralStarts(
    text: string,
    normalized: string,
    literal: string
  ): ReadonlySet<number> | undefined {
    const sections = text.split(literal);
    if (sections.length === 1) return undefined;
    // Locate those same occurrences after normalization. Keep the full normalized
    // chunk for pre-tokenization, where prefix insertion and merges depend on context.
    const normalizedSections =
      text === normalized ? sections : sections.map(section => this.normalize(section));
    if (normalizedSections.join(literal) !== normalized) return undefined;
    const starts = new Set<number>();
    let offset = 0;
    for (let index = 0; index < normalizedSections.length - 1; index++) {
      offset += normalizedSections[index].length;
      starts.add(offset);
      offset += literal.length;
    }
    return starts;
  }

  private trackLiteralPiece(
    tracker: LiteralTokenTracker,
    literalStarts: ReadonlySet<number>,
    piece: string,
    sourceStart: number,
    output: readonly number[],
    firstToken: number
  ): void {
    const byteStarts = new Set<number>();
    let previousStart = 0;
    let byteOffset = 0;
    for (
      let start = piece.indexOf(tracker.literal);
      start >= 0;
      start = piece.indexOf(tracker.literal, start + tracker.literal.length)
    ) {
      if (literalStarts.has(sourceStart + start)) {
        byteOffset += this.encoder.encode(piece.slice(previousStart, start)).length;
        byteStarts.add(byteOffset);
        previousStart = start;
      }
    }
    byteOffset = 0;
    for (let index = firstToken; index < output.length; index++) {
      const id = output[index];
      // A complete BPE piece has one byte per character of its model spelling.
      const byteLength = this.model.tokenPieces.get(id)!.length;
      if (
        id === tracker.tokenId &&
        byteLength === tracker.byteLength &&
        byteStarts.has(byteOffset)
      ) {
        tracker.matchedCount++;
      }
      byteOffset += byteLength;
    }
  }

  /** Joins bytes before UTF-8 decoding, even when a code point straddles token boundaries. */
  decode(tokenIds: ArrayLike<number>, options: BytePairDecodeOptions = {}): string {
    const {maximumDecodedBytes, maximumTokenCount} = BYTE_PAIR_TOKENIZER_LIMITS;
    validateCapacity(TOKENIZER_ID, 'tokenIds.length', tokenIds.length, 0, maximumTokenCount);
    let bytes = new Uint8Array(Math.min(maximumDecodedBytes, Math.max(16, tokenIds.length * 4)));
    let length = 0;
    for (let index = 0; index < tokenIds.length; index++) {
      const tokenId = tokenIds[index];
      if (options.skipSpecialTokens && this.added.specialIds.has(tokenId)) continue;
      const piece = this.added.normalizedPieces.get(tokenId) ?? this.getToken(tokenId);
      validateRequirement(
        TOKENIZER_ID,
        piece !== undefined,
        `tokenIds[${index}] must reference a known ID; received ${tokenId}`
      );
      let literalBytes: Uint8Array | undefined;
      for (const character of piece) {
        if (!ALPHABET_BYTES.has(character)) {
          literalBytes = this.encoder.encode(piece);
          break;
        }
      }
      const end = length + (literalBytes?.length ?? piece.length);
      validateCapacity(TOKENIZER_ID, 'decoded byteLength', end, 0, maximumDecodedBytes);
      if (end > bytes.length) {
        const expanded = new Uint8Array(
          Math.min(maximumDecodedBytes, Math.max(end, bytes.length * 2))
        );
        expanded.set(bytes);
        bytes = expanded;
      }
      if (literalBytes) {
        bytes.set(literalBytes, length);
      } else {
        for (const character of piece) bytes[length++] = ALPHABET_BYTES.get(character)!;
      }
      length = end;
    }
    return this.decoder.decode(bytes.subarray(0, length));
  }

  private encodePiece(piece: string, output: number[]): number {
    const bytes = this.encoder.encode(piece);
    if (this.model.ignoreMerges) {
      const mapped = Array.from(bytes, byte => BYTE_ALPHABET[byte]).join('');
      const tokenId = this.model.tokenIds.get(mapped);
      if (tokenId !== undefined) {
        output.push(tokenId);
        return 0;
      }
    }
    const tokenIds: number[] = [];
    let invalidCount = 0;
    let previousUnknown = false;
    for (const byte of bytes) {
      const tokenId = this.model.alphabetIds[byte];
      if (tokenId !== undefined) {
        tokenIds.push(tokenId);
        previousUnknown = false;
      } else {
        invalidCount++;
        const unknownId = this.model.unknownId;
        if (unknownId !== undefined && (!previousUnknown || !this.model.fuseUnknown)) {
          tokenIds.push(unknownId);
        }
        previousUnknown = true;
      }
    }
    mergeBytePairPieces(tokenIds, this.model.rules, output);
    return invalidCount;
  }
}
