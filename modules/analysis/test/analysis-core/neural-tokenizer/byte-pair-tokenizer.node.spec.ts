// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {expect, it} from 'vitest';
import {BYTE_ALPHABET} from '../../../src/analysis-core/neural-kernels/tokenizer/byte-alphabet';
import {encodeWithLiteralTokenStatus} from '../../../src/analysis-core/neural-kernels/tokenizer/byte-pair-tokenizer';
import {
  BYTE_PAIR_TOKENIZER_LIMITS,
  BytePairTokenizer
} from '../../../src/analysis-core/neural-kernels/tokenizer/index';
import {BYTE_PAIR_CASES, getTokenizerFixture} from './tokenizer-reference';

it('matches all 256 byte positions, including the exceptional soft-hyphen byte', () => {
  const codePoints = (start: number, length: number) =>
    Array.from({length}, (_, index) => start + index);
  const expectedCodePoints = [
    ...codePoints(0x100, 33),
    ...codePoints(0x21, 94),
    ...codePoints(0x121, 34),
    ...codePoints(0xa1, 12),
    0x143,
    ...codePoints(0xae, 82)
  ];
  const expectedAlphabet = expectedCodePoints.map(codePoint => String.fromCharCode(codePoint));
  expect(BYTE_ALPHABET).toEqual(expectedAlphabet);

  // These three code points encode as C2 AC, C2 AD and C2 AE in UTF-8.
  const text = '\u00ac\u00ad\u00ae';
  const tokenizer = new BytePairTokenizer({
    model: {vocab: {Â: 0, '\u00ac': 1, '\u0143': 2, '\u00ae': 3}, merges: []}
  });
  expect(tokenizer.encode(text)).toEqual(Uint32Array.of(0, 1, 0, 2, 0, 3));
  expect(tokenizer.decode([0, 1, 0, 2, 0, 3])).toBe(text);
});

it('matches the hand-derived ranks, word boundaries and UTF-8 bytes', () => {
  const tokenizer = new BytePairTokenizer(getTokenizerFixture());
  for (const {text, tokenIds} of BYTE_PAIR_CASES) {
    expect(tokenizer.encodeWithStatus(text), JSON.stringify(text)).toEqual({
      tokenIds: Uint32Array.from(tokenIds),
      status: {complete: 1, invalidCount: 0}
    });
    expect(tokenizer.decode(tokenIds)).toBe(text);
  }
  expect(tokenizer.decode([13])).toBe('\ufffd');
  expect(tokenizer.decode([13, 14, 15, 16])).toBe('😀');
});

it('checks BPE token provenance across normalization, digit splitting and UTF-8 offsets', () => {
  const {model} = getTokenizerFixture();
  const tokenizer = new BytePairTokenizer({
    model,
    normalizer: {type: 'NFKC'},
    pre_tokenizer: {
      type: 'Sequence',
      pretokenizers: [
        {type: 'Digits', individual_digits: false},
        {type: 'ByteLevel', add_prefix_space: true, use_regex: false}
      ]
    }
  });
  // e + combining acute becomes é. Digit splitting starts three ByteLevel
  // pieces, each with a synthetic space. The emoji contributes four bytes.
  const prefix = [8, 12, 20, 18, 8, 13, 14, 15, 16];
  const status = {complete: 1, invalidCount: 0};
  expect(encodeWithLiteralTokenStatus(tokenizer, 'e\u030112😀ab', 'ab', 3)).toEqual({
    tokenIds: Uint32Array.of(...prefix, 3),
    status,
    literalTokensMatch: true
  });
  // The literal ab merges into abc (5). The only ID 3 comes from fullwidth ａb.
  expect(encodeWithLiteralTokenStatus(tokenizer, 'e\u030112😀ａbabc', 'ab', 3)).toEqual({
    tokenIds: Uint32Array.of(...prefix, 3, 5),
    status,
    literalTokensMatch: false
  });
});

it('agrees with exhaustive adjacent-pair rescanning over seeded overlapping merges', () => {
  const fixture = getTokenizerFixture();
  const {model} = fixture;
  const tokenizer = new BytePairTokenizer({
    model,
    pre_tokenizer: {...fixture.pre_tokenizer, use_regex: false}
  });
  const alphabet = ['a', 'b', 'c', 'a', 'é', '😀', ' ', '\n'];
  // Literal GPT-2 byte spellings of the only nonidentity bytes in this fixture.
  const byteSpellings: Record<number, string> = {
    10: 'Ċ',
    32: 'Ġ',
    0x80: 'Ģ',
    0x98: 'ĺ',
    0x9f: 'Ł',
    0xa9: '©',
    0xc3: 'Ã',
    0xf0: 'ð'
  };
  const ranks = model.merges.map(row => (typeof row === 'string' ? row.split(' ') : row));
  const encoder = new TextEncoder();
  let state = 217;
  for (let caseIndex = 0; caseIndex < 32; caseIndex++) {
    const input = Array.from({length: caseIndex}, () => {
      state = (state * 16807) % 2147483647;
      return alphabet[state % alphabet.length];
    }).join('');
    const pieces = Array.from(
      encoder.encode(input),
      byte => byteSpellings[byte] ?? String.fromCharCode(byte)
    );
    for (;;) {
      let bestIndex = -1;
      let bestRank = ranks.length;
      for (let index = 0; index + 1 < pieces.length; index++) {
        const rank = ranks.findIndex(
          ([left, right]) => left === pieces[index] && right === pieces[index + 1]
        );
        if (rank >= 0 && rank < bestRank) {
          bestRank = rank;
          bestIndex = index;
        }
      }
      if (bestIndex < 0) break;
      pieces.splice(bestIndex, 2, pieces[bestIndex] + pieces[bestIndex + 1]);
    }
    const expected = Uint32Array.from(pieces, piece => model.vocab[piece]);
    expect(tokenizer.encodeWithStatus(input), JSON.stringify(input)).toEqual({
      tokenIds: expected,
      status: {complete: 1, invalidCount: 0}
    });
    expect(tokenizer.decode(expected)).toBe(input);
  }
});

it('applies SmolLM digit splitting before ByteLevel splitting', () => {
  const fixture = getTokenizerFixture();
  const defaultTokenizer = new BytePairTokenizer(fixture);
  expect(defaultTokenizer.encode(' 12')).toEqual(Uint32Array.of(20, 18));
  for (const individualDigits of [true, false]) {
    const tokenizer = new BytePairTokenizer({
      ...fixture,
      pre_tokenizer: {
        type: 'Sequence',
        pretokenizers: [
          {type: 'Digits', individual_digits: individualDigits},
          fixture.pre_tokenizer
        ]
      }
    });
    expect(tokenizer.encode(' 12')).toEqual(
      individualDigits ? Uint32Array.of(8, 17, 18) : Uint32Array.of(8, 19)
    );
  }
});

it('implements the Qwen Split expression with scoped case folding, NFC and no second regex', () => {
  const fixture = getTokenizerFixture();
  const tokenizer = new BytePairTokenizer({
    ...fixture,
    normalizer: {type: 'NFC'},
    pre_tokenizer: {
      type: 'Sequence',
      pretokenizers: [
        {
          type: 'Split',
          behavior: 'Isolated',
          invert: false,
          pattern: {
            Regex: String.raw`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
          }
        },
        {...fixture.pre_tokenizer, use_regex: false}
      ]
    }
  });
  expect(tokenizer.encode("a'S 12 e\u0301")).toEqual(Uint32Array.of(0, 23, 8, 17, 18, 8, 12));
  expect(new BytePairTokenizer(fixture).encode("a'S")).toEqual(Uint32Array.of(0, 21, 22));
});

it('retains gaps between regex matches and can disable lexical splitting or add a prefix', () => {
  const fixture = getTokenizerFixture();
  const preTokenizer = {...fixture.pre_tokenizer, use_regex: false};
  const isolated = new BytePairTokenizer({
    ...fixture,
    pre_tokenizer: {
      type: 'Sequence',
      pretokenizers: [{type: 'Split', behavior: 'Isolated', pattern: {Regex: 'b'}}, preTokenizer]
    }
  });
  expect(isolated.encode('abc')).toEqual(Uint32Array.of(0, 1, 2));
  const noSplit = new BytePairTokenizer({...fixture, pre_tokenizer: preTokenizer});
  expect(noSplit.encode('a a')).toEqual(Uint32Array.of(24, 0));
  const withPrefix = new BytePairTokenizer({
    ...fixture,
    pre_tokenizer: {...fixture.pre_tokenizer, add_prefix_space: true}
  });
  expect(withPrefix.encode('a')).toEqual(Uint32Array.of(9));
  expect(withPrefix.encode(' a')).toEqual(Uint32Array.of(9));
  expect(withPrefix.encode('')).toEqual(new Uint32Array());
});

it('isolates Unicode decimal digits before BPE can merge across their byte boundary', () => {
  const model = {vocab: {a: 0, Ù: 1, '¡': 2, aÙ: 3}, merges: ['a Ù']};
  const byteLevel = {type: 'ByteLevel', add_prefix_space: false, use_regex: false};
  // U+0661 encodes as D9 A1 (Ù ¡). Without a split, the supplied merge consumes a and Ù.
  expect(new BytePairTokenizer({model, pre_tokenizer: byteLevel}).encode('a١')).toEqual(
    Uint32Array.of(3, 2)
  );
  for (const pattern of [String.raw`\d+`, String.raw`[\d]+`, String.raw`\D+`]) {
    const tokenizer = new BytePairTokenizer({
      model,
      pre_tokenizer: {
        type: 'Sequence',
        pretokenizers: [{type: 'Split', behavior: 'Isolated', pattern: {Regex: pattern}}, byteLevel]
      }
    });
    expect(tokenizer.encodeWithStatus('a١')).toEqual({
      tokenIds: Uint32Array.of(0, 1, 2),
      status: {complete: 1, invalidCount: 0}
    });
  }
});

it('refuses an Oniguruma byte escape that JavaScript would interpret as a character', () => {
  const model = {vocab: {a: 0, Ã: 1, '©': 2, aÃ: 3}, merges: ['a Ã']};
  const byteLevel = {type: 'ByteLevel', add_prefix_space: false, use_regex: false};
  expect(new BytePairTokenizer({model, pre_tokenizer: byteLevel}).encode('aé')).toEqual(
    Uint32Array.of(3, 2)
  );
  const makeTokenizer = (pattern: string) =>
    new BytePairTokenizer({
      model,
      pre_tokenizer: {
        type: 'Sequence',
        pretokenizers: [{type: 'Split', behavior: 'Isolated', pattern: {Regex: pattern}}, byteLevel]
      }
    });
  expect(makeTokenizer('é').encode('aé')).toEqual(Uint32Array.of(0, 1, 2));
  expect(() => makeTokenizer(String.raw`\xC3\xA9`)).toThrow(
    /^byte-pair-tokenizer.*pattern.Regex must use supported Unicode regex syntax/
  );
});

it('refuses UTF-16 surrogate escapes while preserving literal astral Split patterns', () => {
  const model = {vocab: {a: 0, ð: 1, Ł: 2, ĺ: 3, Ģ: 4, að: 5}, merges: ['a ð']};
  const byteLevel = {type: 'ByteLevel', add_prefix_space: false, use_regex: false};
  const makeTokenizer = (pattern: string) =>
    new BytePairTokenizer({
      model,
      pre_tokenizer: {
        type: 'Sequence',
        pretokenizers: [{type: 'Split', behavior: 'Isolated', pattern: {Regex: pattern}}, byteLevel]
      }
    });
  // The four UTF-8 bytes of 😀 are F0 9F 98 80. Splitting prevents the only merge.
  expect(makeTokenizer('😀').encode('a😀')).toEqual(Uint32Array.of(0, 1, 2, 3, 4));
  // Native Tokenizers does not treat these two escapes as a Unicode scalar.
  expect(() => makeTokenizer(String.raw`\uD83D\uDE00`)).toThrow(
    /^byte-pair-tokenizer.*pattern.Regex must use supported Unicode regex syntax/
  );
});

it('distinguishes omitted ByteLevel stages from explicitly disabled stages', () => {
  const model = {vocab: {a: 0, b: 1, ab: 2, 'ab!': 3, '!': 4}, merges: ['a b', 'ab !']};
  const tokenizer = new BytePairTokenizer({model});
  expect(tokenizer.encode('ab!')).toEqual(Uint32Array.of(2, 4));
  expect(tokenizer.decode([0, 1])).toBe('ab');
  expect(() => new BytePairTokenizer({model, pre_tokenizer: null})).toThrow(
    'byte-pair-tokenizer pre_tokenizer final stage must be ByteLevel when supplied'
  );
  expect(() => new BytePairTokenizer({model, decoder: null})).toThrow(
    'byte-pair-tokenizer decoder must be ByteLevel when supplied'
  );
});

it('resolves overlapping added tokens, strips whitespace, and respects word boundaries', () => {
  const tokenizer = new BytePairTokenizer(getTokenizerFixture());
  expect(tokenizer.encode('<a>bb')).toEqual(Uint32Array.of(101, 1));
  expect(tokenizer.encode('a \t<strip>\n b')).toEqual(Uint32Array.of(0, 103, 1));
  expect(tokenizer.encode('bb xbb bbx bb')).toEqual(
    Uint32Array.of(102, 8, 26, 1, 1, 8, 1, 1, 26, 8, 102)
  );
  expect(tokenizer.encode('𐐀bb')).not.toContain(102);
  expect(tokenizer.decode([0, 103, 1, 102])).toBe('a<strip>bbb');
  expect(tokenizer.decode([0, 103, 1, 102], {skipSpecialTokens: true})).toBe('abbb');
  expect(tokenizer.decode([13, 100, 14, 15, 16], {skipSpecialTokens: true})).toBe('😀');
  expect(tokenizer.getTokenId('<a>')).toBe(100);
  expect(tokenizer.getToken(0)).toBe('a');
  expect(tokenizer.getToken(99)).toBeUndefined();
});

it('matches a literal leading space even when the previous token strips it', () => {
  const tokenizer = new BytePairTokenizer({
    model: {vocab: {A: 100, B: 1, Ġ: 2}, merges: []},
    added_tokens: [
      {id: 100, content: 'A', normalized: false, rstrip: true},
      {id: 101, content: ' B', normalized: false}
    ]
  });
  expect(tokenizer.encode('A B')).toEqual(Uint32Array.of(100, 101));
  expect(tokenizer.encode('A  B')).toEqual(Uint32Array.of(100, 101));
});

it('retains the tab after a literal space token supersedes an earlier right strip', () => {
  const tokenizer = new BytePairTokenizer({
    model: {vocab: {A: 0, B: 1, ĉ: 2}, merges: []},
    added_tokens: [
      {id: 0, content: 'A', normalized: false, rstrip: true},
      {id: 3, content: ' ', normalized: false}
    ]
  });
  // Hugging Face Tokenizers 0.23.2 leaves the unmatched tab after the literal space.
  expect(tokenizer.encodeWithStatus('A \tB')).toEqual({
    tokenIds: Uint32Array.of(0, 3, 2, 1),
    status: {complete: 1, invalidCount: 0}
  });
});

it('matches raw additions before NFC and normalized additions after NFC', () => {
  const tokenizer = new BytePairTokenizer({...getTokenizerFixture(), normalizer: {type: 'NFC'}});
  expect(tokenizer.encode('@e\u0301')).toEqual(Uint32Array.of(105));
  expect(tokenizer.encode('e\u0301')).toEqual(Uint32Array.of(12));
  expect(tokenizer.encode('😀e\u0301')).toEqual(Uint32Array.of(104));
  expect(tokenizer.decode([104])).toBe('😀é');
});

it('decodes the normalized spelling of an added ID and preserves its original lookup', () => {
  const tokenizer = new BytePairTokenizer({
    model: {vocab: {f: 0, i: 1}, merges: []},
    normalizer: {type: 'NFKC'},
    added_tokens: [{id: 100, content: 'ﬁ', normalized: true}]
  });
  expect(tokenizer.encode('fi')).toEqual(Uint32Array.of(100));
  expect(tokenizer.encode('ﬁ')).toEqual(Uint32Array.of(100));
  expect(tokenizer.decode([100])).toBe('fi');
  expect(tokenizer.getTokenId('ﬁ')).toBe(100);
  expect(tokenizer.getTokenId('fi')).toBeUndefined();
  expect(tokenizer.getToken(100)).toBe('ﬁ');
});

it('preserves ID zero and snapshots vocabulary, merges, normalizer, and added-token flags', () => {
  const fixture = getTokenizerFixture();
  const normalizer = {type: 'NFC'};
  const tokenizer = new BytePairTokenizer({...fixture, normalizer});
  fixture.model.vocab['a'] = 77;
  fixture.model.merges.reverse();
  fixture.added_tokens[0].id = 200;
  fixture.added_tokens[0].special = false;
  fixture.pre_tokenizer.add_prefix_space = true;
  normalizer.type = 'NFD';
  const tokenIds = tokenizer.encode('a abc<a>e\u0301');
  expect(tokenIds).toEqual(Uint32Array.of(0, 8, 5, 100, 12));
  tokenIds[0] = 255;
  expect(tokenizer.encode('a')).toEqual(Uint32Array.of(0));
  expect(tokenizer.decode([100], {skipSpecialTokens: true})).toBe('');
  const maximumId = new BytePairTokenizer({model: {vocab: {a: 0xffffffff}, merges: []}});
  expect(maximumId.encode('a')).toEqual(Uint32Array.of(0xffffffff));
  expect(maximumId.decode(maximumId.encode('a'))).toBe('a');
});

it('supports Roberta sequence boundaries with an explicit opt-out', () => {
  const tokenizer = new BytePairTokenizer({
    ...getTokenizerFixture(),
    post_processor: {type: 'RobertaProcessing', cls: ['<s>', 40], sep: ['</s>', 41]}
  });
  expect(tokenizer.encode('abc')).toEqual(Uint32Array.of(40, 5, 41));
  expect(tokenizer.encode('')).toEqual(Uint32Array.of(40, 41));
  expect(tokenizer.encode('abc', {addSpecialTokens: false})).toEqual(Uint32Array.of(5));
  expect(tokenizer.decode([40, 5, 41], {skipSpecialTokens: true})).toBe('abc');
});

it('keeps ordinary vocabulary IDs that also serve as Roberta sequence boundaries', () => {
  const tokenizer = new BytePairTokenizer({
    model: {vocab: {a: 0, b: 1}, merges: []},
    post_processor: {type: 'RobertaProcessing', cls: ['a', 0], sep: ['b', 1]}
  });
  expect(tokenizer.encode('a')).toEqual(Uint32Array.of(0, 0, 1));
  expect(tokenizer.decode([0, 1], {skipSpecialTokens: true})).toBe('ab');
  expect(tokenizer.decode([0], {skipSpecialTokens: true})).toBe('a');
});

it('reports omitted or substituted bytes and honors ignore_merges for whole lexical pieces', () => {
  const model = {type: 'BPE', vocab: {a: 0, aa: 1, '?': 2}, merges: []};
  const preTokenizer = {type: 'ByteLevel', add_prefix_space: false, use_regex: false};
  const omissions = new BytePairTokenizer({model, pre_tokenizer: preTokenizer});
  expect(omissions.encodeWithStatus('axxa')).toEqual({
    tokenIds: Uint32Array.of(0, 0),
    status: {complete: 0, invalidCount: 2}
  });
  for (const fuseUnknown of [true, false]) {
    const tokenizer = new BytePairTokenizer({
      model: {...model, unk_token: '?', fuse_unk: fuseUnknown, ignore_merges: true},
      pre_tokenizer: preTokenizer
    });
    expect(tokenizer.encodeWithStatus('axxa')).toEqual({
      tokenIds: fuseUnknown ? Uint32Array.of(0, 2, 0) : Uint32Array.of(0, 2, 2, 0),
      status: {complete: 0, invalidCount: 2}
    });
    expect(tokenizer.encode('aa')).toEqual(Uint32Array.of(1));
  }
  const addedPiece = new BytePairTokenizer({
    model: {vocab: {Ġ: 0, x: 1}, merges: [], ignore_merges: true},
    added_tokens: [{id: 2, content: 'Ġx'}]
  });
  expect(addedPiece.encode('Ġx')).toEqual(Uint32Array.of(2));
  expect(addedPiece.encode(' x')).toEqual(Uint32Array.of(0, 1));
});

it('names construction refusals for invalid or unsupported tokenizer.json data', () => {
  const fixture = getTokenizerFixture();
  const {model, pre_tokenizer: preTokenizer} = fixture;
  const split = (stage: object) => ({type: 'Sequence', pretokenizers: [stage, preTokenizer]});
  const regexStage = (pattern: string) => ({
    type: 'Split',
    behavior: 'Isolated',
    pattern: {Regex: pattern}
  });
  const cases: [unknown, string][] = [
    [null, 'tokenizerJSON must be an object'],
    [{}, 'model must be a BPE object'],
    [{...fixture, padding: {}}, 'padding must be null'],
    [{...fixture, truncation: {}}, 'truncation must be null'],
    [{...fixture, decoder: {type: 'WordPiece'}}, 'decoder must be ByteLevel when supplied'],
    [{...fixture, model: {...model, type: 'Unigram'}}, 'model.type must be BPE'],
    [{...fixture, model: {...model, dropout: 0.25}}, 'model.dropout must be zero or null'],
    [
      {...fixture, model: {...model, continuing_subword_prefix: '##'}},
      'model.continuing_subword_prefix must be empty'
    ],
    [
      {...fixture, model: {...model, end_of_word_suffix: '</w>'}},
      'model.end_of_word_suffix must be empty'
    ],
    [{...fixture, model: {...model, byte_fallback: true}}, 'model.byte_fallback must be false'],
    [{...fixture, model: {...model, fuse_unk: 'false'}}, 'model.fuse_unk must be a boolean'],
    [{...fixture, model: {...model, vocab: []}}, 'model.vocab must be a piece-to-ID object'],
    [
      {...fixture, model: {...model, vocab: {}}},
      'model.vocab entry count must be an integer in [1, 262144]'
    ],
    [{...fixture, model: {...model, vocab: {'': 0}}}, 'model.vocab[""].length must be an integer'],
    [
      {...fixture, model: {...model, vocab: {a: -1}}},
      'model.vocab["a"] must be an integer in [0, 4294967295]'
    ],
    [
      {...fixture, model: {...model, vocab: {a: 0, b: 0}}},
      'model.vocab["b"] must have a unique ID'
    ],
    [
      {...fixture, model: {...model, unk_token: '<missing>'}},
      'model.unk_token must be null or a piece'
    ],
    [{...fixture, model: {...model, merges: 'b c'}}, 'model.merges must be an ordered array'],
    [{...fixture, model: {...model, merges: ['b c d']}}, 'model.merges[0] must supply two pieces'],
    [{...fixture, model: {...model, merges: [[1, 'c']]}}, 'model.merges[0][0] must be a string'],
    [
      {...fixture, model: {...model, merges: ['c a']}},
      'model.merges[0] pieces and their concatenation'
    ],
    [
      {...fixture, model: {...model, merges: ['b c', ['b', 'c']]}},
      'model.merges[1] must be a unique pair'
    ],
    [{...fixture, normalizer: []}, 'normalizer must be a Unicode normalizer object'],
    [{...fixture, normalizer: {type: 'BertNormalizer'}}, 'normalizer.type must be NFC'],
    [
      {...fixture, normalizer: {type: 'Sequence', normalizers: []}},
      'normalizer.normalizers.length must be an integer'
    ],
    [
      {...fixture, pre_tokenizer: {type: 'Whitespace'}},
      'pre_tokenizer final stage must be ByteLevel'
    ],
    [
      {...fixture, pre_tokenizer: {type: 'Sequence', pretokenizers: {}}},
      'pre_tokenizer.pretokenizers must be an array'
    ],
    [
      {...fixture, pre_tokenizer: split([])},
      'pre_tokenizer.pretokenizers[0] must be a pre-tokenizer object'
    ],
    [
      {...fixture, pre_tokenizer: split({type: 'Whitespace'})},
      'pre_tokenizer.pretokenizers[0].type must be Digits or Split'
    ],
    [
      {...fixture, pre_tokenizer: split({...regexStage('b'), invert: true})},
      'pre_tokenizer.pretokenizers[0] must use Isolated behavior'
    ],
    [
      {...fixture, pre_tokenizer: split({type: 'Split', behavior: 'Isolated'})},
      'pre_tokenizer.pretokenizers[0].pattern must supply a Regex string'
    ],
    [
      {...fixture, pre_tokenizer: split(regexStage('['))},
      'pre_tokenizer.pretokenizers[0].pattern.Regex must use supported Unicode regex syntax'
    ],
    [
      {...fixture, pre_tokenizer: split(regexStage('a*'))},
      'pre_tokenizer.pretokenizers[0].pattern.Regex must consume input'
    ],
    [
      {...fixture, pre_tokenizer: split(regexStage('(?=b)'))},
      'pre_tokenizer.pretokenizers[0].pattern.Regex must use supported Unicode regex syntax'
    ],
    [
      {...fixture, pre_tokenizer: split(regexStage(String.raw`\b\w+`))},
      'pre_tokenizer.pretokenizers[0].pattern.Regex must use supported Unicode regex syntax'
    ],
    [{...fixture, added_tokens: {}}, 'added_tokens must be an array'],
    [{...fixture, added_tokens: [null]}, 'added_tokens[0] must be a token descriptor'],
    [
      {...fixture, added_tokens: [{id: 0, content: '<a>'}]},
      'added_tokens[0] must have a unique ID and content'
    ],
    [
      {...fixture, added_tokens: [{id: 100, content: '<a>', rstrip: 3}]},
      'added_tokens[0].rstrip must be a boolean'
    ],
    [
      {
        ...fixture,
        normalizer: {type: 'NFC'},
        added_tokens: [
          {id: 100, content: 'é'},
          {id: 101, content: 'e\u0301'}
        ]
      },
      'added_tokens[1].content must have a unique normalized spelling'
    ],
    [
      {...fixture, post_processor: {type: 'BertProcessing'}},
      'post_processor must be null, ByteLevel or RobertaProcessing'
    ],
    [
      {...fixture, post_processor: {type: 'RobertaProcessing', cls: []}},
      'post_processor.cls must supply [piece, ID]'
    ],
    [
      {...fixture, post_processor: {type: 'RobertaProcessing', cls: ['<s>', 41]}},
      'post_processor.cls must match a known token and ID'
    ]
  ];
  for (const [input, message] of cases) {
    expect(() => new BytePairTokenizer(input)).toThrow(`byte-pair-tokenizer ${message}`);
  }
});

it('enforces declared table, regex, text, and decode budgets', () => {
  const fixture = getTokenizerFixture();
  const limits = BYTE_PAIR_TOKENIZER_LIMITS;
  expect(
    () =>
      new BytePairTokenizer({
        ...fixture,
        model: {...fixture.model, merges: new Array(limits.maximumMerges + 1)}
      })
  ).toThrow('byte-pair-tokenizer model.merges.length must be an integer in [0, 262144]');
  expect(
    () =>
      new BytePairTokenizer({
        ...fixture,
        added_tokens: new Array(limits.maximumAddedTokens + 1)
      })
  ).toThrow('byte-pair-tokenizer added_tokens.length must be an integer in [0, 8192]');
  expect(
    () =>
      new BytePairTokenizer({
        ...fixture,
        pre_tokenizer: {
          type: 'Sequence',
          pretokenizers: [
            {
              type: 'Split',
              behavior: 'Isolated',
              pattern: {Regex: 'x'.repeat(limits.maximumPatternLength + 1)}
            },
            fixture.pre_tokenizer
          ]
        }
      })
  ).toThrow('byte-pair-tokenizer pre_tokenizer.pretokenizers[0].pattern.Regex.length');
  const tokenizer = new BytePairTokenizer({...fixture, normalizer: {type: 'NFKC'}});
  expect(() => tokenizer.encode('a'.repeat(limits.maximumTextLength + 1))).toThrow(
    'byte-pair-tokenizer text.length must be an integer in [0, 65536]'
  );
  expect(() => tokenizer.encode('ﬃ'.repeat(21_846))).toThrow(
    'byte-pair-tokenizer normalized text.length must be an integer in [0, 65536]'
  );
  expect(() => tokenizer.decode({length: limits.maximumTokenCount + 1})).toThrow(
    'byte-pair-tokenizer tokenIds.length must be an integer'
  );
  expect(() => tokenizer.decode([99])).toThrow(
    'byte-pair-tokenizer tokenIds[0] must reference a known ID'
  );
  const longToken = 'x'.repeat(limits.maximumTokenLength);
  const longDecoder = new BytePairTokenizer({model: {vocab: {[longToken]: 0}, merges: []}});
  expect(() => longDecoder.decode(new Uint32Array(1025))).toThrow(
    'byte-pair-tokenizer decoded byteLength must be an integer in [0, 1048576]'
  );
});
