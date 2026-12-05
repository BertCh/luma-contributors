// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {BytePairAddedToken} from '../../../src/analysis-core/neural-kernels/tokenizer/index';

export function getTokenizerFixture() {
  // UTF-8 é is C3 A9 (Ã ©) and 😀 is F0 9F 98 80 (ð Ł ĺ Ģ).
  const vocab: Record<string, number> = {
    a: 0,
    b: 1,
    c: 2,
    ab: 3,
    bc: 4,
    abc: 5,
    aa: 6,
    Ċ: 7,
    Ġ: 8,
    Ġa: 9,
    Ã: 10,
    '©': 11,
    'Ã©': 12,
    ð: 13,
    Ł: 14,
    ĺ: 15,
    Ģ: 16,
    '1': 17,
    '2': 18,
    '12': 19,
    Ġ1: 20,
    "'": 21,
    S: 22,
    "'S": 23,
    aĠ: 24,
    '?': 25,
    x: 26,
    '@': 27,
    '<': 28,
    '>': 29,
    ĉ: 30,
    Â: 31,
    ħ: 32,
    Ì: 33,
    ģ: 34,
    ï: 35,
    '»': 36,
    '¿': 37,
    s: 38,
    "'s": 39,
    '<s>': 40,
    '</s>': 41,
    e: 42,
    Âħ: 43,
    ÂħĊ: 44
  };
  const merges: (string | [string, string])[] = [
    'b c',
    'a b',
    ['a', 'bc'],
    'a a',
    'a Ġ',
    'Ġ a',
    ['Ã', '©'],
    'Ġ 1',
    '1 2',
    "' S",
    "' s",
    ['Â', 'ħ'],
    ['Âħ', 'Ċ']
  ];
  const addedTokens: BytePairAddedToken[] = [
    {id: 100, content: '<a>', special: true},
    {id: 101, content: '<a>b', special: true},
    {id: 102, content: 'bb', single_word: true, normalized: false},
    {id: 103, content: '<strip>', special: true, lstrip: true, rstrip: true},
    {id: 104, content: '😀é', normalized: true},
    {id: 105, content: '@e\u0301', normalized: false},
    {id: 40, content: '<s>', special: true},
    {id: 41, content: '</s>', special: true}
  ];
  return {
    model: {type: 'BPE', vocab, merges},
    added_tokens: addedTokens,
    pre_tokenizer: {type: 'ByteLevel', add_prefix_space: false, use_regex: true},
    decoder: {type: 'ByteLevel'}
  };
}

/** Hand-derived from the visible byte symbols and the ranked merges in the fixture. */
export const BYTE_PAIR_CASES = [
  // bc wins before ab, enabling (a,bc). With ab first there is no (ab,c) rule.
  {text: 'abcabc', tokenIds: [5, 5]},
  // Repeated (a,a) pairs overlap. Consume the leftmost pair and invalidate its neighbor.
  {text: 'aaaaa', tokenIds: [6, 6, 0]},
  // Match leading spaces with words and keep the newline and four emoji bytes.
  {text: 'abc a\n😀 é', tokenIds: [5, 9, 7, 13, 14, 15, 16, 8, 12]},
  {text: 'a  a', tokenIds: [0, 8, 9]},
  // Preserve a leading UTF-8 BOM and the byte alphabet's remapped whitespace.
  {text: '\ufeff', tokenIds: [35, 36, 37]},
  {text: 'a\u0085\n', tokenIds: [0, 44]},
  {text: '', tokenIds: []}
] as const;

export const EMBEDDING_PROMPT = '<a>abc a\n😀 é';
export const EMBEDDING_TOKEN_COUNT = 10;
/** Rows at IDs 100, 5, 9, 7, 13, 14, 15, 16, 8 and 12 of the fixed embedding table. */
export const EMBEDDING_ROWS = [
  295, 28, 10_000, 10, 123, 25, 22, 119, 81, 16, 121, 49, 34, 115, 169, 37, 114, 196, 40, 113, 225,
  43, 112, 256, 19, 120, 64, 31, 116, 144
];

// Width 2000 gives 2 pixels/bin and height 500 gives 0.5 pixels/bin. The top-left sample is (0, 0).
export const FLORENCE_IMAGE_SIZE = {width: 2000, height: 500};
export const FLORENCE_BOX_TEXT =
  '<s><od>red cat<loc_0><loc_1><loc_100><loc_999>' +
  '<box><loc_300> <loc_2><loc_400><loc_6></box>' +
  'blue dog<loc_999><loc_0><loc_999><loc_50></od></s>';
export const FLORENCE_BOXES = [
  {phrase: 'red cat', box: [0.5, 0.25, 200.5, 499.25]},
  {phrase: 'red cat', box: [600.5, 0.75, 800.5, 2.75]},
  {phrase: 'blue dog', box: [1998.5, -0.25, 1998.5, 24.75]}
];
