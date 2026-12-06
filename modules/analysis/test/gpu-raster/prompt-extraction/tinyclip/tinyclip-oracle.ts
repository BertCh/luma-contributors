// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Row = readonly number[];
type Matrix = readonly Row[];
type Linear = {weights: Matrix; bias: Row};
type Norm = {scale: Row; shift: Row};
type Block = {
  attentionNorm: Norm;
  query: Linear;
  key: Linear;
  value: Linear;
  attentionOutput: Linear;
  feedForwardNorm: Norm;
  feedForwardExpansion: Linear;
  feedForwardOutput: Linear;
};

export const TINYCLIP_TEST_EPSILON = 1e-5;
export const TINYCLIP_TEST_HEAD_COUNT = 2;
export const TINYCLIP_TEST_EPSILON_PACKED = Math.fround(TINYCLIP_TEST_EPSILON);
export const TINYCLIP_TEST_TOKENS = [1, 3, 2, 0];
export const TINYCLIP_TEST_END = 2;
export const TINYCLIP_TEST_VOCABULARY = {
  'red</w>': 3,
  'abba</w>': 4,
  '1</w>': 5,
  '2</w>': 6,
  'Ã©</w>': 7,
  '!</w>': 8
};
export const TINYCLIP_TEST_MERGES = [
  ['b', 'b'],
  ['a', 'bb'],
  ['a', 'b'],
  ['abb', 'a</w>'],
  ['r', 'e'],
  ['re', 'd</w>'],
  ['Ã', '©</w>']
] as const;

export const TINYCLIP_BYTE_BOUNDARY_VOCABULARY = {
  'Â\u0143</w>': 3,
  Â: 4,
  '\u00ac</w>': 5,
  '\u00ac': 6,
  '\u00ae</w>': 7,
  '\u00acÂ': 8
};
export const TINYCLIP_BYTE_BOUNDARY_MERGES = [
  ['Â', '\u0143</w>'],
  ['\u00ac', 'Â']
] as const;

// These punctuation characters encode as C2 AC, C2 AD and C2 AE. C2 stays Â, AC and AE
// stay literal, and AD maps to U+0143. The word-final AD merges with C2 at rank zero.
export const TINYCLIP_BYTE_BOUNDARY_CASES = [
  {text: '\u00ac', tokenIds: [1, 4, 5, 2], endTokenPosition: 3},
  {text: '\u00ad', tokenIds: [1, 3, 2, 0], endTokenPosition: 2},
  {text: '\u00ae', tokenIds: [1, 4, 7, 2], endTokenPosition: 3}
];

export function makeSeededTinyCLIPBoundaryPrompts(contextLength: number) {
  const words = [
    {text: '\u00ac', pieces: [4, 5]},
    {text: '\u00ad', pieces: [3]},
    {text: '\u00ae', pieces: [4, 7]}
  ];
  let state = 0x8aa4b514;
  return Array.from({length: 24}, (_, index) => {
    const selected = Array.from({length: index % 6}, () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return words[(state >>> 8) % words.length];
    });
    const pieces = selected.flatMap(word => word.pieces);
    const content = pieces.slice(0, contextLength - 2);
    const endTokenPosition = content.length + 1;
    const tokenIds = [
      1,
      ...content,
      2,
      ...new Array<number>(contextLength - content.length - 2).fill(0)
    ];
    // Spaces separate the punctuation into independent CLIP words, so their literal IDs
    // concatenate regardless of how the shared alphabet or BPE implementation is structured.
    return {
      text: selected.map(word => word.text).join(' '),
      tokenIds,
      endTokenPosition,
      truncated: pieces.length > content.length
    };
  });
}

const identity: Matrix = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1]
];
const norm: Norm = {scale: [1, 0.75, 1.25, 1], shift: [0.125, -0.25, 0, 0.125]};

export const TINYCLIP_TEST_BLOCK: Block = {
  attentionNorm: norm,
  query: {weights: identity, bias: [0.25, 0, -0.125, 0]},
  key: {
    weights: [
      [0.5, 0, 0, 0.5],
      [0, 0.25, 0, 0],
      [0, 0, 0, 1],
      [0, 0, -1, 0]
    ],
    bias: [0, 0.125, 0, 0]
  },
  value: {
    weights: [
      [0, 1, 0, 0],
      [0, 0, 0.5, 0],
      [1, 0, 0, 0],
      [0, 0, 0, -0.5]
    ],
    bias: [0, -0.125, 0.25, 0]
  },
  attentionOutput: {weights: identity, bias: [0, 0.125, 0, -0.125]},
  feedForwardNorm: norm,
  feedForwardExpansion: {
    weights: [
      [1, -0.5, 0, 0],
      [0, 0, 1, 0.5],
      [0, 0.5, -1, 0]
    ],
    bias: [-0.125, 0.125, 0.25]
  },
  feedForwardOutput: {
    weights: [
      [0.25, 0, -0.5],
      [0, -0.5, 0],
      [0.5, 0, 0],
      [0, 0.25, 0.5]
    ],
    bias: [0.125, 0, -0.125, 0]
  }
};
export const TINYCLIP_TEST_SECOND_BLOCK: Block = {
  ...TINYCLIP_TEST_BLOCK,
  query: {
    weights: [
      [0, 0, 1, 0],
      [0, 1, 0, 0],
      [1, 0, 0, 0],
      [0, 0, 0, 1]
    ],
    bias: [-0.125, 0.25, 0, 0]
  },
  feedForwardOutput: {
    weights: [
      [-0.25, 0.5, 0],
      [0.5, 0, 0],
      [0.25, 0, 0],
      [0, 0, -0.5]
    ],
    bias: [0.5, 0, -0.25, 0.125]
  }
};

export const TINYCLIP_TEXT_EMBEDDINGS: Matrix = [
  [4, 9, -2, -3],
  [0.5, -1, 1.5, 0],
  [-0.5, 1, -1, 0.25],
  [1.5, 0.5, -1, -0.5],
  [-2, 1.5, 0.5, 2],
  // Distinguish the two literal boundary bytes even though their EOT positions agree.
  [2, -1, 0.5, -0.25],
  [0, 0, 0, 0],
  [-2, 1, -0.5, 0.25],
  [0, 0, 0, 0]
];
export const TINYCLIP_TEXT_POSITIONS: Matrix = [
  [0, 0, 0.25, 0],
  [0.25, 0, 0, -0.25],
  [0, -0.5, 0, 0.25],
  [9, -3, 2, 0]
];
export const TINYCLIP_IMAGE_POSITIONS: Matrix = [
  [0, 0.25, 0, -0.5],
  [0.25, 0, 0, 0],
  [0, -0.25, 0.5, 0],
  [0, 0, 0.25, 0],
  [0, 0, 0, 0.75]
];
export const TINYCLIP_IMAGE: Matrix = [
  [1, 2, -1, 0, 0, 1, -2, 1, 0, 2, 1, 1, -1, 0, 1.5, 0],
  [0, -1, 0.5, 2, -2, 0, 1, 0.25, 1, 2, 0, -1, 0, 1, -0.5, 0],
  [-0.5, 0.5, 2, 1, 0, 1, 1, -1, 1.5, 0, -1.5, 1, 2, 0.25, 1, 0]
];
export const TINYCLIP_PATCH_WEIGHTS: Matrix = [
  [1, 0, 0.5, -0.25, 0, 0, 0, 0, 0.25, 0, 0, 0],
  [0, 0, 0, 0, 0.5, 0, -1, 0.25, 0, 0.25, 0, 0],
  [-1, 0.25, 0, 0, 0, 0.5, 0, 0, 0, 1, 0.5, 0],
  [0, 0, 0, 0.125, 1, 0, 0, 0, 0, 0, 0, -0.25]
];
export const TINYCLIP_CLASS_EMBEDDING = [0.5, -0.5, 1, 0];
export const TINYCLIP_INPUT_NORM = norm;
export const TINYCLIP_OUTPUT_NORM = {scale: [1, 0.5, 1, 0.75], shift: [0, 0.25, -0.25, 0]};
export const TINYCLIP_PROJECTION: Matrix = [
  [1, -0.5, 0],
  [0.125, 1, 0],
  [0, 0.25, -0.5],
  [0.5, 0, 1]
];

export function dot(left: Row, right: Row): number {
  return left.reduce((sum, value, channel) => sum + value * right[channel], 0);
}

function add(left: Row, right: Row): number[] {
  return left.map((value, channel) => value + right[channel]);
}

function normalize(row: Row, {scale, shift}: Norm): number[] {
  const mean = row.reduce((total, value) => total + value, 0) / row.length;
  const variance = row.reduce((total, value) => total + (value - mean) ** 2, 0) / row.length;
  return row.map(
    (value, channel) =>
      ((value - mean) / Math.sqrt(variance + TINYCLIP_TEST_EPSILON_PACKED)) * scale[channel] +
      shift[channel]
  );
}

function linear(input: Row, {weights, bias}: Linear): number[] {
  return weights.map((row, destination) => dot(input, row) + bias[destination]);
}

// Integrate the Gaussian density from zero using Simpson's rule. Inputs in these
// fixtures remain in [-5, 5]. This does not use the GPU's polynomial or tail expression.
function gelu(value: number): number {
  const intervals = 128;
  const step = value / intervals;
  let samples = 1 + Math.exp(-0.5 * value * value);
  for (let index = 1; index < intervals; index++) {
    const offset = index * step;
    samples += (index % 2 ? 4 : 2) * Math.exp(-0.5 * offset * offset);
  }
  return value * (0.5 + (samples * step) / (3 * Math.sqrt(2 * Math.PI)));
}

function runBlock(tokens: Matrix, causal: boolean, weights: Block): number[][] {
  const normalized = tokens.map(row => normalize(row, weights.attentionNorm));
  const queries = normalized.map(row => linear(row, weights.query));
  const keys = normalized.map(row => linear(row, weights.key));
  const values = normalized.map(row => linear(row, weights.value));
  return queries.map((query, row) => {
    // Explicitly materialize each head's full attention row and softmax.
    const channels = query.length / TINYCLIP_TEST_HEAD_COUNT;
    const attended = Array.from({length: TINYCLIP_TEST_HEAD_COUNT}, (_, head) => {
      const offset = head * channels;
      const queryHead = query.slice(offset, offset + channels);
      const liveKeys = causal ? keys.slice(0, row + 1) : keys;
      const logits = liveKeys.map(
        key => dot(queryHead, key.slice(offset, offset + channels)) / Math.sqrt(channels)
      );
      const exponentials = logits.map(logit => Math.exp(logit));
      const denominator = exponentials.reduce((total, value) => total + value, 0);
      return Array.from({length: channels}, (_, channel) =>
        exponentials.reduce(
          (total, weight, keyRow) =>
            total + (weight / denominator) * values[keyRow][offset + channel],
          0
        )
      );
    }).flat();
    const afterAttention = add(tokens[row], linear(attended, weights.attentionOutput));
    const expanded = linear(
      normalize(afterAttention, weights.feedForwardNorm),
      weights.feedForwardExpansion
    );
    return add(afterAttention, linear(expanded.map(gelu), weights.feedForwardOutput));
  });
}

export function projectTinyCLIPReference(row: Row, projection: Matrix) {
  const pooled = projection[0].map((_, channel) =>
    projection.reduce((sum, weights, source) => sum + row[source] * weights[channel], 0)
  );
  const length = Math.hypot(...pooled);
  return {pooled, embedding: pooled.map(value => (length === 0 ? 0 : value / length))};
}

export function projectTinyCLIPImagePatches(): number[][] {
  return [0, 2, 8, 10].map(topLeft => {
    const pixels = TINYCLIP_IMAGE.flatMap(plane => [
      plane[topLeft],
      plane[topLeft + 1],
      plane[topLeft + 4],
      plane[topLeft + 5]
    ]);
    return TINYCLIP_PATCH_WEIGHTS.map(weights => dot(weights, pixels));
  });
}

export function encodeTinyCLIPReference(
  kind: 'text' | 'image',
  causal = kind === 'text',
  tokenIds = TINYCLIP_TEST_TOKENS,
  endPosition = TINYCLIP_TEST_END,
  secondBlock = TINYCLIP_TEST_SECOND_BLOCK
) {
  // The text reference removes the unused suffix completely. The GPU instead runs its
  // fixed-size graph with a triangular mask, so looking beyond EOT changes the result.
  const tokens =
    kind === 'text'
      ? (causal ? tokenIds.slice(0, endPosition + 1) : tokenIds).map((tokenId, index) =>
          index > endPosition
            ? [0, 0, 0, 0]
            : add(TINYCLIP_TEXT_EMBEDDINGS[tokenId], TINYCLIP_TEXT_POSITIONS[index])
        )
      : [TINYCLIP_CLASS_EMBEDDING, ...projectTinyCLIPImagePatches()].map((row, index) =>
          normalize(add(row, TINYCLIP_IMAGE_POSITIONS[index]), TINYCLIP_INPUT_NORM)
        );
  const final = runBlock(runBlock(tokens, causal, TINYCLIP_TEST_BLOCK), causal, secondBlock);
  return projectTinyCLIPReference(
    normalize(final[kind === 'text' ? endPosition : 0], TINYCLIP_OUTPUT_NORM),
    TINYCLIP_PROJECTION
  );
}

export function selectTinyCLIPReference(
  text: Row,
  images: Matrix,
  ids: Row,
  minimumSimilarity: number,
  count: number,
  imageComplete: Row = ids.map(() => 1),
  textComplete = 1,
  detectorComplete = 1
) {
  const scores = ids.map((id, row) => {
    if (row >= count || id === 0xffffffff || imageComplete[row] !== 1 || textComplete !== 1) {
      return NaN;
    }
    const rawScore = Math.fround(dot(text.map(Math.fround), images[row].map(Math.fround)));
    return Number.isFinite(rawScore) ? Math.max(-1, Math.min(1, rawScore)) : NaN;
  });
  const parameterValid = Number.isFinite(minimumSimilarity) && Math.abs(minimumSimilarity) <= 1;
  const objectRows = scores.flatMap((score, row) =>
    parameterValid && score >= minimumSimilarity ? [row] : []
  );
  return {
    scores,
    objectRows,
    objectIds: objectRows.map(row => ids[row]),
    complete: Number(
      parameterValid &&
        textComplete === 1 &&
        detectorComplete === 1 &&
        count <= ids.length &&
        scores.slice(0, count).every(Number.isFinite)
    )
  };
}
