// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type SemanticRows =
  | {mode: 'labels'; labels: Uint32Array}
  | {mode: 'scores'; scores: Float32Array; minimumSimilarity: number};

type SemanticGraphInput = SemanticRows & {
  indices: Uint32Array;
  counts: Uint32Array;
  capacity: number;
  neighborStatus?: Uint32Array;
  mask?: Uint32Array;
  validity?: Uint32Array;
  inputComplete?: number;
  inputLoss?: readonly number[];
};

export const MISSING_COMPONENT = 0xffffffff;
const MINIMUM_NORMAL_SCORE = 2 ** -126;

function isSupportedScore(score: number): boolean {
  const magnitude = Math.abs(score);
  return magnitude === 0 || (magnitude >= MINIMUM_NORMAL_SCORE && magnitude <= 1);
}

/** Independent CPU oracle. Builds an undirected adjacency list and walks it in row order. */
export function computeSplatSemanticComponentsReference(input: SemanticGraphInput) {
  const rowCount = input.counts.length;
  const threshold = input.mode === 'scores' ? Math.fround(input.minimumSimilarity) : 0;
  const cutoffValid = isSupportedScore(threshold);
  const admitted = Array.from({length: rowCount}, (_, row) => {
    if (input.mask?.[row] === 0 || input.validity?.[row] === 0) return false;
    if (input.mode === 'labels') return input.labels[row] !== MISSING_COMPONENT;
    const score = input.scores[row];
    return cutoffValid && isSupportedScore(score) && score >= threshold;
  });
  const adjacency = Array.from({length: rowCount}, (): number[] => []);
  let candidateOverflow = 0;
  for (let row = 0; row < rowCount; row++) {
    if (input.counts[row] > input.capacity || ((input.neighborStatus?.[row] ?? 0) & 7) !== 0) {
      candidateOverflow = 1;
    }
    const length = Math.min(input.counts[row], input.capacity);
    for (let slot = 0; slot < length; slot++) {
      const other = input.indices[row * input.capacity + slot];
      if (other >= rowCount) {
        candidateOverflow = 1;
      } else if (
        row !== other &&
        admitted[row] &&
        admitted[other] &&
        (input.mode === 'scores' || input.labels[row] === input.labels[other])
      ) {
        adjacency[row].push(other);
        adjacency[other].push(row);
      }
    }
  }

  const componentIds = new Array<number>(rowCount).fill(MISSING_COMPONENT);
  const componentSizes = new Array<number>(rowCount).fill(0);
  let componentCount = 0;
  for (let root = 0; root < rowCount; root++) {
    if (!admitted[root] || componentIds[root] !== MISSING_COMPONENT) continue;
    componentCount++;
    const queue = [root];
    componentIds[root] = root;
    for (let cursor = 0; cursor < queue.length; cursor++) {
      for (const neighbor of adjacency[queue[cursor]]) {
        if (componentIds[neighbor] !== MISSING_COMPONENT) continue;
        componentIds[neighbor] = root;
        queue.push(neighbor);
      }
    }
    for (const member of queue) componentSizes[member] = queue.length;
  }
  const inputIncomplete = Number(
    (input.inputComplete !== undefined && input.inputComplete !== 1) ||
      (input.inputLoss?.some(value => value !== 0) ?? false)
  );
  const complete = Number(cutoffValid && candidateOverflow === 0 && inputIncomplete === 0);
  return {
    componentIds,
    componentSizes,
    componentCount,
    candidateOverflow,
    inputIncomplete,
    complete
  };
}

/** One-way links, a masked bridge, an invalid bridge, duplicate links and same-label islands. */
export function makeSemanticLabelFixture() {
  return {
    mode: 'labels' as const,
    labels: Uint32Array.of(0, 0, 0, 0, 0, 1, MISSING_COMPONENT, 0, 0),
    mask: Uint32Array.of(1, 2, 0, 1, 1, 1, 1, 1, 1),
    validity: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 0, 1),
    counts: Uint32Array.of(0, 3, 1, 3, 3, 0, 0, 1, 0),
    capacity: 3,
    indices: Uint32Array.of(
      8,
      MISSING_COMPONENT,
      MISSING_COMPONENT, // Uncounted tail, even though row 8 is usable.
      0,
      2,
      5,
      3,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      4,
      6,
      7,
      3,
      3,
      4,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      8,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT
    )
  };
}

/** Inclusive boundary, below-cutoff bridge, invalid scores and a disconnected equal-score row. */
export function makeSemanticScoreFixture() {
  return {
    mode: 'scores' as const,
    scores: Float32Array.of(0.5, 0.75, 0.25, 1, NaN, Infinity, -1, 0.75, 2),
    minimumSimilarity: 0.5,
    counts: Uint32Array.of(0, 1, 2, 2, 2, 1, 0, 0, 1),
    capacity: 2,
    indices: Uint32Array.of(
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      0,
      MISSING_COMPONENT,
      1,
      3,
      4,
      6,
      1,
      3,
      3,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      7,
      MISSING_COMPONENT
    )
  };
}

/** Raw float32 words bracket zero and the lowest supported positive score. */
export function makeSemanticSmallScoreFixture() {
  const scoreWords = Uint32Array.of(0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00800000);
  return {
    mode: 'scores' as const,
    scores: new Float32Array(scoreWords.buffer),
    minimumSimilarity: 0,
    counts: new Uint32Array(scoreWords.length),
    capacity: 1,
    indices: new Uint32Array(scoreWords.length).fill(MISSING_COMPONENT)
  };
}
