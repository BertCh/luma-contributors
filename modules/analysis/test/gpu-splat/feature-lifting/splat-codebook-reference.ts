// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Independent float64 arithmetic on the actual float32 component values.
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export function computeCodebookCosine(first: readonly number[], second: readonly number[]): number {
  const firstNorm = Math.hypot(...first);
  const secondNorm = Math.hypot(...second);
  if (
    !Number.isFinite(firstNorm) ||
    !Number.isFinite(secondNorm) ||
    !first.some(value => Math.abs(value) >= MINIMUM_NORMAL_FLOAT32) ||
    !second.some(value => Math.abs(value) >= MINIMUM_NORMAL_FLOAT32)
  ) {
    return NaN;
  }
  return first.reduce(
    (similarity, value, component) =>
      similarity + (value / firstNorm) * (second[component] / secondNorm),
    0
  );
}

export function splitCodebookRows(values: Float32Array, featureCount: number): number[][] {
  return Array.from({length: values.length / featureCount}, (_, row) =>
    Array.from(values.subarray(row * featureCount, (row + 1) * featureCount))
  );
}

/** Missing scores are excluded and exact ties retain original scene row order. */
export function rankCodebookScores(scores: readonly number[]): number[] {
  return scores
    .map((score, row) => ({score, row}))
    .filter(({score}) => Number.isFinite(score))
    .sort((first, second) => second.score - first.score || first.row - second.row)
    .map(({row}) => row);
}

export function makeCodebookRetrievalFixture() {
  const featureCount = 8;
  const vector = (first: number, last: number) => [first, -0, 0, 0, 0, 0, 0, last];
  const features = Float32Array.from([
    ...vector(3, 1),
    ...vector(4, 0),
    ...vector(1, 3),
    ...vector(-3, 1),
    ...vector(0, 1),
    ...vector(100, 0),
    ...vector(0, 5),
    ...vector(NaN, 1),
    ...vector(0, 0),
    ...vector(1, 0),
    ...vector(-1, -1)
  ]);
  // A specific input NaN payload and signed zeros make accidental feature writes observable.
  new Uint32Array(features.buffer)[7 * featureCount] = 0x7fc12345;
  const codebook = Float32Array.from([
    ...vector(2, 0),
    ...vector(0, 3),
    ...vector(-4, 0),
    ...vector(1, 0)
  ]);
  const sourceIds = Uint32Array.of(91, 17, 42, 0xf1234567, 5, 22, 3, 200, 11, 0xffffffff, 81);
  const mask = Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 9);
  const validity = Uint32Array.of(1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 7);
  const weightSum = Float32Array.of(1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0.25);
  return {
    features,
    featureCount,
    codebook,
    codebookCount: 4,
    rowCount: sourceIds.length,
    sourceIds,
    mask,
    validity,
    weightSum,
    query: Float32Array.from(vector(3, 4)),
    recallQueries: [Float32Array.from(vector(1, 0)), Float32Array.from(vector(-1, 0))]
  };
}

type Fixture = ReturnType<typeof makeCodebookRetrievalFixture>;

function isCodebookFixtureVisible(fixture: Fixture, row: number): boolean {
  const weight = fixture.weightSum[row];
  return (
    fixture.mask[row] !== 0 &&
    fixture.validity[row] !== 0 &&
    weight > 0 &&
    Number.isFinite(weight)
  );
}

export function getCodebookFixtureIndices(fixture: Fixture): number[] {
  const codewords = splitCodebookRows(fixture.codebook, fixture.featureCount);
  return splitCodebookRows(fixture.features, fixture.featureCount).map((row, index) => {
    if (!isCodebookFixtureVisible(fixture, index)) {
      return -1;
    }
    const similarities = codewords.map(codeword => computeCodebookCosine(row, codeword));
    return rankCodebookScores(similarities)[0] ?? -1;
  });
}

export function decodeCodebookFixtureIndices(codes: Iterable<number>, rowCount: number): number[] {
  const halves = Array.from(codes).flatMap(word => [word % 65536, Math.floor(word / 65536)]);
  return halves.slice(0, rowCount).map(value => (value === 65535 ? -1 : value));
}

export function scoreDecodedCodebookFixture(
  fixture: Fixture,
  indices: readonly number[],
  query: Float32Array
): number[] {
  const codewords = splitCodebookRows(fixture.codebook, fixture.featureCount);
  const queryRow = Array.from(query);
  return indices.map(codeIndex =>
    codewords[codeIndex] ? computeCodebookCosine(codewords[codeIndex], queryRow) : NaN
  );
}

export function getExactCodebookFixtureMatch(fixture: Fixture, query: Float32Array): number {
  const queryRow = Array.from(query);
  const scores = splitCodebookRows(fixture.features, fixture.featureCount).map((row, index) =>
    isCodebookFixtureVisible(fixture, index) ? computeCodebookCosine(row, queryRow) : NaN
  );
  return rankCodebookScores(scores)[0] ?? -1;
}
