// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import inlaFixtureText from './bym2-inla-fixture.tsv?raw';

/** Original two-area case with a hand-solvable joint mode. */
export const BYM2_ANALYTIC_FIXTURE = {
  counts: [5, 1],
  expectedCounts: [3 * Math.exp(-1.25), 2 * Math.exp(1)],
  adjacency: [
    [0, 1],
    [1, 0]
  ],
  offsets: [0, 1, 2],
  neighbors: [1, 0],
  weights: [1, 1],
  mixing: 0.5,
  precision: 2,
  // Exact expectations derived from Q+ / scale = [[1, -1], [-1, 1]] and residuals [2, -1].
  structuredEffects: [0.75, -0.75],
  unstructuredEffects: [0.5, -0.25],
  logRelativeRisks: [1.25, -1],
  fittedCounts: [3, 2]
};

/** Unequal weighted path, with an inert zero slot and one arbitrary unused capacity slot. */
export const BYM2_WEIGHTED_PATH = {
  counts: [0, 8, 2],
  expectedCounts: [1.5, 4, 0.25],
  adjacency: [
    [0, 1, 0],
    [1, 0, 3],
    [0, 3, 0]
  ],
  offsets: [0, 2, 4, 5],
  neighbors: [1, 2, 0, 2, 1, 0xffffffff],
  weights: [1, 0, 1, 3, 3, NaN],
  mixing: Math.fround(0.65),
  precision: 1.25
};

export function createBYM2FixtureGraph(adjacency: number[][]) {
  const offsets = [0];
  const neighbors: number[] = [];
  const weights: number[] = [];
  for (const row of adjacency) {
    for (const [column, weight] of row.entries()) {
      if (weight > 0) {
        neighbors.push(column);
        weights.push(weight);
      }
    }
    offsets.push(neighbors.length);
  }
  return {adjacency, offsets, neighbors, weights};
}

/** Read the required external reference when a parity spec runs. */
/** True once `verify-bym2-inla.R` has recorded an R-INLA version in the committed fixture. */
export function hasRecordedBYM2INLAFixture(): boolean {
  const [, firstLine] = inlaFixtureText
    .split(/\r?\n/)
    .filter(line => line && !line.startsWith('#'));
  const inlaVersion = firstLine?.split('\t')[1]?.trim();
  return Boolean(inlaVersion) && inlaVersion !== 'pending';
}

export function getRecordedBYM2INLAFixture() {
  const [header, ...lines] = inlaFixtureText
    .split(/\r?\n/)
    .filter(line => line && !line.startsWith('#'));
  if (
    header !==
      [
        'schemaVersion',
        'inlaVersion',
        'mixing',
        'precision',
        'area',
        'count',
        'expectedCount',
        'neighbors',
        'structuredEffect',
        'unstructuredEffect',
        'logRelativeRisk',
        'fittedCount'
      ].join('\t') ||
    lines.length < 2
  ) {
    throw new Error('Unrecognized BYM2 R-INLA fixture schema');
  }
  const rows = lines.map(line => line.split('\t'));
  const [, inlaVersion, mixingText, precisionText] = rows[0];
  const mixing = Number(mixingText);
  const precision = Number(precisionText);
  if (
    !inlaVersion?.trim() ||
    !(mixing > 0 && mixing < 1 && mixing !== 0.5) ||
    !(precision > 0 && Number.isFinite(precision)) ||
    rows.some(
      (row, index) =>
        row.length !== 12 ||
        row[0] !== '1' ||
        row[1] !== inlaVersion ||
        row[2] !== mixingText ||
        row[3] !== precisionText ||
        Number(row[4]) !== index + 1
    )
  ) {
    throw new Error('Inconsistent BYM2 R-INLA fixture version, hyperparameters or area order');
  }
  if (
    inlaVersion === 'pending' ||
    rows.some(row => row.slice(8).some(value => !value.trim() || !Number.isFinite(Number(value))))
  ) {
    throw new Error(
      'Missing recorded BYM2 R-INLA mode. Run Rscript verify-bym2-inla.R bym2-inla-fixture.tsv from the fixture directory.'
    );
  }
  const adjacency = rows.map(row => {
    const neighbors = row[7].split(',').map(Number);
    return rows.map((_, column) => Number(neighbors.includes(column + 1)));
  });
  const reference = {
    structuredEffects: rows.map(row => Number(row[8])),
    unstructuredEffects: rows.map(row => Number(row[9])),
    logRelativeRisks: rows.map(row => Number(row[10])),
    fittedCounts: rows.map(row => Number(row[11]))
  };
  return {
    inlaVersion,
    input: {
      counts: rows.map(row => Number(row[5])),
      expectedCounts: rows.map(row => Number(row[6])),
      ...createBYM2FixtureGraph(adjacency),
      mixing,
      precision
    },
    reference
  };
}
