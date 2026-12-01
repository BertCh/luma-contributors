// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {entries as recipeEntries} from '../../../../../website/src/catalog/entries/recipes-trajectories';
import {entries as statisticsEntries} from '../../../../../website/src/catalog/entries/spatial-statistics';

test('Quantile LISA card distinguishes population certification from tested rows', () => {
  const entry = recipeEntries.find(({id}) => id === 'quantile-lisa')!;
  expect(entry.explanation).toContain(
    '`status.complete = 1` to certify the full analysis population'
  );
  expect(entry.explanation).toContain('`tested = 1` to identify individual rows');
  expect(entry.explanation).toContain('Zero `overflow` only clears the local neighbor-limit flag');
  expect(entry.outputs.find(({name}) => name === 'tested')?.description).toContain(
    '1 for each row'
  );
  expect(entry.example).toContain('tested, status: {overflow, complete}');
});

test('local permutation card lists separate capacity, invalidity, and completeness words', () => {
  const entry = statisticsEntries.find(({id}) => id === 'local-permutation-test')!;
  const status = entry.outputs.find(({name}) => name === 'status');
  for (const field of [
    'neighborOverflow',
    'weightsOverflow',
    'candidateOverflow',
    'invalidInput',
    'invalidCount',
    'complete'
  ])
    expect(status?.type).toContain(`${field}?: GraphDataView<"uint32">`);
  expect(entry.explanation).toContain(
    '`complete = 1` certifies that the whole nonempty analysis population was tested'
  );
});
