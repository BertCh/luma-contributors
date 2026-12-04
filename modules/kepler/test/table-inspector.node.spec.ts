// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUData} from '@luma.gl/graph/gpu-data';
import {describe, expect, onTestFinished, test, vi} from 'vitest';
import * as columnStatistics from '../src/exploration/gpu-column-statistics';
import {
  GPUKeplerTableInspector,
  validateTablePageRequest,
  type KeplerTableDerivedSnapshot,
  type KeplerTablePageRequest
} from '../src/exploration/gpu-table-inspector';
import {KeplerAllocationError} from '../src/runtime/dataset-registry';
import {KeplerComputeSession, type KeplerSessionExplorer} from '../src/session/compute-session';

const request: KeplerTablePageRequest = {
  offset: 0,
  limit: 25,
  columns: ['value'],
  population: 'selected'
};
describe('resident native table request admission', () => {
  test('rejects unbounded and malformed inspection requests before allocation', () => {
    for (const change of [
      {offset: -1},
      {offset: Infinity},
      {limit: 0},
      {limit: 26},
      {columns: ['value', 'value']},
      {columns: ['missing']}
    ]) {
      expect(() => validateTablePageRequest({...request, ...change}, ['value'], 25)).toThrow();
    }
    expect(() => validateTablePageRequest(request, ['value'], 25)).not.toThrow();
  });
  test('accepts bounded identity-only pages without synthetic source fields', () => {
    expect(() => validateTablePageRequest({...request, columns: []}, [], 25)).not.toThrow();
  });
  test('accepts sorting hidden source fields but rejects unknown sort columns', () => {
    expect(() =>
      validateTablePageRequest(
        {...request, sort: {column: 'hidden', direction: 'descending'}},
        ['value', 'hidden'],
        25
      )
    ).not.toThrow();
    expect(() =>
      validateTablePageRequest(
        {...request, sort: {column: 'missing', direction: 'ascending'}},
        ['value'],
        25
      )
    ).toThrow();
  });
});

function createInspector(maximumInspectionReadbackBytes: number, selectedCount = 1) {
  const device = new NullDevice({});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 8 * 1024 * 1024});
  const schema = new arrow.Schema([
    new arrow.Field('first', new arrow.Float32(), true),
    new arrow.Field('second', new arrow.Float32(), false)
  ]);
  const dataset = session.importArrowDataset({
    id: 'table',
    table: new arrow.Table(schema, {
      first: arrow.vectorFromArray([7, null], new arrow.Float32()),
      second: arrow.vectorFromArray([2, 3], new arrow.Float32())
    })
  });
  const revision = 1;
  const submission = 0;
  const permutationRows = Uint32Array.of(1, 0);
  const permutation = device.createBuffer({data: permutationRows, usage: Buffer.COPY_SRC});
  const permutationView = new GPUData({buffer: permutation, format: 'uint32', length: 2});
  const derived: KeplerTableDerivedSnapshot = {
    revision: 'derived',
    columns: Object.fromEntries(
      Array.from({length: 10}, (_, index) => [`derived-${index}`, dataset.value.columns['first']])
    ),
    validity: {'derived-0': dataset.value.analytics.validity['first']},
    isCurrent: () => true
  };
  const transfers: number[] = [];
  const gatherPage = (rows: readonly number[], columns: readonly string[]) => {
    const masked = columns.filter(name => dataset.value.analytics.validity[name]);
    if (rows.length) transfers.push(rows.length * (1 + columns.length + masked.length) * 4);
    return {
      revision,
      datasetRevision: dataset.revision,
      sourceRowIndices: Uint32Array.from(rows),
      columns: Object.fromEntries(
        columns.map(name => [
          name,
          Float32Array.from(rows, row => (name === 'first' ? 7 : 2 + row))
        ])
      ),
      validity: Object.fromEntries(masked.map(name => [name, Uint32Array.from(rows, () => 1)]))
    };
  };
  const explorer = {
    dataset,
    allowIncompletePopulation: false,
    maximumInspectionPageSize: 2,
    maximumInspectionReadbackBytes,
    isCurrent: true,
    currentRevision: revision,
    selectionMask: dataset.value.analytics.validity['first'],
    isSelectionCurrent: vi.fn<KeplerSessionExplorer['isSelectionCurrent']>(
      snapshot => snapshot.revision === revision && snapshot.submission === submission
    ),
    readSelectionSnapshot: vi.fn<KeplerSessionExplorer['readSelectionSnapshot']>(async () => {
      transfers.push(4);
      return {revision, submission, datasetRevision: dataset.revision, selectedCount};
    }),
    readPage: vi.fn<KeplerSessionExplorer['readPage']>(async (offset, limit, columns = []) => {
      transfers.push(4);
      const length = Math.min(limit, Math.max(0, selectedCount - offset));
      return gatherPage(
        Array.from({length}, (_, index) => offset + index),
        columns
      );
    }),
    readRows: vi.fn<KeplerSessionExplorer['readRows']>(async (rows, columns = []) => {
      return gatherPage(rows, columns);
    }),
    readPermutationPage: vi.fn<KeplerSessionExplorer['readPermutationPage']>(async request => {
      const {offset, length, columns, additional} = request;
      expect(request.permutation).toBe(permutationView);
      const rows = Array.from(permutationRows.subarray(offset, offset + length));
      const sourceNames = columns.filter(name => !additional?.columns[name]);
      const derivedNames = columns.filter(name => additional?.columns[name]);
      const page = gatherPage(rows, sourceNames);
      for (const name of derivedNames) {
        page.columns[name] = Float32Array.from(rows, () =>
          additional?.columns[name] === dataset.value.columns['first'] ? 7 : 2
        );
        transfers[transfers.length - 1] += length * 4;
        if (additional?.validity?.[name]) {
          page.validity[name] = Uint32Array.from(rows, () => 1);
          transfers[transfers.length - 1] += length * 4;
        }
      }
      return page;
    })
  };
  const inspector = new GPUKeplerTableInspector({
    session,
    explorer: explorer as unknown as KeplerSessionExplorer,
    sortMemoryBudgetBytes: 0,
    getDerivedColumns: () => derived
  });
  const readDerivedPage = vi.fn<GPUKeplerTableInspector['readDerivedPage']>(
    async (rows, names, snapshot) => {
      const masked = names.filter(name => snapshot.validity?.[name]);
      if (rows.length) transfers.push(rows.byteLength * (names.length + masked.length));
      return {
        columns: Object.fromEntries(
          names.map(name => [
            name,
            Float32Array.from(rows, () =>
              snapshot.columns[name] === dataset.value.columns['first'] ? 7 : 2
            )
          ])
        ),
        validity: Object.fromEntries(masked.map(name => [name, Uint32Array.from(rows, () => 1)]))
      };
    }
  );
  const readPermutation = vi.spyOn(permutation, 'readAsync');
  const getSortProgram = vi.fn().mockResolvedValue({
    snapshot: {revision, submission},
    query: {globalRowIndices: {data: [permutationView]}}
  });
  Object.assign(inspector, {readDerivedPage, getSortProgram});
  onTestFinished(async () => {
    await inspector.destroy();
    await session.destroy(Promise.resolve());
    permutation.destroy();
    device.destroy();
  });
  return {
    inspector,
    explorer,
    derived,
    readDerivedPage,
    readPermutation,
    permutationView,
    getSortProgram,
    transfers
  };
}

async function expectOverBudget(result: Promise<unknown>) {
  await expect(result).rejects.toBeInstanceOf(KeplerAllocationError);
  await expect(result).rejects.toMatchObject({
    reason: 'memory-budget',
    message: 'Table page exceeds readback byte budget'
  });
}

test('table pages and explicit rows reject wide derived reads before any transfer', async () => {
  const columns = Array.from({length: 10}, (_, index) => `derived-${index}`);
  const {inspector, transfers} = createInspector(32);
  for (const result of [
    inspector.readPage({offset: 0, limit: 1, columns, population: 'selected'}),
    inspector.readRows([0], columns)
  ]) {
    await expectOverBudget(result);
  }
  expect(transfers).toEqual([]);
});

test.each([
  {columns: ['second'], budget: 12, expectedTransfers: [4, 8]},
  {columns: ['first', 'derived-0'], budget: 24, expectedTransfers: [4, 12, 8]}
])('explicit rows accept exactly $budget bytes and reject one byte under', async ({
  columns,
  budget,
  expectedTransfers
}) => {
  const accepted = createInspector(budget);
  expect(await accepted.inspector.readRows([0], columns)).toMatchObject({
    totalCount: 1,
    sourceRowIndices: Uint32Array.of(0)
  });
  expect(accepted.transfers).toEqual(expectedTransfers);

  const rejected = createInspector(budget - 1);
  await expectOverBudget(rejected.inspector.readRows([0], columns));
  expect(rejected.transfers).toEqual([]);
});

test.each([
  {population: 'selected', budget: 16, expectedTransfers: [4, 4, 8]},
  {
    population: 'selected',
    sort: {column: 'second', direction: 'ascending'},
    budget: 12,
    expectedTransfers: [4, 8]
  },
  {population: 'all', budget: 12, expectedTransfers: [4, 8]}
] as const)('$population page accepts exactly $budget bytes with sort $sort', async scenario => {
  const {budget, expectedTransfers, population} = scenario;
  const sort = 'sort' in scenario ? scenario.sort : undefined;
  const pageRequest = {offset: 0, limit: 1, columns: ['second'], population, sort};
  const accepted = createInspector(budget);
  expect(await accepted.inspector.readPage(pageRequest)).toMatchObject({
    sourceRowIndices: Uint32Array.of(sort ? 1 : 0),
    columns: {second: Float32Array.of(sort ? 3 : 2)}
  });
  expect(accepted.transfers).toEqual(expectedTransfers);
  expect(accepted.explorer.readPermutationPage).toHaveBeenCalledTimes(sort ? 1 : 0);
  if (sort) {
    expect(accepted.explorer.readPermutationPage).toHaveBeenCalledWith(
      expect.objectContaining({permutation: accepted.permutationView, offset: 0, length: 1})
    );
  }
  expect(accepted.readPermutation).not.toHaveBeenCalled();

  const rejected = createInspector(budget - 1);
  await expectOverBudget(rejected.inspector.readPage(pageRequest));
  expect(rejected.transfers).toEqual([]);
  expect(rejected.explorer.readPermutationPage).not.toHaveBeenCalled();
  expect(rejected.readPermutation).not.toHaveBeenCalled();
});

test('a sorted selected page beyond the source only transfers the initial count', async () => {
  const {inspector, explorer, readPermutation, transfers} = createInspector(4);
  expect(
    await inspector.readPage({
      offset: 2,
      limit: 2,
      columns: ['second'],
      population: 'selected',
      sort: {column: 'second', direction: 'ascending'}
    })
  ).toMatchObject({sourceRowIndices: new Uint32Array(), totalCount: 1});
  expect(transfers).toEqual([4]);
  expect(explorer.readPage).not.toHaveBeenCalled();
  expect(explorer.readPermutationPage).not.toHaveBeenCalled();
  expect(readPermutation).not.toHaveBeenCalled();
});

test('explicit rows at the inspection budget include source and derived values and validity', async () => {
  const {inspector, explorer, derived, readDerivedPage} = createInspector(24);
  const page = await inspector.readRows([0], ['first', 'derived-0']);
  expect(page).toMatchObject({
    totalCount: 1,
    sourceRowIndices: Uint32Array.of(0),
    columns: {first: Float32Array.of(7), 'derived-0': Float32Array.of(7)},
    validity: {first: Uint32Array.of(1), 'derived-0': Uint32Array.of(1)}
  });
  expect(explorer.readSelectionSnapshot).toHaveBeenCalledOnce();
  expect(explorer.readRows).toHaveBeenCalledExactlyOnceWith([0], ['first']);
  expect(readDerivedPage).toHaveBeenCalledExactlyOnceWith(
    Uint32Array.of(0),
    ['derived-0'],
    expect.objectContaining({revision: derived.revision})
  );
  const captured = readDerivedPage.mock.calls[0][2];
  expect(captured.columns['derived-0']).toBe(derived.columns['derived-0']);
  expect(captured.validity?.['derived-0']).toBe(derived.validity?.['derived-0']);
});

test.each([
  {route: 'rows', budget: 12},
  {route: 'selected page', budget: 16},
  {route: 'sorted page', budget: 12}
])('queued $route use the derived views admitted at $budget bytes', async ({route, budget}) => {
  const {inspector, explorer, derived, getSortProgram, transfers} = createInspector(budget);
  const columns = ['derived-1'];
  const sort =
    route === 'sorted page' ? {column: 'derived-2', direction: 'ascending' as const} : undefined;
  const originalSortColumn = derived.columns['derived-2'];
  const pending =
    route === 'rows'
      ? inspector.readRows([0], columns)
      : inspector.readPage({offset: 0, limit: 1, population: 'selected', columns, sort});

  const replacementColumn = explorer.dataset.value.columns['second'];
  Object.assign(derived.columns, {'derived-1': replacementColumn, 'derived-2': replacementColumn});
  Object.assign(derived.validity!, {
    'derived-1': explorer.selectionMask,
    'derived-2': explorer.selectionMask
  });

  const page = await pending;
  expect(transfers.reduce((total, byteLength) => total + byteLength, 0)).toBe(budget);
  expect(page?.columns).toEqual({'derived-1': Float32Array.of(7)});
  expect(page?.validity).toEqual({});
  if (sort) {
    const sortSnapshot = getSortProgram.mock.calls[0][1] as KeplerTableDerivedSnapshot;
    expect(sortSnapshot.columns[sort.column]).toBe(originalSortColumn);
    expect(sortSnapshot.validity?.[sort.column]).toBeUndefined();
  }
});

test.each([
  0, 1
])('statistics validate before reading a selection of %i rows', async selectedCount => {
  const {inspector, explorer} = createInspector(32, selectedCount);
  const statisticsRequest = {column: 'first', population: 'selected'} as const;
  for (const histogramBinCount of [0, 1.5, 2 ** 20 + 1]) {
    await expect(
      inspector.readColumnStatistics({...statisticsRequest, histogramBinCount})
    ).rejects.toMatchObject({
      name: 'AnalysisValidationError',
      message: 'column-statistics histogramBinCount must be an integer in [1, 1048576]'
    });
  }
  await expect(
    inspector.readColumnStatistics({...statisticsRequest, column: 'missing'})
  ).rejects.toThrow('Unknown table column');
  expect(explorer.readSelectionSnapshot).not.toHaveBeenCalled();
});

test('queued statistics retain the column, population and bin count given at entry', async () => {
  const {inspector, explorer} = createInspector(32);
  const histogram = Uint32Array.of(1, 0, 0);
  const readStatistics = vi.spyOn(columnStatistics, 'readGPUColumnStatistics').mockResolvedValue({
    populationRows: 1,
    count: 1,
    nullCount: 0,
    minimum: 7,
    maximum: 7,
    sum: 7,
    mean: 7,
    standardDeviation: 0,
    sampleVariance: 0,
    distinctEstimate: 1,
    histogram
  });
  onTestFinished(() => {
    readStatistics.mockRestore();
  });
  const statisticsRequest: Parameters<GPUKeplerTableInspector['readColumnStatistics']>[0] = {
    column: 'first',
    population: 'selected',
    histogramBinCount: 3
  };
  const pending = inspector.readColumnStatistics(statisticsRequest);
  Object.assign(statisticsRequest, {column: 'second', population: 'all', histogramBinCount: 5});
  expect(await pending).toMatchObject({populationRows: 1, mean: 7, histogram, revision: 1});
  expect(readStatistics).toHaveBeenCalledExactlyOnceWith(
    expect.objectContaining({
      values: explorer.dataset.value.columns['first'],
      selection: explorer.selectionMask,
      populationRows: 1,
      histogramBinCount: 3
    })
  );
});

test('empty statistics are not published for a derived column retired during the count read', async () => {
  const {inspector, explorer, derived} = createInspector(32, 0);
  let resolveCount: (
    value: Awaited<ReturnType<KeplerSessionExplorer['readSelectionSnapshot']>>
  ) => void = () => {};
  explorer.readSelectionSnapshot.mockReturnValueOnce(
    new Promise(resolve => {
      resolveCount = resolve;
    })
  );
  const pending = inspector.readColumnStatistics({column: 'derived-0', population: 'selected'});
  await vi.waitFor(() => expect(explorer.readSelectionSnapshot).toHaveBeenCalledOnce());
  Object.assign(derived, {isCurrent: () => false});
  resolveCount({
    revision: 1,
    submission: 0,
    datasetRevision: explorer.dataset.revision,
    selectedCount: 0
  });
  expect(await pending).toBeNull();
});
