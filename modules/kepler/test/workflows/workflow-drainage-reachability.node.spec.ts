// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {CatalogParameterValue} from '../../src/analysis/catalog-binding-types';
import type {CatalogTableInput} from '../../src/analysis/catalog-data-input';
import {GPURiverReaches} from '@luma-contributors/analysis/gpu-network';
import {validateKeplerOperationDescriptor} from '../../src/descriptors/validate-operation-descriptor';
import {getWorkflowOperationRegistry} from '../../src/workflows/workflow-operations';
import {
  type DrainageReachabilityReadback,
  prepareDrainageReachability,
  publishDrainageReachability
} from '../../src/curated/bindings/drainage-reachability/drainage-reachability-data';
import {
  makeReorderedTributaryTable,
  makeTributaryTable,
  REORDERED_REACHES,
  traceTributaryOnCPU
} from './workflow-drainage-reachability-reference';

test('the independent edge-list oracle follows the trunk without entering a sibling headwater', () => {
  expect(traceTributaryOnCPU(REORDERED_REACHES, 1)).toEqual([0, 2]);
  expect(traceTributaryOnCPU(REORDERED_REACHES, 3)).toEqual([1, 2]);
  expect(traceTributaryOnCPU(REORDERED_REACHES, 7)).toEqual([2]);
  expect(traceTributaryOnCPU(REORDERED_REACHES, 17)).toEqual([]);
});

test('the default registry resolves the public adapter and both topology operations', () => {
  expect(GPURiverReaches).toBeTypeOf('function');
  const registry = getWorkflowOperationRegistry();
  expect(registry.get('curated-drainage-network')?.outputs.map(output => output.name)).toEqual([
    'streams',
    'catchment-cells',
    'catchments'
  ]);
  const topology = registry.get('curated-drainage-topology')!;
  expect(topology.outputs.map(output => output.name)).toEqual(['reach-topology']);
  expect(
    validateKeplerOperationDescriptor(topology.analysisDescriptor!, topology.analysisBinding!)
  ).toEqual([]);
  expect(registry.get('curated-drainage-reachability')?.inputs[0].accepts).toEqual(['table']);
});

test('the reachability binding distinguishes missing input, missing header, and zero reaches', () => {
  expect(() => prepareDrainageReachability({}, {startCell: 1})).toThrow(
    /^curated-drainage-reachability reaches must be a geometry-free table/
  );
  const input = makeTributaryTable();
  input.table.rowCount = 0;
  for (const name of Object.keys(input.table.columns)) input.table.columns[name] = [];
  expect(() => prepareDrainageReachability({reaches: input}, {startCell: 1})).toThrow(
    /^curated-drainage-reachability reaches.table.rowCount must be an integer in \[1, 65537\]/
  );
  const empty = prepareDrainageReachability({reaches: makeTributaryTable([])}, {startCell: 1});
  expect(empty).toMatchObject({sourceComplete: true, originalReachCount: 0, cellCount: 20});
  const result = publishDrainageReachability(empty);
  expect(result.summary['status']).toBe('start-not-found');
  expect(result.tables[1].columns['source_complete']).toEqual([true]);
  expect(result.tables[1].columns['search_performed']).toEqual([false]);
});

const invalidParameters: [Record<string, CatalogParameterValue>, RegExp][] = [
  [{}, /startCell must be an integer in \[0, 19\]/],
  [{startCell: 20}, /startCell must be an integer in \[0, 19\]/],
  [{startCell: 1, maximumIterations: 0}, /maximumIterations must be an integer in \[1, 1024\]/],
  [{startCell: 1, nodeCapacity: 65537}, /nodeCapacity must be an integer in \[0, 65536\]/],
  [{startCell: 1, edgeCapacity: 1.5}, /edgeCapacity must be an integer in \[0, 65536\]/]
];

test.each(
  invalidParameters
)('reports the bound for invalid parameters %j', (parameters, message) => {
  expect(() => prepareDrainageReachability({reaches: makeTributaryTable()}, parameters)).toThrow(
    new RegExp(`^curated-drainage-reachability ${message.source}`)
  );
});

const invalidColumns: [(input: CatalogTableInput) => void, RegExp][] = [
  [
    input => {
      input.table.columnTypes['source_cell'] = 'float64';
    },
    /reaches.source_cell must have column type int32/
  ],
  [
    input => {
      input.table.columns['cell_count'] = [0, null, null, null];
    },
    /reaches.cell_count must be an integer in \[1, 65536\]/
  ],
  [
    input => {
      input.table.columns['extraction_complete'] = [1, null, null, null];
    },
    /reaches.extraction_complete header must be boolean/
  ],
  [
    input => {
      input.table.columns['topology_key'] = ['wrong', null, null, null];
    },
    /reaches.topology_key header must be a 32-character hexadecimal content identity/
  ],
  [
    input => {
      input.table.columns['source_id'] = [null, null, null, null];
    },
    /reaches.source_id header must identify the raster/
  ],
  [
    input => {
      input.table.columns['band_index'] = [0, null, null, null];
    },
    /reaches.band_index must be an integer in \[1, 4294967295\]/
  ],
  [
    input => {
      input.table.columns['original_reach_count'] = [-1, null, null, null];
    },
    /reaches.original_reach_count must be an integer in \[0, 65536\]/
  ],
  [
    input => {
      input.table.columns['source_reach_id'] = [0, 0, 1, 2];
    },
    /reaches.source_reach_id must be null on the topology header/
  ],
  [
    input => {
      input.table.columns['source_reach_id'] = [null, -1, 1, 2];
    },
    /reaches.source_reach_id must be an integer in \[0, 2\]/
  ],
  [
    input => {
      input.table.columns['source_reach_id'] = [null, 0, 0, 2];
    },
    /reaches.source_reach_id must be unique within the extraction/
  ],
  [
    input => {
      input.table.columns['source_cell'] = [null, 7, 3, -1];
    },
    /reaches.source_cell must be an integer in \[0, 19\]/
  ],
  [
    input => {
      input.table.columns['target_cell'] = [null, 17, 7, 20];
    },
    /reaches.target_cell must be an integer in \[0, 19\]/
  ],
  [
    input => {
      input.table.columns['length'] = [null, Infinity, 5, 5];
    },
    /reaches.length must be a finite number in \[0, /
  ]
];

test.each(invalidColumns)('reports an invalid topology column %#', (mutate, message) => {
  const input = makeTributaryTable();
  mutate(input);
  expect(() => prepareDrainageReachability({reaches: input}, {startCell: 1})).toThrow(
    new RegExp(`^curated-drainage-reachability ${message.source}`)
  );
});

test('the certificate fails after filtering, editing reach content, changing source, or clearing extraction completeness', () => {
  const filtered = makeTributaryTable(undefined, 20, [0, 1, 2]);
  const edited = makeTributaryTable();
  edited.table.columns['target_cell'] = [null, 7, 7, 12];
  const editedLength = makeTributaryTable();
  const originalLength = editedLength.table.columns['length'][1];
  const changedLength = 5.0000001;
  expect(originalLength).toBe(5);
  expect(changedLength).not.toBe(originalLength);
  expect(Math.fround(changedLength)).toBe(originalLength);
  editedLength.table.columns['length'] = [null, changedLength, 5, 8];
  const mixed = makeTributaryTable();
  mixed.table.columns['source_id'] = ['different-origin', null, null, null];
  const lossy = makeTributaryTable();
  lossy.table.columns['extraction_complete'] = [false, null, null, null];
  for (const reaches of [filtered, edited, editedLength, mixed, lossy]) {
    const prepared = prepareDrainageReachability({reaches}, {startCell: 1});
    expect(prepared.sourceComplete).toBe(false);
    const result = publishDrainageReachability(prepared);
    expect(result.tables[0].rowCount).toBe(0);
    expect(result.tables[1].columns['source_complete']).toEqual([false]);
    expect(result.tables[1].columns['reachable_count']).toEqual([null]);
    expect(result.summary).toMatchObject({
      status: 'incomplete-topology',
      complete: 0,
      inputIncomplete: 1
    });
  }
});

function makeReadback(): DrainageReachabilityReadback {
  return {
    offsets: Uint32Array.of(0, 1, 2, 3, 3, 3, 3),
    reachIds: Uint32Array.of(1, 2, 0),
    costs: Float32Array.of(0, Infinity, 5, 13, Infinity, Infinity),
    startNode: 0,
    nodeStatus: {count: 4, requiredCount: 4, overflow: 0},
    topologyStatus: {
      count: 3,
      requiredCount: 3,
      overflow: 0,
      candidateOverflow: 0,
      unresolvedCount: 0,
      invalidCount: 0,
      complete: 1
    },
    searchStatus: {inputIncomplete: 0, converged: 1, iterationCount: 2, iterationLimitReached: 0}
  };
}

test('publication translates the CSR permutation to stable IDs and omits an unreached tributary', () => {
  const prepared = prepareDrainageReachability(
    {reaches: makeReorderedTributaryTable()},
    {startCell: 1}
  );
  const {tables, summary} = publishDrainageReachability(prepared, makeReadback());
  expect(tables[0].columns['source_reach_id']).toEqual(traceTributaryOnCPU(REORDERED_REACHES, 1));
  expect(tables[0].columns['source_cell']).toEqual([1, 7]);
  expect(tables[0].columns['target_cell']).toEqual([7, 17]);
  expect(tables[0].columns['length']).toEqual([5, 8]);
  expect(tables[1].columns['reachable_count']).toEqual([2]);
  expect(summary).toMatchObject({count: 2, complete: 1, status: 'complete'});
});

test('publication distinguishes incomplete topology, missing starts, a search budget exit and an outlet', () => {
  const input = {reaches: makeReorderedTributaryTable()};
  const prepared = prepareDrainageReachability(input, {startCell: 1});
  const readback = makeReadback();
  const clipped = publishDrainageReachability(prepared, {
    ...readback,
    topologyStatus: {...readback.topologyStatus, count: 2, overflow: 1, complete: 0},
    searchStatus: {...readback.searchStatus, inputIncomplete: 1}
  });
  expect(clipped.tables[0].rowCount).toBe(0);
  expect(clipped.tables[1].columns['reachable_count']).toEqual([null]);
  expect(clipped.tables[1].columns['edge_required_count']).toEqual([3]);
  expect(clipped.summary).toMatchObject({
    status: 'incomplete-topology',
    complete: 0,
    overflow: 1,
    inputIncomplete: 1
  });
  const missing = publishDrainageReachability(prepared, {...readback, startNode: 0xffffffff});
  expect(missing.tables[0].rowCount).toBe(0);
  expect(missing.summary['status']).toBe('start-not-found');
  const exhausted = publishDrainageReachability(prepared, {
    ...readback,
    searchStatus: {...readback.searchStatus, converged: 0, iterationLimitReached: 1}
  });
  expect(exhausted.tables[0].rowCount).toBe(0);
  expect(exhausted.summary['status']).toBe('iteration-limit-reached');
  const outlet = publishDrainageReachability(prepareDrainageReachability(input, {startCell: 17}), {
    ...readback,
    startNode: 3,
    costs: Float32Array.of(Infinity, Infinity, Infinity, 0)
  });
  expect(outlet.tables[1].columns['reachable_count']).toEqual([0]);
  expect(outlet.summary['complete']).toBe(1);
});
