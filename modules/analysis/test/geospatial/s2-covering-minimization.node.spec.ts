// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  CPUS2CoveringMinimizationOperation,
  computeS2CoveringMinimizationOnCPU,
  type CPUS2CoveringMinimizationOperationProps,
  type S2CoveringMinimizationOptions
} from '../../src/geospatial-analysis/s2-adaptive/index';
import {fixtureS2Key, fixtureS2Words, getLevelTwoLeaves} from './s2-adaptive-reference';

function minimize(
  keys: bigint[],
  maximumCellCount: number,
  mode: S2CoveringMinimizationOptions['mode'],
  minimumLevel = 0
) {
  const inputCapacity = keys.length + 1;
  const cells = fixtureS2Words(keys, inputCapacity);
  // Nonzero, invalid padding catches an accidental walk over inputCapacity.
  cells[cells.length - 1] = 0xffffffff;
  return computeS2CoveringMinimizationOnCPU(
    {cells, counts: Uint32Array.of(keys.length, keys.length), status: Uint32Array.of(0)},
    {inputCapacity, maximumCellCount, mode, minimumLevel}
  );
}

it('normalizes mixed depths, excludes duplicates and merges complete sibling quartets exactly', () => {
  const quartet = [3, 1, 0, 2].map(child => fixtureS2Key(5, 1, child));
  const alreadyCovered = [fixtureS2Key(0, 1, 0), fixtureS2Key(0, 1), fixtureS2Key(0, 1, 3)];
  const input = [...quartet, ...alreadyCovered, quartet[0]];
  const expected = [fixtureS2Key(0, 1), fixtureS2Key(5, 1)];
  const result = minimize(input, 4, 'interior');
  expect(getLevelTwoLeaves(expected)).toEqual(getLevelTwoLeaves(input));
  expect(result.cells).toEqual(fixtureS2Words(expected, 4));
  expect(result.status).toEqual({
    count: 2,
    requiredCount: 2,
    overflow: 0,
    complete: 1,
    approximation: 0,
    inputIncomplete: 0,
    invalidCount: 0
  });
});

it('coarsens exterior groups deepest-first, then by ascending ID, and honors the minimum level', () => {
  const input = [
    fixtureS2Key(0, 2, 3),
    fixtureS2Key(5, 3, 2),
    fixtureS2Key(0, 0, 2),
    fixtureS2Key(0, 2, 0),
    fixtureS2Key(0, 0, 0)
  ];
  const firstMerge = [fixtureS2Key(0, 0), fixtureS2Key(0, 2, 0), fixtureS2Key(0, 2, 3), input[1]];
  const withFourCells = minimize(input, 4, 'exterior');
  expect(withFourCells.cells).toEqual(fixtureS2Words(firstMerge));
  expect(getLevelTwoLeaves(firstMerge)).toEqual([0, 1, 2, 3, 8, 11, 94]);
  expect(withFourCells.status).toMatchObject({count: 4, complete: 1, approximation: 1});
  const withTwoCells = minimize(input, 2, 'exterior');
  expect(withTwoCells.cells).toEqual(fixtureS2Words([fixtureS2Key(0), input[1]]));
  expect(withTwoCells.status).toMatchObject({count: 2, requiredCount: 2, overflow: 0, complete: 1});
  const boundedLevel = minimize(input, 2, 'exterior', 1);
  expect(boundedLevel.cells).toEqual(fixtureS2Words([fixtureS2Key(0, 0), fixtureS2Key(0, 2)]));
  expect(boundedLevel.status).toMatchObject({count: 2, requiredCount: 3, overflow: 1, complete: 0});
  const interior = minimize(input, 2, 'interior');
  expect(interior.cells).toEqual(fixtureS2Words([fixtureS2Key(0, 0, 0), fixtureS2Key(0, 0, 2)]));
  expect(interior.status).toMatchObject({
    count: 2,
    requiredCount: 5,
    overflow: 1,
    complete: 0,
    approximation: 0
  });
});

it('collapses a completed face before adding area to another face', () => {
  const otherFace = [fixtureS2Key(1, 0, 0), fixtureS2Key(1, 0, 2)];
  const input = [
    ...[0, 1, 2].map(child => fixtureS2Key(0, child)),
    fixtureS2Key(0, 3, 0),
    fixtureS2Key(0, 3, 2),
    ...otherFace
  ];
  const expected = [fixtureS2Key(0), ...otherFace];
  // The first promotion reduces seven cells to six. Collapsing the completed
  // quartet reduces six to three and adds no area beyond that first promotion.
  const inputLeaves = new Set(getLevelTwoLeaves(input));
  expect(getLevelTwoLeaves(expected).filter(leaf => !inputLeaves.has(leaf))).toEqual([13, 15]);
  for (const budget of [5, 6]) {
    const result = minimize(input, budget, 'exterior');
    expect(result.cells).toEqual(fixtureS2Words(expected, budget));
    expect(result.status).toMatchObject({
      count: 3,
      requiredCount: 3,
      overflow: 0,
      complete: 1,
      approximation: 1
    });
  }
  const boundedLevel = minimize(input, 5, 'exterior', 1);
  expect(boundedLevel.cells).toEqual(
    fixtureS2Words([...[0, 1, 2, 3].map(child => fixtureS2Key(0, child)), fixtureS2Key(1, 0)])
  );
});

it('cascades through successive quartets using siblings ahead of the scan cursor', () => {
  const otherFace = [fixtureS2Key(1, 0, 0, 0), fixtureS2Key(1, 0, 0, 2)];
  const input = [
    fixtureS2Key(0, 0, 0, 0),
    fixtureS2Key(0, 0, 0, 2),
    ...[1, 2, 3].map(child => fixtureS2Key(0, 0, child)),
    ...[1, 2, 3].map(child => fixtureS2Key(0, child)),
    ...otherFace
  ];
  const result = minimize(input, 8, 'exterior');
  expect(result.cells).toEqual(fixtureS2Words([fixtureS2Key(0), ...otherFace], 8));
  expect(result.status).toMatchObject({
    count: 3,
    requiredCount: 3,
    overflow: 0,
    complete: 1,
    approximation: 1
  });
});

it('merges level-30 siblings across low-word offsets and respects a level-30 floor', () => {
  const prefix = Array<number>(29).fill(3);
  const children = [2, 1, 3, 0].map(child => fixtureS2Key(5, ...prefix, child));
  const exact = minimize(children, 1, 'interior');
  expect(exact.cells).toEqual(fixtureS2Words([fixtureS2Key(5, ...prefix)]));
  expect(exact.status).toMatchObject({count: 1, requiredCount: 1, complete: 1, approximation: 0});
  const floor = minimize(children, 1, 'exterior', 30);
  expect(floor.cells).toEqual(fixtureS2Words([fixtureS2Key(5, ...prefix, 0)]));
  expect(floor.status).toMatchObject({count: 1, requiredCount: 4, overflow: 1, complete: 0});
});

it('handles an empty cover, zero budget, invalid cell IDs and incomplete producer evidence', () => {
  expect(minimize([], 0, 'exterior').status).toMatchObject({
    count: 0,
    requiredCount: 0,
    complete: 1
  });
  expect(minimize([fixtureS2Key(0)], 0, 'exterior').status).toMatchObject({
    count: 0,
    requiredCount: 1,
    overflow: 1,
    complete: 0
  });
  const acrossFaces = minimize([fixtureS2Key(5), fixtureS2Key(0)], 1, 'exterior');
  expect(acrossFaces.cells).toEqual(fixtureS2Words([fixtureS2Key(0)]));
  expect(acrossFaces.status).toMatchObject({
    count: 1,
    requiredCount: 2,
    overflow: 1,
    complete: 0,
    approximation: 0
  });
  const invalid = minimize([fixtureS2Key(0), 0n, 2n, 6n << 61n], 1, 'exterior', 1);
  expect(invalid.status).toMatchObject({invalidCount: 4, count: 0, requiredCount: 0, complete: 0});
  for (const [written, required, status] of [
    [1, 2, 0],
    [2, 2, 0],
    [1, 1, 2],
    [0, 0, 4]
  ]) {
    const result = computeS2CoveringMinimizationOnCPU(
      {
        cells: fixtureS2Words([fixtureS2Key(0)]),
        counts: Uint32Array.of(written, required),
        status: Uint32Array.of(status)
      },
      {inputCapacity: 1, maximumCellCount: 1, mode: 'exterior'}
    );
    expect(result.cells).toEqual(Uint32Array.of(0, 0));
    expect(result.status).toMatchObject({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      complete: 0,
      inputIncomplete: 1
    });
  }
});

it('validates the covering reference stage at construction', () => {
  const props: CPUS2CoveringMinimizationOperationProps = {
    inputCapacity: 4,
    maximumCellCount: 1,
    mode: 'exterior',
    input: {cells: 'rawCells', counts: 'rawCounts', status: 'rawStatus'},
    output: {
      cells: 'cells',
      status: {
        count: 'count',
        requiredCount: 'requiredCount',
        overflow: 'overflow',
        complete: 'complete',
        approximation: 'approximation',
        inputIncomplete: 'inputIncomplete',
        invalidCount: 'invalidCount'
      }
    }
  };
  const refusals = [
    [{inputCapacity: 0}, 'inputCapacity must be an integer in [1, 65536]'],
    [{maximumCellCount: 65537}, 'maximumCellCount must be an integer in [0, 65536]'],
    [{minimumLevel: 31}, 'minimumLevel must be an integer in [0, 30]'],
    [{mode: 'unknown' as 'exterior'}, "mode must be 'interior' or 'exterior'"],
    [
      {output: {...props.output, cells: 'rawCells'}},
      'outputs.minimizedCells must name a graph value'
    ]
  ] as const;
  for (const [change, message] of refusals) {
    expect(() => new CPUS2CoveringMinimizationOperation({...props, ...change})).toThrow(
      `s2-covering-minimization ${message}`
    );
  }
  for (const field of ['cells', 'counts', 'status'] as const) {
    const input: Partial<typeof props.input> = {...props.input};
    delete input[field];
    expect(
      () =>
        new CPUS2CoveringMinimizationOperation({
          ...props,
          input: input as typeof props.input
        })
    ).toThrow(`s2-covering-minimization inputs.${field} must be a non-empty graph value name`);
  }
  for (const field of [
    'count',
    'requiredCount',
    'overflow',
    'complete',
    'approximation',
    'inputIncomplete',
    'invalidCount'
  ] as const) {
    const status: Partial<typeof props.output.status> = {...props.output.status};
    delete status[field];
    expect(
      () =>
        new CPUS2CoveringMinimizationOperation({
          ...props,
          output: {...props.output, status: status as typeof props.output.status}
        })
    ).toThrow(
      `s2-covering-minimization outputs.${field}.value must be a non-empty graph value name`
    );
  }
  expect(
    () =>
      new CPUS2CoveringMinimizationOperation({
        ...props,
        output: {...props.output, status: {} as typeof props.output.status}
      })
  ).toThrow('s2-covering-minimization outputs.count.value must be a non-empty graph value name');
});
