// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect} from 'vitest';
import type {MultimodalAnalogueSearchOperationProps} from '../../../src/gpu-spatial-analysis/analogue-search/analogue-search-operation-ports';
import {searchAnalogueReference, type AnalogueSearchCase} from './analogue-search-reference';

export const SEARCH_OUTPUT_NAMES = {
  topIds: 'ranked-places',
  distances: 'match-distance',
  validity: 'match-validity',
  counts: 'match-counts',
  contributions: 'block-explanations',
  status: {complete: 'search-complete'}
} as const;

export function createSearchOperationProps(
  input: AnalogueSearchCase
): MultimodalAnalogueSearchOperationProps {
  const columnCount = input.blocks.reduce((sum, block) => sum + block.columnCount, 0);
  const rowCount = input.values.length / columnCount;
  const queryCount = input.queryIds.length;
  return {
    id: 'analogue-forms',
    rowCount,
    queryCount,
    blocks: input.blocks,
    resultCapacity: input.resultCapacity,
    maximumPairCount: rowCount * queryCount,
    values: 'place-features',
    queryIds: 'query-places',
    blockMask: input.blockMask && 'modality-present',
    mask: input.mask && 'candidate-places',
    regionMask: input.regionMask && 'query-regions',
    positions: input.positions && 'place-positions',
    spatialContext: input.geographicUnits && {
      coordinateSpace: 'longitude-latitude',
      metric: 'great-circle',
      units: input.geographicUnits,
      sphereRadius: input.sphereRadius
    },
    parameters: 'query-controls',
    output: {...SEARCH_OUTPUT_NAMES, status: {...SEARCH_OUTPUT_NAMES.status}}
  };
}

export function createWeightedAnalogueCase(): AnalogueSearchCase {
  // Each row is [embedding x, embedding y, indicator, constant].
  // The NaN excludes only that embedding.
  return {
    values: Float32Array.of(
      1,
      0,
      0,
      7,
      0,
      1,
      2,
      7,
      0,
      1,
      2,
      7,
      -1,
      0,
      0,
      7,
      NaN,
      1,
      0,
      7,
      1,
      0,
      4,
      7,
      1,
      0,
      4,
      7,
      1,
      0,
      4,
      7
    ),
    blocks: [
      {columnCount: 2, metric: 'cosine'},
      {columnCount: 2, metric: 'euclidean'}
    ],
    queryIds: Uint32Array.of(0, 0, 0xffffffff),
    resultCapacity: 3,
    blockMask: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1),
    mask: Uint32Array.of(0, 1, 1, 1, 1, 1, 0, 1),
    regionMask: Uint32Array.of(
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      0,
      1,
      0,
      0,
      1,
      0,
      1,
      1,
      0,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1
    ),
    positions: Float32Array.of(0, 0, 3, 0, 4, 0, 5, 0, 6, 0, 0, -2, 8, 0, 9, 0)
  };
}

/** Enumerate expected weighted distances with the existing independent float64 oracle. */
export function getSearchOperationOracle(input: AnalogueSearchCase, parameters: Float32Array) {
  const expected = searchAnalogueReference(input, parameters);
  return {
    [SEARCH_OUTPUT_NAMES.topIds]: expected.ids,
    [SEARCH_OUTPUT_NAMES.distances]: expected.distances,
    [SEARCH_OUTPUT_NAMES.validity]: expected.validity,
    [SEARCH_OUTPUT_NAMES.counts]: expected.counts,
    [SEARCH_OUTPUT_NAMES.contributions]: expected.contributions,
    [SEARCH_OUTPUT_NAMES.status.complete]: Uint32Array.of(expected.complete)
  };
}

export function expectSearchOutputs(
  actual: Record<string, ArrayLike<number>>,
  expected: Record<string, ArrayLike<number>>,
  absoluteTolerance: number
): void {
  for (const [name, expectedValues] of Object.entries(expected)) {
    const actualValues = actual[name];
    expect(actualValues, name).toHaveLength(expectedValues.length);
    for (const [index, value] of Array.from(expectedValues).entries()) {
      const label = `${name}[${index}]`;
      if (Number.isNaN(value)) {
        expect(Number.isNaN(actualValues[index]), label).toBe(true);
      } else if (expectedValues instanceof Uint32Array) {
        expect(actualValues[index], label).toBe(value);
      } else {
        expect(Number.isFinite(actualValues[index]), label).toBe(true);
        expect(Math.abs(actualValues[index] - value), label).toBeLessThanOrEqual(absoluteTolerance);
      }
    }
  }
}
