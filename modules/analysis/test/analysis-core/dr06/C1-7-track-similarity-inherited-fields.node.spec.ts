// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  GPUTrackSimilarityOperation,
  snapshotTrackSimilarityOperationProps
} from '../../../src/gpu-spatial-analysis/track-similarity/gpu-track-similarity-operation';

test('track similarity uses an inherited pairCount to size named graph outputs', () => {
  let pairCountReads = 0;
  const props = new (class {
    #pairCount = 5;
    linesA = {positions: 'positions', lineOffsets: 'offsets'};
    pairA = 'left';
    pairB = 'right';
    output = {frechet: 'distances'};

    get pairCount() {
      pairCountReads++;
      return this.#pairCount;
    }
  })();

  const operation = new GPUTrackSimilarityOperation(props);
  expect(operation.outputs['frechet']).toEqual({value: 'distances', format: 'float32', length: 5});
  expect(pairCountReads).toBe(1);
});

test('track similarity captures a non-enumerable construction getter', () => {
  let pairCountReads = 0;
  const props = {
    linesA: {positions: 'positions', lineOffsets: 'offsets'},
    pairA: 'left',
    pairB: 'right',
    output: {frechet: 'distances'},
    get pairCount() {
      pairCountReads++;
      return 5;
    }
  };
  Object.defineProperty(props, 'pairCount', {enumerable: false});

  const operation = new GPUTrackSimilarityOperation(props);
  expect(operation.outputs['frechet']?.length).toBe(5);
  expect(pairCountReads).toBe(1);
});

test('track similarity snapshot retains own field order and explicit undefined', () => {
  const reads: string[] = [];
  const props = {
    get pairCount() {
      reads.push('pairCount');
      return 5;
    },
    get pairB() {
      reads.push('pairB');
      return 'right';
    },
    linesA: {positions: 'positions', lineOffsets: 'offsets'},
    get pairA() {
      reads.push('pairA');
      return 'left';
    },
    output: {frechet: 'distances'},
    densify: undefined
  };

  const snapshot = snapshotTrackSimilarityOperationProps(props);
  expect(reads).toEqual(['pairCount', 'pairB', 'pairA']);
  expect(Object.keys(snapshot)).toEqual([
    'pairCount',
    'pairB',
    'linesA',
    'pairA',
    'output',
    'densify',
    'linesB',
    'editDistanceGapPoint'
  ]);
  expect(Object.hasOwn(snapshot, 'densify')).toBe(true);
  expect(Object.hasOwn(snapshot, 'activePairCount')).toBe(false);
});
