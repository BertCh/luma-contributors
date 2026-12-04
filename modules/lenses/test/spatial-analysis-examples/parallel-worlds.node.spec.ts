// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {expect, it, vi} from 'vitest';
import {
  createParallelWorldsExample,
  getParallelWorldsDeadlineValues
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/parallel-worlds/parallel-worlds-compute';
import type {ParallelWorldId} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/parallel-worlds/parallel-worlds-data';
import {ParallelWorldsResources} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/parallel-worlds/parallel-worlds-ensemble';
import {loadScene} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/registry';
import {foldParallelWorldsReference, getParallelWorldsReference} from './parallel-worlds-reference';

it('discovers Parallel Worlds through the normal scene selector', async () => {
  const scene = await loadScene('parallel-worlds');
  expect(scene?.id).toBe('parallel-worlds');
  expect(scene?.chapter).toBe('hydrology');
  expect(scene?.datasets).toEqual([]);
  expect(scene?.options).toMatchObject([{id: 'arrivalDeadline', default: 1, unit: 's'}]);
  for (const step of scene?.story ?? []) {
    expect(step.textAlternative?.trim().length).toBeGreaterThanOrEqual(24);
  }
  expect(scene?.story.find(step => step.id === 'omitted-world')?.textAlternative).toMatch(
    /zero seconds in columns one and five/
  );
  expect(scene?.story.find(step => step.id === 'later-arrivals')?.textAlternative).toMatch(
    /50% at 15 seconds to 0% at 13 seconds/
  );
});

it('requires each fixed world exactly once before allocating any buffers', async () => {
  const unusedDevice = undefined as unknown as Device;
  for (const worldOrder of [[], ['west', 'dual', 'west'], ['west', 'dual', 'south']]) {
    await expect(
      createParallelWorldsExample(unusedDevice, {
        worldOrder: worldOrder as readonly ParallelWorldId[]
      })
    ).rejects.toThrow('parallel-worlds worldOrder must contain west, dual and east exactly once');
  }
});

it('packs the deadline as one float32 word and refuses values outside the scene bounds', () => {
  expect(getParallelWorldsDeadlineValues(0)).toEqual(Float32Array.of(0));
  expect(getParallelWorldsDeadlineValues(1.25)).toEqual(Float32Array.of(1.25));
  expect(getParallelWorldsDeadlineValues(20)).toEqual(Float32Array.of(20));
  for (const deadline of [-0.25, 20.25, NaN, Infinity]) {
    expect(() => getParallelWorldsDeadlineValues(deadline)).toThrow(
      'parallel-worlds arrivalDeadline must be a finite number in [0, 20]'
    );
  }
});

it('includes exact deadline ties and excludes the overflowing world at every cell', () => {
  const {west, dual, east} = getParallelWorldsReference();
  expect(east.arrivals[3]).toBeCloseTo(13.9282, 4);
  expect(foldParallelWorldsReference([west, dual, east], 5, 0.75)).toEqual({
    validCount: [2, 2, 2, 2, 2],
    probability: [0.5, 0, 0, 0, 0.5]
  });
  expect(foldParallelWorldsReference([west, dual, east], 5, 1)).toEqual({
    validCount: [2, 2, 2, 2, 2],
    probability: [0.5, 0.5, 0, 0, 0.5]
  });
  expect(foldParallelWorldsReference([east, dual, west], 5, 15)).toEqual({
    validCount: [2, 2, 2, 2, 2],
    probability: [0.5, 0.5, 0, 0.5, 0.5]
  });
  expect(foldParallelWorldsReference([dual], 5, 1)).toEqual({
    validCount: [0, 0, 0, 0, 0],
    probability: [NaN, NaN, NaN, NaN, NaN]
  });
});

it('releases independent GPU resources and retries the failed releases in order', () => {
  const resources = new ParallelWorldsResources(undefined as unknown as Device);
  const sequence: string[] = [];
  const failure = new Error('injected release error');
  const buffer = resources.track({destroy: vi.fn(() => sequence.push('buffer'))});
  const ensemble = resources.track({
    destroy: vi
      .fn(() => sequence.push('ensemble retry'))
      .mockImplementationOnce(() => {
        sequence.push('ensemble failure');
        throw failure;
      })
  });
  const graph = resources.track({
    destroy: vi
      .fn(() => sequence.push('graph retry'))
      .mockImplementationOnce(() => {
        sequence.push('graph failure');
        throw failure;
      })
  });

  expect(() => resources.destroy()).toThrow(AggregateError);
  expect(sequence).toEqual(['graph failure', 'ensemble failure', 'buffer']);
  resources.destroy();
  resources.destroy();
  expect(sequence).toEqual([
    'graph failure',
    'ensemble failure',
    'buffer',
    'graph retry',
    'ensemble retry'
  ]);
  expect(buffer.destroy).toHaveBeenCalledTimes(1);
  expect(ensemble.destroy).toHaveBeenCalledTimes(2);
  expect(graph.destroy).toHaveBeenCalledTimes(2);
});
