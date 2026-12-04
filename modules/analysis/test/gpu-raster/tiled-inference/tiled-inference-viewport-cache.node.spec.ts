// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  TiledInferenceViewportCache,
  type TiledInferenceViewportCacheProps
} from '../../../src/raster-analysis/tiled-inference/tiled-inference-viewport-cache';
import {
  createViewportSources,
  evaluateViewportTileOnCPU,
  FIRST_TILE,
  SECOND_TILE,
  VIEWPORT_INVALID_SAMPLE,
  VIEWPORT_LEVELS,
  VIEWPORT_STEPS
} from './viewport-cache-oracle';

const OPTIONS: TiledInferenceViewportCacheProps = {
  levels: VIEWPORT_LEVELS,
  maximumEntryCount: 16,
  maximumCacheByteLength: 4_096,
  maximumViewportTileCount: 3
};
const REQUEST = {
  level: 0,
  modelId: 'model',
  kind: 'prediction',
  outputBounds: [0, 0, 4, 4]
} as const;

function payload(word: number, byteLength = 8) {
  return {values: Uint32Array.of(word), validity: Uint32Array.of(7), byteLength};
}

it('refuses invalid cache limits and level declarations with named messages', () => {
  const failures: [Partial<TiledInferenceViewportCacheProps>, RegExp][] = [
    [
      {maximumEntryCount: 0},
      /^tiled-inference-viewport-cache maximumEntryCount.*\[1, 4294967295\]/
    ],
    [
      {maximumCacheByteLength: Number.MAX_SAFE_INTEGER + 1},
      /^tiled-inference-viewport-cache maximumCacheByteLength.*\[1, 9007199254740991\]/
    ],
    [
      {maximumViewportTileCount: 0},
      /^tiled-inference-viewport-cache maximumViewportTileCount.*\[1, 4294967295\]/
    ],
    [{levels: []}, /^tiled-inference-viewport-cache levels must supply at least one/],
    [
      {levels: [null as never]},
      /^tiled-inference-viewport-cache levels\[0\].*grid and inputRevision/
    ],
    [
      {levels: [VIEWPORT_LEVELS[0], VIEWPORT_LEVELS[0]]},
      /^tiled-inference-viewport-cache levels.*unique grid.level/
    ],
    [
      {levels: [{...VIEWPORT_LEVELS[0], inputRevision: -1}]},
      /^tiled-inference-viewport-cache levels\[0\].inputRevision.*\[0, 9007199254740991\]/
    ],
    [{levels: [{...VIEWPORT_LEVELS[0], halo: 2}]}, /^tiled-inference-viewport-cache halo.*\[0, 1\]/]
  ];
  for (const [overrides, message] of failures) {
    expect(() => new TiledInferenceViewportCache({...OPTIONS, ...overrides})).toThrow(message);
  }
});

it('refuses malformed requests, edit bounds and payload accounting', () => {
  const cache = new TiledInferenceViewportCache<Uint32Array, Uint32Array>({
    ...OPTIONS,
    maximumViewportTileCount: 1
  });
  const request = () => cache.requestViewport(REQUEST).tiles[0];
  expect(() => cache.requestViewport({...REQUEST, level: 2})).toThrow(
    /^tiled-inference-viewport-cache level must be one of the declared grid.level values/
  );
  expect(() => cache.requestViewport({...REQUEST, modelId: ''})).toThrow(
    /^tiled-inference-viewport-cache modelId must be a nonempty string/
  );
  expect(() => cache.requestViewport({...REQUEST, kind: 'tensor' as never})).toThrow(
    /^tiled-inference-viewport-cache kind must be prediction or embedding/
  );
  expect(() => cache.requestViewport({...REQUEST, outputBounds: [4, 0, 5, 4]})).toThrow(
    /^tiled-inference-viewport-cache viewport tileCount.*\[1, 1\]/
  );
  expect(() => cache.invalidate(0, 0)).toThrow(
    /^tiled-inference-viewport-cache inputRevision.*\[1, 9007199254740991\]/
  );
  expect(() => cache.invalidate(0, 1, [0, 0] as never)).toThrow(
    /^tiled-inference-viewport-cache pixelBounds must contain four half-open edges/
  );
  expect(() => cache.invalidate(0, 1, [-1, 0, 1, 1])).toThrow(
    /^tiled-inference-viewport-cache pixelBounds\[0\].*\[0, 4294967295\]/
  );
  expect(() => cache.invalidate(0, 1, [1, 0, 0, 1])).toThrow(
    /^tiled-inference-viewport-cache pixelBounds must have ordered half-open edges/
  );
  expect(() => request().publish(null as never)).toThrow(
    /^tiled-inference-viewport-cache value must supply values, validity and byteLength/
  );
  expect(() => request().publish({values: Uint32Array.of(1), byteLength: 4} as never)).toThrow(
    /^tiled-inference-viewport-cache value.validity must supply a non-null payload/
  );
  expect(() => request().publish(payload(1, 0))).toThrow(
    /^tiled-inference-viewport-cache value.byteLength.*\[1, 9007199254740991\]/
  );
  expect(request().publish(payload(1)).accepted).toBe(true);
  expect(cache.requestViewport(REQUEST).inputRevision).toBe(0);
});

it('rejects nullish payload fields before consuming a request or evicting a resident', () => {
  const cache = new TiledInferenceViewportCache<Uint32Array, Uint32Array>({
    ...OPTIONS,
    maximumEntryCount: 2,
    maximumCacheByteLength: 16
  });
  const resident = payload(1);
  expect(cache.requestViewport(REQUEST).tiles[0].publish(resident).accepted).toBe(true);
  const next = {...REQUEST, modelId: 'next'};
  const request = cache.requestViewport(next).tiles[0];
  const attempted = payload(2, 16);
  for (const missing of [null, undefined]) {
    expect(() => request.publish({...attempted, values: missing} as never)).toThrow(
      /^tiled-inference-viewport-cache value.values must supply a non-null payload/
    );
    expect(() => request.publish({...attempted, validity: missing} as never)).toThrow(
      /^tiled-inference-viewport-cache value.validity must supply a non-null payload/
    );
  }
  expect(cache.requestViewport(next).tiles[0].value).toBeUndefined();
  expect(cache.requestViewport(REQUEST).tiles[0].value?.values).toBe(resident.values);
  expect(request.publish(payload(2))).toEqual({accepted: true, evicted: []});
  expect(cache.requestViewport(next).tiles[0].value?.values[0]).toBe(2);
  expect(cache.requestViewport(REQUEST).tiles[0].value?.values).toBe(resident.values);
});

it('consumes a successful publication even if another insertion evicts its entry', () => {
  const cache = new TiledInferenceViewportCache<Uint32Array, Uint32Array>({
    ...OPTIONS,
    maximumEntryCount: 1
  });
  const first = cache.requestViewport(REQUEST).tiles[0];
  const next = {...REQUEST, modelId: 'next'};
  expect(first.publish(payload(1)).accepted).toBe(true);
  expect(cache.requestViewport(next).tiles[0].publish(payload(2)).accepted).toBe(true);
  expect(first.publish(payload(3))).toEqual({accepted: false, evicted: []});
  expect(cache.requestViewport(next).tiles[0].value?.values[0]).toBe(2);
  const fresh = cache.requestViewport(REQUEST).tiles[0];
  expect(fresh.value).toBeUndefined();
  const publication = fresh.publish(payload(4));
  expect(publication.accepted).toBe(true);
  expect(publication.evicted.map(value => value.values[0])).toEqual([2]);
});

it('reuses full-tile words through pan, zoom, a source edit and revisits', () => {
  const cache = new TiledInferenceViewportCache<Uint32Array, Uint32Array>(OPTIONS);
  const sources = createViewportSources();
  const handCheck = evaluateViewportTileOnCPU(sources[0], FIRST_TILE);
  expect(Array.from(handCheck.prediction.subarray(0, 4))).toEqual([
    0x41a00000, // 10 + 10
    0x80000000, // negative zero
    0x7fc00023, // missing with a NaN payload
    0x41b80000 // 13 + 10
  ]);
  expect(Array.from(handCheck.embedding.subarray(0, 4))).toEqual([
    0, 0x3f800000, 0x40000000, 0x40400000
  ]);
  expect(Array.from(handCheck.validity.subarray(0, 4))).toEqual([7, 7, 0, 7]);

  let cachedEvaluations = 0;
  let uncachedEvaluations = 0;
  for (const step of VIEWPORT_STEPS) {
    if ('edit' in step) {
      sources[step.level][0] = VIEWPORT_INVALID_SAMPLE;
      cache.invalidate(step.level, 1, step.edit);
    }
    const viewport = cache.requestViewport({...REQUEST, ...step});
    expect(viewport.tiles.map(({tile}) => tile.bounds)).toEqual(step.expectedTiles);
    let evaluations = 0;
    for (const [index, {tile, value, publish}] of viewport.tiles.entries()) {
      const expected = evaluateViewportTileOnCPU(sources[step.level], step.expectedTiles[index]);
      uncachedEvaluations++;
      let actual = value;
      if (!actual) {
        const evaluated = evaluateViewportTileOnCPU(sources[step.level], tile.bounds);
        actual = {
          values: evaluated.prediction,
          validity: evaluated.validity,
          byteLength: evaluated.prediction.byteLength + evaluated.validity.byteLength
        };
        expect(publish(actual).accepted).toBe(true);
        evaluations++;
      }
      expect(actual.values).toEqual(expected.prediction);
      expect(actual.validity).toEqual(expected.validity);
      if ('edit' in step) expect(actual.validity[0]).toBe(index === 0 ? 0 : 7);
    }
    expect(evaluations).toBe(step.evaluations);
    cachedEvaluations += evaluations;
  }
  expect([cachedEvaluations, uncachedEvaluations]).toEqual([5, 10]);
});

it('plans guarded windows over inward-shifted edge tiles in global row-major order', () => {
  const level = VIEWPORT_LEVELS[0];
  const cache = new TiledInferenceViewportCache<Uint32Array, Uint32Array>({
    ...OPTIONS,
    levels: [
      {
        ...level,
        grid: {...level.grid, width: 13, height: 7},
        receptiveFieldRadius: 1
      }
    ],
    maximumViewportTileCount: 4
  });
  const guarded = cache.requestViewport({...REQUEST, outputBounds: [8, 3, 9, 4]});
  expect(guarded.tiles.map(({tile}) => tile.index)).toEqual([4, 5]);
  const viewport = cache.requestViewport({...REQUEST, outputBounds: [8, 4, 9, 5]});
  expect(viewport.tiles.map(({tile}) => tile.index)).toEqual([4, 5, 7, 8]);
  expect(viewport.tiles.map(({tile}) => tile.bounds)).toEqual([
    [4, 2, 10, 6],
    [7, 2, 13, 6],
    [4, 3, 10, 7],
    [7, 3, 13, 7]
  ]);
  expect(viewport.window.inputBounds).toEqual([4, 2, 13, 7]);
  expect(viewport.window.inputGrid.affine).toEqual([10, 0, 240, 0, -10, 280]);
});

it('isolates prediction heads and embeddings and drops stale publications on half-open edits', () => {
  const cache = new TiledInferenceViewportCache<Uint32Array, Uint32Array>(OPTIONS);
  const both = {...REQUEST, outputBounds: [4, 0, 6, 4]} as const;
  const embedding = {...both, modelId: 'encoder', kind: 'embedding'} as const;
  const prediction = cache.requestViewport(both);
  const retainedEmbedding = payload(0x7fc00023);
  expect(prediction.tiles.map(({tile}) => tile.bounds)).toEqual([FIRST_TILE, SECOND_TILE]);
  expect(prediction.tiles[0].publish(payload(0x80000000)).accepted).toBe(true);
  expect(prediction.tiles[0].publish(payload(5)).accepted).toBe(false);
  expect(cache.requestViewport(embedding).tiles[0].publish(retainedEmbedding).accepted).toBe(true);
  expect(cache.requestViewport({...both, modelId: 'new-head'}).tiles[0].value).toBeUndefined();
  expect(cache.requestViewport({...embedding, kind: 'prediction'}).tiles[0].value).toBeUndefined();
  expect(cache.requestViewport(embedding).tiles[0].value?.values).toBe(retainedEmbedding.values);
  expect(cache.requestViewport(embedding).tiles[0].value?.validity).toBe(
    retainedEmbedding.validity
  );

  // The left tile's exclusive right edge touches this edit. The right tile overlaps it.
  expect(prediction.tiles[1].publish(payload(8)).accepted).toBe(true);
  expect(cache.invalidate(0, 1, [6, 0, 7, 1]).map(value => value.values[0])).toEqual([8]);
  expect(prediction.tiles[1].publish(payload(9)).accepted).toBe(false);
  expect(cache.requestViewport(both).tiles.map(({value}) => value?.values[0])).toEqual([
    0x80000000,
    undefined
  ]);
  expect(cache.requestViewport(embedding).tiles[0].value?.values).toBe(retainedEmbedding.values);
  const refreshed = cache.requestViewport(both);
  expect(refreshed.tiles[1].publish(payload(10)).accepted).toBe(true);
  cache.invalidate(0, 2, [4, 0, 4, 4]);
  cache.invalidate(0, 3, [14, 0, 17, 4]);
  expect(cache.requestViewport(both).tiles.map(({value}) => value?.values[0])).toEqual([
    0x80000000, 10
  ]);

  // Changing a pixel in the overlap invalidates both full footprints and the embedding.
  cache.invalidate(0, 4, [4, 0, 5, 1]);
  expect(cache.requestViewport(both).tiles.map(({value}) => value)).toEqual([undefined, undefined]);
  expect(cache.requestViewport(embedding).tiles[0].value).toBeUndefined();
  expect(cache.requestViewport(both).tiles[1].publish(payload(11)).accepted).toBe(true);
  cache.invalidate(0, 5);
  expect(cache.requestViewport(both).tiles[1].value).toBeUndefined();
});

it('honors both retention budgets and snapshots caller-owned metadata', () => {
  const level = {...VIEWPORT_LEVELS[0], grid: {...VIEWPORT_LEVELS[0].grid}};
  const cache = new TiledInferenceViewportCache<Uint32Array, Uint32Array>({
    ...OPTIONS,
    levels: [level],
    maximumEntryCount: 2,
    maximumCacheByteLength: 24
  });
  level.grid.level = 9;
  level.inputRevision = 20;
  const request = (modelId: string) => cache.requestViewport({...REQUEST, modelId}).tiles[0];
  const first = payload(1);
  expect(request('first').publish(first).accepted).toBe(true);
  first.byteLength = 1000;
  expect(request('first').value?.byteLength).toBe(8);
  expect(request('second').publish(payload(2)).accepted).toBe(true);
  expect(request('first').value?.values).toBe(first.values);
  expect(request('oversized').publish(payload(3, 25))).toEqual({accepted: false, evicted: []});
  const third = request('third').publish(payload(4));
  expect(third.accepted).toBe(true);
  expect(third.evicted.map(value => value.values[0])).toEqual([2]);
  expect(request('second').value).toBeUndefined();
  expect(request('first').value).toBeDefined();
  // This insertion needs all 24 bytes, so it evicts both residents even though only one
  // slot would have to be cleared to satisfy the entry-count limit.
  const largest = request('largest').publish(payload(5, 24));
  expect(largest.accepted).toBe(true);
  expect(largest.evicted.map(value => value.values[0])).toEqual([4, 1]);
  expect(request('first').value).toBeUndefined();
  expect(request('third').value).toBeUndefined();
  expect(request('largest').value?.values[0]).toBe(5);
  const pending = request('pending');
  expect(cache.destroy().map(value => value.values[0])).toEqual([5]);
  expect(cache.destroy()).toEqual([]);
  expect(pending.publish(payload(6))).toEqual({accepted: false, evicted: []});
  expect(() => request('largest')).toThrow(/^tiled-inference-viewport-cache cache must be live/);
});
