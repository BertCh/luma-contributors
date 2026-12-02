// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createRandom} from '../segment-intersection/segment-intersection-oracle';
import {
  evaluateRelationalPredicate,
  getOracleDimension,
  line,
  polygonWithRings,
  rectangle,
  type OracleFeature
} from './spatial-predicate-oracle';
import {
  createRealisticRelateScene,
  hashFeatureCoordinates
} from './spatial-relate-realistic-scenes';
import {comparePairs, runScaleJoin} from './spatial-relate-scale-harness';
import {SHAPELY_SCALE_RELATE, SHAPELY_SCALE_SCENE_HASHES} from './shapely-scale-fixtures';
import {requireTestDevice} from '../../utils/require-test-device';

const SCENE = createRealisticRelateScene(createRandom);

const SHORT_LENGTH = 2 ** -80;
const LONG_LENGTH = 2 ** 80;
const STEP = LONG_LENGTH * 0.75;
const SHORT_LINE = line([0, 0], [SHORT_LENGTH, 0]);
const LONG_LINE = line([0, 0], [LONG_LENGTH, 0]);
const SQUARE = rectangle(-1, -1, 2, 2);
const NARROW_BOX = rectangle(0, -1, SHORT_LENGTH, 2);
const WIDE_POLYGON = polygonWithRings([
  [0, 0],
  [STEP, 0],
  [STEP, 1],
  [LONG_LENGTH, 1],
  [LONG_LENGTH, -1],
  [0, -1]
]);

it.each([
  {
    name: 'underflow',
    line: SHORT_LINE,
    polygon: SQUARE,
    within: '1FF0FF212',
    contains: '102FF1FF2'
  },
  {
    name: 'overflow',
    line: LONG_LINE,
    polygon: WIDE_POLYGON,
    within: '11FF0F212',
    contains: '1F2101FF2'
  }
])('cooperative relate preserves line interior with squared-length $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const predicate of ['within', 'contains'] as const) {
    const [left, right] =
      predicate === 'within' ? [fixture.line, fixture.polygon] : [fixture.polygon, fixture.line];
    const result = await runScaleJoin(device, [left], [right], predicate, {
      engine: 'relate',
      matrix: true
    });
    expect(result.usesRelateEngine, predicate).toBe(true);
    expect(result.pairs, predicate).toEqual(['0,0']);
    expect(result.matrices, predicate).toEqual([fixture[predicate]]);
    expect(result.overflow, predicate).toBe(0);
    expect(result.uncertainCount, predicate).toBe(0);
  }
});

it.each([
  {name: 'underflow', line: SHORT_LINE, polygon: NARROW_BOX},
  {name: 'overflow', line: LONG_LINE, polygon: WIDE_POLYGON}
])('fast containment preserves line interior with squared-length $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const predicate of ['within', 'contains'] as const) {
    const [left, right] =
      predicate === 'within' ? [fixture.line, fixture.polygon] : [fixture.polygon, fixture.line];
    const result = await runScaleJoin(device, [left], [right], predicate, {engine: 'fast'});
    expect(result.usesRelateEngine, predicate).toBe(false);
    expect(result.pairs, predicate).toEqual(['0,0']);
    expect(result.overflow, predicate).toBe(0);
    expect(result.uncertainCount, predicate).toBe(0);
  }
});

it('realistic relate scene is the one pinned by the Shapely fixtures', () => {
  for (const [name, features] of Object.entries(SCENE)) {
    expect(hashFeatureCoordinates(features), name).toBe(
      SHAPELY_SCALE_SCENE_HASHES[name as keyof typeof SHAPELY_SCALE_SCENE_HASHES]
    );
  }
});

it('GPUSpatialPredicateJoin relate matrices match Shapely on realistic polygons and lines', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenes: [string, OracleFeature[], OracleFeature[]][] = [
    ['zips-queries', SCENE.zips, SCENE.queries],
    ['zips-lines', SCENE.zips, SCENE.lines],
    ['cells-blocks', SCENE.cells, SCENE.blocks]
  ];
  for (const [name, lefts, rights] of scenes) {
    const expected = SHAPELY_SCALE_RELATE[name];
    const result = await runScaleJoin(device, lefts, rights, 'relate', {matrix: true});
    expect(result.overflow, name).toBe(0);
    expect(result.uncertainCount, name).toBe(0);
    const actual: Record<string, string> = {};
    result.pairs.forEach((pair, slot) => {
      actual[pair] = result.matrices[slot];
    });
    expect(Object.keys(expected).length, name).toBeGreaterThan(5);
    expect(actual, name).toEqual(expected);
  }
});

it('GPUSpatialPredicateJoin engines match Shapely predicates and auto picks relate for large features', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenes: [string, OracleFeature[], OracleFeature[]][] = [
    ['zips-queries', SCENE.zips, SCENE.queries],
    ['zips-lines', SCENE.zips, SCENE.lines],
    ['cells-blocks', SCENE.cells, SCENE.blocks]
  ];
  let total = 0;
  for (const [name, lefts, rights] of scenes) {
    const leftDimension = getOracleDimension(lefts[0]);
    const rightDimension = getOracleDimension(rights[0]);
    for (const predicate of ['intersects', 'contains', 'within'] as const) {
      const label = `${name} ${predicate}`;
      // Expected pairs follow from the pinned Shapely matrices (all other pairs are disjoint).
      const expected = Object.entries(SHAPELY_SCALE_RELATE[name])
        .filter(([, matrix]) =>
          evaluateRelationalPredicate(predicate, matrix, leftDimension, rightDimension)
        )
        .map(([pair]) => pair)
        .sort(comparePairs);
      const relate = await runScaleJoin(device, lefts, rights, predicate, {engine: 'relate'});
      const auto = await runScaleJoin(device, lefts, rights, predicate, {});
      expect(relate.usesRelateEngine, label).toBe(true);
      expect(auto.usesRelateEngine, label).toBe(true);
      expect(relate.pairs.sort(comparePairs), label).toEqual(expected);
      expect(auto.pairs.sort(comparePairs), label).toEqual(expected);
      const fast = await runScaleJoin(device, lefts, rights, predicate, {engine: 'fast'});
      expect(fast.usesRelateEngine, label).toBe(false);
      expect(fast.pairs.sort(comparePairs), label).toEqual(expected);
      total += expected.length;
    }
  }
  expect(total).toBeGreaterThan(40);
});

it('GPUSpatialPredicateJoin dwithin workgroup kernel matches the single-invocation kernel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenes: [string, OracleFeature[], OracleFeature[]][] = [
    ['zips-queries', SCENE.zips, SCENE.queries],
    ['zips-lines', SCENE.zips, SCENE.lines],
    ['cells-blocks', SCENE.cells, SCENE.blocks]
  ];
  let total = 0;
  for (const [name, lefts, rights] of scenes) {
    for (const distance of [0, 0.02, 0.4]) {
      const label = `${name} dwithin ${distance}`;
      const fast = await runScaleJoin(device, lefts, rights, 'dwithin', {engine: 'fast', distance});
      const workgroup = await runScaleJoin(device, lefts, rights, 'dwithin', {
        engine: 'relate',
        distance
      });
      const auto = await runScaleJoin(device, lefts, rights, 'dwithin', {distance});
      expect(fast.usesWorkgroupDistance, label).toBe(false);
      expect(workgroup.usesWorkgroupDistance, label).toBe(true);
      expect(auto.usesWorkgroupDistance, label).toBe(true);
      expect(workgroup.pairs, label).toEqual(fast.pairs);
      expect(auto.pairs, label).toEqual(fast.pairs);
      total += fast.pairs.length;
    }
  }
  expect(total).toBeGreaterThan(40);
});

it('GPUSpatialPredicateJoin engine auto keeps the fast kernel for small features', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const squares: OracleFeature[] = [0, 1, 2].map(
    (index): OracleFeature => ({
      kind: 'polygons',
      polygons: [
        [
          [
            [index, 0],
            [index + 2, 0],
            [index + 2, 2],
            [index, 2]
          ]
        ]
      ]
    })
  );
  const auto = await runScaleJoin(device, squares, squares, 'intersects', {});
  expect(auto.usesRelateEngine).toBe(false);
  expect(auto.usesWorkgroupDistance).toBe(false);
  expect(auto.pairs.length).toBe(9);
});
