// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {beforeAll, describe, expect, it} from 'vitest';
import {measureBeachRest} from './slice-fixtures';
import {trackExteriorOnset} from './exterior-fixture';
import {measureEnclosedCavities, measureImpact} from './impact-fixture';
import {runPlungingWave} from './plunging-fixture';

describe.each([0.1, 0.05])('solitary wave on a 1:15 slope at %f m', cellSize => {
  let result: ReturnType<typeof measureImpact>;
  beforeAll(() => {
    result = measureImpact(cellSize, 'retain', 10, 5.2);
  }, 600_000);
  it('resolves a persistent exterior overhang after the initial marker reversal', () => {
    process.stdout.write(JSON.stringify(result) + '\n');
    expect(result.failure).toBeUndefined();
    expect(result.onset?.time).toBeGreaterThan(result.marker?.time ?? Infinity);
    if (cellSize === 0.05) {
      expect(result.firstClosure?.previousOpenFraction).toBeGreaterThanOrEqual(0.5);
      expect(result.firstClosure?.area).toBeGreaterThanOrEqual(0.01);
    }
    expect(result.onset?.depth).toBeGreaterThan(0);
    expect(result.onset?.height).toBeGreaterThan(0);
  });
  // Coarse exterior onset is 44% too shallow (RO-COAST-08).
  // Keep integration and valid detection above as ordinary assertions.
  const grilliDepth = 0.149 / (1.521 / 15 / Math.sqrt(0.45) / 0.45) ** 0.523;
  const checkDepth = cellSize === 0.1 ? it.fails : it;
  checkDepth('agrees with the Grilli onset depth within 25%', () => {
    expect(Math.abs((result.onset?.depth ?? NaN) / grilliDepth - 1)).toBeLessThan(0.25);
  });
});

it('rejects a transient fold and a spatial jump', () => {
  const track = trackExteriorOnset();
  const sample = (x: number, reach: number, frame: number) =>
    track({peakReach: reach, frontX: x, height: 0.5, crestX: x - 0.1}, frame / 95);
  expect(sample(23, 0.01, 0)).toBeUndefined();
  expect(sample(23, 0, 1)).toBeUndefined();
  expect(sample(23, 0.01, 2)).toBeUndefined();
  expect(sample(24, 0.01, 3)).toBeUndefined();
  expect(sample(24.03, 0.02, 4)).toBeUndefined();
  expect(sample(24.06, 0.03, 5)?.time).toBe(3 / 95);
});

it('finds no exterior overhang on the unforced interpolated beach through eight seconds', () => {
  const result = runPlungingWave(0.1, undefined, 0, {
    bedContact: 'interpolated',
    volumeHistory: 'retain',
    qualifyExterior: true,
    windowHeight: 2,
    sampleSeconds: 1 / 95,
    endTime: 8
  });
  expect(result.onset).toBeUndefined();
  expect(result.greatestCrest).toBeLessThan(0.1);
}, 120_000);

it('limits median still-water motion over the slope to one particle spacing at 3.75 s', () => {
  const result = measureBeachRest(0.1, 'interpolated', 'retain');
  expect(result.median).toBeLessThan(result.cellSize / 2);
}, 120_000);

it('counts the exact pixel area of an asymmetric enclosed cavity and excludes exterior air', () => {
  const columns = 8;
  const rows = 7;
  const spacing = 0.125;
  const fill = new Float64Array(columns * rows).fill(1);
  const enclosed = [2 * columns + 3, 2 * columns + 4, 3 * columns + 3];
  const exterior = [4 * columns, 4 * columns + 1];
  const bed = [columns + 5, columns + 6];
  for (const pixel of [...enclosed, ...exterior, ...bed]) fill[pixel] = 0;
  const previousOpen = new Uint8Array(fill.length);
  previousOpen[enclosed[0]] = previousOpen[enclosed[2]] = 1;
  const {cavities, openUnderLip} = measureEnclosedCavities(
    fill,
    {columns, rows, spacing, firstX: 12, firstZ: -0.125, crestX: 12.35},
    previousOpen
  );
  expect(cavities).toEqual([
    {
      area: 3 * spacing ** 2,
      width: 2 * spacing,
      height: 2 * spacing,
      cavityCentreX: (12.375 + 12.5 + 12.375) / 3,
      previousOpenFraction: 2 / 3
    }
  ]);
  expect(Array.from(openUnderLip.keys()).filter(pixel => openUnderLip[pixel])).toEqual(exterior);
});
