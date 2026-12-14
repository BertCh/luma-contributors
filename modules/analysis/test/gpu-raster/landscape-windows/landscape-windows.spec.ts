// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPURasterForestFragmentation,
  GPURasterLandscapeDiversity,
  GPURasterLocalLacunarity,
  GPURasterMapDisagreement
} from '../../../src/raster-analysis/landscape-windows/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

async function runWindows(
  width: number,
  radius: number,
  labels: number[],
  options: {
    validity?: number[];
    comparison?: number[];
    comparisonValidity?: number[];
  } = {}
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const grid = makeGPURasterMetadata({width, height: labels.length / width});
    const makeBand = (data: number[], validity?: number[]) =>
      makeGPURasterBand(harness.integers(data), grid, {
        noDataValue: 99,
        validity: validity ? harness.integers(validity) : undefined
      });
    const forest = makeBand(labels, options.validity);
    const comparison = makeBand(options.comparison ?? labels, options.comparisonValidity);
    const floats = (name: string) => harness.output(name, 'float32', labels.length);
    const integers = (name: string) => harness.output(name, 'uint32', labels.length);
    return await harness.run([
      new GPURasterForestFragmentation({
        grid,
        radius,
        input: {forest},
        output: {
          forestDensity: floats('density'),
          forestConnectivity: floats('connectivity'),
          fragmentationClass: integers('category'),
          validity: integers('forestValidity')
        }
      }),
      new GPURasterLocalLacunarity({
        grid,
        radius,
        input: {foreground: forest},
        output: {
          lacunarity: floats('lacunarity'),
          meanMass: floats('meanMass'),
          boxCount: integers('boxCount'),
          validity: integers('boxValidity')
        }
      }),
      new GPURasterLandscapeDiversity({
        grid,
        radius,
        input: {landCover: forest},
        output: {
          richness: integers('richness'),
          shannon: floats('shannon'),
          simpson: floats('simpson'),
          validity: integers('classValidity')
        }
      }),
      new GPURasterMapDisagreement({
        grid,
        radius,
        input: {reference: forest, comparison},
        output: {
          quantity: floats('quantity'),
          allocation: floats('allocation'),
          sampleCount: integers('sampleCount'),
          validity: integers('pairValidity')
        }
      })
    ]);
  } finally {
    harness.destroy();
  }
}

// Concatenate 3×3 patterns. A radius-one center sees only its own pattern.
it('distinguishes cardinal connectivity at equal cover and counts every complete gliding box', async () => {
  const patterns = [
    ['111', '111', '000'],
    ['111', '110', '100'],
    ['000', '010', '000'],
    ['100', '000', '000'],
    ['111', '010', '000'],
    ['111', '111', '111'],
    ['000', '000', '000']
  ];
  const width = patterns.length * 3;
  const labels = [0, 1, 2].flatMap(row =>
    patterns.flatMap(pattern => [...pattern[row]].map(Number))
  );
  const results = await runWindows(width, 1, labels);
  const centers = (key: string) =>
    patterns.map((_, position) => results[key][width + 3 * position + 1]);
  expect(centers('category')).toEqual([3, 4, 1, 0xffffffff, 2, 6, 0xffffffff]);
  expect(centers('forestValidity')).toEqual([1, 1, 1, 0, 1, 1, 0]);
  expect(centers('density')[0]).toBeCloseTo(6 / 9, 6);
  expect(centers('density')[1]).toBeCloseTo(6 / 9, 6);
  expect(centers('connectivity')[0]).toBeCloseTo(7 / 10, 6);
  expect(centers('connectivity')[1]).toBeCloseTo(6 / 10, 6);
  // One occupied pixel at center vs corner changes masses from [1,1,1,1] to [1,0,0,0].
  expect(centers('lacunarity').slice(2, 4)).toEqual([1, 4]);
  expect(centers('meanMass').slice(2, 4)).toEqual([1, 0.25]);
  expect(centers('boxCount').slice(2, 4)).toEqual([4, 4]);
  expect(centers('lacunarity')[6]).toBeNaN();
  expect(centers('boxValidity')[6]).toBe(0);
  expect(centers('simpson')[5]).toBe(0);
  expect(centers('shannon')[5]).toBe(0);
});

it('classifies an isolated forest center only when another observed pair touches forest', async () => {
  const labels = new Array<number>(25).fill(99);
  labels[12] = 1;
  labels[0] = 1;
  labels[1] = 0;
  const result = await runWindows(5, 2, labels);
  expect(result['category'][12]).toBe(4);
  expect(result['density'][12]).toBeCloseTo(2 / 3, 6);
  expect(result['connectivity'][12]).toBe(0);
  expect(result['boxValidity'][12]).toBe(0);
  labels[1] = 99;
  const isolated = await runWindows(5, 2, labels);
  expect(isolated['forestValidity'][12]).toBe(0);
  expect(isolated['category'][12]).toBe(0xffffffff);
});

it('keeps exact fragmentation ties and counts the rightmost bit of a 17-cell row', async () => {
  const tied = await runWindows(5, 2, [...'1111111111111110001110011'].map(Number));
  expect(tied['density'][12]).toBeCloseTo(20 / 25, 6);
  expect(tied['connectivity'][12]).toBeCloseTo(28 / 35, 6);
  expect(tied['category'][12]).toBe(5);
  const occupied = Array.from({length: 17 * 17}, (_, index) => Number(index % 17 === 16));
  const result = await runWindows(17, 8, occupied);
  // 16 of 256 boxes contain two occupied cells. At the top left no box sees the right edge.
  expect(result['lacunarity'][144]).toBe(16);
  expect(result['boxCount'][144]).toBe(256);
  expect(result['boxValidity'][0]).toBe(0);
  expect(result['sampleCount'][0]).toBe(81);
  expect(result['sampleCount'][144]).toBe(289);
});

it('keeps class zero, masks gaps, and separates net quantity error from swapped labels', async () => {
  const result = await runWindows(3, 1, [1, 0, 99, 1, 0, 0xffffffff, 1, 1, 1], {
    validity: [2, 1, 1, 1, 1, 1, 0, 0, 0],
    comparison: [0, 1, 0, 1, 0, 0, 0, 0, 0],
    comparisonValidity: [1, 1, 1, 1, 1, 1, 1, 1, 1]
  });
  expect(result['shannon'][4]).toBeCloseTo(Math.log(2), 6);
  expect(result['simpson'][4]).toBe(0.5);
  expect(result['richness'][4]).toBe(2);
  expect(result['boxCount'][4]).toBe(1);
  expect(result['meanMass'][4]).toBe(2);
  expect(result['sampleCount'][4]).toBe(4);
  expect(result['quantity'][4]).toBe(0);
  expect(result['allocation'][4]).toBe(0.5);
  expect(result['classValidity']).toEqual([1, 1, 0, 1, 1, 0, 0, 0, 0]);
  expect(result['shannon'][2]).toBeNaN();
  const shifted = await runWindows(2, 1, [1, 1, 0, 1], {
    comparison: [0, 0, 1, 0],
    comparisonValidity: [1, 1, 1, 0]
  });
  expect(shifted['quantity'][0]).toBeCloseTo(1 / 3, 6);
  expect(shifted['allocation'][0]).toBeCloseTo(2 / 3, 6);
  expect(shifted['sampleCount']).toEqual([3, 3, 3, 0]);
  expect(shifted['quantity'][3]).toBeNaN();
});

it('invalidates windows touching unmasked codes outside the supported domain', async () => {
  const result = await runWindows(4, 1, [15, 1, 1, 16]);
  expect(result['classValidity']).toEqual([1, 1, 0, 0]);
  expect(result['richness']).toEqual([2, 2, 0, 0]);
  expect(result['forestValidity']).toEqual([0, 0, 0, 0]);
  expect(result['pairValidity']).toEqual([0, 0, 0, 0]);
  expect(result['quantity'][0]).toBeNaN();
  expect(result['boxValidity']).toEqual([0, 0, 0, 0]);
});

it('matches an explicit box and pair enumeration on a masked tile and on its halo-cropped core', async () => {
  const width = 23;
  const height = 19;
  const radius = 3;
  const labels = Array.from({length: width * height}, (_, index) =>
    Number((index * 17 + Math.floor(index / width) ** 2) % 11 < 6)
  );
  const validity = labels.map((_, index) => Number(index % 13 !== 2));
  const full = await runWindows(width, radius, labels, {validity});
  // Column 0 in the retained core has the true left edge. The right edge is artificial.
  const coreWidth = 9;
  const tileWidth = coreWidth + radius;
  const crop = (values: number[]) => values.filter((_, index) => index % width < tileWidth);
  const tile = await runWindows(tileWidth, radius, crop(labels), {validity: crop(validity)});
  for (const key of Object.keys(full)) {
    const core = tile[key].filter((_, index) => index % tileWidth < coreWidth);
    expect(core, key).toEqual(full[key].filter((_, index) => index % width < coreWidth));
  }

  for (let center = 0; center < labels.length; center++) {
    if (!validity[center]) continue;
    const column = center % width;
    const row = Math.floor(center / width);
    const lastColumn = Math.min(width - 1, column + radius);
    const lastRow = Math.min(height - 1, row + radius);
    let touching = 0;
    let connected = 0;
    const masses: number[] = [];
    for (let neighborRow = Math.max(0, row - radius); neighborRow <= lastRow; neighborRow++) {
      for (
        let neighborColumn = Math.max(0, column - radius);
        neighborColumn <= lastColumn;
        neighborColumn++
      ) {
        const cell = neighborRow * width + neighborColumn;
        if (!validity[cell]) continue;
        for (const neighbor of [
          neighborColumn < lastColumn ? cell + 1 : -1,
          neighborRow < lastRow ? cell + width : -1
        ]) {
          if (neighbor < 0 || !validity[neighbor]) continue;
          const pair = labels[cell] + labels[neighbor];
          if (pair > 0) touching++;
          if (pair === 2) connected++;
        }
        if (neighborColumn < lastColumn && neighborRow < lastRow) {
          const box = [cell, cell + 1, cell + width, cell + width + 1];
          if (box.every(index => validity[index]))
            masses.push(box.reduce((sum, index) => sum + labels[index], 0));
        }
      }
    }
    if (labels[center] && touching) {
      expect(full['connectivity'][center]).toBeCloseTo(connected / touching, 6);
    }
    const mean = masses.reduce((sum, mass) => sum + mass, 0) / masses.length;
    if (mean > 0) {
      const variance = masses.reduce((sum, mass) => sum + (mass - mean) ** 2, 0) / masses.length;
      expect(full['boxCount'][center]).toBe(masses.length);
      expect(full['lacunarity'][center]).toBeCloseTo(1 + variance / mean ** 2, 5);
    } else {
      expect(full['boxValidity'][center]).toBe(0);
    }
  }
});
