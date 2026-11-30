// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../utils/require-test-device';
import fixtureJson from './fixtures/cell-cover-thin.json';
import {
  coverQuadbinOnCPU,
  createStarPolygon,
  flattenCoverFeatures,
  roundFeatures,
  type CoverFeature
} from './cell-cover-oracle';
import {
  createBox,
  createScanlineComparisonScenes,
  createStrip,
  expectSameRun,
  runCover,
  type Run,
  type Vertex
} from './gpu-cell-cover-scanline-fixtures';

// Oracles
// - H3: fixtures/cell-cover-thin.json, written by test/oracles/cells-cover-thin.py with h3-py
//   `h3shape_to_cells` (cell center inside the polygon). Thin strips, a buffered random-walk river,
//   a comb, polygons with holes and an island, multipolygons with far-apart parts and a strip at
//   the latitude limit, at resolutions 5, 7 and 9. Cells whose center lies within the fixture's
//   `centerMargin` of the boundary are listed as ambiguous and may differ (float32 centers).
// - Quadbin: `coverQuadbinOnCPU` (the bit-exact CPU mirror of the kernel) for every containment.
// - 'scanline' and 'auto' must equal 'bounds' exactly (cells, order, feature rows, core flags),
//   because the scanline stage only prunes candidates (see cell-cover-scanline.ts).

// ---------------------------------------------------------------------------------------------
// Quadbin: scanline equals bounds equals the CPU oracle.
// ---------------------------------------------------------------------------------------------

function createComb(
  origin: Vertex,
  teeth: number,
  pitch: number,
  toothWidth: number,
  height: number
) {
  const bar = height / 8;
  const ring: number[][] = [
    [origin[0], origin[1]],
    [origin[0] + (teeth - 1) * pitch + toothWidth, origin[1]],
    [origin[0] + (teeth - 1) * pitch + toothWidth, origin[1] + bar]
  ];
  for (let tooth = teeth - 1; tooth >= 0; tooth--) {
    const left = origin[0] + tooth * pitch;
    ring.push(
      [left + toothWidth, origin[1] + bar],
      [left + toothWidth, origin[1] + height],
      [left, origin[1] + height],
      [left, origin[1] + bar]
    );
  }
  ring.push([origin[0], origin[1] + bar]);
  return ring;
}

function createSparseScene(): CoverFeature[] {
  return roundFeatures([
    // Thin diagonal strip (1e-3 degrees wide, 6 degrees long).
    [[createStrip([0.3, 0.2], [6.1, 5.9], 1e-3)]],
    // Wider strip.
    [[createStrip([20.2, 40.1], [26.4, 44.7], 0.05)]],
    // Comb.
    [[createComb([30, 10], 12, 0.5, 0.04, 3)]],
    // Rectangle with two holes.
    [
      [
        createBox([-30, 10, -27, 13]),
        createBox([-29.6, 10.4, -28.8, 11.2]).reverse(),
        createBox([-28.2, 11.8, -27.4, 12.6]).reverse()
      ]
    ],
    // Multipolygon with far-apart parts.
    [
      [createBox([-60, -30, -59.8, -29.8])],
      [createBox([-45, -20, -44.6, -19.7])],
      [createStrip([-52, -28], [-50.5, -26.5], 0.02)]
    ],
    // Tiny polygon inside one tile.
    [[createBox([5.0001, 5.0001, 5.0003, 5.0003])]],
    // Star (dense) for a mix of choices in one run.
    [[createStarPolygon(7, [-100.2, 40.4], 1.4, 17)]],
    // Empty feature.
    [],
    // Feature with a non-finite vertex: keeps the bounding box.
    [
      [
        [
          [8, 8],
          [8.5, NaN],
          [9, 8.4],
          [8.6, 8.9]
        ]
      ]
    ]
  ]);
}

it('GPUCellCover quadbin scanline equals bounds and the CPU oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const features = createSparseScene();
  const arrays = flattenCoverFeatures(features);
  for (const resolution of [9, 11, 13]) {
    for (const containment of ['center', 'full', 'intersects'] as const) {
      const label = `z${resolution} ${containment}`;
      const expected = coverQuadbinOnCPU(arrays, resolution, containment);
      const base = {
        family: 'quadbin',
        resolution,
        containment,
        candidateCapacity: 2_000_000,
        outputCapacity: Math.max(expected.cells.length + 64, 64)
      } as const;
      const bounds = await runCover(device, features, {...base, candidateEnumeration: 'bounds'});
      expect(bounds.candidateOverflow, `${label} bounds overflow`).toBe(0);
      expect(
        bounds.cells.map(cell => cell.toString(16)),
        `${label} bounds vs oracle`
      ).toEqual(expected.cells.map(cell => cell.toString(16)));
      for (const enumeration of ['scanline', 'auto'] as const) {
        for (const edgeSlabs of [false, true]) {
          const actual = await runCover(device, features, {
            ...base,
            candidateEnumeration: enumeration,
            edgeSlabs
          });
          expectSameRun(actual, bounds, `${label} ${enumeration} slabs ${edgeSlabs}`);
          expect(actual.candidateOverflow).toBe(0);
          // The scanline enumeration never visits more cells than the boxes.
          expect(actual.candidateCount).toBeLessThanOrEqual(bounds.candidateCount);
        }
      }
      const forced = await runCover(device, features, {
        ...base,
        candidateEnumeration: 'scanline'
      });
      if (resolution >= 11) {
        // Thin and sparse features: far fewer candidates than the sum of the boxes.
        expect(forced.candidateCount * 3).toBeLessThan(bounds.candidateCount);
      }
    }
  }
});

it('GPUCellCover scanline falls back per feature to the bounding box', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const features = createSparseScene();
  const arrays = flattenCoverFeatures(features);
  const expected = coverQuadbinOnCPU(arrays, 12, 'center');
  const base = {
    family: 'quadbin',
    resolution: 12,
    candidateCapacity: 2_000_000,
    outputCapacity: expected.cells.length + 64
  } as const;
  const bounds = await runCover(device, features, {...base, candidateEnumeration: 'bounds'});
  // A stage too small for any feature (rows plus slots) keeps every bounding box.
  const tiny = await runCover(device, features, {
    ...base,
    candidateEnumeration: 'scanline',
    scanlineSlotCapacity: 4
  });
  expectSameRun(tiny, bounds, 'tiny stage');
  expect(tiny.candidateCount).toBe(bounds.candidateCount);
  // A stage that holds only the first feature that fits: still identical output.
  const small = await runCover(device, features, {
    ...base,
    candidateEnumeration: 'scanline',
    scanlineSlotCapacity: 600
  });
  expectSameRun(small, bounds, 'small stage');
  expect(small.candidateCount).toBeLessThanOrEqual(bounds.candidateCount);
});

// ---------------------------------------------------------------------------------------------
// H3: scanline and auto equal bounds and h3-py.
// ---------------------------------------------------------------------------------------------

type ThinCase = {
  name: string;
  resolution: number;
  polygons: {shell: [number, number][]; holes: [number, number][][]}[];
  cells: string[];
  ambiguous: string[];
  boundsCandidates: number;
  pentagonCells: number;
};

const fixture = fixtureJson as unknown as {
  tolerances: {centerMargin: number};
  cases: ThinCase[];
};

/** Cases whose bounding-box enumeration fits `candidateCapacity` and one storage binding. */
const BOUNDS_FEASIBLE_LIMIT = 4_000_000;

function getFeature(testCase: ThinCase): CoverFeature {
  return testCase.polygons.map(polygon => [polygon.shell, ...polygon.holes]);
}

function expectMatchesH3(run: Run, testCase: ThinCase, label: string) {
  const expected = new Set(testCase.cells);
  const ambiguous = new Set(testCase.ambiguous);
  const actual = run.cells.map(cell => cell.toString(16));
  expect(new Set(actual).size, `${label} duplicate cells`).toBe(actual.length);
  const unexpected = actual.filter(cell => !expected.has(cell) && !ambiguous.has(cell));
  const missing = testCase.cells.filter(cell => !new Set(actual).has(cell) && !ambiguous.has(cell));
  expect(unexpected, `${label} cells h3 does not have`).toEqual([]);
  expect(missing, `${label} cells h3 has`).toEqual([]);
}

it('GPUCellCover h3 scanline equals bounds and h3-py on thin, sparse and large polygons', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const report: string[] = [];
  for (const testCase of fixture.cases) {
    const label = `${testCase.name} res ${testCase.resolution}`;
    const features = [getFeature(testCase)];
    const feasible = testCase.boundsCandidates <= BOUNDS_FEASIBLE_LIMIT;
    // Rows of the box must fit the default stage; the far-apart multipolygon needs the maximum.
    const candidateCapacity = feasible ? testCase.boundsCandidates + 16 : 1_000_000;
    const base = {
      family: 'h3',
      resolution: testCase.resolution,
      candidateCapacity,
      outputCapacity: testCase.cells.length + testCase.ambiguous.length + 256,
      scanlineSlotCapacity: Math.min(1 << 17, candidateCapacity)
    } as const;
    const scanline = await runCover(device, features, {...base, candidateEnumeration: 'scanline'});
    expect(scanline.candidateOverflow, `${label} scanline candidate overflow`).toBe(0);
    expect(scanline.overflow, `${label} scanline overflow`).toBe(0);
    expectMatchesH3(scanline, testCase, `${label} scanline`);
    const auto = await runCover(device, features, {...base, candidateEnumeration: 'auto'});
    expectSameRun(auto, scanline, `${label} auto`);
    if (feasible) {
      const bounds = await runCover(device, features, {...base, candidateEnumeration: 'bounds'});
      expect(bounds.candidateOverflow, `${label} bounds candidate overflow`).toBe(0);
      expectSameRun(scanline, bounds, `${label} scanline vs bounds`);
      expectMatchesH3(bounds, testCase, `${label} bounds`);
      expect(scanline.candidateCount).toBeLessThanOrEqual(bounds.candidateCount);
      report.push(
        `${label}: candidates ${scanline.candidateCount} of ${bounds.candidateCount}, ` +
          `${scanline.milliseconds.toFixed(1)} ms vs ${bounds.milliseconds.toFixed(1)} ms`
      );
    } else {
      // The bounding box cannot be enumerated: the scanline stage is the only way to cover it.
      const bounds = await runCover(device, features, {...base, candidateEnumeration: 'bounds'});
      expect(bounds.candidateOverflow, `${label} bounds overflow expected`).toBe(1);
      expect(scanline.candidateCount * 1000).toBeLessThan(testCase.boundsCandidates);
      report.push(
        `${label}: candidates ${scanline.candidateCount} of ${testCase.boundsCandidates} (bounds overflows)`
      );
    }
  }
  // eslint-disable-next-line no-console
  console.log(`H3 scanline enumeration:\n${report.join('\n')}`);
});

it('GPUCellCover h3 scanline keeps one cell per lattice point across features', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // One run holding every feasible resolution-7 case plus a feature with a non-finite vertex.
  const cases = fixture.cases.filter(
    testCase => testCase.resolution === 7 && testCase.boundsCandidates <= BOUNDS_FEASIBLE_LIMIT
  );
  const features: CoverFeature[] = [
    ...cases.map(getFeature),
    [
      [
        [
          [12.3, 41.2],
          [12.4, Number.NaN],
          [12.5, 41.3],
          [12.35, 41.4]
        ]
      ]
    ]
  ];
  const base = {
    family: 'h3',
    resolution: 7,
    candidateCapacity: 3_000_000,
    outputCapacity: 20_000
  } as const;
  const bounds = await runCover(device, features, {...base, candidateEnumeration: 'bounds'});
  const scanline = await runCover(device, features, {...base, candidateEnumeration: 'scanline'});
  const auto = await runCover(device, features, {...base, candidateEnumeration: 'auto'});
  expect(bounds.candidateOverflow).toBe(0);
  expectSameRun(scanline, bounds, 'mixed scanline');
  expectSameRun(auto, bounds, 'mixed auto');
});

it('GPUCellCover scanline fits polygons the bounding box cannot enumerate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testCase = fixture.cases.find(
    item => item.name === 'multipolygon far apart' && item.resolution === 9
  )!;
  const features = [getFeature(testCase)];
  const base = {
    family: 'h3',
    resolution: 9,
    candidateCapacity: 200_000,
    outputCapacity: 2048,
    scanlineSlotCapacity: 1 << 17
  } as const;
  expect(testCase.boundsCandidates).toBeGreaterThan(2 ** 24);
  const bounds = await runCover(device, features, {...base, candidateEnumeration: 'bounds'});
  expect(bounds.candidateOverflow).toBe(1);
  const scanline = await runCover(device, features, {...base, candidateEnumeration: 'scanline'});
  expect(scanline.candidateOverflow).toBe(0);
  expectMatchesH3(scanline, testCase, 'far apart');
  // A small stage cannot take the feature; it then overflows like the bounding box.
  const small = await runCover(device, features, {
    ...base,
    candidateEnumeration: 'scanline',
    scanlineSlotCapacity: 64
  });
  expect(small.candidateOverflow).toBe(1);
});

it('GPUCellCover scanline and auto agree on diagonal strips and scattered multipolygons', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const completedSceneLabels: string[] = [];
  for (const {
    label,
    features,
    options,
    expectedBoundsCandidateOverflow
  } of createScanlineComparisonScenes()) {
    const bounds = await runCover(device, features, {...options, candidateEnumeration: 'bounds'});
    const scanline = await runCover(device, features, {
      ...options,
      candidateEnumeration: 'scanline'
    });
    const auto = await runCover(device, features, {...options, candidateEnumeration: 'auto'});
    expect(bounds.candidateOverflow, `${label} bounds candidate overflow`).toBe(
      expectedBoundsCandidateOverflow
    );
    for (const [enumeration, result] of [
      ['scanline', scanline],
      ['auto', auto]
    ] as const) {
      expect(result.candidateOverflow, `${label} ${enumeration} candidate overflow`).toBe(0);
      expect(result.overflow, `${label} ${enumeration} output overflow`).toBe(0);
      expect(result.count, `${label} ${enumeration} written count`).toBeGreaterThan(0);
    }
    if (expectedBoundsCandidateOverflow === 0) {
      expectSameRun(scanline, bounds, `${label} scanline`);
      expectSameRun(auto, bounds, `${label} auto`);
    } else {
      expectSameRun(auto, scanline, `${label} auto`);
    }
    completedSceneLabels.push(label);
  }
  expect(completedSceneLabels).toEqual([
    'quadbin z14 strip 0.01 x 20',
    'h3 res 9 strip 0.01 x 1.5',
    'h3 res 9 strip 0.01 x 20',
    'quadbin z14 1000 parts in 5 x 5',
    'h3 res 9 1000 parts in 1.4 x 1.4'
  ]);
});
