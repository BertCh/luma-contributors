// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {LASWriter} from '@loaders.gl/pointclouds/las/bundled';
import {expect, it} from 'vitest';
import {
  prepareLidarJourneyInput,
  loadLidarJourneyLAS,
  type LidarJourneyColumns,
  type LidarJourneyOptions
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/lidar-journey/lidar-journey-input';
import {
  loadTinyLidarJourneyTile,
  makeTinyLidarJourneyTile
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/lidar-journey/lidar-journey-tile';
import lidarJourney from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/lidar-journey/lidar-journey.scene';
import {getTinyLidarJourneyReference} from './lidar-journey-reference';

it('explicitly exposes the view selector on each story step and downloads on the roof step', () => {
  expect(Object.fromEntries(lidarJourney.story.map(step => [step.id, step.controls]))).toEqual({
    returns: ['view'],
    ground: ['view'],
    canopy: ['view'],
    crowns: ['view'],
    roofs: ['view', 'downloadArrow', 'downloadParquet']
  });
});

it('decodes the original LAS from scaled absolute XYZ and keeps IDs and returns through filtering', async () => {
  const input = await loadTinyLidarJourneyTile();
  expect(input.sourcePointCount).toBe(133);
  expect(input.sourceRows).toHaveLength(132);
  expect(input.lasFrame.origin).toEqual([800_000, 4_500_000, 100]);
  expect(Array.from(input.positions.slice(0, 3))).toEqual([0.5, 0.5, 0]);
  expect(Array.from(input.sourceRows.slice(108, 116))).toEqual([
    108, 109, 110, 112, 113, 114, 115, 116
  ]);
  expect(Array.from(input.returnNumber!.slice(108, 114))).toEqual([2, 1, 3, 1, 2, 1]);
  expect(Array.from(input.positions.slice(113 * 3, 114 * 3))).toEqual([2.25, 2.25, 6]);
  expect(input.classifications[113]).toBe(6);
});

it('checks the hand-derived roof and tree predictions on the decoded positions', async () => {
  const input = await loadTinyLidarJourneyTile();
  const {tree, roofs} = getTinyLidarJourneyReference();
  const indexFor = (sourceRow: number) => input.sourceRows.indexOf(sourceRow);
  const treeHeights = [
    0,
    ...tree.pointSourceRows.map(sourceRow => input.positions[indexFor(sourceRow) * 3 + 2])
  ];
  expect(treeHeights).toEqual([0, 2, 4, 8]);
  expect(treeHeights.filter(height => height > 2).length / treeHeights.length).toBe(
    tree.canopyCover
  );
  expect((treeHeights[1] + treeHeights[2]) / 2).toBe(tree.heightPercentile[0]);
  expect(treeHeights[2] + 0.85 * (treeHeights[3] - treeHeights[2])).toBeCloseTo(
    tree.heightPercentile[1],
    12
  );
  for (const {sourceRows, coefficients, ring, areaSquareMetres} of roofs) {
    const [eastNormal, northNormal, upNormal, offset] = coefficients;
    for (const sourceRow of sourceRows) {
      const position = indexFor(sourceRow) * 3;
      const [east, north, elevation] = input.positions.subarray(position, position + 3);
      expect(eastNormal * east + northNormal * north + upNormal * elevation + offset).toBeCloseTo(
        0,
        12
      );
    }
    expect((ring[1][0] - ring[0][0]) * (ring[2][1] - ring[1][1])).toBe(areaSquareMetres);
    expect(ring.at(-1)).toEqual(ring[0]);
  }
  const [east, , elevation] = input.positions.subarray(indexFor(123) * 3, indexFor(123) * 3 + 3);
  expect(Math.abs((-east + 2 * elevation - 39 / 4) / Math.sqrt(5))).toBeGreaterThan(5);
});

const COLUMNS = {positions: Float32Array.of(0.5, 0.5, 0), classifications: Uint32Array.of(2)};
const OPTIONS = {
  sourceId: 'test',
  grid: {origin: [0, 0], cellSize: 1, width: 4, height: 4},
  roofWindows: []
} satisfies LidarJourneyOptions;
const WINDOW = {id: 'roof', bounds: [0, 0, 2, 2], classification: 6} as const;

it.each<[Partial<LidarJourneyColumns>, Partial<LidarJourneyOptions>, RegExp]>([
  [{}, {sourceId: ''}, /^lidar-journey sourceId must be a nonempty string/],
  [
    {positions: Float32Array.of(0, 0)},
    {},
    /^lidar-journey positions XYZ row count must be an integer in \[1, 131072\]/
  ],
  [{classifications: new Uint32Array(0)}, {}, /^lidar-journey classifications length must equal/],
  [{sourceRows: new Uint32Array(2)}, {}, /^lidar-journey sourceRows length must equal/],
  [{returnNumber: new Uint32Array(2)}, {}, /^lidar-journey returnNumber length must equal/],
  [
    {sourceRows: Uint32Array.of(0xffffffff)},
    {},
    /^lidar-journey sourceRows must be unique and below/
  ],
  [{classifications: Uint32Array.of(7)}, {}, /^lidar-journey positions must contain at least one/],
  [{}, {grid: {...OPTIONS.grid, width: 0}}, /^lidar-journey grid.width must be an integer/],
  [{}, {grid: {...OPTIONS.grid, height: 0}}, /^lidar-journey grid.height must be an integer/],
  [
    {},
    {grid: {...OPTIONS.grid, width: 129, height: 128}},
    /^lidar-journey grid cell count must be an integer in \[1, 16384\]/
  ],
  [
    {},
    {grid: {...OPTIONS.grid, cellSize: 9}},
    /^lidar-journey grid.cellSize must be a finite number/
  ],
  [
    {},
    {grid: {...OPTIONS.grid, cellSize: 0.3}},
    /^lidar-journey grid.cellSize must be exactly representable/
  ],
  [{}, {grid: {...OPTIONS.grid, origin: [1e10, 0]}}, /^lidar-journey grid extent must be positive/],
  [
    {},
    {grid: {...OPTIONS.grid, origin: [2 ** 24, 0]}},
    /^lidar-journey grid.width cell centres must lie inside/
  ],
  [
    {},
    {roofWindows: Array.from({length: 5}, () => WINDOW)},
    /^lidar-journey roofWindows.length must be an integer in \[0, 4\]/
  ],
  [
    {},
    {roofWindows: [WINDOW, WINDOW]},
    /^lidar-journey roofWindows\[1\].id must be a unique nonempty string/
  ],
  [
    {},
    {roofWindows: [{...WINDOW, classification: 5 as 6}]},
    /^lidar-journey roofWindows\[0\].classification must be 1 or 6/
  ],
  [
    {},
    {roofWindows: [{...WINDOW, bounds: [-1, 0, 2, 2]}]},
    /^lidar-journey roofWindows\[0\].bounds must have positive area inside grid/
  ],
  [
    {},
    {roofWindows: [WINDOW, {...WINDOW, id: 'overlap'}]},
    /^lidar-journey roofWindows\[1\].bounds must have disjoint interiors/
  ]
])('refuses malformed inputs with the LiDAR journey prop and limit (%#)', (columns, options, message) => {
  expect(() =>
    prepareLidarJourneyInput({...COLUMNS, ...columns}, {...OPTIONS, ...options})
  ).toThrow(message);
});

it('refuses an oversized LAS declaration before decoding its deliberately short point payload', async () => {
  const bytes = makeTinyLidarJourneyTile();
  // LAS 1.2 public header, legacy point count. The original payload still has only 133 rows.
  new DataView(bytes).setUint32(107, 131_073, true);
  await expect(
    loadLidarJourneyLAS(bytes, {
      ...OPTIONS,
      las: {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          units: 'meters',
          axisMetersPerUnit: [1, 1, 1]
        }
      }
    })
  ).rejects.toThrow(/^lidar-journey LAS header point count must be an integer in \[1, 131072\]/);
});

it('retains one local frame and source row sequence across LAS decode batches', async () => {
  const pointCount = 8193;
  const positions = new Float64Array(pointCount * 3);
  for (let row = 0; row < pointCount; row++) {
    positions.set([800_000, 4_500_000, 100], row * 3);
  }
  positions.set([800_002, 4_500_000, 104], (pointCount - 1) * 3);
  const bytes = LASWriter.encodeSync(
    {
      schema: {fields: [], metadata: {}},
      topology: 'point-list',
      mode: 0,
      attributes: {
        POSITION: {value: positions, size: 3},
        classification: {value: new Uint8Array(pointCount).fill(2), size: 1}
      }
    },
    {
      las: {
        version: '1.2',
        pointDataRecordFormat: 0,
        offset: [800_000, 4_500_000, 100],
        scale: [1 / 128, 1 / 128, 1 / 128]
      }
    }
  );
  const input = await loadLidarJourneyLAS(bytes, {
    ...OPTIONS,
    grid: {...OPTIONS.grid, origin: [-2, -2]},
    las: {
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        units: 'meters',
        axisMetersPerUnit: [1, 1, 1]
      }
    }
  });
  expect(input.sourcePointCount).toBe(pointCount);
  expect(input.lasFrame.origin).toEqual([800_001, 4_500_000, 102]);
  expect(Array.from(input.positions.slice(0, 3))).toEqual([-1, 0, -2]);
  expect(Array.from(input.positions.slice(-3))).toEqual([1, 0, 2]);
  expect(Array.from(input.sourceRows.slice(-2))).toEqual([8191, 8192]);
});

it('assigns the exact west side of a rounded float32 subtraction to its original cell', () => {
  const westOfFace = -(2 ** -24);
  expect(Math.fround(westOfFace + 96)).toBe(96);
  const input = prepareLidarJourneyInput(
    {positions: Float32Array.of(westOfFace, 1, 3, 0, 1, 5), classifications: Uint32Array.of(5, 5)},
    {
      ...OPTIONS,
      grid: {origin: [-96, -6], width: 52, height: 7, cellSize: 2}
    }
  );
  expect(Array.from(input.cellRows)).toEqual([203, 204]);
  expect(Array.from(input.rasterPositions)).toEqual([-1, 1, 3, 1, 1, 5]);
  expect(input.positions[0]).toBe(westOfFace);
});

it('uses half-open plot bounds and snapshots row identity and grid configuration', () => {
  const columns = {
    positions: Float32Array.of(0, 0, 0, 4, 2, 0, 2, 4, 0),
    classifications: Uint32Array.of(2, 2, 2),
    sourceRows: Uint32Array.of(19, 27, 53)
  };
  const options = {...OPTIONS, grid: {...OPTIONS.grid, origin: [0, 0] as [number, number]}};
  const input = prepareLidarJourneyInput(columns, options);
  columns.sourceRows[0] = 42;
  options.grid.origin[0] = 10;
  expect(Array.from(input.sourceRows)).toEqual([19]);
  expect(input.grid.origin).toEqual([0, 0]);
});
