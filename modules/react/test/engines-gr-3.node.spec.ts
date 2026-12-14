// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeIsolinesOnCPU,
  getGPUIsolinesParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {expect, it} from 'vitest';
import drainageNetwork from '../src/workspace/processing/gpu/drainage-network';
import {
  packContourSegments,
  publishContours
} from '../src/workspace/processing/gpu/gr-3-contour-output';
import {
  assembleReachIds,
  decodeReachRows,
  planFlowStorage
} from '../src/workspace/processing/gpu/gr-3-flow';
import {
  createRasterOutputCheck,
  getRasterLayout,
  packRasterBand
} from '../src/workspace/processing/gpu/gr-3-raster';
import rasterContours, {
  packContourLevels,
  planContourStorage
} from '../src/workspace/processing/gpu/raster-contours';
import streamReaches from '../src/workspace/processing/gpu/stream-reaches';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import type {ToolRun} from '../src/workspace/processing/types';
import {vectorTools} from '../src/workspace/processing/vector';
import {createLayer} from '../src/workspace/session';

function makeInput() {
  const layer = createLayer(
    {
      name: 'Selected cells',
      features: [0.1, null, 8, 9].map((elevation, cell) => ({
        type: 'Feature',
        geometry: gridPolygon([0, 0, 2, 2], 2, 2, cell),
        properties: {elevation}
      })),
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({width: 2, height: 2, firstCenter: [0.5, 1.5], spacing: [1, 1]})
        }
      ]
    },
    'selected-cells'
  );
  return {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [0, 1, 2],
    values: {field: 'elevation'},
    signal: new AbortController().signal
  } satisfies ToolRun;
}

const LIMITS = {maxBufferSize: 128 * 1024 * 1024, maxStorageBufferBindingSize: 128 * 1024 * 1024};

it('packs missing and off-selection cells as NaN without shifting the grid', () => {
  const input = makeInput();
  const grid = getRasterLayout(input, 'GR-3 test');
  const band = packRasterBand(input, grid);
  expect([...band.values]).toEqual([Math.fround(0.1), NaN, 8, NaN]);
  expect(band.minimum).toBe(Math.fround(0.1));
  expect(band.maximum).toBe(8);
  expect([...packContourLevels({mode: 'single', level: 0.1}, band.minimum, band.maximum)]).toEqual([
    Math.fround(0.1)
  ]);
  expect([...packContourLevels({mode: 'auto', count: 2}, 0, 6)]).toEqual([2, 4]);
  expect(() => packContourLevels({mode: 'auto', count: 2}, 1, Math.fround(1 + 2 ** -23))).toThrow(
    /coincide.*float32/
  );
  expect(() => packContourLevels({mode: 'single', level: 0}, -3e38, 3e38)).toThrow(
    /range.*float32/
  );
  expect(() => getRasterLayout({...input, rows: []}, 'GR-3 test')).toThrow(/selected row count/);
  expect(() => getRasterLayout({...input, rows: Array(65_537).fill(0)}, 'GR-3 test')).toThrow(
    /selected row count.*65536/
  );
});

it('checks reach and contour binding limits and the working byte budget before allocation', () => {
  expect(planFlowStorage(4, LIMITS, 'Drainage')).toEqual({reachCapacity: 4, vertexCapacity: 8});
  expect(planContourStorage(2, 2, 2, LIMITS)).toBe(4);
  expect(planContourStorage(256, 256, 32, LIMITS)).toBe(250_000);
  expect(() => planFlowStorage(100, {...LIMITS, maxBufferSize: 2399}, 'Drainage')).toThrow(
    /storage binding byte count.*2399/
  );
  expect(() => planFlowStorage(100_000, LIMITS, 'Drainage')).toThrow(/working byte count/);
  expect(() => planContourStorage(2, 2, 2, {...LIMITS, maxStorageBufferBindingSize: 63})).toThrow(
    /storage binding byte count.*63/
  );
  expect(() => planContourStorage(2, 2, 1, {...LIMITS, maxBufferSize: 40})).toThrow(
    /storage binding byte count.*40/
  );
  expect(() => planContourStorage(65_536, 65_536, 32, LIMITS)).toThrow(/maximum required segments/);
});

it('maps packed reach vertices back to cells and gives a terminal confluence its own reach ID', () => {
  const grid = getRasterLayout(makeInput(), 'GR-3 test');
  const network = {
    sources: Uint32Array.of(0, 1),
    targets: Uint32Array.of(3, 3),
    offsets: Uint32Array.of(0, 2, 4),
    positions: Float32Array.of(0.5, -0.5, 1.5, -1.5, 1.5, -0.5, 1.5, -1.5),
    lengths: Float32Array.of(157_000, 111_000)
  };
  const reaches = decodeReachRows(grid, network);
  expect(reaches.map(reach => reach.cells)).toEqual([
    [0, 3],
    [1, 3]
  ]);
  expect([
    ...assembleReachIds(Uint32Array.of(1, 1, 0, 1), Uint32Array.of(2, 4, 0, 0), reaches)
  ]).toEqual([1, 2, NaN, 4]);
  expect([
    ...assembleReachIds(Uint32Array.of(1, 0, 0, 1), Uint32Array.of(2, 0, 0, 0), [reaches[0]])
  ]).toEqual([1, NaN, NaN, 1]);
  expect(() => decodeReachRows(grid, {...network, offsets: Uint32Array.of(0, 2, 5)})).toThrow(
    /vertex offsets/
  );
});

function packContourFixture(
  width: number,
  elevations: Float32Array,
  levels: Float32Array,
  checkOutput?: (rows: number) => void
) {
  const layout = {...getRasterLayout(makeInput(), 'GR-3 test'), width, height: 2};
  const grid = {
    width,
    height: 2,
    affine: [1, 0, 0, 0, -1, 0],
    pixelInterpretation: 'point'
  } as const;
  const parameters = getGPUIsolinesParameterValues({levelCount: levels.length}, grid);
  const raw = computeIsolinesOnCPU(
    {values: elevations, levels, parameters},
    {grid, segmentCapacity: 2 * (width - 1) * levels.length}
  );
  const [count] = raw.count;
  return {
    raw,
    packed: packContourSegments(
      layout,
      elevations,
      levels,
      {
        segments: raw.segments.subarray(0, 4 * count),
        segmentEdges: raw.segmentEdges.subarray(0, 2 * count),
        levelRows: raw.segmentLevels.subarray(0, count)
      },
      checkOutput
    )
  };
}

it('charges the workflow budget per emitted contour level rather than per segment', () => {
  const elevations = Float32Array.of(0, 5, 0, 0, 5, 0);
  const check = createRasterOutputCheck({...makeInput(), outputLimits: {rows: 1}}, 4);
  expect(
    packContourFixture(3, elevations, Float32Array.of(4), check).packed.groups[0]
  ).toHaveLength(2);
  expect(() => packContourFixture(3, elevations, Float32Array.of(4, 5), check)).toThrow(
    /1-row output budget/
  );
  const checkCells = createRasterOutputCheck({...makeInput(), outputLimits: {cells: 8}}, 4);
  expect(() => packContourFixture(3, elevations, Float32Array.of(4), checkCells)).toThrow(
    /8-cell output budget/
  );
});

it('removes a true shared level edge and exact zero-length corners', () => {
  const levels = Float32Array.of(4, 5);
  const {raw, packed} = packContourFixture(3, Float32Array.of(0, 5, 0, 0, 5, 0), levels);
  expect(raw.count[0]).toBe(4);
  expect([...packed.groupIds].sort()).toEqual([0, 0, 1]);
  expect([...packed.lineOffsets]).toEqual([0, 2, 4, 6]);
  const {features} = publishContours(levels, packed.groups, Float32Array.of(200, 100));
  expect(
    features.map(feature => [
      feature.properties.Level,
      feature.properties.Segments,
      feature.properties['Length (m)']
    ])
  ).toEqual([
    [4, 2, 200],
    [5, 1, 100]
  ]);
  expect(
    packContourFixture(2, Float32Array.of(1, 0, 0, 0), Float32Array.of(1)).packed.groupIds
  ).toHaveLength(0);
});

it('keeps a published float32 contour at its decimal Level and Length thresholds', async () => {
  const {features, summary} = publishContours(
    Float32Array.of(0.7),
    [
      [
        [
          [0, 0],
          [0, 0.0000063]
        ]
      ]
    ],
    Float32Array.of(0.7)
  );
  expect(summary).toEqual([{label: 'float32Fields', value: '["Level","Length (m)"]'}]);
  const layer = createLayer({name: 'Published contour', features, summary}, 'contour');
  const filter = vectorTools.find(tool => tool.id === 'filter');
  if (!filter) throw new Error('Expected the CPU attribute filter.');
  for (const field of ['Level', 'Length (m)']) {
    expect(Number(layer.features[0].properties[field])).toBeLessThan(0.7);
    const retained = await filter.run({
      layer,
      layers: [layer],
      rows: [0],
      kind: layer.kind,
      values: {field, operator: 'atLeast', value: '0.7'},
      signal: new AbortController().signal
    });
    expect(retained.features).toEqual(layer.features);
  }
});

it.each([
  {width: 128, column: 90, summit: 200.001, level: 200},
  {width: 12, column: 9, summit: 0.10000001, level: 0.1}
])('restores two crossings that snapped to the same float32 column on a $width-cell ridge', ({
  width,
  column,
  summit,
  level
}) => {
  const elevations = new Float32Array(width * 2).fill(-200);
  elevations[column] = elevations[width + column] = summit;
  const {raw, packed} = packContourFixture(width, elevations, Float32Array.of(level));
  expect(raw.count[0]).toBe(2);
  expect([raw.segments[0], raw.segments[2], raw.segments[4], raw.segments[6]]).toEqual([
    column,
    column,
    column,
    column
  ]);
  expect(packed.groups[0]).toHaveLength(2);
  const longitudes = packed.groups[0]
    .map(path => path[0][0])
    .sort((first, second) => first - second);
  expect(longitudes[0]).toBeLessThan(column + 0.5);
  expect(longitudes[1]).toBeGreaterThan(column + 0.5);
});

it('rejects a near-level peak whose tiny segments cannot be measured at float32 latitude precision', () => {
  const width = 128;
  const elevations = new Float32Array(width * 2).fill(-200);
  elevations[90] = 0.10000001;
  expect(() => packContourFixture(width, elevations, Float32Array.of(0.1))).toThrow(
    /WebGPU precision.*Choose the CPU engine/
  );
});

it('requires a borrowed device and honors cancellation before processing', async () => {
  const input = makeInput();
  for (const engine of [drainageNetwork, streamReaches, rasterContours]) {
    await expect(engine.run(input)).rejects.toThrow(/live shared WebGPU device/);
    const controller = new AbortController();
    controller.abort(new Error('Raster run cancelled'));
    await expect(engine.run({...input, signal: controller.signal})).rejects.toThrow(
      'Raster run cancelled'
    );
  }
});
