// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '@luma-contributors/analysis/analysis-core';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {expect, expectTypeOf, test, vi} from 'vitest';
import {getDemoTheme} from '../../../../website/src/gpu/demos/kit';
import type {RunBuffer, RunBuilder} from '../../../../website/src/gpu/runs/define-run';
import {
  getChartBackingLayer,
  uploadChartBacking
} from '../../../../website/src/gpu/runs/entries/_shared/run-helpers/inset';
import {
  drawPanel,
  uploadPanel
} from '../../../../website/src/gpu/runs/entries/categories-cells-tests/_lib/grid-panel';
import {getColoredBarLayers} from '../../../../website/src/gpu/runs/entries/raster-embeddings-flow/_lib/insets';
import {addKernelPass as addRegressionPass} from '../../../../website/src/gpu/runs/entries/regression-weights/shared/kernel';
import {addKernelPass as addEventPass} from '../../../../website/src/gpu/runs/entries/space-time-events/_lib/kernel';
import {drawReferenceHistogram as drawEventHistogram} from '../../../../website/src/gpu/runs/entries/space-time-events/_lib/permutation-chart';
import {createInsetBacking} from '../../../../website/src/gpu/runs/entries/space-time-models/_lib/inset';
import {
  createReferenceHistogramText,
  drawReferenceHistogram as drawStatisticsHistogram
} from '../../../../website/src/gpu/runs/entries/spatial-statistics/shared/permutation-chart';
import {RecipeTestFixture} from '../../../analysis/test/gpu-spatial-analysis/recipes/recipe-harness';
import {
  CHART_RECTANGLE,
  EDGE_BINS,
  EDGE_GLYPHS,
  EDGE_SAMPLES,
  EDGE_SUMMARY,
  WORLD,
  wrapRunBuffer
} from './website-run-helpers-reference';

test('both chart paths put an exact edge in the upper bin and emit the same guides in order', () => {
  type EventHistogram = Parameters<typeof drawEventHistogram>[0]['histogram'];
  expectTypeOf<EventHistogram['format']>().toEqualTypeOf<'float32'>();
  const fixture = new RecipeTestFixture(createNullWebGPUDevice(), 'permutation-chart-fixture');
  try {
    const eventHistogram = wrapRunBuffer('event-bins', fixture.output('event-bins', 'float32', 4));
    const statisticsHistogram = wrapRunBuffer(
      'statistics-bins',
      fixture.output('statistics-bins', 'float32', 4)
    );
    const eventWrite = vi.spyOn(eventHistogram, 'write');
    const statisticsWrite = vi.spyOn(statisticsHistogram, 'write');
    const options = {
      observed: 5,
      sampleCount: EDGE_SAMPLES.length,
      rectangle: CHART_RECTANGLE,
      world: WORLD
    };
    const textOptions = {
      histogram: statisticsHistogram,
      rectangle: CHART_RECTANGLE,
      world: WORLD,
      statistic: 'count',
      decimals: 0
    };
    expect(createReferenceHistogramText(textOptions)).toEqual({});

    expect(
      drawEventHistogram({
        ...options,
        histogram: eventHistogram,
        samples: Float32Array.of(900, ...EDGE_SAMPLES, -900),
        start: 1
      })
    ).toEqual({glyphs: EDGE_GLYPHS, summary: EDGE_SUMMARY});
    expect(
      drawStatisticsHistogram({
        ...options,
        histogram: statisticsHistogram,
        samples: EDGE_SAMPLES,
        pseudoP: 0.75
      })
    ).toEqual({glyphs: EDGE_GLYPHS, summary: EDGE_SUMMARY});
    expect(eventWrite.mock.calls).toEqual([[EDGE_BINS]]);
    expect(statisticsWrite.mock.calls).toEqual([[EDGE_BINS]]);

    const text = createReferenceHistogramText(textOptions);
    expect(text.labels?.map(label => label.text)).toEqual([
      '0',
      '5',
      '10',
      'shuffled count',
      'observed 5 · p 0.750'
    ]);
    expect(text.labels?.slice(-2).map(label => label.at)).toEqual([
      [1, 1],
      [3, 1.06]
    ]);
    expect(createReferenceHistogramText({...textOptions, histogram: eventHistogram})).toEqual({});
    for (const invalid of [
      {samples: null, observed: 5},
      {samples: [NaN, Infinity], observed: 5},
      {samples: EDGE_SAMPLES, observed: NaN}
    ]) {
      expect(
        drawStatisticsHistogram({...options, histogram: statisticsHistogram, ...invalid})
      ).toEqual({
        glyphs: [],
        summary: null
      });
    }
    expect(statisticsWrite).toHaveBeenCalledTimes(1);
    expect(createReferenceHistogramText(textOptions)).toEqual(text);
  } finally {
    fixture.destroy();
  }
});

test('a constant reference uses the padded center bin, with both markers retained', () => {
  const fixture = new RecipeTestFixture(createNullWebGPUDevice(), 'constant-chart-fixture');
  try {
    const histogram = wrapRunBuffer('bins', fixture.output('bins', 'float32', 5));
    const write = vi.spyOn(histogram, 'write');
    const chart = drawEventHistogram({
      histogram,
      samples: Uint32Array.of(7, 7, 7),
      sampleCount: 3,
      observed: 7,
      rectangle: CHART_RECTANGLE,
      world: WORLD
    });
    expect(write.mock.calls).toEqual([[Float32Array.of(0, 0, 1, 0, 0)]]);
    expect(chart.summary).toEqual({mean: 7, greaterCount: 3, sampleCount: 3});
    expect(chart.glyphs.slice(1)).toEqual([
      {shape: 'line', from: [3, 0.5], to: [3, 1], dashed: true},
      {shape: 'line', from: [3, 0.5], to: [3, 1.06]}
    ]);

    const large = 2 ** 25;
    expect(
      drawEventHistogram({
        histogram,
        samples: Float32Array.of(large, large, large),
        sampleCount: 3,
        observed: large,
        rectangle: CHART_RECTANGLE,
        world: WORLD
      })
    ).toEqual({glyphs: [], summary: null});
    expect(write).toHaveBeenCalledTimes(1);

    const outside = drawEventHistogram({
      histogram,
      samples: Uint32Array.of(0, 0, 1),
      sampleCount: 3,
      observed: 4,
      rectangle: CHART_RECTANGLE,
      world: WORLD
    });
    // The observed value sets the upper extent, giving padded bounds [-0.2, 4.2].
    expect(write).toHaveBeenLastCalledWith(Float32Array.of(1, 0.5, 0, 0, 0));
    expect(outside.summary).toEqual({mean: 1 / 3, greaterCount: 0, sampleCount: 3});
  } finally {
    fixture.destroy();
  }
});

test('the inset keeps its upload layout and sits behind embedding bars in both themes', () => {
  const fixture = new RecipeTestFixture(createNullWebGPUDevice(), 'inset-fixture');
  try {
    const positions = wrapRunBuffer(
      'inset-positions',
      fixture.output('inset-positions', 'float32x2', 4)
    );
    const indices = wrapRunBuffer('inset-indices', fixture.output('inset-indices', 'uint32', 6));
    const owners = wrapRunBuffer('inset-owners', fixture.output('inset-owners', 'uint32', 2));
    const values = wrapRunBuffer('inset-values', fixture.output('inset-values', 'float32', 1));
    const upload = vi
      .fn()
      .mockReturnValueOnce(positions)
      .mockReturnValueOnce(indices)
      .mockReturnValueOnce(owners)
      .mockReturnValueOnce(values);
    const builder: RunBuilder = {
      device: fixture.device,
      graph: fixture.graph,
      upload,
      allocate: vi.fn(),
      own: vi.fn()
    };
    const backing = createInsetBacking(builder, 'inset', {x0: 1, y0: 0.5, x1: 5, y1: 1});
    expect(upload.mock.calls).toEqual([
      ['inset-positions', 'float32x2', Float32Array.of(1, 0.5, 5, 0.5, 5, 1, 1, 1)],
      ['inset-indices', 'uint32', Uint32Array.of(0, 1, 2, 0, 2, 3)],
      ['inset-owners', 'uint32', Uint32Array.of(0, 0)],
      ['inset-values', 'float32', Float32Array.of(1)]
    ]);
    const first = wrapRunBuffer('first', fixture.output('first', 'float32', 1));
    const second = wrapRunBuffer('second', fixture.output('second', 'float32', 1));
    for (const setting of ['light', 'dark'] as const) {
      const theme = getDemoTheme(setting);
      const layers = getColoredBarLayers(
        {backing, bars: [first, second], rectangle: CHART_RECTANGLE},
        theme
      );
      expect(layers).toMatchObject([
        {
          ...backing,
          layer: 'polygons',
          context: true,
          triangleCount: 2,
          color: [...theme.background.slice(0, 3), 0.88]
        },
        {layer: 'chart', values: first, rectangle: [0.125, 0.25, 0.375, 0.5]},
        {layer: 'chart', values: second, rectangle: [0.375, 0.25, 0.625, 0.5]}
      ]);
    }
  } finally {
    fixture.destroy();
  }
});

test('chart backing matches both category panel margins and omits inputs-only visibility', () => {
  const fixture = new RecipeTestFixture(createNullWebGPUDevice(), 'category-backing-fixture');
  try {
    const buffers = new Map<string, RunBuffer>([
      [
        'panel-positions',
        wrapRunBuffer('panel-positions', fixture.output('panel-positions', 'float32x2', 4))
      ],
      [
        'panel-indices',
        wrapRunBuffer('panel-indices', fixture.output('panel-indices', 'uint32', 6))
      ],
      ['panel-owners', wrapRunBuffer('panel-owners', fixture.output('panel-owners', 'uint32', 2))],
      ['panel-values', wrapRunBuffer('panel-values', fixture.output('panel-values', 'float32', 1))]
    ]);
    const upload = vi.fn();
    upload.mockImplementation((id: string) => buffers.get(id));
    const builder: RunBuilder = {
      device: fixture.device,
      graph: fixture.graph,
      upload,
      allocate: vi.fn(),
      own: vi.fn()
    };
    const fractions = [0.015, 0.01, 0.62, 0.75] as const;
    for (const {margin, rectangle} of [
      {margin: undefined, rectangle: {x0: -0.04, y0: -0.02, x1: 5.12, y1: 1.54}},
      {margin: 0.015, rectangle: {x0: 0, y0: -0.01, x1: 5.08, y1: 1.53}}
    ]) {
      const {x0, y0, x1, y1} = rectangle;
      const expectedUploads = [
        ['panel-positions', 'float32x2', Float32Array.of(x0, y0, x1, y0, x1, y1, x0, y1)],
        ['panel-indices', 'uint32', Uint32Array.of(0, 1, 2, 0, 2, 3)],
        ['panel-owners', 'uint32', Uint32Array.of(0, 0)],
        ['panel-values', 'float32', Float32Array.of(0)]
      ];
      upload.mockClear();
      const panel = uploadPanel(builder, fractions, WORLD, margin);
      expect(upload.mock.calls).toStrictEqual(expectedUploads);
      upload.mockClear();
      const backing = uploadChartBacking(builder, {id: 'panel', rectangle, value: 0});
      expect(upload.mock.calls).toStrictEqual(expectedUploads);

      for (const theme of ['light', 'dark'] as const) {
        const {background} = getDemoTheme(theme);
        const layer = getChartBackingLayer(backing, {background});
        expect(layer).toStrictEqual(drawPanel(panel, background));
        expect(layer).not.toHaveProperty('context');
      }
    }
  } finally {
    fixture.destroy();
  }
});

test('both kernel paths record logical counts and padded workloads', () => {
  const fixture = new RecipeTestFixture(createNullWebGPUDevice(), 'run-kernel-fixture');
  try {
    const {graph} = fixture;
    const add = vi.spyOn(graph, 'add');
    recordWGSLKernelNodes(graph);
    const packed = fixture.output('packed', 'float32x2', 258);
    const counts = wrapRunBuffer('counts', fixture.output('counts', 'uint32', 257));
    const positions = wrapRunBuffer('positions', {
      buffer: packed.buffer,
      view: graph.createDataView(packed.view.buffer, {
        format: 'float32x2',
        length: 257,
        byteOffset: 8
      })
    });
    const pass = {
      bindings: [
        {name: 'positions', buffer: positions, access: 'read'},
        {name: 'counts', buffer: counts, access: 'read_write'}
      ],
      body: 'counts[countsOffset + index] = u32(positions[positionsOffset + 2u * index]);'
    } as const;
    for (const [invocationCount, workgroupCount, maximumInvocationCount] of [
      [0, 1, 256],
      [1, 1, 256],
      [257, 2, 512]
    ]) {
      const eventId = `event-${invocationCount}`;
      const regressionId = `regression-${invocationCount}`;
      addEventPass({graph}, {...pass, id: eventId, invocationCount});
      addRegressionPass({graph}, {...pass, id: regressionId, invocationCount});
      for (const id of [eventId, regressionId]) {
        expect(add).toHaveBeenCalledWith(
          expect.objectContaining({
            id,
            workload: expect.objectContaining({
              maximumWorkgroupCount: workgroupCount,
              maximumInvocationCount
            })
          })
        );
        const kernel = getWGSLKernelNodeRecord(graph, id);
        expect(kernel).toMatchObject({
          workgroupSize: [256, 1, 1],
          workgroups: [workgroupCount, 1, 1],
          invocationCount,
          constants: {INVOCATION_COUNT: invocationCount}
        });
        expect(kernel?.source).toContain('const positionsOffset: u32 = 2u;');
        expect(kernel?.source).toContain('@binding(0) var<storage, read> positions: array<f32>;');
        expect(kernel?.source).toContain('var<storage, read_write> counts: array<u32>;');
        expect(kernel?.source).toContain('if (index >= INVOCATION_COUNT)');
      }
    }
    for (const invocationCount of [-1, 1.5, 2 ** 32]) {
      expect(() => addEventPass({graph}, {...pass, id: 'invalid-pass', invocationCount})).toThrow(
        'invalid-pass invocationCount must be an integer in [0, 4294967295]'
      );
    }
  } finally {
    fixture.destroy();
  }
});
