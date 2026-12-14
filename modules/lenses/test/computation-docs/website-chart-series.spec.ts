// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {createGpuDevice} from '../../../../website/src/gpu/device';
import {DEMOS} from '../../../../website/src/gpu/demos';
import runQuantiles from '../../../../website/src/gpu/runs/entries/dataframe-pointcloud-records/column-quantiles';
import type {RunBuffer} from '../../../../website/src/gpu/runs/define-run';
import {
  readLayerSeries,
  readSceneValues,
  readSegmentLengths
} from '../../../../website/src/gpu/runs/chart-series';
import {createStorageBuffer} from '../../../../website/src/gpu/demos/kit';

// Keep the terrain demo offline. All demo graphs still run on WebGPU.
vi.mock('../../../../website/src/gpu/data/elevation', () => ({
  sampleElevation: async (columns: number, rows: number) => ({
    elevation: Float32Array.from(
      {length: columns * rows},
      (_, index) => Math.floor(index / columns) + (index % columns) / 10
    ),
    cellSize: 1
  })
}));

test('chart snapshots read bounded real GPU layers, respect counts and retain DBSCAN noise', async () => {
  const canvas = document.createElement('canvas');
  canvas.width = 384;
  canvas.height = 216;
  const device = await createGpuDevice(canvas);
  if (!device) throw new Error('Chart snapshot test requires a device');
  const context = {
    canvas,
    device,
    width: 384,
    height: 216,
    theme: 'light',
    reducedMotion: true,
    seed: 1,
    parameters: {}
  } as const;
  try {
    const values = createStorageBuffer(device, new Float32Array(5000).fill(23));
    const lines = createStorageBuffer(device, Float32Array.of(0, 0, 3, 4, 0, 0, 12, 5));
    const count = createStorageBuffer(device, Uint32Array.of(1));
    try {
      const snapshot = await readSceneValues({
        label: 'Test',
        buffer: values,
        format: 'float32',
        count: 5000
      });
      expect(snapshot.values.length).toBe(4096);
      const positions = {
        id: 'positions',
        buffer: lines,
        length: 2,
        format: 'float32x2'
      } as RunBuffer;
      const layers = Array.from({length: 6}, (_, index) => ({
        layer: 'dots' as const,
        positions,
        values: {id: 'field-' + index, format: 'float32', buffer: values, length: 2} as RunBuffer
      }));
      const series = await readLayerSeries(
        [...layers, {layer: 'raster', values: layers[0].values, columns: 2, rows: 1}],
        ({buffer}, offset, length) => buffer.readAsync(offset, length)
      );
      expect(series).toHaveLength(7);
      expect(series[0].rowGroup).toBeDefined();
      expect(series[5].rowGroup).toBe(series[0].rowGroup);
      expect(series[6]).toMatchObject({columns: 2});
      expect(series[6].rowGroup).toBeUndefined();
      expect(snapshot.totalCount).toBe(5000);
      expect(snapshot.values[4095]).toBe(23);
      expect((await readSegmentLengths(lines, count)).values).toEqual(Float64Array.of(5));
    } finally {
      values.destroy();
      lines.destroy();
      count.destroy();
    }
    const scene = await runQuantiles(context);
    try {
      const snapshot = await scene.readChartSeries!();
      const mask = snapshot.find(series => series.label === 'output-mask')!;
      expect(mask.view).toBe('categories');
      expect(mask.field).toBe('outputMask');
      expect(mask.values.length).toBe(2000);
      expect(new Set(mask.values)).toEqual(new Set([0, 1]));
      expect(snapshot.some(series => series.label === 'flash-energy')).toBe(false);
    } finally {
      scene.destroy();
    }
    for (const demo of DEMOS) {
      const loaded = await demo.loader();
      const instance = await loaded.default(context);
      try {
        instance.render(0);
        const series = await instance.readChartSeries!();
        expect(series.length, demo.id).toBeGreaterThan(0);
        for (const column of series) {
          expect(column.values.length, demo.id).toBeLessThanOrEqual(4096);
          expect(column.values.some(Number.isFinite), demo.id + ' ' + column.label).toBe(true);
        }
        if (demo.id === 'dbscan') {
          const [labels, clusterCount] = series;
          expect(labels.categories?.[0xffffffff]).toBe('Noise');
          expect(labels.values.every(Number.isFinite)).toBe(true);
          const classes = new Set(labels.values);
          classes.delete(0xffffffff);
          expect(classes.size).toBe(clusterCount.values[0]);
        }
      } finally {
        instance.destroy();
      }
    }
  } finally {
    device.destroy();
  }
}, 60000);
