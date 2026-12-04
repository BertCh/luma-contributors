// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test, vi} from 'vitest';
import {entries} from '../../../../website/src/catalog/entries/dataframe-pointcloud-records';
import {createGpuDevice} from '../../../../website/src/gpu/device';
import {getRunParameters, getRunScene} from '../../../../website/src/gpu/runs/registry';
import type {GpuSceneInstance} from '../../../../website/src/gpu/types';

test('the GeoParquet catalog run probes the original row after a null geometry', async () => {
  const entry = entries.find(({id}) => id === 'geoparquet-table');
  if (!entry) throw new Error('Missing GeoParquet catalog entry');
  const loadScene = getRunScene(entry.id);
  if (!loadScene) throw new Error('Missing GeoParquet run');
  const scene = await loadScene();
  expect(scene.default).toHaveProperty('parameters', getRunParameters(entry.id));

  const width = 320;
  const height = 200;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const device = await createGpuDevice(canvas);
  requireTestDevice(device);
  const reportReadout = vi.fn<(readout: string | null) => void>();
  let instance: GpuSceneInstance | undefined;
  try {
    expect(device.type).toBe('webgpu');
    instance = await scene.default({
      device,
      canvas,
      width,
      height,
      theme: 'light',
      reducedMotion: true,
      seed: 1,
      parameters: {geometryColumn: 1, rowCount: 16},
      reportReadout
    });

    // At 16 rows, source row 6 is two fifths along the survey. Its aligned point
    // is at (0.416, 0.63756) in fractions of the scene, with y increasing upward.
    // Rows 3 and 10 are null, so row 6 is vertex 5 and only 14 points are live.
    reportReadout.mockClear();
    instance.setPointer?.([0.416 * width, 0.36244 * height]);
    expect(reportReadout).toHaveBeenLastCalledWith('aligned · row 6 · 14/16 points');
  } finally {
    instance?.destroy();
    device.destroy();
  }
}, 60000);
