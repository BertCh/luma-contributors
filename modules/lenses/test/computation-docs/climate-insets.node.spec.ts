// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {expect, test, vi} from 'vitest';
import {getDemoTheme, getWorldPosition} from '../../../../website/src/gpu/demos/kit';
import {RunBufferSet} from '../../../../website/src/gpu/runs/define-run';
import {medoidCompositeSpec} from '../../../../website/src/gpu/runs/entries/raster-composites-climate/medoid-composite';
import {createPanelData} from '../../../../website/src/gpu/runs/entries/raster-composites-climate/support/panel';
import {
  getClimatePanelLayers,
  getClimatePanelWorldBounds,
  uploadClimatePanelBacking
} from '../../../../website/src/gpu/runs/entries/raster-composites-climate/support/positioned-panel';
import {getRunPanelViewport, validateRunPanel} from '../../../../website/src/gpu/runs/run-panel';
import {CASES, GRID, projectLegacyClimatePoint, VIEWS, WORLD} from './climate-insets-reference';

test.each(CASES)('$scene.name inset matches legacy corners and frames in the $view.name view', ({
  view,
  scene: {panels, legacyPlots, legacyFills}
}) => {
  const device = createNullWebGPUDevice();
  const buffers = new RunBufferSet();
  const builder = buffers.createBuilder(device, new GPUCommandGraph<void>(device));
  const upload = vi.spyOn(builder, 'upload');
  const theme = getDemoTheme(view.theme);
  try {
    const legacy = createPanelData(WORLD, legacyFills);
    const backing = uploadClimatePanelBacking(builder, WORLD, panels);
    expect(upload.mock.calls).toEqual([
      ['panel-values', 'uint32', Uint32Array.of(0)],
      ['panel-frame', 'float32x4', legacy.frame]
    ]);
    const layers = getClimatePanelLayers(backing, theme);
    expect(layers.map(layer => layer.layer)).toEqual([...panels.map(() => 'raster'), 'lines']);
    expect(layers.at(-1)).toMatchObject({
      segments: backing.frame,
      count: panels.length * 4,
      color: [...theme.muted, 0.9]
    });
    panels.forEach((panel, index) => {
      expect(() => validateRunPanel(panel)).not.toThrow();
      const [left, bottom, right, top] = legacyPlots[index];
      expect(getClimatePanelWorldBounds(panel, WORLD)).toEqual([
        left * WORLD.width,
        bottom * WORLD.height,
        right * WORLD.width,
        top * WORLD.height
      ]);
      const fill = layers[index];
      expect(fill).toMatchObject({
        values: backing.fill,
        columns: 1,
        rows: 1,
        ramp: 'categorical',
        range: [0, 1],
        categories: [[...theme.background.slice(0, 3), 0.88]]
      });
      if (fill.layer !== 'raster' || !fill.panel) throw new Error('Missing inset backing bounds');
      const fillPanel = fill.panel;
      expect(() => validateRunPanel(fillPanel)).not.toThrow();
      // Test device-pixel scaling as well as both directions of letterboxing.
      const [pixelLeft, pixelTop, width, height] = getRunPanelViewport(
        fillPanel,
        view,
        2 * view.width,
        2 * view.height
      );
      const corners = [
        [pixelLeft, pixelTop + height],
        [pixelLeft + width, pixelTop + height],
        [pixelLeft + width, pixelTop],
        [pixelLeft, pixelTop]
      ];
      corners.forEach(([pixelX, pixelY], corner) => {
        const offset = index * 8 + corner * 2;
        const [expectedX, expectedY] = projectLegacyClimatePoint(
          view,
          legacy.positions[offset],
          legacy.positions[offset + 1]
        );
        // Legacy vertices were stored as float32 before projection.
        expect(Math.abs(pixelX - expectedX * 2)).toBeLessThan(1e-5);
        expect(Math.abs(pixelY - expectedY * 2)).toBeLessThan(1e-5);
      });
    });
  } finally {
    buffers.destroy();
    device.destroy();
  }
});

test.each(
  VIEWS
)('the medoid probe resolves cell 5 and the unpadded plot in the $name view', view => {
  const cellCount = GRID.columns * GRID.rows;
  const bandCount = 6;
  const sliceCount = 3;
  // Per-cell, slice and band sentinels independently distinguish every stride.
  const spectrum = (base: number) =>
    Float32Array.from({length: bandCount}, (_, band) => base + band);
  const values = Float32Array.from({length: cellCount * sliceCount * bandCount}, (_, index) => {
    const observation = Math.floor(index / bandCount);
    const cell = Math.floor(observation / sliceCount);
    return 100 * cell + 10 * (observation % sliceCount) + (index % bandCount);
  });
  const validity = Uint32Array.from({length: cellCount * sliceCount}, (_, index) =>
    Number(index % sliceCount !== 1)
  );
  const composite = Float32Array.from(
    {length: cellCount * bandCount},
    (_, index) => 1000 + 100 * Math.floor(index / bandCount) + (index % bandCount)
  );
  const choices = Uint32Array.from({length: cellCount}, (_, cell) => (cell === 5 ? 2 : 0));
  const inputs = {
    world: WORLD,
    scenes: {
      ...GRID,
      cellCount,
      ground: new Float32Array(cellCount * bandCount),
      fields: new Float32Array(cellCount * sliceCount),
      noise: new Float32Array(values.length)
    },
    composed: {values, validity}
  };
  const device = createNullWebGPUDevice();
  const buffers = new RunBufferSet();
  const builder = buffers.createBuilder(device, new GPUCommandGraph<void>(device));
  try {
    const probe = medoidCompositeSpec.interaction;
    expect(probe.hint).toBe('probe a cell');
    const {outputs} = medoidCompositeSpec.build(builder, inputs, {sliceCount});
    const writeFlagged = vi.spyOn(outputs.flaggedY, 'write');
    const writeValid = vi.spyOn(outputs.validY, 'write');
    const writeMean = vi.spyOn(outputs.meanLine, 'write');
    const writeMedoid = vi.spyOn(outputs.medoidLine, 'write');
    const [pixelX, pixelY] = projectLegacyClimatePoint(
      view,
      0.38 * WORLD.width,
      0.4 * WORLD.height
    );
    const [x, y] = getWorldPosition(view, [pixelX, pixelY]);
    const readbacks = new Map<unknown, Float32Array | Uint32Array>([
      [outputs.composite.buffer, composite],
      [outputs.sliceIndex.buffer, choices]
    ]);
    const result = probe.resolve(
      {x, y, unitX: pixelX / view.width, unitY: pixelY / view.height},
      {
        inputs,
        outputs,
        values: {sliceCount},
        world: WORLD,
        pixelSize: 1 / view.height,
        toUnit: ([worldX, worldY]) => [worldX / WORLD.width, 1 - worldY / WORLD.height],
        peek: ({buffer}) => readbacks.get(buffer) ?? null,
        build: 0
      }
    );
    expect(writeFlagged).toHaveBeenCalledExactlyOnceWith(
      Float32Array.of(...spectrum(500), ...spectrum(510), ...spectrum(520))
    );
    expect(writeValid).toHaveBeenCalledExactlyOnceWith(
      Float32Array.of(...spectrum(500), ...spectrum(500), ...spectrum(520))
    );
    expect(writeMean).toHaveBeenCalledExactlyOnceWith(spectrum(510));
    expect(writeMedoid).toHaveBeenCalledExactlyOnceWith(spectrum(1500));
    expect(result.readout).toBe('medoid: scene 2 | 2 of 3 valid');
    expect(result.glyphs).toEqual([
      {shape: 'box', minimum: [0.5, expect.closeTo(1 / 3)], maximum: [1, expect.closeTo(2 / 3)]},
      {shape: 'box', minimum: [0.06, 0.06], maximum: [0.8, 0.44]}
    ]);
  } finally {
    buffers.destroy();
    device.destroy();
  }
});

test('the shared panel validator refuses reversed or out-of-range bounds', () => {
  expect(() => validateRunPanel([0.4, 0.05, 0.03, 0.3])).toThrow(
    'run-panel panel must have increasing bounds in [0, 1]'
  );
  expect(() => validateRunPanel([0.03, 0.05, 1.01, 0.3])).toThrow(
    'run-panel panel must have increasing bounds in [0, 1]'
  );
});
