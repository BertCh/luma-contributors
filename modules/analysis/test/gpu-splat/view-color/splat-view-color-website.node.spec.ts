// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import type {OperationRunSpec} from '../../../../../website/src/gpu/runs/define-run';
import type {RunInteractionState} from '../../../../../website/src/gpu/runs/interaction';
import run from '../../../../../website/src/gpu/runs/entries/splat-analysis/splat-view-color';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: (specification: unknown) => specification
}));

it('places the evaluated camera on the terrain and projects any clamped camera back to the map', () => {
  const {interaction} = run as unknown as OperationRunSpec<unknown, unknown>;
  if (!interaction) throw new Error('Expected a camera interaction');
  const width = 2.75;
  const state: RunInteractionState<unknown, unknown> = {
    inputs: undefined,
    outputs: undefined,
    values: {},
    world: {width, height: 1},
    pixelSize: 0.01,
    toUnit: ([x, y]) => [x / width, 1 - y],
    peek: () => null,
    build: 1
  };
  const placed = interaction.resolve({x: 0.6875, y: 0.75, unitX: 0.25, unitY: 0.25}, state);
  expect(placed.values).toEqual({'cameraPosition[0]': -660, 'cameraPosition[1]': 240});
  expect(placed.readout).toBe('Camera E -660 · N 240 m');
  expect(placed.glyphs).toEqual([{shape: 'crosshair', at: [0.6875, 0.75]}]);

  const clamped = interaction.resolve({x: width, y: 0.5, unitX: 1, unitY: 0.5}, state);
  expect(clamped.values).toEqual({'cameraPosition[0]': 1100, 'cameraPosition[1]': 0});
  expect(clamped.glyphs).toEqual([{shape: 'crosshair', at: [width / 2 + 1100 / 960, 0.5]}]);
});
