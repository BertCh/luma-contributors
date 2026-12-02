// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import type {RunBuffer, RunLayer} from '../../../../../website/src/gpu/runs/define-run';
import run from '../../../../../website/src/gpu/runs/entries/raster-bands-indices/raster-cellular-automaton';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: (specification: unknown) => specification
}));

it('draws all three initial forest states on the muted sequential ramp', () => {
  type ForestBuffer = Pick<RunBuffer<'uint32'>, 'id' | 'format'>;
  const {draw} = run as unknown as {
    draw(state: {
      inputs: {columns: number; rows: number};
      outputs: {initial: ForestBuffer; state: ForestBuffer};
    }): readonly RunLayer[];
  };
  const initial = {id: 'initial', format: 'uint32'} as const;
  const state = {id: 'state', format: 'uint32'} as const;
  const layers = draw({inputs: {columns: 64, rows: 40}, outputs: {initial, state}});

  expect(layers.filter(layer => layer.context)).toEqual([
    expect.objectContaining({layer: 'raster', values: initial, ramp: 'sequential', range: [0, 2]})
  ]);
});
