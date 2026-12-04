// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {getDemoTheme} from '../../../../../website/src/gpu/demos/kit';
import {defineOperationRun} from '../../../../../website/src/gpu/runs/define-run';
import {
  getCounterRandomNormalFromWords,
  getCounterRandomSample
} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: vi.fn()
}));

it('keeps the normal scatter axis fixed and places tail draws inside the plot', async () => {
  await import(
    '../../../../../website/src/gpu/runs/entries/dataframe-pointcloud-records/counter-random-stream'
  );
  const [specification] = vi.mocked(defineOperationRun).mock.calls[0];
  const {draw} = specification;
  if (typeof draw !== 'function') throw new Error('Expected the run draw callback');
  const tailDraw = getCounterRandomSample({
    seed: 42,
    scenario: 0,
    cell: 4,
    step: 0,
    draw: 25
  }).normal;
  expect(tailDraw).toBeCloseTo(-4.2447367, 6);
  const minimum = getCounterRandomNormalFromWords(0, 0x80000000);
  const maximum = getCounterRandomNormalFromWords(0, 0);
  for (const scenario of [0, 5]) {
    const layers = draw({
      inputs: {},
      outputs: {normal: {}, uniform: {}},
      values: {seed: 42, scenario},
      theme: getDemoTheme('light'),
      world: {width: 16 / 9, height: 1},
      extra: undefined,
      extraIsCurrent: false,
      interaction: {},
      pointer: null
    });
    const scatter = layers.find(layer => layer.layer === 'chart');
    expect(scatter).toMatchObject({kind: 'scatter', range: [-6, 6]});
    const [lower, upper] = scatter!.range!;
    expect(lower).toBeLessThan(Math.min(minimum, tailDraw));
    expect(upper).toBeGreaterThan(maximum);
    const labels = layers.flatMap(layer => (layer.layer === 'text' ? (layer.labels ?? []) : []));
    expect(labels.filter(label => label.group === 'y-ticks').map(label => label.text)).toEqual([
      '−6',
      '0',
      '6'
    ]);
  }
});
