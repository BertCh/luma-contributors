// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {getDemoTheme} from '../../../../../website/src/gpu/demos/kit';
import {defineOperationRun} from '../../../../../website/src/gpu/runs/define-run';
import {
  GPUImageHazeFit,
  GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH,
  getGPUImageHazeFitParameterValues
} from '../../../src/raster-analysis/image-haze-fit/index';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({defineOperationRun: vi.fn()}));
vi.mock('@luma-contributors/analysis/raster-analysis', () => ({
  GPUImageHazeFit,
  GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH,
  getGPUImageHazeFitParameterValues
}));

it('displays the same unchanged sky color on either side of the swipe in both themes', async () => {
  await import('../../../../../website/src/gpu/runs/entries/raster-embeddings-flow/image-haze-fit');
  const [specification] = vi.mocked(defineOperationRun).mock.calls[0];
  const world = {width: 16 / 9, height: 1};
  const inputs = specification.createInputs({
    seed: 2173,
    random: () => 0.5,
    world,
    aspect: world.width
  }) as {colors: Float32Array; range: Float32Array};
  expect(inputs.range[0]).toBe(0);
  const sky = Array.from(inputs.colors.slice(0, 3));
  const source = {};
  const dehazed = {};
  const {draw} = specification;
  if (typeof draw !== 'function') throw new Error('Expected an image swipe draw callback');
  for (const mode of ['light', 'dark'] as const) {
    const theme = getDemoTheme(mode);
    const layers = draw({
      inputs,
      outputs: {source, dehazed},
      theme,
      world,
      values: {},
      interaction: {curtain: 0.5},
      pointer: null,
      extra: undefined,
      extraIsCurrent: false
    });
    const [left, right] = layers;
    expect(left).toMatchObject({
      layer: 'image',
      colors: source,
      context: true,
      clip: {side: 'left'}
    });
    expect(right).toMatchObject({layer: 'image', colors: dehazed, clip: {side: 'right'}});
    if (left.layer !== 'image' || right.layer !== 'image') throw new Error('Expected image layers');
    const composite = (layer: typeof left) => {
      const alpha = layer.alpha ?? (layer.context ? 0.45 : 1);
      return sky.map((channel, index) => channel * alpha + theme.background[index] * (1 - alpha));
    };
    expect(composite(left)).toEqual(sky);
    expect(composite(right)).toEqual(sky);
  }
});
