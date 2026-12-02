// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  getGPUReliefBlendParameterValues,
  GPUReliefBlend,
  type GPUReliefBlendLayerSettings
} from '../../../src/gpu-terrain/relief-visualization/gpu-relief-blend';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

it.each([
  [{minimum: 16777216, maximum: 16777217}, /layers\[1\]\.maximum.*greater.*float32/],
  [{minimum: 0, maximum: Number.MAX_VALUE}, /layers\[1\]\.maximum.*finite/],
  [{minimum: -Number.MAX_VALUE, maximum: 0}, /layers\[1\]\.minimum.*finite/]
] as const)('F11 rejects unrepresentable bounds %j before updating the target', (bounds, error) => {
  const target = new Float32Array(10).fill(17);
  expect(() =>
    getGPUReliefBlendParameterValues([{minimum: 0, maximum: 1}, bounds], target)
  ).toThrow(error);
  expect(target).toEqual(new Float32Array(10).fill(17));
});

it('M3 stretches extreme spans and preserves the original float32 words for ordinary stretches', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const grid = makeGPURasterMetadata({width: 5, height: 1});
    const layer = createTransientView(graph, 'layer', 'float32', 5);
    const parameters = createTransientView(graph, 'parameters', 'float32', 5);
    const blend = createTransientView(graph, 'blend', 'float32', 5);
    const contributor = new GPUReliefBlend({grid, layers: [layer], parameters, output: {blend}});
    const [kernel] = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    const source = kernel.source.replace(/^\s*_ = [^;]*;$/gm, '');
    const originalSource = source.replace(
      'stretchFraction(value, minimum, maximum)',
      '(value - minimum) / (maximum - minimum)'
    );
    expect(originalSource).not.toBe(source);

    const run = (shader: string, input: Float32Array, settings: GPUReliefBlendLayerSettings) => {
      const result = new Float32Array(input.length).fill(NaN);
      new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups(
        'main',
        1,
        {0: {0: input, 1: getGPUReliefBlendParameterValues([settings]), 2: result}},
        {constants: kernel.constants}
      );
      return result;
    };

    const limit = 2 ** 127;
    const extreme = new Float32Array([-limit, -limit / 2, 0, limit / 2, limit]);
    expect(Math.fround(limit - -limit)).toBe(Infinity);
    expect(run(source, extreme, {minimum: -limit, maximum: limit})).toEqual(
      new Float32Array([0, 0.25, 0.5, 0.75, 1])
    );

    const ordinary = new Float32Array([-4, -0.625, 0, 0.4, 10]);
    for (const settings of [
      {minimum: -1.3, maximum: 7.2},
      {minimum: -1.3, maximum: 7.2, invert: true},
      {minimum: 0, maximum: limit}
    ]) {
      const original = run(originalSource, ordinary, settings);
      const result = run(source, ordinary, settings);
      expect(result.every(Number.isFinite)).toBe(true);
      expect(new Uint32Array(result.buffer)).toEqual(new Uint32Array(original.buffer));
    }
  } finally {
    device.destroy();
  }
});

it('captures inherited relief inputs and outputs before validating and declaring the graph', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const affine: [number, number, number, number, number, number] = [1, 0, 0, 0, 1, 0];
    const grid = {...makeGPURasterMetadata({width: 1, height: 1}), affine};
    const originalLayer = createTransientView(graph, 'layer', 'float32', 1);
    const blend = createTransientView(graph, 'blend', 'float32', 1);
    const layers = [originalLayer];
    const output = Object.create({blend}) as {blend: typeof blend};
    const props = {
      grid,
      layers,
      output,
      parameters: createTransientView(graph, 'parameters', 'float32', 5)
    };
    const contributor = new GPUReliefBlend(Object.create(props));

    grid.width = 2;
    affine[0] = 2;
    layers.length = 0;
    output.blend = createTransientView(graph, 'changed-blend', 'float32', 2);

    expect(contributor.props.grid.width).toBe(1);
    expect(contributor.props.grid.affine).toEqual([1, 0, 0, 0, 1, 0]);
    expect(contributor.props.grid.affine).not.toBe(grid.affine);
    expect(contributor.props.layers[0]).toBe(originalLayer);
    expect(contributor.props.output.blend).toBe(blend);
    const [node] = contributor.getCommandNodes(graph);
    expect(node.workload?.maximumInvocationCount).toBe(1);
  } finally {
    device.destroy();
  }
});
