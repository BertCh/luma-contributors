// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUReliefBlendParameterValues,
  GPUReliefBlend
} from '../../../src/gpu-terrain/relief-visualization/gpu-relief-blend';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it('M3 stretches a finite layer whose float32 span would overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const limit = 2 ** 127;
  const input = new Float32Array([-limit, -limit / 2, 0, limit / 2, limit]);
  const settings = getGPUReliefBlendParameterValues([{minimum: -limit, maximum: limit}]);
  const layer = createInputBuffer(device, input);
  const parameters = createInputBuffer(device, settings);
  const blend = createOutputBuffer(device, input.length);
  try {
    const graph = new GPUCommandGraph(device);
    graph.add(
      new GPUReliefBlend({
        grid: makeGPURasterMetadata({width: input.length, height: 1}),
        layers: [importGraphBuffer(graph, 'layer', layer, 'float32', input.length)],
        parameters: importGraphBuffer(graph, 'parameters', parameters, 'float32', settings.length),
        output: {blend: importGraphBuffer(graph, 'blend', blend, 'float32', input.length)}
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readFloat32(blend, input.length)).toEqual([0, 0.25, 0.5, 0.75, 1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    blend.destroy();
    parameters.destroy();
    layer.destroy();
  }
});
