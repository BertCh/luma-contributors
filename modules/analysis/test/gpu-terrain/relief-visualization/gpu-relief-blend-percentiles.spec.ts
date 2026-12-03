// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUReliefBlendParameterValues,
  GPUReliefBlend,
  type GPUReliefBlendLayerSettings,
  type GPUReliefBlendPercentileStretch
} from '../../../src/gpu-terrain/relief-visualization/gpu-relief-blend';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {computeReferencePercentileBlend} from './relief-blend-percentiles-oracle';

const WIDTH = 3;
const HEIGHT = 2;
const PIXEL_COUNT = WIDTH * HEIGHT;

it.each([
  'exact',
  'histogram'
] as const)('GPUReliefBlend recomputes %s percentile bounds and status on replay', async method => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bottom = new Float32Array([0, 4, 2, 1, 3, Infinity]);
  const options = [undefined, {lowerPercentile: 0.25, upperPercentile: 0.75, method}] as const;
  const originalStyle: GPUReliefBlendLayerSettings[] = [
    {minimum: 0, maximum: 4},
    {minimum: 0, maximum: 256, invert: true, blendMode: 'screen', opacity: 0.5}
  ];
  const updatedStyle: GPUReliefBlendLayerSettings[] = [
    originalStyle[0],
    {minimum: 0, maximum: 8, blendMode: 'multiply', opacity: 0.75}
  ];
  const frames = [
    {top: [256, 40, NaN, 80, 0, 140], style: originalStyle},
    {top: [4, 4, 4, 4, 4, 4], style: updatedStyle},
    {top: [512, 312, 256, 368, 432, -Infinity], style: updatedStyle},
    {top: [0, 40, 40.25, 40.5, 256, Infinity], style: originalStyle},
    {top: [NaN, Infinity, NaN, -Infinity, NaN, Infinity], style: originalStyle}
  ];
  const bottomBuffer = createInputBuffer(device, bottom);
  const topBuffer = createInputBuffer(device, new Float32Array(PIXEL_COUNT + 1));
  const parameters = createOutputBuffer(device, 10);
  const blend = createOutputBuffer(device, PIXEL_COUNT);
  const validity = createOutputBuffer(device, PIXEL_COUNT);
  const color = createOutputBuffer(device, PIXEL_COUNT);
  const approximation = createOutputBuffer(device, 1);
  try {
    const graph = new GPUCommandGraph(device);
    const topHandle = graph.importBuffer(
      {
        id: 'top-storage',
        byteLength: topBuffer.byteLength,
        usage: topBuffer.usage
      },
      topBuffer
    );
    const topView = graph.createDataView(topHandle, {
      format: 'float32',
      length: PIXEL_COUNT,
      byteOffset: Float32Array.BYTES_PER_ELEMENT
    });
    graph.add(
      new GPUReliefBlend({
        grid: makeGPURasterMetadata({width: WIDTH, height: HEIGHT}),
        layers: [importGraphBuffer(graph, 'bottom', bottomBuffer, 'float32'), topView],
        parameters: importGraphBuffer(graph, 'parameters', parameters, 'float32'),
        percentileStretch: options,
        output: {
          blend: importGraphBuffer(graph, 'blend', blend, 'float32'),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
          color: importGraphBuffer(graph, 'color', color, 'uint32'),
          status: {
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const frame of frames) {
        const top = new Float32Array(frame.top);
        const packed = getGPUReliefBlendParameterValues(frame.style);
        topBuffer.write(top, Float32Array.BYTES_PER_ELEMENT);
        parameters.write(packed);
        approximation.write(new Uint32Array([17]));
        submitGraph(device, compiled, undefined);
        const expected = computeReferencePercentileBlend([bottom, top], frame.style, options);
        const [actualBlend, actualValidity, actualColor, actualApproximation, actualParameters] =
          await Promise.all([
            readFloat32(blend),
            readUint32(validity),
            readUint32(color),
            readUint32(approximation),
            readFloat32(parameters)
          ]);
        expect(actualApproximation).toEqual([expected.approximation]);
        expect(actualParameters).toEqual(Array.from(packed));
        for (const [pixel, expectedBlend] of expected.blend.entries()) {
          if (Number.isNaN(expectedBlend)) {
            expect(actualBlend[pixel]).toBeNaN();
            expect(actualValidity[pixel]).toBe(0);
            expect(actualColor[pixel]).toBe(0);
            continue;
          }
          expect(Number.isFinite(actualBlend[pixel])).toBe(true);
          expect(Math.abs(actualBlend[pixel] - expectedBlend)).toBeLessThan(2e-6);
          expect(actualValidity[pixel]).toBe(1);
          const grey = actualColor[pixel] & 255;
          expect(Math.abs(grey - Math.round(expectedBlend * 255))).toBeLessThanOrEqual(1);
          expect(actualColor[pixel] >>> 0).toBe((0xff000000 | (grey * 0x010101)) >>> 0);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [
      bottomBuffer,
      topBuffer,
      parameters,
      blend,
      validity,
      color,
      approximation
    ]) {
      buffer.destroy();
    }
  }
});

it('uses observed endpoints for both methods and matches a hand-calibrated blend bit for bit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bottom = createInputBuffer(device, new Float32Array([-4, -2, 0, 2, 4, -1]));
  const top = createInputBuffer(device, new Float32Array([32, 24, 16, 8, 0, 20]));
  const bottomStyle = {minimum: -4, maximum: 4};
  const topStyle = {minimum: 0, maximum: 32, blendMode: 'multiply', opacity: 0.5} as const;
  const manual = createInputBuffer(
    device,
    getGPUReliefBlendParameterValues([bottomStyle, topStyle])
  );
  const automatic = createInputBuffer(
    device,
    getGPUReliefBlendParameterValues([
      {minimum: 0, maximum: 1},
      {...topStyle, minimum: 0, maximum: 1}
    ])
  );
  const manualBlend = createOutputBuffer(device, PIXEL_COUNT);
  const automaticBlend = createOutputBuffer(device, PIXEL_COUNT);
  const manualApproximation = createOutputBuffer(device, 1);
  const approximation = createOutputBuffer(device, 1);
  try {
    const graph = new GPUCommandGraph(device);
    const grid = makeGPURasterMetadata({width: WIDTH, height: HEIGHT});
    const layers = [
      importGraphBuffer(graph, 'bottom', bottom, 'float32'),
      importGraphBuffer(graph, 'top', top, 'float32')
    ];
    graph.add(
      new GPUReliefBlend({
        id: 'manual',
        grid,
        layers,
        parameters: importGraphBuffer(graph, 'manual-settings', manual, 'float32'),
        output: {
          blend: importGraphBuffer(graph, 'manual-blend', manualBlend, 'float32'),
          status: {
            approximation: importGraphBuffer(
              graph,
              'manual-approximation',
              manualApproximation,
              'uint32'
            )
          }
        }
      })
    );
    graph.add(
      new GPUReliefBlend({
        id: 'automatic',
        grid,
        layers,
        parameters: importGraphBuffer(graph, 'automatic-settings', automatic, 'float32'),
        percentileStretch: [
          {lowerPercentile: 0, upperPercentile: 1},
          {lowerPercentile: 0, upperPercentile: 1, method: 'histogram'}
        ],
        output: {
          blend: importGraphBuffer(graph, 'automatic-blend', automaticBlend, 'float32'),
          status: {
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      manualApproximation.write(new Uint32Array([17]));
      approximation.write(new Uint32Array([17]));
      submitGraph(device, compiled, undefined);
      expect(await readFloat32(automaticBlend)).toEqual([
        0, 0.21875, 0.375, 0.46875, 0.5, 0.3046875
      ]);
      expect(await readUint32(automaticBlend)).toEqual(await readUint32(manualBlend));
      expect(await readUint32(manualApproximation)).toEqual([0]);
      expect(await readUint32(approximation)).toEqual([0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [
      bottom,
      top,
      manual,
      automatic,
      manualBlend,
      automaticBlend,
      manualApproximation,
      approximation
    ]) {
      buffer.destroy();
    }
  }
});

type SingleLayerFrame = {
  probabilities?: readonly [number, number];
  blend: readonly number[];
  approximation: number;
};

async function expectSingleLayerPercentileFrames(
  values: readonly number[],
  [minimum, maximum]: readonly [minimum: number, maximum: number],
  stretch: GPUReliefBlendPercentileStretch | 'runtime' | undefined,
  frames: readonly SingleLayerFrame[]
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pixels = createInputBuffer(device, new Float32Array(values));
  const styles = createInputBuffer(device, getGPUReliefBlendParameterValues([{minimum, maximum}]));
  const probabilities = createInputBuffer(device, new Float32Array(2));
  const blend = createOutputBuffer(device, values.length);
  const approximation = createOutputBuffer(device, 1);
  try {
    const graph = new GPUCommandGraph(device);
    const option =
      stretch === 'runtime'
        ? {probabilities: importGraphBuffer(graph, 'probabilities', probabilities, 'float32')}
        : stretch;
    graph.add(
      new GPUReliefBlend({
        grid: makeGPURasterMetadata({width: values.length, height: 1}),
        layers: [importGraphBuffer(graph, 'pixels', pixels, 'float32')],
        parameters: importGraphBuffer(graph, 'styles', styles, 'float32'),
        percentileStretch: [option],
        output: {
          blend: importGraphBuffer(graph, 'blend', blend, 'float32'),
          status: {
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const frame of frames) {
        if (frame.probabilities) probabilities.write(new Float32Array(frame.probabilities));
        approximation.write(new Uint32Array([17]));
        submitGraph(device, compiled, undefined);
        const output = await readFloat32(blend);
        for (const [pixel, expected] of frame.blend.entries()) {
          if (Number.isNaN(expected)) {
            expect(output[pixel]).toBeNaN();
          } else {
            expect(Number.isFinite(output[pixel])).toBe(true);
            expect(Math.abs(output[pixel] - expected), `pixel ${pixel}`).toBeLessThan(2e-6);
          }
        }
        expect(await readUint32(approximation)).toEqual([frame.approximation]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [pixels, styles, probabilities, blend, approximation]) buffer.destroy();
  }
}

const QUARTILES = {lowerPercentile: 0.25, upperPercentile: 0.75};
const ENDPOINTS = {lowerPercentile: 0, upperPercentile: 1};

it('matches literal RVT-style linear quartile pixels and retries tied exact bounds', async () => {
  await expectSingleLayerPercentileFrames([0, 10, 20, 30], [0, 100], QUARTILES, [
    {blend: [0, 1 / 6, 5 / 6, 1], approximation: 0}
  ]);
  await expectSingleLayerPercentileFrames([0, 0, 0, 0, 30], [0, 100], QUARTILES, [
    {blend: [0, 0, 0, 0, 1], approximation: 0}
  ]);
});

it('replays exact probabilities independently of the pixels and falls back for invalid pairs', async () => {
  await expectSingleLayerPercentileFrames([0, 10, 20, 30], [0, 100], 'runtime', [
    {probabilities: [0.25, 0.75], blend: [0, 1 / 6, 5 / 6, 1], approximation: 0},
    {probabilities: [0.1, 0.9], blend: [0, 7 / 24, 17 / 24, 1], approximation: 0},
    {probabilities: [0.8, 0.2], blend: [0, 0.1, 0.2, 0.3], approximation: 0},
    {probabilities: [NaN, 0.75], blend: [0, 0.1, 0.2, 0.3], approximation: 0},
    {probabilities: [0, 1], blend: [0, 1 / 3, 2 / 3, 1], approximation: 0}
  ]);
});

it('keeps invalid samples out of histogram ranges and population ranks', async () => {
  await expectSingleLayerPercentileFrames(
    [0, 10, 20, 30, NaN, Infinity],
    [0, 100],
    {...QUARTILES, method: 'histogram'},
    [{blend: [0, 2545 / 5100, 1, 1, NaN, NaN], approximation: 1}]
  );
});

it('falls back when two histogram bounds differ only below float32 resolution', async () => {
  await expectSingleLayerPercentileFrames(
    [1, 1, 1, 1 + 2 ** -23],
    [0, 2],
    {method: 'histogram', lowerPercentile: 0, upperPercentile: 0.5},
    [{blend: [0.5, 0.5, 0.5, 0.5 + 2 ** -24], approximation: 0}]
  );
});

it('uses finite histogram endpoints even when the sample sum would overflow', async () => {
  await expectSingleLayerPercentileFrames(
    [2e38, 3e38],
    [0, 1],
    {...ENDPOINTS, method: 'histogram'},
    [{blend: [0, 1], approximation: 0}]
  );
});

it('stretches an interior pixel when a finite span has a subnormal reciprocal', async () => {
  const minimum = 2 ** 126;
  const maximum = 3 * minimum;
  const values = [minimum, 2 * minimum, maximum];
  const expected = [{blend: [0, 0.5, 1], approximation: 0}];
  await expectSingleLayerPercentileFrames(values, [minimum, maximum], undefined, expected);
  await expectSingleLayerPercentileFrames(
    values,
    [0, 1],
    {...ENDPOINTS, method: 'histogram'},
    expected
  );
});
