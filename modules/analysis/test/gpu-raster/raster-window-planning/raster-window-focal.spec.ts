// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPURasterNeighborhood,
  GPURasterTileCoreExtract,
  type GPURasterBufferBand
} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  planRasterWindows,
  type RasterWindow
} from '../../../src/raster-analysis/raster-window-planning/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeReferenceFocal,
  FOCAL_KERNEL,
  FOCAL_RADIUS,
  getFocalPlanProps,
  makeFocalRasterFixture,
  readFocalWindow
} from './raster-window-reference';

type FocalResult = ReturnType<typeof computeReferenceFocal>;
type FocalInput = ReturnType<typeof readFocalWindow>;
const ABSOLUTE_FOCAL_TOLERANCE = 0.00002;

async function runFocal(
  device: Device,
  input: FocalInput,
  window?: RasterWindow
): Promise<FocalResult> {
  const {width, height} = input;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function track(buffer: Buffer): Buffer {
    buffers.push(buffer);
    return buffer;
  }

  try {
    const sourceValues = track(createInputBuffer(device, input.values));
    const sourceValidity = track(createInputBuffer(device, input.validity));
    const focalValues = track(createOutputBuffer(device, width * height));
    const focalValidity = track(createOutputBuffer(device, width * height));
    const focalOutput = importGraphBuffer(graph, 'focal-values', focalValues, 'float32');
    const focalOutputValidity = importGraphBuffer(graph, 'focal-validity', focalValidity, 'uint32');
    const band: GPURasterBufferBand<'float32'> = {
      id: 'input',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, 'input-values', sourceValues, 'float32')
      },
      validity: importGraphBuffer(graph, 'input-validity', sourceValidity, 'uint32')
    };
    new GPURasterNeighborhood({
      width,
      height,
      input: band,
      output: focalOutput,
      outputValidity: focalOutputValidity,
      radius: FOCAL_RADIUS,
      kernel: FOCAL_KERNEL,
      borderMode: 'nodata',
      noDataPolicy: 'ignore-renormalize',
      normalize: true
    }).addToGraph(graph);

    let resultValues = focalValues;
    let resultValidity = focalValidity;
    if (window) {
      const [column, row] = window.coreOffsetInInput;
      const coreWidth = window.coreGrid.width;
      const coreHeight = window.coreGrid.height;
      resultValues = track(createOutputBuffer(device, coreWidth * coreHeight));
      resultValidity = track(createOutputBuffer(device, coreWidth * coreHeight));
      new GPURasterTileCoreExtract({
        // Use allocation-local coordinates so virtual padding at negative global pixels is valid.
        availablePixelBounds: [0, 0, width, height],
        corePixelBounds: [column, row, column + coreWidth, row + coreHeight],
        input: {
          id: 'processed',
          format: 'float32',
          storage: {kind: 'buffer', values: focalOutput},
          validity: focalOutputValidity
        },
        output: importGraphBuffer(graph, 'core-values', resultValues, 'float32'),
        outputValidity: importGraphBuffer(graph, 'core-validity', resultValidity, 'uint32')
      }).addToGraph(graph);
    }
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    return {
      values: Float32Array.from(await readFloat32(resultValues)),
      validity: Uint32Array.from(await readUint32(resultValidity))
    };
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectFocalResult(actual: FocalResult, expected: FocalResult): void {
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.values).toHaveLength(expected.values.length);
  for (let index = 0; index < expected.values.length; index++) {
    if (expected.validity[index]) {
      expect(Number.isFinite(actual.values[index])).toBe(true);
      expect(Math.abs(actual.values[index] - expected.values[index])).toBeLessThanOrEqual(
        ABSOLUTE_FOCAL_TOLERANCE
      );
    } else {
      expect(actual.values[index]).toBeNaN();
    }
  }
}

it.each([
  'clipped',
  'padded'
] as const)('publishes %s budgeted focal cores matching both resident GPU and independent CPU results', async inputLayout => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = makeFocalRasterFixture();
  const expected = computeReferenceFocal(source);
  const whole = await runFocal(device, source);
  expectFocalResult(whole, expected);

  const plan = planRasterWindows(getFocalPlanProps(inputLayout));
  expect([plan.coreWidth, plan.coreHeight, plan.windowCount, plan.reservedByteLength]).toEqual([
    3, 2, 9, 1088
  ]);
  const stitched = {
    values: new Float32Array(source.values.length).fill(NaN),
    validity: new Uint32Array(source.values.length).fill(9)
  };
  for (let index = 0; index < plan.windowCount; index++) {
    const window = plan.getWindow(index);
    const result = await runFocal(device, readFocalWindow(source, window, inputLayout), window);
    const [left, top] = window.corePixelBounds;
    const {width, height} = window.coreGrid;
    expect(result.validity).toHaveLength(width * height);
    for (let row = 0; row < height; row++) {
      const destinationStart = (top + row) * source.width + left;
      stitched.values.set(result.values.subarray(row * width, (row + 1) * width), destinationStart);
      stitched.validity.set(
        result.validity.subarray(row * width, (row + 1) * width),
        destinationStart
      );
    }
  }
  expectFocalResult(stitched, expected);
  expectFocalResult(stitched, whole);
}, 30000);
