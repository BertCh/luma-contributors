// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUImageSegmentAnything,
  getMobileSAMOutputSizes
} from '../../../src/raster-analysis/segment-anything';
import {
  attendMobileSAM,
  normalizeMobileSAM,
  normalizeMobileSAMUpscaling,
  projectMobileSAM,
  projectMobileSAMUpscaling
} from '../../../src/raster-analysis/segment-anything/mobile-sam-kernels';
import {resolveMobileSAMGrid} from '../../../src/raster-analysis/segment-anything/mobile-sam-parameters';
import {planMobileSAMPreprocessing} from '../../../src/raster-analysis/segment-anything/mobile-sam-preprocessing';
import {
  getMobileSAMCommandNodes,
  mobileSAMPort,
  MobileSAMProgram,
  type MobileSAMTensor,
  type MobileSAMBindings
} from '../../../src/raster-analysis/segment-anything/mobile-sam-program';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {
  getSyntheticMobileSAMWeights,
  SYNTHETIC_MOBILE_SAM_CONFIGURATION
} from './mobile-sam-test-data';
import pillow from './mobile-sam-pillow-resize.json';
import fixture from './synthetic-mobile-sam.json';

type Harness = ReturnType<typeof createRasterTimeSeriesHarness>;

function publish(
  program: MobileSAMProgram,
  harness: Harness,
  bindings: MobileSAMBindings,
  source: MobileSAMTensor
) {
  const destination = mobileSAMPort('result', source.length, 'float32');
  bindings[destination.name] = harness.output('result', 'float32', source.length);
  program.kernel(
    'publish-result',
    {source},
    {destination},
    source.length,
    'destination[destinationOffset + index] = source[sourceOffset + index];'
  );
}

function runKernel(harness: Harness, program: MobileSAMProgram, bindings: MobileSAMBindings) {
  return harness.run({
    getCommandNodes: graph =>
      getMobileSAMCommandNodes(graph, 'test-mobile-sam', graph.device, program, bindings)
  });
}

it.each(pillow.cases)('matches upstream Pillow byte preprocessing for $name', async testCase => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const program = new MobileSAMProgram();
  const {width, height, imageSize, name} = testCase;
  const grid = resolveMobileSAMGrid('test-mobile-sam', width, height, imageSize);
  const row = (index: number) => Math.floor(index / width);
  const red = Float32Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    return 255 * Number(name === 'enlarge' ? column % 2 === 1 : column % 4 === 0);
  });
  const green = Float32Array.from(red, (_, index) => {
    const column = index % width;
    return ((column * 11 + row(index) * 29) % 251) + (column % 2 === 0 ? 0.49 : 0.5);
  });
  const blue = Float32Array.from(red, (_, index) => {
    const line = row(index);
    return (((index % width) * 7 + line * 71) % 251) + (line % 2 === 0 ? 0.5 : 0.25);
  });
  const bindings: MobileSAMBindings = {
    red: harness.floats(red),
    green: harness.floats(green),
    blue: harness.floats(blue)
  };
  const {preprocessed} = planMobileSAMPreprocessing(program, grid, [false, false, false]);
  publish(program, harness, bindings, preprocessed);
  const result = (await runKernel(harness, program, bindings))['result'];
  const means = [123.675, 116.28, 103.53];
  const deviations = [58.395, 57.12, 57.375];
  expect(testCase.resizedWidth).toBe(grid.resizedWidth);
  expect(testCase.resizedHeight).toBe(grid.resizedHeight);
  for (const {row, column, rgb} of testCase.samples) {
    const base = (row * imageSize + column) * 3;
    for (let channel = 0; channel < 3; channel++)
      expect(result[base + channel], `${name} [${row},${column},${channel}]`).toBeCloseTo(
        rgb ? (rgb[channel] - means[channel]) / deviations[channel] : 0,
        5
      );
  }
}, 120_000);

it('keeps the 128:16 attention partition weight ratio under a common large score offset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const offset of [0, 2 ** 28]) {
    const harness = createRasterTimeSeriesHarness(device);
    const program = new MobileSAMProgram();
    const keyCount = 144;
    const query = mobileSAMPort('query', 1, 'float32');
    const key = mobileSAMPort('key', keyCount, 'float32');
    const value = mobileSAMPort('value', keyCount, 'float32');
    const result = attendMobileSAM(
      program,
      'offset-attention',
      query,
      key,
      value,
      1,
      keyCount,
      1,
      1
    );
    const bindings: MobileSAMBindings = {
      query: harness.floats([1]),
      key: harness.floats(new Float32Array(keyCount).fill(offset)),
      value: harness.floats(
        Float32Array.from({length: keyCount}, (_, index) => Number(index >= 128))
      )
    };
    publish(program, harness, bindings, result);
    expect((await runKernel(harness, program, bindings))['result'][0]).toBeCloseTo(1 / 9, 6);
  }
}, 120_000);

it.each([
  {name: 'scaled dot product', headWidth: 64, keyCount: 2, queryKey: 2 ** 62, amplitude: 3},
  {name: '128-key value reduction', headWidth: 1, keyCount: 128, queryKey: 1, amplitude: 2 ** 122},
  {name: 'two-partition value merge', headWidth: 1, keyCount: 256, queryKey: 1, amplitude: 2 ** 122}
])('keeps the $name finite', async ({headWidth, keyCount, queryKey, amplitude}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const program = new MobileSAMProgram();
  const keyLength = keyCount * headWidth;
  const query = mobileSAMPort('query', headWidth, 'float32');
  const key = mobileSAMPort('key', keyLength, 'float32');
  const value = mobileSAMPort('value', keyLength, 'float32');
  const result = attendMobileSAM(
    program,
    'finite-attention',
    query,
    key,
    value,
    1,
    keyCount,
    headWidth,
    1
  );
  const bindings: MobileSAMBindings = {
    query: harness.floats(new Float32Array(headWidth).fill(queryKey)),
    key: harness.floats(new Float32Array(keyLength).fill(queryKey)),
    value: harness.floats(
      Float32Array.from({length: keyLength}, (_, index) =>
        index < keyLength / 2 ? amplitude * 0.5 : amplitude * 1.5
      )
    )
  };
  publish(program, harness, bindings, result);
  const outputs = (await runKernel(harness, program, bindings))['result'];
  expect(outputs).toHaveLength(headWidth);
  for (const output of outputs) {
    expect(Number.isFinite(output)).toBe(true);
    expect(output / amplitude).toBeCloseTo(1, 6);
  }
}, 120_000);

it('preserves the negative GELU tail through the next projection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const program = new MobileSAMProgram();
  const input = mobileSAMPort('input', 1, 'float32');
  const activated = projectMobileSAM(program, 'mask_decoder.activation', input, 1, 1, 1, 'gelu');
  const result = projectMobileSAM(program, 'mask_decoder.amplify', activated, 1, 1, 1);
  const weightGroup = program.weightGroups.get('mask_decoder')!;
  const weights = new Float32Array(weightGroup.length);
  weights[program.weights.get('mask_decoder.activation.weight')!.offset] = 1;
  weights[program.weights.get('mask_decoder.amplify.weight')!.offset] = 1e8;
  const bindings: MobileSAMBindings = {
    input: harness.floats([-6]),
    [weightGroup.name]: harness.floats(weights)
  };
  publish(program, harness, bindings, result);
  // Exact GELU at -6, amplified by the second projection. Allow for the erf polynomial.
  expect((await runKernel(harness, program, bindings))['result'][0]).toBeCloseTo(-0.591952587, 2);
}, 120_000);

it.each([
  false,
  true
])('normalizes a finite row whose unscaled square sum would overflow (upscale %s)', async upscale => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const program = new MobileSAMProgram();
  const width = 16;
  const amplitude = 2 ** 62;
  const row = Float32Array.from({length: width}, (_, channel) =>
    channel % 2 === 0 ? amplitude : -amplitude
  );
  const input = mobileSAMPort('input', upscale ? 1 : width, 'float32');
  const name = 'mask_decoder.test-norm';
  const output = upscale
    ? normalizeMobileSAMUpscaling(
        program,
        name,
        projectMobileSAMUpscaling(
          program,
          'mask_decoder.test-upscale',
          {data: input, side: 1, channels: 1},
          width
        )
      ).data
    : normalizeMobileSAM(program, name, input, width);
  const group = program.weightGroups.get('mask_decoder')!;
  const weights = new Float32Array(group.length);
  const gain = program.weights.get(`${name}.weight`)!;
  weights.fill(1, gain.offset, gain.offset + gain.length);
  if (upscale) {
    const projection = program.weights.get('mask_decoder.test-upscale.weight')!;
    for (let channel = 0; channel < width; channel++)
      weights.fill(
        row[channel],
        projection.offset + channel * 4,
        projection.offset + (channel + 1) * 4
      );
  }
  const bindings: MobileSAMBindings = {
    input: harness.floats(upscale ? [1] : row),
    [group.name]: harness.floats(weights)
  };
  publish(program, harness, bindings, output);
  const values = (await runKernel(harness, program, bindings))['result'];
  for (const [index, value] of values.entries()) {
    const positive = index % 2 === 0;
    expect(value).toBeCloseTo(
      upscale ? (positive ? 0.841344746 : -0.158655254) : positive ? 1 : -1,
      6
    );
  }
}, 120_000);

function replayFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const bind = <Format extends 'float32' | 'uint32'>(buffer: Buffer, format: Format) => {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {
        id: `replay-port-${buffers.length}`,
        byteLength: buffer.byteLength,
        usage: buffer.usage
      },
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length: buffer.byteLength / 4})};
  };
  const {grid} = fixture;
  const configuration = SYNTHETIC_MOBILE_SAM_CONFIGURATION;
  const prompts = fixture.cases[0];
  const points = bind(
    createInputBuffer(device, Float32Array.from(prompts.points.flat())),
    'float32'
  );
  const labels = bind(createInputBuffer(device, Uint32Array.from(prompts.labels)), 'uint32');
  const box = bind(createInputBuffer(device, Float32Array.from(prompts.box!)), 'float32');
  const embedding = bind(
    createInputBuffer(device, Float32Array.from(fixture.embedding)),
    'float32'
  );
  const certificate = bind(createInputBuffer(device, Uint32Array.of(1)), 'uint32');
  const weights = Object.fromEntries(
    Object.entries(getSyntheticMobileSAMWeights().groups).map(([name, data]) => [
      name,
      bind(createInputBuffer(device, data), 'float32').view
    ])
  );
  const sizes = getMobileSAMOutputSizes(grid, prompts.labels.length, true, true, configuration);
  const complete = bind(createOutputBuffer(device, 1), 'uint32');
  const outputs = {
    lowResolutionLogits: bind(createOutputBuffer(device, sizes.lowResolutionLogits), 'float32'),
    maskLogits: bind(createOutputBuffer(device, sizes.maskLogits), 'float32'),
    iou: bind(createOutputBuffer(device, sizes.iou), 'float32'),
    promptEmbedding: bind(createOutputBuffer(device, sizes.promptEmbedding), 'float32')
  };
  graph.add(
    new GPUImageSegmentAnything({
      stage: 'decode',
      device,
      grid,
      configuration,
      weights,
      embedding: embedding.view,
      inputStatus: {complete: certificate.view},
      points: {count: prompts.labels.length, coordinates: points.view, labels: labels.view},
      box: box.view,
      multimask: true,
      output: {
        lowResolutionLogits: outputs.lowResolutionLogits.view,
        maskLogits: outputs.maskLogits.view,
        iou: outputs.iou.view,
        promptEmbedding: outputs.promptEmbedding.view,
        status: {complete: complete.view}
      }
    })
  );
  return {graph, buffers, outputs, complete, labels, box, embedding, certificate, prompts};
}

it('rewrites all decoder outputs on replay after invalid prompts, embeddings and certificates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, buffers, outputs, complete, labels, box, embedding, certificate, prompts} =
    replayFixture(device);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    compiled = graph.compile();
    const run = async (expectedComplete: number) => {
      submitGraph(device, compiled!);
      expect(await readUint32(complete.buffer)).toEqual([expectedComplete]);
      return Promise.all(Object.values(outputs).map(({buffer}) => readFloat32(buffer)));
    };
    const valid = await run(1);
    expect(valid.every(values => values.every(Number.isFinite))).toBe(true);
    const expectInvalid = async () => {
      for (const values of await run(0)) expect(values.every(Number.isNaN)).toBe(true);
    };

    labels.buffer.write(Uint32Array.of(2));
    await expectInvalid();
    labels.buffer.write(Uint32Array.from(prompts.labels));
    expect(await run(1)).toEqual(valid);

    const [left, top, right, bottom] = prompts.box!;
    box.buffer.write(Float32Array.of(right, top, left, bottom));
    await expectInvalid();
    box.buffer.write(Float32Array.from(prompts.box!));
    expect(await run(1)).toEqual(valid);

    embedding.buffer.write(Float32Array.of(Infinity));
    await expectInvalid();
    embedding.buffer.write(Float32Array.of(fixture.embedding[0]));
    expect(await run(1)).toEqual(valid);

    certificate.buffer.write(Uint32Array.of(0));
    await expectInvalid();
    certificate.buffer.write(Uint32Array.of(1));
    expect(await run(1)).toEqual(valid);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}, 120_000);
