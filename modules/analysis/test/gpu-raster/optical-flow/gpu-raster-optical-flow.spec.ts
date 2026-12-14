// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core';
import {
  GET_QUIET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../src/analysis-core/kernels/wgsl-common';
import {
  GPURasterOpticalFlow,
  GPURasterOpticalFlowOperation,
  getRaftSmallWeightLayout,
  type GPURasterOpticalFlowOutput,
  type GPURasterOpticalFlowProps
} from '../../../src/raster-analysis/optical-flow';
import {resolveRasterOpticalFlowProps} from '../../../src/raster-analysis/optical-flow/gpu-raster-optical-flow';
import {
  RAFT_CORRELATION_LOOKUP_BODY,
  RAFT_CORRELATION_LOOKUP_DECLARATIONS
} from '../../../src/raster-analysis/optical-flow/optical-flow-kernels';
import {createRasterOpticalFlowNodes} from '../../../src/raster-analysis/optical-flow/optical-flow-nodes';
import {
  RAFT_SMALL_CORRELATION_CHANNELS,
  RAFT_SMALL_FEATURE_CHANNELS,
  RAFT_SMALL_HIDDEN_CHANNELS
} from '../../../src/raster-analysis/optical-flow/optical-flow-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import checkpoint from './fixtures/checkpoint-expected.json';
import synthetic from './fixtures/synthetic-expected.json';
import {band, randomWeights, syntheticImages, translatedImage} from './raft-small-test-data';

type RasterHarness = ReturnType<typeof createRasterTimeSeriesHarness>;

function captureStage(harness: RasterHarness, stage: string, view: GraphDataView<'float32'>) {
  const destination = harness.output(stage, 'float32', view.length);
  return [
    createWGSLKernelNode(harness.graph, {
      id: `read-${stage}`,
      operation: 'InterrogateRaftStage',
      bindings: [
        {name: 'source', view, type: 'f32', access: 'read'},
        {name: 'destination', view: destination, type: 'f32', access: 'read_write'}
      ],
      invocationCount: view.length,
      body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
    })
  ];
}

function outputViews(
  harness: RasterHarness,
  pixels: number,
  history: number
): GPURasterOpticalFlowOutput {
  return {
    flow: {u: harness.output('u', 'float32', pixels), v: harness.output('v', 'float32', pixels)},
    validity: harness.output('validity', 'uint32', pixels),
    perIteration: history
      ? {
          u: harness.output('historyU', 'float32', history * pixels),
          v: harness.output('historyV', 'float32', history * pixels)
        }
      : undefined,
    status: {
      complete: harness.output('complete', 'uint32', 1),
      iterationCount: harness.output('iterationCount', 'uint32', 1),
      converged: harness.output('converged', 'uint32', 1),
      iterationLimitReached: harness.output('iterationLimitReached', 'uint32', 1)
    }
  };
}

function decodeFloat32(encoded: string): Float32Array {
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  return Float32Array.from({length: bytes.byteLength / 4}, (_, index) =>
    view.getFloat32(4 * index, true)
  );
}

function expectClose(
  values: ArrayLike<number>,
  expected: ArrayLike<number>,
  absoluteTolerance: number,
  relativeTolerance: number,
  stage: string
) {
  expect(values.length, stage).toBe(expected.length);
  let worstRatio = 0;
  let worstIndex = 0;
  for (let index = 0; index < expected.length; index++) {
    const difference = Math.abs(values[index] - expected[index]);
    const limit = absoluteTolerance + Math.abs(expected[index]) * relativeTolerance;
    const ratio = Number.isFinite(difference) ? difference / limit : Infinity;
    if (ratio > worstRatio) {
      worstRatio = ratio;
      worstIndex = index;
    }
  }
  expect(
    worstRatio,
    `${stage} at ${worstIndex}: GPU ${values[worstIndex]}, reference ${expected[worstIndex]}`
  ).toBeLessThanOrEqual(1);
}

it('matches NumPy float64 at each RAFT stage with deterministic small weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const {width, height, iterations, stages} = synthetic;
  const layout = getRaftSmallWeightLayout();
  const {first, second} = syntheticImages(width, height);
  const props: GPURasterOpticalFlowProps = {
    grid: {width, height},
    first: [
      band(harness.floats(first[0])),
      band(harness.floats(first[1])),
      band(harness.floats(first[2]))
    ],
    second: [band(harness.floats(second))],
    normalization: 'zero-to-one',
    weights: {values: harness.floats(randomWeights(layout)), layout},
    maximumIterations: iterations,
    output: outputViews(harness, width * height, iterations)
  };
  const plan = resolveRasterOpticalFlowProps(props);
  const result = await harness.run({
    getCommandNodes(graph) {
      return createRasterOpticalFlowNodes(graph, plan, (stage, view) =>
        Object.hasOwn(stages, stage) ? captureStage(harness, stage, view) : []
      );
    }
  });
  for (const [stage, encoded] of Object.entries(stages)) {
    expectClose(result[stage], decodeFloat32(encoded), 3e-4, 3e-4, stage);
  }
  for (const name of ['u', 'v', 'historyU', 'historyV'] as const) {
    expectClose(result[name], decodeFloat32(synthetic[name]), 6e-4, 3e-4, name);
  }
  expect(result['validity']).toEqual(new Array(width * height).fill(1));
  expect(result['complete']).toEqual([1]);
  expect(result['iterationCount']).toEqual([iterations]);
  expect(result['iterationLimitReached']).toEqual([1]);
  expect(result['converged']).toEqual([0]);
}, 120_000);

it.each([
  {name: 'large finite values', bias: 2 ** 68, weight: 2 ** 50, low: 0, positive: 1},
  {
    name: 'a mean between float32 values',
    bias: 2 ** 24,
    weight: 2,
    low: 0,
    positive: 1 / Math.sqrt(1 + 1e-5)
  },
  {
    name: 'a finite variance with an overflowing second moment',
    bias: 0,
    weight: 2 ** 60,
    low: -1,
    positive: 1
  }
])('normalizes a feature channel with $name', async ({bias, weight, low, positive}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const width = 64;
  const height = 64;
  const pixels = width * height;
  const layout = getRaftSmallWeightLayout();
  const weights = new Float32Array(layout.elementCount);
  const tensors = layout.tensors;
  weights[tensors['feature_encoder.convnormrelu.0.weight'].offset + 3 * 7 + 3] = weight;
  weights[tensors['feature_encoder.convnormrelu.0.bias'].offset] = bias;
  // The center taps sample even input columns. The feature channel alternates at that stride.
  const image = harness.floats(
    Float32Array.from({length: pixels}, (_, index) => ((index % width) % 4 < 2 ? low : 1))
  );
  const plan = resolveRasterOpticalFlowProps({
    grid: {width, height},
    first: [band(image)],
    second: [band(image)],
    normalization: 'minus-one-to-one',
    weights: {values: harness.floats(weights), layout},
    maximumIterations: 1,
    output: outputViews(harness, pixels, 0)
  });
  const result = await harness.run({
    getCommandNodes(graph) {
      return createRasterOpticalFlowNodes(graph, plan, (stage, view) =>
        stage === 'firstStem' ? captureStage(harness, stage, view) : []
      );
    }
  });
  const channel = result['firstStem'].filter((_, index) => index % 32 === 0);
  const expectedChannel = Float32Array.from({length: pixels / 4}, (_, index) =>
    index % 2 === 0 ? 0 : positive
  );
  expectClose(channel, expectedChannel, 1e-6, 0, 'first stem channel');
}, 120_000);

it('preserves large constant correlations and saturates opposite ConvGRU update logits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const width = 64;
  const height = 64;
  const pixels = width * height;
  const layout = getRaftSmallWeightLayout();
  const weights = new Float32Array(layout.elementCount);
  const tensors = layout.tensors;
  weights[tensors['feature_encoder.conv.bias'].offset] = 2 ** 65;
  weights.set([0.25, 0.25], tensors['context_encoder.conv.bias'].offset);
  weights.set([-100, 100], tensors['update_block.recurrent_block.convgru1.convz.bias'].offset);
  weights.set([-0.5, -0.5], tensors['update_block.recurrent_block.convgru1.convq.bias'].offset);
  const image = harness.floats(new Float32Array(pixels));
  const plan = resolveRasterOpticalFlowProps({
    grid: {width, height},
    first: [band(image)],
    second: [band(image)],
    normalization: 'minus-one-to-one',
    weights: {values: harness.floats(weights), layout},
    maximumIterations: 1,
    output: outputViews(harness, pixels, 0)
  });
  const result = await harness.run({
    getCommandNodes(graph) {
      return createRasterOpticalFlowNodes(graph, plan, (stage, view) =>
        stage === 'firstHidden' || stage.startsWith('correlation')
          ? captureStage(harness, stage, view)
          : []
      );
    }
  });
  const expectedCorrelation = 2 ** 130 / Math.sqrt(RAFT_SMALL_FEATURE_CHANNELS);
  for (const level of [0, 1, 2, 3]) {
    const stage = `correlation${level}`;
    const expectedLength = 64 * (8 >> level) ** 2;
    expectClose(
      result[stage],
      new Float32Array(expectedLength).fill(expectedCorrelation),
      0,
      2e-6,
      stage
    );
  }
  const hidden = result['firstHidden'];
  const firstChannel = hidden.filter((_, index) => index % RAFT_SMALL_HIDDEN_CHANNELS === 0);
  const secondChannel = hidden.filter((_, index) => index % RAFT_SMALL_HIDDEN_CHANNELS === 1);
  expectClose(firstChannel, new Float32Array(64).fill(Math.tanh(0.25)), 1e-6, 0, 'closed gate');
  expectClose(secondChannel, new Float32Array(64).fill(Math.tanh(-0.5)), 1e-6, 0, 'open gate');
}, 120_000);

it('samples distinct cells of a 2×2 coarsest correlation plane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  // A 16×16 level zero (128×128 image) gives each query a 2×2 coarsest target plane.
  const destination = harness.output('lookup', 'float32', 2 * RAFT_SMALL_CORRELATION_CHANNELS);
  const sources = {
    levelZero: new Float32Array(2 * 16 ** 2),
    levelOne: new Float32Array(2 * 8 ** 2),
    levelTwo: new Float32Array(2 * 4 ** 2),
    levelThree: [1, 3, 7, 15, 20, 40, 60, 100],
    coordinates: [2, 4, 8, 8]
  };
  const bindings = Object.entries(sources).map(([name, values]) => ({
    name,
    view: harness.floats(values),
    type: 'f32' as const,
    access: 'read' as const
  }));
  const result = await harness.run({
    getCommandNodes(graph) {
      return [
        createWGSLKernelNode(graph, {
          id: 'raft-coarsest-lookup',
          operation: 'InterrogateRaftStage',
          bindings: [
            ...bindings,
            {name: 'destination', view: destination, type: 'f32', access: 'read_write'}
          ],
          invocationCount: destination.length,
          constants: {LEVEL_ZERO_WIDTH: 16, LEVEL_ZERO_HEIGHT: 16},
          declarations:
            IS_FINITE_VALUE_WGSL + GET_QUIET_NAN_WGSL + RAFT_CORRELATION_LOOKUP_DECLARATIONS,
          body: RAFT_CORRELATION_LOOKUP_BODY
        })
      ];
    }
  });
  const lookup = result['lookup'];
  const coarsestCenter = 3 * 49 + 24;
  // Query zero samples (0.25, 0.5), and its y−1 neighbor includes zero padding.
  expect(lookup[coarsestCenter]).toBeCloseTo(5.25, 6);
  expect(lookup[coarsestCenter - 1]).toBeCloseTo(0.75, 6);
  // Query one samples (1, 1) in its own target plane.
  expect(lookup[RAFT_SMALL_CORRELATION_CHANNELS + coarsestCenter]).toBe(100);
});

it('replays valid, masked, and valid frames and counts executed refinements', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const width = 64;
  const height = 64;
  const pixels = width * height;
  const buffers: Buffer[] = [];
  const importRows = <Format extends 'float32' | 'uint32'>(
    name: string,
    buffer: Buffer,
    format: Format
  ) => {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length: buffer.byteLength / 4});
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    return {buffer, view: importRows(name, buffer, format)};
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const layout = getRaftSmallWeightLayout();
    const weights = new Float32Array(layout.elementCount);
    const tensors = layout.tensors;
    const headBias = tensors['update_block.flow_head.conv1.bias'].offset;
    const finalWeights = tensors['update_block.flow_head.conv2.weight'].offset;
    weights[headBias] = weights[headBias + 1] = 1;
    weights[tensors['update_block.flow_head.conv2.bias'].offset] = 1;
    // These center taps cancel. Adding the unit bias before the dot product loses it in float32.
    weights[finalWeights + 4] = 2 ** 25;
    weights[finalWeights + 9 + 4] = -(2 ** 25);
    const mask = new Uint32Array(pixels).fill(1);
    const maskBuffer = createInputBuffer(device, mask);
    const maskView = importRows('mask', maskBuffer, 'uint32');
    const image = importRows(
      'image',
      createInputBuffer(device, new Float32Array(pixels)),
      'float32'
    );
    const finalU = output('u', 'float32', pixels);
    const finalV = output('v', 'float32', pixels);
    const historyU = output('history-u', 'float32', pixels);
    const historyV = output('history-v', 'float32', pixels);
    const validity = output('validity', 'uint32', pixels);
    const complete = output('complete', 'uint32', 1);
    const iterationCount = output('iteration-count', 'uint32', 1);
    const converged = output('converged', 'uint32', 1);
    const iterationLimitReached = output('iteration-limit-reached', 'uint32', 1);
    graph.add(
      new GPURasterOpticalFlow({
        grid: {width, height},
        first: [band(image, maskView)],
        second: [band(image)],
        normalization: 'minus-one-to-one',
        weights: {
          values: importRows('weights', createInputBuffer(device, weights), 'float32'),
          layout
        },
        maximumIterations: 1,
        output: {
          flow: {u: finalU.view, v: finalV.view},
          perIteration: {u: historyU.view, v: historyV.view},
          validity: validity.view,
          status: {
            complete: complete.view,
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view
          }
        }
      })
    );
    compiled = graph.compile();
    for (const valid of [true, false, true]) {
      mask[width + 3] = Number(valid);
      maskBuffer.write(mask);
      submitGraph(device, compiled);
      for (const [destination, displacement] of [
        [finalU, 8],
        [historyU, 8],
        [finalV, 0],
        [historyV, 0]
      ] as const) {
        const data = await readFloat32(destination.buffer);
        expect(data).toHaveLength(pixels);
        expect(data.every(value => (valid ? value === displacement : Number.isNaN(value)))).toBe(
          true
        );
      }
      expect(await readUint32(validity.buffer)).toEqual(new Array(pixels).fill(Number(valid)));
      expect(await readUint32(complete.buffer)).toEqual([Number(valid)]);
      expect(await readUint32(iterationCount.buffer)).toEqual([Number(valid)]);
      expect(await readUint32(converged.buffer)).toEqual([0]);
      expect(await readUint32(iterationLimitReached.buffer)).toEqual([Number(valid)]);
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
}, 120_000);

it('publishes NaN and gates all refinements for a fully finite image with a masked sample', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 64;
  const height = 64;
  const pixels = width * height;
  const iterations = 1;
  const layout = getRaftSmallWeightLayout();
  const image = new Float32Array(pixels).fill(0.5);
  const validity = new Uint32Array(pixels).fill(1);
  validity[width + 3] = 0;
  const result = await runOperationGraph(device, {
    inputs: {
      image: {format: 'float32', values: image},
      mask: {format: 'uint32', values: validity},
      weights: {format: 'float32', values: new Float32Array(layout.elementCount)}
    },
    operations: [
      new GPURasterOpticalFlowOperation({
        grid: {width, height},
        first: [{values: 'image', validity: 'mask'}],
        second: [{values: 'image'}],
        normalization: 'zero-to-one',
        weights: {values: 'weights', layout},
        maximumIterations: iterations,
        output: {
          flow: {u: 'u', v: 'v'},
          validity: 'validity',
          perIteration: {u: 'historyU', v: 'historyV'},
          status: {
            complete: 'complete',
            iterationCount: 'iterationCount',
            iterationLimitReached: 'iterationLimitReached',
            converged: 'converged'
          }
        }
      })
    ],
    outputs: [
      'u',
      'v',
      'validity',
      'historyU',
      'historyV',
      'complete',
      'iterationCount',
      'iterationLimitReached',
      'converged'
    ]
  });
  for (const name of ['u', 'v', 'historyU', 'historyV']) {
    expect(result[name]).toHaveLength(pixels);
    expect(result[name].every(Number.isNaN)).toBe(true);
  }
  expect(Array.from(result['validity'])).toEqual(new Array(pixels).fill(0));
  expect(Array.from(result['complete'])).toEqual([0]);
  expect(Array.from(result['iterationCount'])).toEqual([0]);
  expect(Array.from(result['iterationLimitReached'])).toEqual([0]);
  expect(Array.from(result['converged'])).toEqual([0]);
}, 120_000);

const checkpointPath: string | undefined = import.meta.env['VITE_RAFT_SMALL_WEIGHTS'];

it.runIf(Boolean(checkpointPath))(
  'matches checkpoint flow from NumPy and recovers a signed RGB translation',
  async () => {
    const path = checkpointPath!;
    const encoded = path.split('/').map(encodeURIComponent).join('/');
    const url = path.startsWith('/') ? `/@fs${encoded}` : `/${encoded}`;
    const response = await fetch(url);
    expect(response.ok, `RAFT checkpoint at ${url}`).toBe(true);
    const bytes = await response.arrayBuffer();
    const hash = await crypto.subtle.digest('SHA-256', bytes);
    expect(
      Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, '0')).join('')
    ).toBe(checkpoint.sha256);
    const layout = getRaftSmallWeightLayout();
    expect(bytes.byteLength).toBe(4 * layout.elementCount);
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRasterTimeSeriesHarness(device);
    const {width, height, iterations, translation} = checkpoint;
    const image = (horizontal: number, vertical: number) => {
      const [red, green, blue] = translatedImage(width, height, horizontal, vertical);
      for (const channel of [red, green, blue]) {
        expect(channel.every(value => Number.isFinite(value) && value >= -1 && value <= 1)).toBe(
          true
        );
      }
      return [
        band(harness.floats(red)),
        band(harness.floats(green)),
        band(harness.floats(blue))
      ] as const;
    };
    const result = await harness.run(
      new GPURasterOpticalFlow({
        grid: {width, height},
        first: image(0, 0),
        second: image(translation[0], translation[1]),
        normalization: 'minus-one-to-one',
        weights: {values: harness.floats(new Float32Array(bytes)), layout},
        output: outputViews(harness, width * height, 0)
      })
    );
    expect(result['iterationCount']).toEqual([iterations]);
    expect(result['complete']).toEqual([1]);
    for (const [component, name] of ['u', 'v'].entries()) {
      const expected = component === 0 ? checkpoint.u : checkpoint.v;
      const flow = result[name];
      expect(flow).toHaveLength(expected.length);
      expectClose(
        expected.indices.map(index => flow[index]),
        expected.values,
        4e-2,
        1e-3,
        name
      );
      const interior: number[] = [];
      for (let row = 24; row < height - 24; row++) {
        interior.push(...flow.slice(row * width + 24, (row + 1) * width - 24));
      }
      interior.sort((first, second) => first - second);
      const center = interior.length / 2;
      const median = (interior[center - 1] + interior[center]) / 2;
      expect(Math.abs(median - translation[component]), name).toBeLessThan(0.6);
      expect(Math.abs(median - checkpoint.referenceMedian[component]), name).toBeLessThan(0.04);
    }
  },
  180_000
);
