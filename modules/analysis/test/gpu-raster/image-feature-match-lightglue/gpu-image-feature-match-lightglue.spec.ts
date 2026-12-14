// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import type {Buffer, Device} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createWGSLKernelNode, getWGSLKernelBinding} from '../../../src/analysis-core/index';
import {
  GPUImageFeatureMatchLightGlue,
  GPUImageFeatureMatchLightGlueOperation,
  type GPUImageFeatureMatchLightGlueProps,
  getGPUImageFeatureMatchLightGlueParameterValues,
  readGPUImageFeatureMatchLightGlueSafetensors,
  type GPUImageFeatureMatchLightGlueWeightValues
} from '../../../src/raster-analysis/image-feature-match-lightglue/index';
import {resolveLightGlueProps} from '../../../src/raster-analysis/image-feature-match-lightglue/gpu-image-feature-match-lightglue';
import {
  createImageFeatureMatchLightGlueNodes,
  makeLightGlueCommands
} from '../../../src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-nodes';
import {alikedNormalizeRow} from '../../../src/raster-analysis/image-feature-match-lightglue/aliked-kernels';
import {matchLightGlue} from '../../../src/raster-analysis/image-feature-match-lightglue/lightglue-nodes';
import {
  LIGHTGLUE_ASSIGNMENT_WEIGHTS,
  LIGHTGLUE_LAYER_WEIGHTS,
  LIGHTGLUE_PROJECTION_WEIGHTS
} from '../../../src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {type OperationGraphInput, runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {extractAlikedOnCPU} from './aliked-reference';
import {matchLightGlueOnCPU} from './lightglue-reference';
import {
  band,
  getAdaptiveFixture,
  getFlatScoreFixtureWeights,
  getReplayFixtureWeights,
  homographyImage,
  outputViews,
  randomWeights,
  texturedPlane,
  zeroWeights
} from './lightglue-test-data';

type Harness = ReturnType<typeof createRasterTimeSeriesHarness>;

function upload(harness: Harness, weights: GPUImageFeatureMatchLightGlueWeightValues) {
  return {
    aliked: harness.floats(weights.aliked),
    projection: harness.floats(weights.projection),
    layers: weights.layers.map(values => harness.floats(values)),
    assignment: harness.floats(weights.assignment)
  };
}

function createProps(
  harness: Harness,
  input: {width: number; height: number; planes: readonly Float32Array[]}[],
  weights: GPUImageFeatureMatchLightGlueWeightValues,
  parameters: Float32Array,
  capacity: number,
  matchCapacity = capacity
) {
  function image(index: number): GPUImageFeatureMatchLightGlueProps['first'] {
    const {width, height, planes} = input[index];
    const first = band(harness.floats(planes[0]));
    return {
      grid: {width, height},
      bands:
        planes.length === 1
          ? [first]
          : [first, band(harness.floats(planes[1])), band(harness.floats(planes[2]))]
    };
  }
  return {
    first: image(0),
    second: image(1),
    keypointCount: capacity,
    maximumIterations: weights.layers.length,
    weights: upload(harness, weights),
    parameters: harness.floats(parameters),
    output: outputViews(harness.output, capacity, matchCapacity)
  } satisfies GPUImageFeatureMatchLightGlueProps;
}

function compare(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance: number,
  label: string
) {
  expect(actual.length, label).toBe(expected.length);
  let maximum = 0;
  for (let index = 0; index < expected.length; index++) {
    maximum = Math.max(maximum, Math.abs(actual[index] - expected[index]));
  }
  expect(maximum, label).toBeLessThanOrEqual(tolerance);
}

function expectMatches(
  result: Record<string, number[]>,
  expected: ReturnType<typeof matchLightGlueOnCPU>,
  matchCapacity: number,
  complete: boolean
) {
  const pairs = expected.pairs.slice(0, matchCapacity);
  expect(result['matches.count']).toEqual([pairs.length]);
  expect(result['matches.requiredCount']).toEqual([expected.pairs.length]);
  expect(result['matches.overflow']).toEqual([Number(expected.pairs.length > matchCapacity)]);
  expect(result['matches.iterationCount']).toEqual([expected.iterationCount]);
  expect(result['matches.converged']).toEqual([Number(expected.converged)]);
  expect(result['matches.iterationLimitReached']).toEqual([Number(expected.iterationLimitReached)]);
  expect(result['matches.complete']).toEqual([Number(complete)]);
  expect(result['matches.leftRows'].slice(0, pairs.length)).toEqual(
    pairs.map(pair => pair.leftRow)
  );
  expect(result['matches.rightRows'].slice(0, pairs.length)).toEqual(
    pairs.map(pair => pair.rightRow)
  );
  compare(
    result['matches.scores'].slice(0, pairs.length),
    pairs.map(pair => pair.score),
    2e-5,
    'match scores'
  );
}

it('compares ALIKED deformable, score and descriptor stages and LightGlue attention, norm and assignment against CPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const capacity = 3;
  const inputs = [
    {width: 21, height: 19, planes: [texturedPlane(21, 19, 0.8)]},
    {width: 19, height: 23, planes: [0.1, 1.8, 2.7].map(phase => texturedPlane(19, 23, phase))}
  ];
  const weights = randomWeights(1);
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0});
  const props = createProps(harness, inputs, weights, parameters, capacity);
  const reference = inputs.map(image =>
    extractAlikedOnCPU(
      image.planes,
      image.width,
      image.height,
      weights.aliked,
      capacity,
      parameters[0]
    )
  );
  const matches = matchLightGlueOnCPU(
    [
      {...inputs[0], ...reference[0]},
      {...inputs[1], ...reference[1]}
    ],
    weights,
    parameters
  );
  const plan = resolveLightGlueProps(props);
  const result = await harness.run({
    getCommandNodes: graph =>
      createImageFeatureMatchLightGlueNodes(graph, plan, (name, view) => {
        const target = harness.output(name, view.format, view.length);
        return [
          createWGSLKernelNode(graph, {
            id: `observe-${name}`,
            operation: 'ObserveLightGlue',
            invocationCount: view.length,
            bindings: [
              getWGSLKernelBinding('source', view),
              getWGSLKernelBinding('destination', target, 'read_write')
            ],
            body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
          })
        ];
      })
  });
  for (const [index, side] of ['first', 'second'].entries()) {
    const expected = reference[index];
    const count = expected.scores.length;
    expect(count).toBeGreaterThan(1);
    expect(result[`${side}.count`]).toEqual([count]);
    expect(result[`${side}.requiredCount`]).toEqual([expected.requiredCount]);
    expect(result[`${side}.overflow`]).toEqual([Number(expected.requiredCount > capacity)]);
    expect(result[`${side}.invalidCount`]).toEqual([0]);
    expect(result[`${side}.validity`].slice(0, count)).toEqual(Array.from(expected.validity));
    compare(
      result[`${side}.coordinates`].slice(0, 2 * count),
      expected.coordinates,
      3e-4,
      `${side} coordinates`
    );
    compare(result[`${side}.scores`].slice(0, count), expected.scores, 2e-5, `${side} scores`);
    compare(
      result[`${side}.descriptors`].slice(0, 128 * count),
      expected.descriptors,
      4e-4,
      `${side} descriptors`
    );
    for (const [name, values] of Object.entries(expected.trace)) {
      compare(result[`${side}-${name}`].slice(0, values.length), values, 3e-4, `${side}-${name}`);
    }
  }
  for (const [name, values] of Object.entries(matches.trace)) {
    compare(result[name].slice(0, values.length), values, 4e-4, name);
  }
  expectMatches(result, matches, capacity, false);
}, 90_000);

for (const early of [true, false]) {
  it(early
    ? 'stops at the confident depth and uses its assignment head'
    : 'prunes confident unmatchable rows and preserves original indices in the next round', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRasterTimeSeriesHarness(device);
    const {first, second, weights} = getAdaptiveFixture(early);
    const thresholds = getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0});
    const expected = matchLightGlueOnCPU([first, second], weights, thresholds);
    const capacity = 3;
    const matchCapacity = 1;
    const inputs = [first, second].map(image => ({
      width: image.width,
      height: image.height,
      planes: [new Float32Array(image.width * image.height)]
    }));
    const props = createProps(harness, inputs, weights, thresholds, capacity, matchCapacity);
    const plan = resolveLightGlueProps(props);
    const features = [first, second].map(feature => ({
      coordinates: harness.floats(feature.coordinates),
      descriptors: harness.floats(feature.descriptors),
      validity: harness.integers(feature.validity),
      invalidCount: harness.integers([0])
    }));
    const result = await harness.run({
      getCommandNodes(graph) {
        const commands = makeLightGlueCommands(graph, plan.id);
        matchLightGlue(commands, plan, [features[0], features[1]]);
        return commands.nodes;
      }
    });
    expect(expected.iterationCount).toBe(early ? 1 : 2);
    expectMatches(result, expected, matchCapacity, early && expected.pairs.length <= matchCapacity);
  }, 90_000);
}

it('lowers the graph operation and withholds matches when a band contains a masked pixel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 7, height: 7};
  const pixels = new Float32Array(7 * 7);
  const validity = new Uint32Array(pixels.length).fill(1);
  validity[10] = 0;
  const weights = zeroWeights(1);
  const inputs: Record<string, OperationGraphInput> = {
    pixels: {format: 'float32', values: pixels},
    mask: {format: 'uint32', values: validity},
    parameters: {format: 'float32', values: getGPUImageFeatureMatchLightGlueParameterValues()},
    aliked: {format: 'float32', values: weights.aliked},
    projection: {format: 'float32', values: weights.projection},
    layer: {format: 'float32', values: weights.layers[0]},
    assignment: {format: 'float32', values: weights.assignment}
  };
  function countNames(side: string) {
    return {
      count: `${side}.count`,
      requiredCount: `${side}.requiredCount`,
      overflow: `${side}.overflow`
    };
  }
  function featureNames(side: string) {
    return {
      coordinates: `${side}.coordinates`,
      scores: `${side}.scores`,
      descriptors: `${side}.descriptors`,
      validity: `${side}.validity`,
      status: {...countNames(side), invalidCount: `${side}.invalidCount`}
    };
  }
  const operation = new GPUImageFeatureMatchLightGlueOperation({
    first: {grid, bands: [{values: 'pixels', validity: 'mask'}]},
    second: {grid, bands: [{values: 'pixels'}]},
    keypointCount: 2,
    matchCapacity: 1,
    maximumIterations: 1,
    weights: {
      aliked: 'aliked',
      projection: 'projection',
      layers: ['layer'],
      assignment: 'assignment'
    },
    parameters: 'parameters',
    output: {
      first: featureNames('first'),
      second: featureNames('second'),
      matches: {
        leftRows: 'left',
        rightRows: 'right',
        scores: 'scores',
        status: {
          ...countNames('matches'),
          complete: 'complete',
          iterationCount: 'iterations',
          converged: 'converged',
          iterationLimitReached: 'limit'
        }
      }
    }
  });
  const result = await runOperationGraph(device, {
    inputs,
    operations: [operation],
    outputs: [
      'first.invalidCount',
      'first.count',
      'matches.count',
      'iterations',
      'limit',
      'complete',
      'converged'
    ]
  });
  expect(result['first.invalidCount'][0]).toBe(1);
  expect(result['first.count'][0]).toBe(0);
  expect(result['matches.count'][0]).toBe(0);
  expect(result['iterations'][0]).toBe(0);
  expect(result['limit'][0]).toBe(0);
  expect(result['converged'][0]).toBe(1);
  expect(result['complete'][0]).toBe(0);
}, 90_000);

const modelsUrl: string | undefined = import.meta.env['VITE_RIGI_LIGHTGLUE_MODELS_URL'];
it.skipIf(!modelsUrl)(
  'matches a projectively warped image with pretrained ALIKED and LightGlue',
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const base = new URL(modelsUrl as string, window.location.href);
    async function checkpoint(name: string) {
      const response = await fetch(new URL(name, base));
      expect(response.ok, name).toBe(true);
      return response.arrayBuffer();
    }
    const [aliked, lightGlue] = await Promise.all([
      checkpoint('aliked-n16.dc5fb7d3.safetensors'),
      checkpoint('lightglue-aliked.f35aee62.safetensors')
    ]);
    const weights = readGPUImageFeatureMatchLightGlueSafetensors(aliked, lightGlue);
    const size = 96;
    const {image, warped, project} = homographyImage(size);
    const inputs = [image, warped].map(plane => ({width: size, height: size, planes: [plane]}));
    const harness = createRasterTimeSeriesHarness(device);
    const capacity = 64;
    const parameters = getGPUImageFeatureMatchLightGlueParameterValues();
    const props = createProps(harness, inputs, weights, parameters, capacity);
    const result = await harness.run(new GPUImageFeatureMatchLightGlue(props));
    const count = result['matches.count'][0];
    expect(count).toBeGreaterThanOrEqual(6);
    expect(new Set(result['matches.leftRows'].slice(0, count)).size).toBe(count);
    expect(new Set(result['matches.rightRows'].slice(0, count)).size).toBe(count);
    let inliers = 0;
    for (let index = 0; index < count; index++) {
      const left = result['matches.leftRows'][index] * 2;
      const right = result['matches.rightRows'][index] * 2;
      const [x, y] = project(
        result['first.coordinates'][left],
        result['first.coordinates'][left + 1]
      );
      const error = Math.hypot(
        x - result['second.coordinates'][right],
        y - result['second.coordinates'][right + 1]
      );
      if (error <= 2) inliers++;
    }
    expect(inliers / count).toBeGreaterThanOrEqual(0.75);
  },
  120_000
);

it('merges rotary attention tiles across 66 active rows with unequal exponential scales', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const capacity = 67;
  const image = {width: 9, height: 9, planes: [new Float32Array(81)]};
  const weights = zeroWeights(1);
  weights.projection[LIGHTGLUE_PROJECTION_WEIGHTS.get('input_proj.weight').offset] = 1;
  const projection = LIGHTGLUE_LAYER_WEIGHTS[0].get('transformers.0.self_attn.Wqkv.weight').offset;
  weights.layers[0][projection] = 8;
  weights.layers[0][projection + 256 * 256] = 8;
  weights.layers[0][projection + 512 * 256] = 1;
  const props = createProps(
    harness,
    [image, image],
    weights,
    getGPUImageFeatureMatchLightGlueParameterValues(),
    capacity
  );
  const plan = resolveLightGlueProps(props);
  const firstValues = new Float32Array(capacity * 128);
  firstValues[0] = 1;
  firstValues[64 * 128] = 0.5;
  firstValues[65 * 128] = 0.75;
  firstValues[66 * 128] = 1; // A high-similarity inactive tail must have no effect.
  const coordinates = harness.floats(new Float32Array(capacity * 2));
  const invalidCount = harness.integers([0]);
  const firstValidity = new Uint32Array(capacity - 1).fill(1);
  const secondValidity = new Uint32Array(capacity);
  secondValidity[0] = 1;
  const result = await harness.run({
    getCommandNodes(graph) {
      const commands = makeLightGlueCommands(graph, plan.id, (stage, view) => {
        if (stage !== 'layer-0-self-context-0') return [];
        const output = harness.output(stage, 'float32', 1);
        return [
          createWGSLKernelNode(graph, {
            id: 'observe-first-attention-row',
            operation: 'ObserveLightGlue',
            invocationCount: 1,
            bindings: [
              getWGSLKernelBinding('source', view),
              getWGSLKernelBinding('destination', output, 'read_write')
            ],
            body: 'destination[destinationOffset] = source[sourceOffset];'
          })
        ];
      });
      matchLightGlue(commands, plan, [
        {
          coordinates,
          invalidCount,
          descriptors: harness.floats(firstValues),
          validity: harness.integers(Uint32Array.of(...firstValidity, 0))
        },
        {
          coordinates,
          invalidCount,
          descriptors: harness.floats(new Float32Array(firstValues.length)),
          validity: harness.integers(secondValidity)
        }
      ]);
      return commands.nodes;
    }
  });
  const expected =
    (Math.exp(8) + Math.exp(4) / 2 + 0.75 * Math.exp(6)) /
    (Math.exp(8) + 63 + Math.exp(4) + Math.exp(6));
  expect(result['layer-0-self-context-0'][0]).toBeCloseTo(expected, 5);
}, 90_000);

function observeStage(harness: Harness, name: string, view: GraphDataView<'float32' | 'uint32'>) {
  const destination = harness.output(name, view.format, view.length);
  return [
    createWGSLKernelNode(harness.graph, {
      id: `observe-${name}`,
      operation: 'ObserveLightGlue',
      invocationCount: view.length,
      bindings: [
        getWGSLKernelBinding('source', view),
        getWGSLKernelBinding('destination', destination, 'read_write')
      ],
      body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
    })
  ];
}

function runPreparedMatcher(
  device: Device,
  weights: GPUImageFeatureMatchLightGlueWeightValues,
  parameters: Float32Array,
  rows: readonly [readonly number[], readonly number[]],
  observe: (stage: string) => boolean = () => false
) {
  const harness = createRasterTimeSeriesHarness(device);
  const capacity = Math.max(...rows.map(side => side.length));
  const image = {width: 9, height: 9, planes: [new Float32Array(81)]};
  const plan = resolveLightGlueProps(
    createProps(harness, [image, image], weights, parameters, capacity)
  );
  const coordinates = harness.floats(new Float32Array(capacity * 2));
  const invalidCount = harness.integers([0]);
  const features = rows.map(values => {
    const descriptors = new Float32Array(capacity * 128);
    values.forEach((value, index) => {
      descriptors[index * 128] = value;
    });
    return {
      coordinates,
      invalidCount,
      descriptors: harness.floats(descriptors),
      validity: harness.integers(
        Uint32Array.from({length: capacity}, (_, index) => Number(index < values.length))
      )
    };
  });
  return harness.run({
    getCommandNodes(graph) {
      const commands = makeLightGlueCommands(graph, plan.id, (name, view) =>
        observe(name) ? observeStage(harness, name, view) : []
      );
      matchLightGlue(commands, plan, [features[0], features[1]]);
      return commands.nodes;
    }
  });
}

it('publishes the same complete confident match at budgets of one and two layers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0.1});
  const rows = [
    [-1, 0.25, 1],
    [1, -1, 0.25]
  ] as const;
  const single = await runPreparedMatcher(
    device,
    getAdaptiveFixture(true, 1).weights,
    parameters,
    rows
  );
  const double = await runPreparedMatcher(
    device,
    getAdaptiveFixture(true, 2).weights,
    parameters,
    rows
  );
  for (const [name, expected] of [
    ['iterationCount', 1],
    ['converged', 1],
    ['iterationLimitReached', 0],
    ['complete', 1],
    ['count', 1],
    ['leftRows', 2],
    ['rightRows', 0]
  ] as const) {
    expect(single[`matches.${name}`][0], name).toBe(expected);
    expect(double[`matches.${name}`][0], name).toBe(expected);
  }
  expect(single['matches.scores'][0]).toBeCloseTo(0.9999754, 6);
  expect(single['matches.scores'][0]).toBe(double['matches.scores'][0]);
}, 90_000);

it.each([
  1, 0.5
])('extracts a non-dyadic flat score map at detection threshold %f', async detectionThreshold => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const image = {width: 7, height: 7, planes: [new Float32Array(49)]};
  const weights = getFlatScoreFixtureWeights();
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues({detectionThreshold});
  const plan = resolveLightGlueProps(createProps(harness, [image, image], weights, parameters, 1));
  const result = await harness.run({
    getCommandNodes: graph =>
      createImageFeatureMatchLightGlueNodes(graph, plan, (name, view) =>
        name === 'first-score' ? observeStage(harness, name, view) : []
      )
  });
  const score = result['first-score'][0];
  expect(score).toBeCloseTo(0.7310585975646973, 7);
  expect(result['first-score']).toEqual(new Array(49).fill(score));
  for (const side of ['first', 'second']) {
    expect(result[`${side}.requiredCount`]).toEqual([detectionThreshold === 1 ? 0 : 9]);
    if (detectionThreshold === 0.5) {
      expect(result[`${side}.validity`]).toEqual([1]);
      expect(result[`${side}.descriptors`][0]).toBeCloseTo(-1, 6);
      expect(result[`${side}.descriptors`].slice(1).every(value => value === 0)).toBe(true);
    }
  }
}, 90_000);

it.each([
  {rows: 1, query: 2 ** 64, value: 3},
  {rows: 2, query: 0, value: 2 ** 127},
  {rows: 65, query: 0, value: 2 ** 127}
])('keeps finite self-attention for $rows equal keys with large logits or values', async ({
  rows,
  query,
  value
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weights = zeroWeights(1);
  const bias = LIGHTGLUE_LAYER_WEIGHTS[0].get('transformers.0.self_attn.Wqkv.bias').offset;
  weights.layers[0][bias] = query;
  weights.layers[0][bias + 256] = query;
  weights.layers[0][bias + 512] = value;
  const result = await runPreparedMatcher(
    device,
    weights,
    getGPUImageFeatureMatchLightGlueParameterValues(),
    [new Array<number>(rows).fill(1), [1]],
    name => name === 'layer-0-self-context-0'
  );
  expect(result['layer-0-self-context-0'][0] / value).toBeCloseTo(1, 6);
}, 90_000);

it('keeps opposite GELU outputs when the hidden row has a large finite variance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weights = zeroWeights(1);
  const layout = LIGHTGLUE_LAYER_WEIGHTS[0];
  const bias = layout.get('transformers.0.self_attn.ffn.0.bias');
  const gain = layout.get('transformers.0.self_attn.ffn.1.weight');
  for (let column = 0; column < bias.length; column++) {
    weights.layers[0][bias.offset + column] = (column % 2 === 0 ? 1 : -1) * 2 ** 63;
    weights.layers[0][gain.offset + column] = 1;
  }
  const result = await runPreparedMatcher(
    device,
    weights,
    getGPUImageFeatureMatchLightGlueParameterValues(),
    [[1], [1]],
    name => name === 'layer-0-self-gelu-0'
  );
  const gelu = result['layer-0-self-gelu-0'];
  expect(gelu[0]).toBeCloseTo(0.841344746, 6);
  expect(gelu[1]).toBeCloseTo(-0.158655254, 6);
}, 90_000);

it.each([1, 2])('applies the strict confidence cutoff %i float32 steps below one', async steps => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weights = zeroWeights(1);
  weights.assignment[
    LIGHTGLUE_ASSIGNMENT_WEIGHTS.get('log_assignment.0.matchability.bias').offset
  ] = 17;
  const result = await runPreparedMatcher(
    device,
    weights,
    getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 1 - steps * 2 ** -24}),
    [[1], [1]]
  );
  const count = steps === 1 ? 0 : 1;
  expect(result['matches.count']).toEqual([count]);
  expect(result['matches.requiredCount']).toEqual([count]);
  if (count === 1) {
    expect(result['matches.leftRows'][0]).toBe(0);
    expect(result['matches.rightRows'][0]).toBe(0);
    expect(result['matches.scores'][0]).toBeCloseTo((1 / (1 + Math.exp(-17))) ** 2, 7);
  }
}, 90_000);

it.each([
  0, 1
])('publishes the unique mutual match at original row 64 on side %i', async longSide => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weights = zeroWeights(1);
  weights.projection[LIGHTGLUE_PROJECTION_WEIGHTS.get('input_proj.weight').offset] = 1;
  weights.assignment[
    LIGHTGLUE_ASSIGNMENT_WEIGHTS.get('log_assignment.0.final_proj.weight').offset
  ] = 8;
  const long = [...new Array<number>(64).fill(0), 1];
  const rows = longSide === 0 ? ([long, [1]] as const) : ([[1], long] as const);
  const result = await runPreparedMatcher(
    device,
    weights,
    getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0.05}),
    rows
  );
  expect(result['matches.count']).toEqual([1]);
  expect(result['matches.requiredCount']).toEqual([1]);
  expect(result['matches.leftRows'][0]).toBe(longSide === 0 ? 64 : 0);
  expect(result['matches.rightRows'][0]).toBe(longSide === 1 ? 64 : 0);
  expect(result['matches.scores'][0]).toBeCloseTo((0.25 * Math.exp(4)) / (64 + Math.exp(4)), 6);
}, 90_000);

it.each([
  1, 9
])('publishes the %i-layer completion status and scores a finite large projection', async iterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weights = zeroWeights(iterations);
  weights.assignment[
    LIGHTGLUE_ASSIGNMENT_WEIGHTS.get(`log_assignment.${iterations - 1}.final_proj.bias`).offset
  ] = 2 ** 64;
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues({
    depthConfidence: 1,
    widthConfidence: 1
  });
  const result = await runPreparedMatcher(device, weights, parameters, [[1], [1]]);
  expect(result['matches.count']).toEqual([1]);
  expect(result['matches.leftRows'][0]).toBe(0);
  expect(result['matches.rightRows'][0]).toBe(0);
  expect(result['matches.scores'][0]).toBeCloseTo(0.25, 6);
  expect(result['matches.iterationCount']).toEqual([iterations]);
  expect(result['matches.converged']).toEqual([Number(iterations === 9)]);
  expect(result['matches.iterationLimitReached']).toEqual([Number(iterations === 1)]);
  expect(result['matches.complete']).toEqual([Number(iterations === 9)]);
}, 120_000);

it.each([
  0.99, 1
])('keeps stable second-layer row order across workgroups at width confidence %f', async width => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {weights} = getAdaptiveFixture(false);
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues({
    depthConfidence: 1,
    widthConfidence: width
  });
  const values = Array.from({length: 70}, (_, row) => (row % 4 === 1 ? -1 : 1));
  const expected = values.flatMap((value, row) => (width === 1 || value > 0 ? [row] : []));
  const result = await runPreparedMatcher(
    device,
    weights,
    parameters,
    [values, values],
    name => name.startsWith('layer-1-input-row-map-') || name === 'width-dispatch'
  );
  for (const side of [0, 1]) {
    expect(result[`layer-1-input-row-map-${side}`].slice(0, expected.length)).toEqual(expected);
  }
  expect(result['matches.iterationCount']).toEqual([2]);
  if (width === 1) {
    expect(result['width-dispatch'].filter((_, index) => index % 3 === 0)).toEqual([0, 0, 0]);
  }
}, 90_000);

it('disarms the indirect work for all eight layers after a confident first layer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weights = zeroWeights(9);
  weights.layers[0][LIGHTGLUE_LAYER_WEIGHTS[0].get('token_confidence.0.token.0.bias').offset] = 12;
  const result = await runPreparedMatcher(
    device,
    weights,
    getGPUImageFeatureMatchLightGlueParameterValues(),
    [[1], [1]],
    name => name.startsWith('round-dispatch-') || name === 'width-dispatch'
  );
  expect(result['matches.iterationCount']).toEqual([1]);
  expect(result['matches.complete']).toEqual([1]);
  const dispatchedWidths = (stage: string) => result[stage].filter((_, word) => word % 3 === 0);
  expect(dispatchedWidths('round-dispatch-0').every(value => value > 0)).toBe(true);
  for (let layer = 1; layer < 9; layer++) {
    expect(
      dispatchedWidths(`round-dispatch-${layer}`).every(value => value === 0),
      `layer ${layer}`
    ).toBe(true);
  }
  expect(dispatchedWidths('width-dispatch')).toEqual([0, 0, 0]);
}, 120_000);

it('normalizes a large finite ALIKED row and excludes zero and non-finite rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const rowCount = 4;
  const dimensions = 128;
  const values = new Float32Array(rowCount * dimensions);
  values[0] = 2 ** 64;
  values[2 * dimensions] = 3;
  values[2 * dimensions + 1] = Infinity;
  values[3 * dimensions] = 4;
  values[3 * dimensions + 1] = NaN;
  const source = harness.floats(values);
  const destination = harness.output('normalized', 'float32', values.length);
  const validity = harness.output('validity', 'uint32', rowCount);
  const result = await harness.run({
    getCommandNodes(graph) {
      return [
        createWGSLKernelNode(graph, {
          id: 'normalize-large-and-zero',
          operation: 'NormalizeAlikedFixture',
          invocationCount: values.length,
          workgroupSize: 128,
          guardIndex: false,
          bindings: [
            getWGSLKernelBinding('source', source),
            getWGSLKernelBinding('destination', destination, 'read_write'),
            getWGSLKernelBinding('validity', validity, 'read_write')
          ],
          declarations: alikedNormalizeRow(128),
          body: `
  let lane = index % 128u;
  let outputValue = normalizeAliked(source[sourceOffset + index], lane);
  destination[destinationOffset + index] = outputValue.value;
  if (lane == 0u) { validity[validityOffset + index / 128u] = select(0u, 1u, outputValue.valid); }`
        })
      ];
    }
  });
  expect(result['validity']).toEqual([1, 0, 0, 0]);
  expect(result['normalized']).toEqual([1, ...Array.from({length: values.length - 1}, () => 0)]);
});

it('recovers concrete matches after a masked pixel and each invalid threshold on one compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testDevice: Device = device;
  const harness = createRasterTimeSeriesHarness(testDevice);
  const width = 7;
  const height = 7;
  const capacity = 1;
  const pixels = texturedPlane(width, height, 0.8);
  const image = {width, height, planes: [pixels]};
  const weights = getReplayFixtureWeights();
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues();
  const props = createProps(harness, [image, image], weights, parameters, capacity);
  const {graph} = harness;
  const external: Buffer[] = [];
  function importBuffer<Format extends 'float32' | 'uint32'>(
    id: string,
    buffer: Buffer,
    format: Format,
    length: number
  ) {
    external.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length});
  }
  const outputBuffers = new Map<string, Buffer>();
  const output = outputViews((name, format, length) => {
    const buffer = createOutputBuffer(device, length);
    outputBuffers.set(name, buffer);
    return importBuffer(name, buffer, format, length);
  }, capacity);
  const parameterBuffer = createInputBuffer(device, parameters);
  const mask = new Uint32Array(pixels.length).fill(1);
  const maskBuffer = createInputBuffer(device, mask);
  const maskView = importBuffer('source-mask', maskBuffer, 'uint32', mask.length);
  graph.add(
    new GPUImageFeatureMatchLightGlue({
      ...props,
      output,
      parameters: importBuffer('thresholds', parameterBuffer, 'float32', parameters.length),
      first: {...props.first, bands: [band(props.first.bands[0].storage.values, maskView)]}
    })
  );
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const executable = graph.compile();
    compiled = executable;
    async function submit(
      expected: 'valid' | 'masked' | 'invalidParameters' | 'maskedInvalidParameters'
    ) {
      submitGraph(testDevice, executable);
      const matches = expected === 'valid';
      const masked = expected === 'masked' || expected === 'maskedInvalidParameters';
      const invalidParameters =
        expected === 'invalidParameters' || expected === 'maskedInvalidParameters';
      const first = Number(matches);
      const second = Number(!invalidParameters);
      const expectedWords = {
        'first.count': first,
        'first.requiredCount': first * 9,
        'first.overflow': first,
        'first.invalidCount': Number(masked),
        'first.validity': first,
        'second.count': second,
        'second.requiredCount': second * 9,
        'second.overflow': second,
        'second.invalidCount': 0,
        'second.validity': second,
        'matches.count': first,
        'matches.requiredCount': first,
        'matches.overflow': 0,
        'matches.iterationCount': first,
        'matches.converged': Number(!invalidParameters),
        'matches.iterationLimitReached': 0,
        'matches.complete': first
      };
      for (const [name, value] of Object.entries(expectedWords)) {
        const buffer = outputBuffers.get(name);
        if (!buffer) throw new Error(`Missing replay output ${name}`);
        expect(await readUint32(buffer, 1), `${expected} ${name}`).toEqual([value]);
      }
      if (matches) {
        for (const name of ['matches.leftRows', 'matches.rightRows']) {
          const buffer = outputBuffers.get(name);
          if (!buffer) throw new Error(`Missing replay output ${name}`);
          expect(await readUint32(buffer, 1)).toEqual([0]);
        }
        const scores = outputBuffers.get('matches.scores');
        if (!scores) throw new Error('Missing replay scores');
        expect((await readFloat32(scores, 1))[0]).toBeCloseTo(0.25, 6);
      }
    }
    await submit('valid');
    mask[10] = 0;
    maskBuffer.write(mask);
    await submit('masked');
    mask[10] = 1;
    maskBuffer.write(mask);
    await submit('valid');
    mask[10] = 0;
    maskBuffer.write(mask);
    parameterBuffer.write(Float32Array.of(-1, parameters[1], parameters[2], parameters[3]));
    await submit('maskedInvalidParameters');
    mask[10] = 1;
    maskBuffer.write(mask);
    await submit('invalidParameters');
    for (const [index, value] of [
      [1, NaN],
      [2, Infinity],
      [3, 2]
    ]) {
      const invalid = parameters.slice();
      invalid[index] = value;
      parameterBuffer.write(invalid);
      await submit('invalidParameters');
    }
    parameterBuffer.write(parameters);
    await submit('valid');
  } finally {
    compiled?.destroy();
    harness.destroy();
    for (const buffer of external) buffer.destroy();
  }
}, 120_000);

it('continues when 19 of 20 tokens equal the packed depth threshold at float32 precision', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {weights} = getAdaptiveFixture(false);
  const confident = Array.from({length: 10}, () => -1);
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues({widthConfidence: 1});
  const result = await runPreparedMatcher(device, weights, parameters, [
    confident,
    [...confident.slice(1), 1]
  ]);
  expect(result['matches.iterationCount']).toEqual([2]);
  expect(result['matches.converged']).toEqual([0]);
  expect(result['matches.iterationLimitReached']).toEqual([1]);
}, 90_000);

it('keeps both log-softmax denominators for a 2-by-2 matrix of 2^60 logits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weights = zeroWeights(1);
  weights.assignment[LIGHTGLUE_ASSIGNMENT_WEIGHTS.get('log_assignment.0.final_proj.bias').offset] =
    2 ** 32;
  const result = await runPreparedMatcher(
    device,
    weights,
    getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0}),
    [
      [1, 1],
      [1, 1]
    ],
    name => name.startsWith('assignment-normalization-')
  );
  for (const side of [0, 1]) {
    const normalization = result[`assignment-normalization-${side}`];
    expect(normalization[0]).toBe(2 ** 60);
    expect(normalization[1]).toBeCloseTo(Math.log(2), 6);
    expect(normalization[2]).toBe(2 ** 60);
    expect(normalization[3]).toBeCloseTo(Math.log(2), 6);
  }
  expect(result['matches.count']).toEqual([1]);
  expect(result['matches.leftRows'][0]).toBe(0);
  expect(result['matches.rightRows'][0]).toBe(0);
  expect(result['matches.scores'][0]).toBeCloseTo(0.0625, 6);
}, 90_000);
