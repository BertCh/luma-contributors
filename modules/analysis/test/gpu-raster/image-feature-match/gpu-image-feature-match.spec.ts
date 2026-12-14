// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {createWGSLKernelNode, getWGSLKernelBinding} from '../../../src/analysis-core';
import {GPUImageFeatureMatchOperation} from '../../../src/raster-analysis/image-feature-match/gpu-image-feature-match-operation';
import {
  GPUImageFeatureMatch,
  resolveImageFeatureMatchProps,
  type GPUImageFeatureMatchProps
} from '../../../src/raster-analysis/image-feature-match/gpu-image-feature-match';
import {createXFeatAffineNodes} from '../../../src/raster-analysis/image-feature-match/image-feature-match-affine';
import {createImageFeatureMatchNodes} from '../../../src/raster-analysis/image-feature-match/image-feature-match-nodes';
import {
  getGPUImageFeatureMatchParameterValues,
  getXFeatWeightLayout,
  type XFeatWeightLayout
} from '../../../src/raster-analysis/image-feature-match/image-feature-match-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import checkpoint from './fixtures/checkpoint.json';
import synthetic from './fixtures/synthetic.json';
import {
  AFFINE_SEED_CASES,
  affineViews,
  band,
  decodeFloat32,
  getAffineSample,
  getXFeatOperationProps,
  outputViews,
  randomWeights,
  REDUCED_CHANNELS,
  syntheticBand,
  texturedBand
} from './xfeat-test-data';

type Harness = ReturnType<typeof createRasterTimeSeriesHarness>;

function expectClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  absolute: number,
  relative: number,
  name: string
) {
  expect(actual.length, name).toBe(expected.length);
  let worstRatio = 0;
  let worstIndex = 0;
  for (let index = 0; index < expected.length; index++) {
    const difference = Math.abs(actual[index] - expected[index]);
    const ratio = difference / (absolute + Math.abs(expected[index]) * relative);
    if (!Number.isFinite(ratio)) throw new Error(`${name}[${index}] must be finite`);
    if (ratio > worstRatio) {
      worstRatio = ratio;
      worstIndex = index;
    }
  }
  expect(
    worstRatio,
    `${name}[${worstIndex}]: ${actual[worstIndex]} vs ${expected[worstIndex]}`
  ).toBeLessThanOrEqual(1);
}

function syntheticProps(harness: Harness, matchCapacity: number) {
  const layout = getXFeatWeightLayout(REDUCED_CHANNELS);
  const {keypointCount, detectionThreshold, cosineThreshold} = synthetic;
  return {
    first: {
      grid: {width: 37, height: 35},
      bands: [
        band(harness.floats(syntheticBand(37, 35, 0, 0))),
        band(harness.floats(syntheticBand(37, 35, 1, 0))),
        band(harness.floats(syntheticBand(37, 35, 2, 0)))
      ]
    },
    second: {
      grid: {width: 32, height: 32},
      bands: [band(harness.floats(syntheticBand(32, 32, 0, 1)))]
    },
    weights: {layout, shards: randomWeights(layout).map(values => harness.floats(values))},
    keypointCount,
    channels: REDUCED_CHANNELS,
    parameters: harness.floats(
      getGPUImageFeatureMatchParameterValues({detectionThreshold, cosineThreshold})
    ),
    output: outputViews(harness.output, keypointCount, matchCapacity)
  } satisfies GPUImageFeatureMatchProps;
}

function runWithStages(harness: Harness, props: GPUImageFeatureMatchProps) {
  const plan = resolveImageFeatureMatchProps(props);
  return harness.run({
    getCommandNodes(graph) {
      return createImageFeatureMatchNodes(graph, plan, (image, stage, view) => {
        const id = `${image}-stage-${stage}`;
        const destination = harness.output(id, 'float32', view.length);
        return [
          createWGSLKernelNode(graph, {
            id,
            operation: 'ReadXFeatStage',
            invocationCount: view.length,
            bindings: [
              getWGSLKernelBinding('source', view),
              getWGSLKernelBinding('destination', destination, 'read_write')
            ],
            body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
          })
        ];
      });
    }
  });
}

function checkFeatures(
  result: Record<string, number[]>,
  side: 'first' | 'second',
  keypointCount: number,
  expected: {
    coordinates: number[];
    scores: number[];
    validity: boolean[];
    requiredCount: number;
    descriptors?: string;
  },
  tolerance: number
) {
  const count = Math.min(keypointCount, expected.requiredCount);
  expect(result[`${side}-count`]).toEqual([count]);
  expect(result[`${side}-requiredCount`]).toEqual([expected.requiredCount]);
  expect(result[`${side}-overflow`]).toEqual([Number(expected.requiredCount > keypointCount)]);
  expect(result[`${side}-invalidCount`]).toEqual([0]);
  expect(result[`${side}-validity`]).toEqual([
    ...expected.validity.map(Number),
    ...new Array<number>(keypointCount - count).fill(0)
  ]);
  expectClose(
    result[`${side}-coordinates`].slice(0, 2 * count),
    expected.coordinates,
    2e-5,
    1e-6,
    `${side} coordinates`
  );
  expectClose(
    result[`${side}-scores`].slice(0, count),
    expected.scores,
    tolerance,
    tolerance,
    `${side} feature scores`
  );
  if (expected.descriptors) {
    expectClose(
      result[`${side}-descriptors`].slice(0, count * 64),
      decodeFloat32(expected.descriptors),
      tolerance,
      tolerance,
      `${side} sparse descriptors`
    );
  }
}

function checkMatches(
  result: Record<string, number[]>,
  capacity: number,
  expected: {leftRows: number[]; rightRows: number[]; scores: number[]},
  tolerance: number
) {
  const count = Math.min(capacity, expected.leftRows.length);
  expect(result['matches-requiredCount']).toEqual([expected.leftRows.length]);
  expect(result['matches-count']).toEqual([count]);
  expect(result['matches-overflow']).toEqual([Number(expected.leftRows.length > capacity)]);
  expect(result['leftRows'].slice(0, count)).toEqual(expected.leftRows.slice(0, count));
  expect(result['rightRows'].slice(0, count)).toEqual(expected.rightRows.slice(0, count));
  expectClose(
    result['matchScores'].slice(0, count),
    expected.scores.slice(0, count),
    tolerance,
    tolerance,
    'cosine scores'
  );
}

it('matches all reduced XFeat stages and publishes compact mutual correspondences in row order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const capacity = 3;
  const props = syntheticProps(harness, capacity);
  const result = await runWithStages(harness, props);
  for (const side of ['first', 'second'] as const) {
    for (const [stage, encoded] of Object.entries(synthetic.stages[side])) {
      const name = `${side}-stage-${stage}`;
      expectClose(result[name], decodeFloat32(encoded), 9e-5, 2e-4, name);
    }
    checkFeatures(result, side, props.keypointCount, synthetic[side], 9e-5);
  }
  checkMatches(result, capacity, synthetic.matches, 2e-5);
  expect(result['complete']).toEqual([0]);
}, 120_000);

it('orders equal scores by source pixel, rejects zero descriptors and invalidates a masked image', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const props = syntheticProps(harness, 12);
  const values = harness.floats(new Float32Array(32 * 32).fill(0.5));
  const mask = new Uint32Array(32 * 32).fill(1);
  mask[32 + 3] = 0;
  const result = await harness.run(
    new GPUImageFeatureMatch({
      ...props,
      first: {grid: props.second.grid, bands: [band(values)]},
      second: {grid: props.second.grid, bands: [band(values, harness.integers(mask))]},
      weights: {
        ...props.weights,
        shards: props.weights.layout.shardLengths.map(length =>
          harness.floats(new Float32Array(length))
        )
      },
      parameters: harness.floats(
        getGPUImageFeatureMatchParameterValues({detectionThreshold: 0.01, cosineThreshold: -1})
      )
    })
  );
  expect(result['first-count']).toEqual([12]);
  expect(result['first-requiredCount']).toEqual([1024]);
  // The first fully in-bounds coarse samples are columns 4 onward on row 4.
  const coordinates = Array.from({length: 12}, (_, index) => [4 + index, 4]).flat();
  expect(result['first-coordinates']).toEqual(coordinates);
  expectClose(
    result['first-scores'],
    new Array<number>(12).fill(0.5 / 65),
    2e-8,
    0,
    'NMS plateau scores'
  );
  expect(result['first-validity']).toEqual(new Array<number>(12).fill(0));
  expect(result['second-count']).toEqual([0]);
  expect(result['second-invalidCount']).toEqual([1]);
  expect(result['matches-count']).toEqual([0]);
  expect(result['complete']).toEqual([0]);
}, 120_000);

it.each([
  'none',
  'source',
  'target'
])('fits affine shear with an outlier and rejects degenerate geometry (degenerate %s)', async degenerate => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const first = [0, 0, 8, 2, 9, 10, 2, 6, 6, 8, 1, 4];
  if (degenerate === 'source') {
    for (let index = 0; index < first.length; index += 2) first[index + 1] = 2 * first[index];
  }
  const second = [];
  for (let index = 0; index < first.length; index += 2) {
    const [column, row] = first.slice(index, index + 2);
    second.push(1.5 * column + 0.25 * row + 3, -0.5 * column + 2 * row - 2);
  }
  second[10] = 80;
  second[11] = 100;
  if (degenerate === 'target') {
    for (let index = 0; index < second.length; index += 2) second[index + 1] = 2 * second[index];
  }
  const collinear = degenerate !== 'none';
  const output = affineViews(harness.output);
  const inputs = {
    id: 'affine-test',
    maximumIterations: 64,
    keypointCount: 6,
    output,
    parameters: harness.floats(
      getGPUImageFeatureMatchParameterValues({inlierRadius: 0.05, seed: 0x1234fedc})
    ),
    first: harness.floats(first),
    second: harness.floats(second),
    matchCount: harness.integers([6]),
    compacted: harness.integers([5, 1, 2, 3, 4, 0]),
    forward: harness.integers([0, 1, 2, 3, 4, 5])
  };
  const result = await harness.run({
    getCommandNodes: graph => createXFeatAffineNodes(graph, inputs)
  });
  expect(result['affineValidity']).toEqual([Number(!collinear)]);
  expect(result['inlierCount']).toEqual([collinear ? 0 : 5]);
  expect(result['iterationCount']).toEqual([64]);
  expect(result['converged']).toEqual([0]);
  expect(result['iterationLimitReached']).toEqual([1]);
  expect(result['approximation']).toEqual([Number(!collinear)]);
  if (collinear) {
    expect(result['affine'].every(Number.isNaN)).toBe(true);
  } else {
    expectClose(result['affine'], [1.5, 0.25, 3, -0.5, 2, -2], 2e-5, 2e-5, 'affine coefficients');
  }
}, 120_000);

const weightsPath: string | undefined = import.meta.env['VITE_XFEAT_WEIGHTS'];

it.runIf(Boolean(weightsPath))(
  'matches extracted checkpoint stages and recovers a known pixel homography',
  async () => {
    const path = weightsPath!.split('/').map(encodeURIComponent).join('/').replace(/\/$/, '');
    const base = path.startsWith('/') ? `/@fs${path}` : `/${path}`;
    const layoutResponse = await fetch(`${base}/layout.json`);
    expect(layoutResponse.ok, 'XFeat extracted layout').toBe(true);
    const layout: XFeatWeightLayout = await layoutResponse.json();
    expect(layout).toEqual(getXFeatWeightLayout());
    const weights = await Promise.all(
      layout.shardLengths.map(async (length, index) => {
        const response = await fetch(`${base}/weights-${index}.f32`);
        expect(response.ok, `XFeat weight shard ${index}`).toBe(true);
        const bytes = await response.arrayBuffer();
        expect(bytes.byteLength).toBe(length * 4);
        const hash = await crypto.subtle.digest('SHA-256', bytes);
        expect(
          Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, '0')).join('')
        ).toBe(checkpoint.sha256[index]);
        const view = new DataView(bytes);
        return Float32Array.from({length}, (_, row) => view.getFloat32(row * 4, true));
      })
    );
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRasterTimeSeriesHarness(device);
    const {
      width,
      height,
      keypointCount,
      detectionThreshold,
      cosineThreshold,
      inlierRadius,
      translation
    } = checkpoint;
    const grid = {width, height};
    const firstSamples = texturedBand(width, height);
    const secondSamples = texturedBand(width, height, translation[0], translation[1]);
    for (const samples of [firstSamples, secondSamples]) {
      expect(samples.every(value => Number.isFinite(value) && value >= 0 && value <= 1)).toBe(true);
    }
    const result = await runWithStages(harness, {
      first: {grid, bands: [band(harness.floats(firstSamples))]},
      second: {grid, bands: [band(harness.floats(secondSamples))]},
      weights: {layout, shards: weights.map(shard => harness.floats(shard))},
      keypointCount,
      maximumIterations: 128,
      parameters: harness.floats(
        getGPUImageFeatureMatchParameterValues({
          detectionThreshold,
          cosineThreshold,
          inlierRadius,
          seed: 8642
        })
      ),
      output: outputViews(harness.output, keypointCount, keypointCount, true)
    });
    for (const side of ['first', 'second'] as const) {
      for (const [stage, expected] of Object.entries(checkpoint.stages[side])) {
        const name = `${side}-stage-${stage}`;
        expectClose(
          expected.indices.map(index => result[name][index]),
          expected.values,
          5e-4,
          4e-4,
          name
        );
      }
      checkFeatures(result, side, keypointCount, checkpoint[side], 2e-4);
    }
    checkMatches(result, keypointCount, checkpoint.matches, 2e-4);
    expect(result['complete']).toEqual([1]);
    expect(result['affineValidity']).toEqual([1]);
    expect(result['inlierCount']).toEqual([checkpoint.inlierCount]);
    expect(result['iterationCount']).toEqual([128]);
    const transform = result['affine'];
    expect(transform.every(Number.isFinite)).toBe(true);
    for (const [column, row] of [
      [10, 10],
      [width - 10, 10],
      [10, height - 10],
      [width - 10, height - 10]
    ]) {
      expect(
        Math.hypot(
          transform[0] * column + transform[1] * row + transform[2] - column - translation[0],
          transform[3] * column + transform[4] * row + transform[5] - row - translation[1]
        )
      ).toBeLessThanOrEqual(1);
    }
  },
  180_000
);

it('lowers XFeat as a named GPUGraph operation and matches identical finite images', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = getXFeatOperationProps(64);
  const image = syntheticBand(32, 32, 0, 1);
  const weightInputs = Object.fromEntries(
    randomWeights(props.weights.layout).map((values, index) => [
      props.weights.shards[index],
      {format: 'float32' as const, values}
    ])
  );
  const result = await runOperationGraph(device, {
    inputs: {
      ...weightInputs,
      leftImage: {format: 'float32', values: image},
      rightImage: {format: 'float32', values: image},
      thresholds: {
        format: 'float32',
        values: getGPUImageFeatureMatchParameterValues({
          detectionThreshold: synthetic.detectionThreshold,
          cosineThreshold: 0.9999
        })
      }
    },
    operations: [new GPUImageFeatureMatchOperation(props)],
    outputs: [
      'leftRows',
      'rightRows',
      'cosine',
      'firstCount',
      'matchCount',
      'complete',
      'iterationCount'
    ]
  });
  expect(Array.from(result['firstCount'])).toEqual([12]);
  expect(Array.from(result['matchCount'])).toEqual([12]);
  expect(Array.from(result['complete'])).toEqual([1]);
  expect(Array.from(result['iterationCount'])).toEqual([64]);
  const rows = Array.from({length: 12}, (_, index) => index);
  expect(Array.from(result['leftRows'])).toEqual(rows);
  expect(Array.from(result['rightRows'])).toEqual(rows);
  expectClose(result['cosine'], new Array<number>(12).fill(1), 2e-6, 0, 'identity match cosine');
}, 120_000);

function biasedDescriptorShards(
  layout: XFeatWeightLayout,
  bias: number,
  componentCount = 1
): Float32Array[] {
  const shards = layout.shardLengths.map(length => new Float32Array(length));
  const layer = layout.layers['block_fusion.2'];
  const kernelWords = layer.shape.reduce((product, dimension) => product * dimension, 1);
  const biasStart = layer.offset + kernelWords;
  shards[layer.shard].fill(bias, biasStart, biasStart + componentCount);
  return shards;
}

it('keeps the direction and mutual match of a finite descriptor whose square overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const layout = getXFeatWeightLayout(REDUCED_CHANNELS);
  const image = {
    grid: {width: 32, height: 32},
    bands: [band(harness.floats(new Float32Array(1024).fill(0.5)))]
  } as const;
  const result = await harness.run(
    new GPUImageFeatureMatch({
      first: image,
      second: image,
      keypointCount: 1,
      channels: REDUCED_CHANNELS,
      weights: {
        layout,
        shards: biasedDescriptorShards(layout, 2 ** 66).map(shard => harness.floats(shard))
      },
      parameters: harness.floats(
        getGPUImageFeatureMatchParameterValues({detectionThreshold: 0.01, cosineThreshold: 0.99})
      ),
      output: outputViews(harness.output, 1, 1)
    })
  );
  const unitDirection = [1, ...new Array<number>(63).fill(0)];
  for (const side of ['first', 'second'] as const) {
    expect(result[`${side}-count`]).toEqual([1]);
    expect(result[`${side}-validity`]).toEqual([1]);
    expectClose(result[`${side}-descriptors`], unitDirection, 1e-7, 0, `${side} unit direction`);
  }
  checkMatches(result, 1, {leftRows: [0], rightRows: [0], scores: [1]}, 1e-7);
  expect(result['complete']).toEqual([1]);
}, 120_000);

it('accepts the only identical mutual descriptor at cosineThreshold one', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const layout = getXFeatWeightLayout(REDUCED_CHANNELS);
  const image = {
    grid: {width: 32, height: 32},
    bands: [band(harness.floats(new Float32Array(1024).fill(0.5)))]
  } as const;
  const result = await harness.run(
    new GPUImageFeatureMatch({
      first: image,
      second: image,
      keypointCount: 1,
      channels: REDUCED_CHANNELS,
      weights: {
        layout,
        shards: biasedDescriptorShards(layout, 1, 6).map(shard => harness.floats(shard))
      },
      parameters: harness.floats(
        getGPUImageFeatureMatchParameterValues({detectionThreshold: 0.01, cosineThreshold: 1})
      ),
      output: outputViews(harness.output, 1, 1)
    })
  );
  const expectedDescriptor = new Array<number>(64).fill(0).fill(1 / Math.sqrt(6), 0, 6);
  for (const side of ['first', 'second'] as const) {
    expect(result[`${side}-count`]).toEqual([1]);
    expect(result[`${side}-validity`]).toEqual([1]);
    expectClose(result[`${side}-descriptors`], expectedDescriptor, 1e-7, 0, `${side} descriptor`);
  }
  checkMatches(result, 1, {leftRows: [0], rightRows: [0], scores: [1]}, 1e-7);
  expect(result['matchScores']).toEqual([1]);
  expect(result['complete']).toEqual([1]);
}, 120_000);

it('reports the pixel center of a painted landmark on unequal grids', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const layout = getXFeatWeightLayout(REDUCED_CHANNELS);
  const shards = biasedDescriptorShards(layout, 1);
  const landmarkChannel = 4 * 8 + 5;
  const firstLayer = layout.layers['keypoint_head.0'];
  shards[firstLayer.shard][firstLayer.offset + landmarkChannel] = 1;
  for (const name of ['keypoint_head.1', 'keypoint_head.2']) {
    const layer = layout.layers[name];
    shards[layer.shard][layer.offset] = 1;
  }
  const lastLayer = layout.layers['keypoint_head.3'];
  shards[lastLayer.shard][lastLayer.offset + landmarkChannel * lastLayer.shape[1]] = 1;

  // On width 63, the sample centered at 10.328125 has support on pixels 10 and 11.
  // The other image already places this landmark in inference pixel (5, 4).
  const first = new Float32Array(63 * 32);
  first.set([1, 1], 4 * 63 + 10);
  const second = new Float32Array(32 * 32);
  second[4 * 32 + 5] = 1;
  const result = await harness.run(
    new GPUImageFeatureMatch({
      first: {grid: {width: 63, height: 32}, bands: [band(harness.floats(first))]},
      second: {grid: {width: 32, height: 32}, bands: [band(harness.floats(second))]},
      weights: {layout, shards: shards.map(shard => harness.floats(shard))},
      keypointCount: 1,
      channels: REDUCED_CHANNELS,
      parameters: harness.floats(getGPUImageFeatureMatchParameterValues({detectionThreshold: 0.2})),
      output: outputViews(harness.output, 1, 1)
    })
  );
  expect(result['first-requiredCount']).toEqual([1]);
  expect(result['second-requiredCount']).toEqual([1]);
  expect(result['first-coordinates']).toEqual([10.328125, 4]);
  expect(result['second-coordinates']).toEqual([5, 4]);
  checkMatches(result, 1, {leftRows: [0], rightRows: [0], scores: [1]}, 1e-7);
}, 120_000);

it.each(AFFINE_SEED_CASES)('uses the caller seed $seed for a single affine hypothesis', async ({
  seed,
  rows,
  translation
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const first = [0, 0, 4, 0, 0, 4, 10, 0, 14, 0, 10, 4];
  const second = [2, 3, 6, 3, 2, 7, 6, 5, 10, 5, 6, 9];
  expect(getAffineSample(seed, 0, 6).rows).toEqual(rows);
  const inputs = {
    id: 'seeded-affine',
    maximumIterations: 1,
    keypointCount: 6,
    output: affineViews(harness.output),
    parameters: harness.floats(getGPUImageFeatureMatchParameterValues({inlierRadius: 0.01, seed})),
    first: harness.floats(first),
    second: harness.floats(second),
    matchCount: harness.integers([6]),
    compacted: harness.integers([0, 1, 2, 3, 4, 5]),
    forward: harness.integers([0, 1, 2, 3, 4, 5])
  };
  const result = await harness.run({
    getCommandNodes: graph => createXFeatAffineNodes(graph, inputs)
  });
  expect(result['affineValidity']).toEqual([1]);
  expect(result['inlierCount']).toEqual([3]);
  expect(result['iterationCount']).toEqual([1]);
  expectClose(
    result['affine'],
    [1, 0, translation[0], 0, 1, translation[1]],
    1e-6,
    0,
    'seed-specific affine'
  );
}, 120_000);

function importedBuffer(view: GraphDataView): Buffer {
  const buffer = view.buffer.defaultBuffer;
  if (!(buffer instanceof Buffer)) throw new Error('XFeat replay needs caller-owned GPU buffers');
  return buffer;
}

it('publishes and clears status and affine coefficients across valid, masked and valid frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const layout = getXFeatWeightLayout(REDUCED_CHANNELS);
  const keypointCount = synthetic.keypointCount;
  const allValid = new Uint32Array(32 * 32).fill(1);
  const masked = allValid.slice();
  masked[35] = 0;
  const mask = harness.integers(allValid);
  const image = harness.floats(syntheticBand(32, 32, 0, 1));
  const grid = {width: 32, height: 32};
  const output = outputViews(harness.output, keypointCount, keypointCount, true);
  const affine = output.affine!;
  const maximumIterations = 32;
  const contributor = new GPUImageFeatureMatch({
    first: {grid, bands: [band(image)]},
    second: {grid, bands: [band(image, mask)]},
    weights: {layout, shards: randomWeights(layout).map(shard => harness.floats(shard))},
    keypointCount,
    channels: REDUCED_CHANNELS,
    maximumIterations,
    parameters: harness.floats(
      getGPUImageFeatureMatchParameterValues({
        detectionThreshold: synthetic.detectionThreshold,
        cosineThreshold: 0.9999,
        inlierRadius: 0.01
      })
    ),
    output
  });
  const scalar = (view: GraphDataView<'uint32'>) => readUint32(importedBuffer(view), 1);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    harness.graph.add(contributor);
    compiled = harness.graph.compile();
    for (const flags of [allValid, masked, allValid]) {
      const valid = flags === allValid;
      importedBuffer(mask).write(flags);
      submitGraph(device, compiled, undefined);
      for (const [side, features] of [
        ['first', output.first],
        ['second', output.second]
      ] as const) {
        const accepted = side === 'first' || valid;
        expect(await scalar(features.status.count)).toEqual([accepted ? keypointCount : 0]);
        expect(await scalar(features.status.requiredCount)).toEqual([
          accepted ? synthetic.second.requiredCount : 0
        ]);
        expect(await scalar(features.status.overflow)).toEqual([Number(accepted)]);
        expect(await scalar(features.status.invalidCount!)).toEqual([Number(!accepted)]);
        expect(await readUint32(importedBuffer(features.validity), keypointCount)).toEqual(
          new Array<number>(keypointCount).fill(Number(accepted))
        );
      }
      const expectedMatches = valid ? keypointCount : 0;
      expect(await scalar(output.matches.status.count)).toEqual([expectedMatches]);
      expect(await scalar(output.matches.status.requiredCount)).toEqual([expectedMatches]);
      expect(await scalar(output.matches.status.overflow)).toEqual([0]);
      expect(await scalar(output.matches.status.complete!)).toEqual([Number(valid)]);
      expect(await scalar(affine.validity)).toEqual([Number(valid)]);
      expect(await scalar(affine.inlierCount)).toEqual([expectedMatches]);
      expect(await scalar(affine.status.iterationCount)).toEqual([valid ? maximumIterations : 0]);
      expect(await scalar(affine.status.converged)).toEqual([0]);
      expect(await scalar(affine.status.iterationLimitReached)).toEqual([Number(valid)]);
      expect(await scalar(affine.status.approximation)).toEqual([Number(valid)]);
      const coefficients = await readFloat32(importedBuffer(affine.coefficients), 6);
      if (valid) expectClose(coefficients, [1, 0, 0, 0, 1, 0], 1e-6, 0, 'identity affine');
      else expect(coefficients).toEqual(new Array<number>(6).fill(NaN));
    }
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}, 120_000);
