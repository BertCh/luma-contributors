// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import type {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core';
import {
  GPUImageDenseFeatures,
  GPUImageDenseFeaturesOperation,
  IMAGE_DENSE_FEATURES_SMALL_MODEL,
  getImageDenseFeaturesWeightLayout,
  type GPUImageDenseFeaturesProps,
  type ImageDenseFeaturesModel,
  type ImageDenseFeaturesWeightLayout
} from '../../../src/raster-analysis/image-dense-features';
import {resolveImageDenseFeaturesProps} from '../../../src/raster-analysis/image-dense-features/gpu-image-dense-features';
import {createImageDenseFeaturesNodes} from '../../../src/raster-analysis/image-dense-features/image-dense-features-nodes';
import {
  DEPTH_GELU_WGSL,
  getDepthAttentionKernel
} from '../../../src/raster-analysis/monocular-depth/monocular-depth-kernels';
import {GPURasterEmbeddingKMeans} from '../../../src/raster-analysis/raster-embeddings/gpu-raster-embedding-kmeans';
import {GPURasterEmbeddingProjection} from '../../../src/raster-analysis/raster-embeddings/gpu-raster-embedding-projection';
import {GPURasterEmbeddingSimilarity} from '../../../src/raster-analysis/raster-embeddings/gpu-raster-embedding-similarity';
import {TESSERA_NANO_ATTENTION_WORKGROUP_SIZE} from '../../../src/raster-analysis/tessera-encoder/tessera-nano-kernels';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import checkpoint from './checkpoint-expected.json';
import {
  SYNTHETIC_WEIGHT_SHARD_BYTES,
  band,
  decodeFloat32,
  decodeFloat64,
  imageSamples,
  randomWeightShards
} from './image-dense-features-test-data';
import synthetic from './synthetic-expected.json';

type Harness = ReturnType<typeof createRasterTimeSeriesHarness>;
type Fixture = {
  width: number;
  height: number;
  model: ImageDenseFeaturesModel;
  stages: Record<string, string>;
  patches: string;
  pixels: string;
};

function expectFeatures(
  stage: string,
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  absoluteTolerance = 8e-5,
  relativeTolerance = 2e-4
) {
  expect(actual.length, stage).toBe(expected.length);
  let worst = 0;
  let worstIndex = 0;
  for (let index = 0; index < expected.length; index++) {
    const difference = Math.abs(actual[index] - expected[index]);
    const tolerance = absoluteTolerance + relativeTolerance * Math.abs(expected[index]);
    const ratio = Number.isFinite(difference) ? difference / tolerance : Infinity;
    if (ratio > worst) {
      worst = ratio;
      worstIndex = index;
    }
  }
  expect(
    worst,
    `${stage} at ${worstIndex}: GPU ${actual[worstIndex]}, NumPy ${expected[worstIndex]}`
  ).toBeLessThanOrEqual(1);
}

function importView<Format extends 'float32' | 'uint32'>(
  graph: Harness['graph'],
  id: string,
  buffer: Buffer,
  format: Format
) {
  const handle = graph.importBuffer(
    {id, byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  return graph.createDataView(handle, {format, length: buffer.byteLength / 4});
}

function captureFeatureStage(harness: Harness, stage: string, view: GraphDataView<'float32'>) {
  const destination = harness.output(stage, 'float32', view.length);
  return createWGSLKernelNode(harness.graph, {
    id: `observe-${stage}`,
    operation: 'ObserveImageDenseFeaturesStage',
    invocationCount: view.length,
    bindings: [
      {name: 'source', view, type: 'f32', access: 'read'},
      {name: 'destination', view: destination, type: 'f32', access: 'read_write'}
    ],
    body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
  });
}

const cases = [
  ['DINOv3 axial RoPE with register tokens', synthetic.rotary],
  ['DINOv2 legacy interpolation with a register token', synthetic.learned],
  ['DINOv2 native learned grid', synthetic.native],
  ['DINOv2 half-pixel interpolation and singleton patch axis', synthetic.singleRow]
] as const;

it.each(cases)(
  'matches the NumPy stages for %s',
  async (_, testCase) => {
    const fixture = testCase as Fixture;
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRasterTimeSeriesHarness(device);
    try {
      const {width, height, model, stages} = fixture;
      const [red, green, blue] = imageSamples(width, height);
      const pixelCount = width * height;
      const patchCount = pixelCount / (model.patchSize ?? 16) ** 2;
      const embeddingWidth = model.embeddingWidth ?? 384;
      const layout = getImageDenseFeaturesWeightLayout(model, SYNTHETIC_WEIGHT_SHARD_BYTES);
      const props: GPUImageDenseFeaturesProps = {
        device,
        grid: {width, height},
        model,
        image: [band(harness.floats(red)), band(harness.floats(green)), band(harness.floats(blue))],
        weights: {layout, buffers: randomWeightShards(layout).map(shard => harness.floats(shard))},
        output: {
          patchEmbeddings: harness.output('patches', 'float32', patchCount * embeddingWidth),
          patchValidity: harness.output('patchValidity', 'uint32', patchCount),
          pixelEmbeddings: harness.output('pixels', 'float32', pixelCount * embeddingWidth),
          pixelValidity: harness.output('pixelValidity', 'uint32', pixelCount),
          status: {complete: harness.output('complete', 'uint32', 1)}
        }
      };
      const plan = resolveImageDenseFeaturesProps(props);
      const observed: string[] = [];
      const readings = await harness.run({
        getCommandNodes(graph) {
          return createImageDenseFeaturesNodes(graph, plan, (stage, view) => {
            if (!Object.hasOwn(stages, stage)) return [];
            observed.push(stage);
            return [captureFeatureStage(harness, stage, view)];
          });
        }
      });
      expect(observed.sort()).toEqual(Object.keys(stages).sort());
      for (const [stage, values] of Object.entries(stages)) {
        expectFeatures(stage, readings[stage], decodeFloat64(values));
      }
      expectFeatures('patchEmbeddings', readings['patches'], decodeFloat64(fixture.patches));
      expectFeatures('pixelEmbeddings', readings['pixels'], decodeFloat64(fixture.pixels));
      expect(readings['complete']).toEqual([1]);
      expect(readings['patchValidity']).toEqual(new Array(patchCount).fill(1));
      expect(readings['pixelValidity']).toEqual(new Array(pixelCount).fill(1));
    } finally {
      harness.destroy();
    }
  },
  120_000
);

it('reuses the compiled contributor and forwards patch embeddings and validity to raster similarity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height, model, patches, pixels} = synthetic.rotary as Fixture;
  const [red, green, blue] = imageSamples(width, height);
  const embeddingWidth = 16;
  const patchCount = 6;
  const layout = getImageDenseFeaturesWeightLayout(model, SYNTHETIC_WEIGHT_SHARD_BYTES);
  const shards = randomWeightShards(layout);
  const expectedPatches = decodeFloat64(patches);
  const expectedPixels = decodeFloat64(pixels);
  const expectedDot = Float64Array.from(
    {length: patchCount},
    (_, index) =>
      expectedPatches[index * embeddingWidth] - 0.25 * expectedPatches[index * embeddingWidth + 1]
  );
  const harness = createRasterTimeSeriesHarness(device);
  const {graph} = harness;
  const resources: Buffer[] = [];
  const track = (buffer: Buffer) => {
    resources.push(buffer);
    return buffer;
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const redBuffer = track(createInputBuffer(device, red));
    const maskBuffer = track(createInputBuffer(device, new Uint32Array(red.length).fill(1)));
    const patchBuffer = track(createOutputBuffer(device, expectedPatches.length));
    const pixelBuffer = track(createOutputBuffer(device, expectedPixels.length));
    const patchValidityBuffer = track(createOutputBuffer(device, patchCount));
    const pixelValidityBuffer = track(createOutputBuffer(device, red.length));
    const completeBuffer = track(createOutputBuffer(device, 1));
    const similarityBuffer = track(createOutputBuffer(device, patchCount));
    const weightBuffers = shards.map(shard => track(createInputBuffer(device, shard)));
    const vectors = importView(graph, 'patches', patchBuffer, 'float32');
    const validity = importView(graph, 'patchValidity', patchValidityBuffer, 'uint32');
    graph.add(
      new GPUImageDenseFeatures({
        device,
        grid: {width, height},
        model,
        image: [
          band(
            importView(graph, 'replay-red', redBuffer, 'float32'),
            importView(graph, 'replay-mask', maskBuffer, 'uint32')
          ),
          band(harness.floats(green)),
          band(harness.floats(blue))
        ],
        weights: {
          layout,
          buffers: weightBuffers.map((buffer, index) =>
            importView(graph, `replay-weight-${index}`, buffer, 'float32')
          )
        },
        output: {
          patchEmbeddings: vectors,
          patchValidity: validity,
          pixelEmbeddings: importView(graph, 'pixels', pixelBuffer, 'float32'),
          pixelValidity: importView(graph, 'pixelValidity', pixelValidityBuffer, 'uint32'),
          status: {complete: importView(graph, 'complete', completeBuffer, 'uint32')}
        }
      })
    );
    graph.add(
      new GPURasterEmbeddingSimilarity({
        dimensions: embeddingWidth,
        pixelCount: patchCount,
        vectors,
        mask: validity,
        metric: 'dot',
        queryCount: 1,
        queries: harness.floats(Float32Array.of(1, -0.25, ...new Array(14).fill(0))),
        output: {similarity: importView(graph, 'similarity', similarityBuffer, 'float32')}
      })
    );
    compiled = graph.compile();
    const verify = async (valid: boolean, stage: string) => {
      if (!compiled) throw new Error('Expected a compiled graph');
      submitGraph(device, compiled, undefined);
      expect(await readUint32(completeBuffer, 1), stage).toEqual([Number(valid)]);
      expect(await readUint32(patchValidityBuffer, patchCount), stage).toEqual(
        new Array(patchCount).fill(Number(valid))
      );
      expect(await readUint32(pixelValidityBuffer, red.length), stage).toEqual(
        new Array(red.length).fill(Number(valid))
      );
      const features = await readFloat32(patchBuffer, expectedPatches.length);
      const upsampled = await readFloat32(pixelBuffer, expectedPixels.length);
      const matches = await readFloat32(similarityBuffer, patchCount);
      if (valid) {
        expectFeatures(`${stage}: patches`, features, expectedPatches);
        expectFeatures(`${stage}: pixels`, upsampled, expectedPixels);
        expectFeatures(`${stage}: similarity`, matches, expectedDot);
      } else {
        expect(features.every(Number.isNaN), stage).toBe(true);
        expect(upsampled.every(Number.isNaN), stage).toBe(true);
        expect(matches.every(Number.isNaN), stage).toBe(true);
      }
    };
    await verify(true, 'baseline');
    maskBuffer.write(Uint32Array.of(0), (red.length - 1) * 4);
    await verify(false, 'one missing RGB channel');
    maskBuffer.write(Uint32Array.of(1), (red.length - 1) * 4);
    await verify(true, 'mask restored');
    redBuffer.write(Float32Array.of(1.01));
    await verify(false, 'out-of-range RGB');
    redBuffer.write(Float32Array.of(red[0]));
    await verify(true, 'RGB restored');
    const {buffer, offset} = layout.tensors['norm.bias'];
    weightBuffers[buffer].write(Float32Array.of(NaN), offset * 4);
    await verify(false, 'nonfinite published feature');
    weightBuffers[buffer].write(Float32Array.of(shards[buffer][offset]), offset * 4);
    await verify(true, 'weights restored');
  } finally {
    compiled?.destroy();
    harness.destroy();
    for (const buffer of resources) buffer.destroy();
  }
}, 120_000);

it('lowers the operation form using graph value names', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height, model, patches} = synthetic.learned as Fixture;
  const [red, green, blue] = imageSamples(width, height);
  const layout = getImageDenseFeaturesWeightLayout(model, SYNTHETIC_WEIGHT_SHARD_BYTES);
  const inputs: Record<string, OperationGraphInput> = {
    red: {format: 'float32', values: red},
    green: {format: 'float32', values: green},
    blue: {format: 'float32', values: blue}
  };
  const buffers = randomWeightShards(layout).map((values, index) => {
    const name = `shard-${index}`;
    inputs[name] = {format: 'float32', values};
    return name;
  });
  const operation = new GPUImageDenseFeaturesOperation({
    device,
    grid: {width, height},
    model,
    weights: {layout, buffers},
    image: [{values: 'red'}, {values: 'green'}, {values: 'blue'}],
    output: {patchEmbeddings: 'patches', status: {complete: 'complete'}}
  });
  try {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [operation],
      outputs: ['patches', 'complete']
    });
    expectFeatures('operation patchEmbeddings', result['patches'], decodeFloat64(patches));
    expect(result['complete']).toEqual(Uint32Array.of(1));
  } finally {
    operation.destroy();
  }
}, 120_000);

it.each([
  {
    name: 'register-checkpoint antialias impulse',
    dataset: synthetic.registerImpulse,
    stage: 'tokens'
  },
  {name: 'the 65th attention key', dataset: synthetic.lastKey, stage: 'block-0-attention'}
] as const)('matches the float64 oracle for $name', async ({dataset, stage}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const {width, height} = dataset;
    const model = dataset.model as ImageDenseFeaturesModel;
    const layout = getImageDenseFeaturesWeightLayout(model);
    const shards = layout.bufferLengths.map(length => new Float32Array(length));
    const tensor = (name: string) => {
      const {buffer, offset, shape} = layout.tensors[name];
      const length = shape.reduce((size, axis) => size * axis, 1);
      return shards[buffer].subarray(offset, offset + length);
    };
    if ('tokens' in dataset) {
      const position = tensor('pos_embed');
      position[1] = 2;
      position[(1 + 1 * 37 + 2) * 4] = 1;
      for (let register = 0; register < 4; register++) {
        tensor('register_tokens')[register * 4 + 2] = register + 1;
      }
    } else {
      tensor('pos_embed').set([3, -1, -1, -1], 64 * 4);
      tensor('blocks.0.norm1.weight').fill(1);
      tensor('blocks.0.attn.qkv.weight')[8] = 65;
      tensor('blocks.0.attn.proj.weight').set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      tensor('blocks.0.ls1.gamma').fill(1);
      tensor('norm.weight').fill(1);
    }
    const [red, green, blue] = imageSamples(width, height);
    const patchCount = (width * height) / (model.patchSize ?? 16) ** 2;
    const plan = resolveImageDenseFeaturesProps({
      device,
      grid: {width, height},
      model,
      image: [band(harness.floats(red)), band(harness.floats(green)), band(harness.floats(blue))],
      weights: {layout, buffers: shards.map(shard => harness.floats(shard))},
      output: {
        patchEmbeddings: harness.output('patches', 'float32', patchCount * 4),
        status: {complete: harness.output('complete', 'uint32', 1)}
      }
    });
    const result = await harness.run({
      getCommandNodes(graph) {
        return createImageDenseFeaturesNodes(graph, plan, (name, view) =>
          name === stage ? [captureFeatureStage(harness, name, view)] : []
        );
      }
    });
    expect(result['complete']).toEqual([1]);
    if ('tokens' in dataset) {
      expect(dataset.ordinaryDifference).toBeGreaterThan(0.1);
      expectFeatures(stage, result[stage], decodeFloat64(dataset.tokens), 1e-6, 2e-5);
    } else {
      expect(dataset.attentionFirstPatch[0]).toBeGreaterThan(1.7);
      expectFeatures(
        'first patch attention',
        result[stage].slice(4, 8),
        dataset.attentionFirstPatch
      );
      expectFeatures(
        'patches influenced by the final key',
        result['patches'],
        decodeFloat64(dataset.patches)
      );
    }
  } finally {
    harness.destroy();
  }
}, 120_000);

it('documents the shared float32 attention precision boundary and preserves the scaled GELU tail', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const {graph} = harness;
    const workgroupSize = TESSERA_NANO_ATTENTION_WORKGROUP_SIZE;
    const attention = getDepthAttentionKernel(2, 4, 1);
    const keys = (name: string, common: number) => {
      const projections = harness.floats(
        Float32Array.of(
          2,
          2,
          0,
          0,
          common,
          0,
          0,
          0,
          0,
          0,
          0,
          0,
          2,
          2,
          0,
          0,
          common,
          1,
          0,
          0,
          1,
          0,
          0,
          0
        )
      );
      return createWGSLKernelNode(graph, {
        id: name,
        operation: name,
        ...attention,
        workgroupSize,
        guardIndex: false,
        invocationCount: 2 * workgroupSize,
        bindings: [
          {name: 'projections', view: projections, type: 'f32', access: 'read'},
          {
            name: 'destination',
            view: harness.output(name, 'float32', 8),
            type: 'f32',
            access: 'read_write'
          }
        ]
      });
    };
    const tail = createWGSLKernelNode(graph, {
      id: 'gelu-tail',
      operation: 'gelu-tail',
      invocationCount: 1,
      declarations: DEPTH_GELU_WGSL,
      bindings: [
        {name: 'source', view: harness.floats(Float32Array.of(-9)), type: 'f32', access: 'read'},
        {
          name: 'destination',
          view: harness.output('gelu', 'float32', 1),
          type: 'f32',
          access: 'read_write'
        }
      ],
      body: 'destination[destinationOffset] = gelu(source[sourceOffset]) * 1e18;'
    });
    const result = await harness.run({
      getCommandNodes() {
        return [keys('rounded', 2 ** 25), keys('centred', 0), tail];
      }
    });
    const {attentionCommonKey, geluTailScaled} = synthetic.handChecks;
    expectFeatures('rounded logits', result['rounded'].slice(0, 1), [0.5], 1e-6, 0);
    expectFeatures('larger logit represented near zero', result['centred'].slice(0, 1), [
      attentionCommonKey
    ]);
    // The shared erf approximation has ~1.5% relative error at -9; a zero tail fails.
    expectFeatures('GELU(-9) times 1e18', result['gelu'], [geluTailScaled], 0.025, 0);
  } finally {
    harness.destroy();
  }
}, 120_000);

it.each([
  true,
  false
])('hands 384-wide patches through projection to k-means with valid RGB %s', async valid => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const width = 48;
    const height = 16;
    const patchCount = 3;
    const model = {...IMAGE_DENSE_FEATURES_SMALL_MODEL, blockCount: 1};
    const {embeddingWidth} = model;
    const [red, green, blue] = imageSamples(width, height);
    const mask = new Uint32Array(width * height).fill(1);
    mask[0] = Number(valid);
    const layout = getImageDenseFeaturesWeightLayout(model);
    const patchEmbeddings = harness.output('patches', 'float32', patchCount * embeddingWidth);
    const patchValidity = harness.output('patchValidity', 'uint32', patchCount);
    const projected = harness.output('projected', 'float32', patchCount * 2);
    const components = new Float32Array(embeddingWidth * 2);
    components[5] = 1;
    components[embeddingWidth + 231] = 1;
    const result = await harness.run([
      new GPUImageDenseFeatures({
        device,
        grid: {width, height},
        model,
        image: [
          band(harness.floats(red), harness.integers(mask)),
          band(harness.floats(green)),
          band(harness.floats(blue))
        ],
        weights: {layout, buffers: randomWeightShards(layout).map(shard => harness.floats(shard))},
        output: {
          patchEmbeddings,
          patchValidity,
          status: {complete: harness.output('complete', 'uint32', 1)}
        }
      }),
      new GPURasterEmbeddingProjection({
        pixelCount: patchCount,
        dimensions: embeddingWidth,
        vectors: patchEmbeddings,
        mask: patchValidity,
        mean: harness.floats(new Float32Array(embeddingWidth)),
        components: harness.floats(components),
        componentCount: 2,
        output: {projected}
      }),
      new GPURasterEmbeddingKMeans({
        pixelCount: patchCount,
        dimensions: 2,
        vectors: projected,
        mask: patchValidity,
        clusterCount: 1,
        maximumIterations: 2,
        output: {
          labels: harness.output('labels', 'uint32', patchCount),
          centroids: harness.output('centroid', 'float32', 2),
          counts: harness.output('counts', 'uint32', 1)
        }
      })
    ]);
    expect(result['complete']).toEqual([Number(valid)]);
    expect(result['patchValidity']).toEqual(new Array(patchCount).fill(Number(valid)));
    expect(result['labels']).toEqual(new Array(patchCount).fill(valid ? 0 : 0xffffffff));
    expect(result['counts']).toEqual([valid ? patchCount : 0]);
    if (valid) {
      const expected = Array.from({length: patchCount}, (_, index) => [
        result['patches'][index * embeddingWidth + 5],
        result['patches'][index * embeddingWidth + 231]
      ]);
      expectFeatures('projected components', result['projected'], expected.flat());
      expectFeatures(
        'cluster mean',
        result['centroid'],
        [0, 1].map(
          component => expected.reduce((sum, vector) => sum + vector[component], 0) / patchCount
        )
      );
    } else {
      expect(result['projected'].every(Number.isNaN)).toBe(true);
    }
  } finally {
    harness.destroy();
  }
}, 120_000);

const checkpointDirectory: string | undefined = import.meta.env[
  'VITE_IMAGE_DENSE_FEATURES_WEIGHTS'
];

it.runIf(Boolean(checkpointDirectory))(
  'matches all twelve Depth Anything V2 Small blocks in two bounded GPU segments',
  async () => {
    const directory = checkpointDirectory as string;
    const encoded = directory.replace(/\/$/, '').split('/').map(encodeURIComponent).join('/');
    const base = directory.startsWith('/') ? `/@fs${encoded}` : `/${encoded}`;
    const pointer = await fetch(`${base}/dino-depth-small-current.json`, {
      headers: {Accept: 'application/json'},
      cache: 'no-store'
    });
    let root = base;
    if (pointer.status !== 404) {
      expect(pointer.ok).toBe(true);
      const {generation} = (await pointer.json()) as {generation: string};
      expect(generation).toMatch(/^dino-depth-small-[a-z0-9_]+$/);
      root = `${base}/${generation}`;
      const metadata = await fetch(`${root}/checkpoint-expected.json`);
      expect(metadata.ok).toBe(true);
      const published = (await metadata.json()) as typeof checkpoint;
      expect(published.segments).toEqual(checkpoint.segments);
    }
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {width, height} = checkpoint;
    const [red, green, blue] = imageSamples(width, height);
    const expectedPatches = decodeFloat64(checkpoint.patches);
    const expectedSplit = decodeFloat64(checkpoint.splitTokens);

    const runSegment = async (
      segment: (typeof checkpoint.segments)[number],
      incoming?: number[]
    ) => {
      const harness = createRasterTimeSeriesHarness(device);
      const weights: Buffer[] = [];
      try {
        const layoutResponse = await fetch(`${root}/${segment.stem}-layout.json`);
        expect(layoutResponse.ok, segment.stem).toBe(true);
        const layout = (await layoutResponse.json()) as ImageDenseFeaturesWeightLayout;
        expect(layout.bufferLengths).toEqual(segment.bufferLengths);
        for (const [index, expected] of segment.sha256.entries()) {
          const response = await fetch(`${root}/${segment.stem}-${index}.f32`);
          expect(response.ok).toBe(true);
          const bytes = await response.arrayBuffer();
          expect(bytes.byteLength).toBe(layout.bufferLengths[index] * 4);
          const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
          expect(Array.from(digest, value => value.toString(16).padStart(2, '0')).join('')).toBe(
            expected
          );
          weights.push(createInputBuffer(device, decodeFloat32(bytes)));
        }
        const props: GPUImageDenseFeaturesProps = {
          device,
          grid: {width, height},
          model: {
            ...checkpoint.model,
            blockCount: segment.blockCount,
            variant: 'dinov2',
            positionInterpolation: 'legacy'
          },
          image: [
            band(harness.floats(red)),
            band(harness.floats(green)),
            band(harness.floats(blue))
          ],
          weights: {
            layout,
            buffers: weights.map((buffer, index) =>
              importView(harness.graph, `checkpoint-weight-${index}`, buffer, 'float32')
            )
          },
          output: {
            patchEmbeddings: harness.output('patches', 'float32', expectedPatches.length),
            status: {complete: harness.output('complete', 'uint32', 1)}
          }
        };
        const plan = resolveImageDenseFeaturesProps(
          props,
          incoming ? harness.floats(incoming) : undefined
        );
        expect(plan.weightByteLength + plan.peakActivationByteLength).toBeLessThan(60 * 1024 ** 2);
        const boundary = `block-${segment.blockCount - 1}`;
        const result = await harness.run({
          getCommandNodes(graph) {
            return createImageDenseFeaturesNodes(graph, plan, (stage, view) =>
              !incoming && stage === boundary ? [captureFeatureStage(harness, 'split', view)] : []
            );
          }
        });
        expect(result['complete']).toEqual([1]);
        return result;
      } finally {
        harness.destroy();
        for (const buffer of weights) buffer.destroy();
      }
    };

    const leading = await runSegment(checkpoint.segments[0]);
    const split = leading['split'];
    expectFeatures('unnormalized tokens after block 8', split, expectedSplit, 1.5e-3, 1e-3);
    const trailing = await runSegment(checkpoint.segments[1], split);
    expectFeatures(
      'normalized patch features after block 12',
      trailing['patches'],
      expectedPatches,
      1.5e-3,
      1e-3
    );
  },
  180_000
);
