// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUImageSegmentAnything,
  GPUImageSegmentAnythingOperation,
  getMobileSAMOutputSizes,
  MOBILE_SAM_CONFIGURATION,
  prepareMobileSAMWeights,
  type GPUImageSegmentAnythingDecodeProps,
  type MobileSAMCheckpointLayout,
  type MobileSAMConfiguration
} from '../../../src/raster-analysis/segment-anything';
import {tinyViTBlock} from '../../../src/raster-analysis/segment-anything/mobile-sam-encoder';
import {
  getMobileSAMCommandNodes,
  mobileSAMPort,
  MobileSAMProgram
} from '../../../src/raster-analysis/segment-anything/mobile-sam-program';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {
  band,
  deterministicMobileSAMValues,
  getSyntheticImageChannel,
  getSyntheticMobileSAMWeights,
  SYNTHETIC_MOBILE_SAM_CONFIGURATION
} from './mobile-sam-test-data';
import checkpoint from './checkpoint-mobile-sam.json';
import encoderCheckpoint from './checkpoint-mobile-sam-encoder.json';
import reference from './synthetic-mobile-sam.json';

type Harness = ReturnType<typeof createRasterTimeSeriesHarness>;
type PromptCase = {
  points: number[][];
  labels: number[];
  box: number[] | null;
  multimask: boolean;
};
type GoldenOutputs = Record<
  'maskLogits' | 'lowResolutionLogits' | 'iou' | 'promptEmbedding',
  number[]
>;

function uploadGroups(
  harness: Harness,
  groups: Readonly<Record<string, Float32Array>>,
  stage?: 'decode'
) {
  return Object.fromEntries(
    Object.entries(groups)
      .filter(([name]) => !stage || !name.startsWith('image_encoder.'))
      .map(([name, values]) => [name, harness.floats(values)])
  );
}

function decodeProps(
  harness: Harness,
  id: string,
  grid: {width: number; height: number},
  configuration: MobileSAMConfiguration,
  weights: GPUImageSegmentAnythingDecodeProps['weights'],
  embedding: GraphDataView<'float32'>,
  prompts: PromptCase,
  complete?: GraphDataView<'uint32'>
): GPUImageSegmentAnythingDecodeProps {
  const sizes = getMobileSAMOutputSizes(
    grid,
    prompts.labels.length,
    Boolean(prompts.box),
    prompts.multimask,
    configuration
  );
  return {
    id,
    stage: 'decode',
    device: harness.graph.device,
    grid,
    configuration,
    weights,
    embedding,
    inputStatus: complete ? {complete} : undefined,
    points: prompts.points.length
      ? {
          count: prompts.points.length,
          coordinates: harness.floats(prompts.points.flat()),
          labels: harness.integers(prompts.labels)
        }
      : undefined,
    box: prompts.box ? harness.floats(prompts.box) : undefined,
    multimask: prompts.multimask,
    output: {
      maskLogits: harness.output(`${id}-maskLogits`, 'float32', sizes.maskLogits),
      lowResolutionLogits: harness.output(
        `${id}-lowResolutionLogits`,
        'float32',
        sizes.lowResolutionLogits
      ),
      iou: harness.output(`${id}-iou`, 'float32', sizes.iou),
      promptEmbedding: harness.output(`${id}-promptEmbedding`, 'float32', sizes.promptEmbedding),
      status: {complete: harness.output(`${id}-complete`, 'uint32', 1)}
    }
  };
}

function expectClose(
  actual: readonly number[],
  expected: readonly number[],
  message: string,
  absoluteTolerance = 3e-5,
  relativeTolerance = 2e-4
) {
  expect(actual.length, message).toBe(expected.length);
  let worstRatio = 0;
  let worstIndex = 0;
  for (let index = 0; index < expected.length; index++) {
    const difference = Math.abs(actual[index] - expected[index]);
    const limit = absoluteTolerance + Math.abs(expected[index]) * relativeTolerance;
    const ratio = Number.isFinite(difference) ? difference / limit : Infinity;
    if (ratio > worstRatio) {
      worstIndex = index;
      worstRatio = ratio;
    }
  }
  expect(
    worstRatio,
    `${message} at ${worstIndex}: GPU ${actual[worstIndex]}, NumPy ${expected[worstIndex]}`
  ).toBeLessThanOrEqual(1);
}

function expectDecoder(actual: Record<string, number[]>, name: string, expected: GoldenOutputs) {
  expect(actual[`${name}-complete`]).toEqual([1]);
  for (const [output, values] of Object.entries(expected))
    expectClose(actual[`${name}-${output}`], values, `${name} ${output}`);
}

it('encodes once and matches NumPy float64 for point, box, and multimask decoding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const configuration = SYNTHETIC_MOBILE_SAM_CONFIGURATION;
  const {grid} = reference;
  const packed = getSyntheticMobileSAMWeights();
  const weights = uploadGroups(harness, packed.groups);
  const embedding = harness.output('embedding', 'float32', reference.embedding.length);
  const complete = harness.output('encoder-complete', 'uint32', 1);
  const image = [
    band(harness.floats(getSyntheticImageChannel(0))),
    band(harness.floats(getSyntheticImageChannel(1))),
    band(harness.floats(getSyntheticImageChannel(2)))
  ] as const;
  const encoder = new GPUImageSegmentAnything({
    stage: 'encode',
    device,
    grid,
    configuration,
    weights,
    image,
    output: {embedding, status: {complete}}
  });
  const invalidRed = new Uint32Array(grid.width * grid.height).fill(1);
  invalidRed[3 * grid.width + 5] = 0;
  const maskedEncoder = new GPUImageSegmentAnything({
    id: 'masked-image',
    stage: 'encode',
    device,
    grid,
    configuration,
    weights,
    image: [band(image[0].storage.values, harness.integers(invalidRed)), image[1], image[2]],
    output: {
      embedding: harness.output('masked-embedding', 'float32', reference.embedding.length),
      status: {complete: harness.output('masked-encoder-complete', 'uint32', 1)}
    }
  });
  const decoders = reference.cases.map(
    prompts =>
      new GPUImageSegmentAnything(
        decodeProps(
          harness,
          prompts.name,
          grid,
          configuration,
          weights,
          embedding,
          prompts,
          complete
        )
      )
  );
  const invalid = new GPUImageSegmentAnything(
    decodeProps(
      harness,
      'incomplete-input',
      grid,
      configuration,
      weights,
      embedding,
      reference.cases[0],
      harness.integers([0])
    )
  );
  const result = await harness.run([encoder, ...decoders, invalid, maskedEncoder]);
  expect(result['masked-encoder-complete']).toEqual([0]);
  expect(result['masked-embedding'].every(Number.isNaN)).toBe(true);
  expect(result['encoder-complete']).toEqual([1]);
  expectClose(result['embedding'], reference.embedding, 'TinyViT embedding');
  for (const prompts of reference.cases) expectDecoder(result, prompts.name, prompts.outputs);
  expect(result['incomplete-input-complete']).toEqual([0]);
  for (const output of ['maskLogits', 'lowResolutionLogits', 'iou', 'promptEmbedding'])
    expect(result[`incomplete-input-${output}`].every(Number.isNaN)).toBe(true);
}, 120_000);

it('merges an uneven second attention partition through the logical graph operation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const golden = reference.partitioned;
  const configuration = {...SYNTHETIC_MOBILE_SAM_CONFIGURATION, imageSize: golden.imageSize};
  const sizes = getMobileSAMOutputSizes(golden.grid, 1, true, false, configuration);
  const decoderWeights = Object.entries(getSyntheticMobileSAMWeights().groups).filter(
    ([name]) => !name.startsWith('image_encoder.')
  );
  const result = await runOperationGraph(device, {
    inputs: {
      ...Object.fromEntries(
        decoderWeights.map(([name, values]) => [name, {format: 'float32' as const, values}])
      ),
      embedding: {
        format: 'float32',
        values: deterministicMobileSAMValues('partitioned-decoder-input', sizes.embedding)
      },
      coordinates: {format: 'float32', values: Float32Array.from(golden.points.flat())},
      labels: {format: 'uint32', values: Uint32Array.from(golden.labels)},
      box: {format: 'float32', values: Float32Array.from(golden.box)}
    },
    operations: [
      new GPUImageSegmentAnythingOperation({
        stage: 'decode',
        device,
        grid: golden.grid,
        configuration,
        embedding: 'embedding',
        points: {count: 1, coordinates: 'coordinates', labels: 'labels'},
        box: 'box',
        weights: Object.fromEntries(decoderWeights.map(([name]) => [name, name])),
        output: {
          lowResolutionLogits: 'lowResolutionLogits',
          maskLogits: 'maskLogits',
          iou: 'iou',
          promptEmbedding: 'promptEmbedding',
          status: {complete: 'complete'}
        }
      })
    ],
    outputs: ['lowResolutionLogits', 'maskLogits', 'iou', 'promptEmbedding', 'complete']
  });
  expect(Array.from(result['complete'])).toEqual([1]);
  for (const [name, output] of Object.entries(golden.outputs))
    expectClose(Array.from(result[name]), output, `partitioned ${name}`);
}, 120_000);

const checkpointUrl = import.meta.env['VITE_MOBILE_SAM_WEIGHTS'] as string | undefined;

async function loadCheckpointFile(filename: string) {
  const directory = checkpointUrl!.replace(/\/$/, '');
  const response = await fetch(`${directory}/${filename}`);
  if (!response.ok)
    throw new Error(`Unable to fetch MobileSAM fixture ${filename}: ${response.status}`);
  return response;
}

async function readCheckpointWeights() {
  const [layout, values] = await Promise.all([
    loadCheckpointFile('mobile-sam-layout.json').then(
      response => response.json() as Promise<MobileSAMCheckpointLayout>
    ),
    loadCheckpointFloat32('mobile-sam-weights.f32')
  ]);
  return prepareMobileSAMWeights(values, layout);
}

async function loadCheckpointFloat32(filename: string) {
  return new Float32Array(await (await loadCheckpointFile(filename)).arrayBuffer());
}

function expectCheckpointMasks(
  result: Record<string, number[]>,
  id: string,
  golden: typeof checkpoint
) {
  expect(result[`${id}-complete`]).toEqual([1]);
  expectClose(result[`${id}-iou`], golden.iou, `${id} predicted IoU`, 0.002, 0.001);
  const pixelCount = golden.grid.width * golden.grid.height;
  const masks = result[`${id}-maskLogits`];
  for (const [index, [row, column]] of golden.positions.entries()) {
    const values = Array.from(
      {length: 3},
      (_, mask) => masks[mask * pixelCount + row * golden.grid.width + column]
    );
    expectClose(values, golden.logitSamples[index], `${id} pixel ${row},${column}`, 0.025, 0.005);
    if (golden.logitSamples[index][golden.best] > 0) {
      expect(values[golden.best], `${id} selected mask at ${row},${column}`).toBeGreaterThan(0);
    }
  }
  let intersection = 0;
  let union = 0;
  const [start, end] = golden.square;
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    const row = Math.floor(pixel / golden.grid.width);
    const column = pixel % golden.grid.width;
    const inSquare = row >= start && row < end && column >= start && column < end;
    const predicted = masks[golden.best * pixelCount + pixel] > 0;
    intersection += Number(inSquare && predicted);
    union += Number(inSquare || predicted);
  }
  expect(Math.abs(intersection / union - golden.squareIoU)).toBeLessThanOrEqual(0.03);
}

it.skipIf(!checkpointUrl)(
  'decodes the pinned MobileSAM checkpoint on a bright-square image embedding',
  async () => {
    const [groups, embedding] = await Promise.all([
      readCheckpointWeights(),
      loadCheckpointFloat32('mobile-sam-reference-embedding.f32')
    ]);
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRasterTimeSeriesHarness(device);
    const weights = uploadGroups(harness, groups, 'decode');
    const contributor = new GPUImageSegmentAnything(
      decodeProps(
        harness,
        'checkpoint',
        checkpoint.grid,
        MOBILE_SAM_CONFIGURATION,
        weights,
        harness.floats(embedding),
        {points: [checkpoint.point], labels: [1], box: null, multimask: true}
      )
    );
    expectCheckpointMasks(await harness.run(contributor), 'checkpoint', checkpoint);
  },
  120_000
);

it.skipIf(!checkpointUrl)(
  'runs the checkpoint encoder and decoder from RGB on a bounded canvas',
  async () => {
    const groups = await readCheckpointWeights();
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRasterTimeSeriesHarness(device);
    const golden = encoderCheckpoint.endToEnd;
    const [start, end] = golden.square;
    const {grid} = golden;
    const color = Float32Array.from({length: grid.width * grid.height}, (_, pixel) => {
      const row = Math.floor(pixel / grid.width);
      const column = pixel % grid.width;
      return row >= start && row < end && column >= start && column < end ? 240 : 15;
    });
    const rgb = band(harness.floats(color));
    const configuration = {...MOBILE_SAM_CONFIGURATION, imageSize: golden.canvas};
    const weights = uploadGroups(harness, groups);
    const sizes = getMobileSAMOutputSizes(grid, 1, false, true, configuration);
    const embedding = harness.output('checkpoint-encoder-embedding', 'float32', sizes.embedding);
    const complete = harness.output('checkpoint-encoder-complete', 'uint32', 1);
    const encode = new GPUImageSegmentAnything({
      stage: 'encode',
      device,
      grid,
      configuration,
      weights,
      image: [rgb, rgb, rgb],
      output: {embedding, status: {complete}}
    });
    const decode = new GPUImageSegmentAnything(
      decodeProps(
        harness,
        'checkpoint-end-to-end',
        grid,
        configuration,
        weights,
        embedding,
        {points: [golden.point], labels: [1], box: null, multimask: true},
        complete
      )
    );
    const outputs = await harness.run([encode, decode]);
    expect(outputs['checkpoint-encoder-complete']).toEqual([1]);
    expect(outputs['checkpoint-encoder-embedding'].every(Number.isFinite)).toBe(true);
    expectClose(
      golden.embeddingIndices.map(index => outputs['checkpoint-encoder-embedding'][index]),
      golden.embeddingSamples,
      'checkpoint encoder embedding',
      0.003,
      0.002
    );
    expectCheckpointMasks(outputs, 'checkpoint-end-to-end', golden);
  },
  120_000
);

it.skipIf(!checkpointUrl)(
  'matches the default checkpoint encoder at interior pixels of a full 14×14 attention window',
  async () => {
    const [groups, input] = await Promise.all([
      readCheckpointWeights(),
      loadCheckpointFloat32('mobile-sam-reference-window-input.f32')
    ]);
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRasterTimeSeriesHarness(device);
    const program = new MobileSAMProgram();
    const stage = MOBILE_SAM_CONFIGURATION.stages[2];
    const inputPort = mobileSAMPort(
      'checkpoint-window-input',
      stage.window ** 2 * stage.channels,
      'float32'
    );
    expect(input.length).toBe(inputPort.length);
    const tile = tinyViTBlock(
      program,
      'image_encoder.layers.2.blocks.0',
      {data: inputPort, side: stage.window, channels: stage.channels},
      stage.heads,
      stage.window
    );
    const groupName = 'image_encoder.layers.2';
    const weightGroup = program.weightGroups.get(groupName)!;
    const output = mobileSAMPort('checkpoint-window-output', inputPort.length, 'float32');
    program.kernel(
      'publish-window-output',
      {source: tile.data},
      {destination: output},
      output.length,
      'destination[destinationOffset + index] = source[sourceOffset + index];'
    );
    const bindings = {
      [inputPort.name]: harness.floats(input),
      [weightGroup.name]: harness.floats(groups[groupName].subarray(0, weightGroup.length)),
      [output.name]: harness.output('window', 'float32', output.length)
    };
    const result = await harness.run({
      getCommandNodes: graph =>
        getMobileSAMCommandNodes(graph, 'checkpoint-window', device, program, bindings)
    });
    const golden = encoderCheckpoint.windowTile;
    for (const [index, [row, column]] of golden.positions.entries()) {
      const first = (row * stage.window + column) * stage.channels;
      expectClose(
        result['window'].slice(first, first + stage.channels),
        golden.values[index],
        `checkpoint window [${row},${column}]`,
        0.002,
        0.002
      );
    }
  },
  120_000
);
