// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  mobileSAMPort,
  type MobileSAMBindings,
  type MobileSAMTensor
} from '../../../src/raster-analysis/segment-anything/mobile-sam-program';
import {
  planSAM2Decoder,
  planSAM2MaskOutputs
} from '../../../src/raster-analysis/segment-anything-2/sam2-decoder';
import {
  planSAM2EncodeCompletion,
  planSAM2Encoder
} from '../../../src/raster-analysis/segment-anything-2/sam2-encoder';
import {
  attendSAM2Global,
  planSAM2WindowAttention
} from '../../../src/raster-analysis/segment-anything-2/sam2-hiera-attention';
import {
  publishSAM2Completion,
  publishSAM2Tensor
} from '../../../src/raster-analysis/segment-anything-2/sam2-kernels';
import {getSAM2FeatureSizes} from '../../../src/raster-analysis/segment-anything-2/sam2-parameters';
import {planSAM2ImagePreparation} from '../../../src/raster-analysis/segment-anything-2/sam2-preprocessing';
import {
  getSAM2CommandNodes,
  preflightSAM2Program,
  SAM2Program
} from '../../../src/raster-analysis/segment-anything-2/sam2-program';
import {planSAM2Prompts} from '../../../src/raster-analysis/segment-anything-2/sam2-prompts';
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
  getDecoderFixtureWeights,
  getEncoderFixtureWeights,
  getPromptedMaskFixtureWeights,
  packFixtureGroups,
  TEST_BACKGROUND,
  TEST_GRID,
  TEST_IOU_LOGITS,
  TEST_MODEL,
  TEST_POSITION_TILE,
  TEST_RED
} from './sam2-fixture';
import {
  decoderReference,
  geluReference,
  globalAttentionReference,
  hieraFirstStageReference,
  interpolateLearnedPosition,
  normalizeFirstChannel,
  promptedMaskLogitReference,
  promptReference,
  resizeChannel,
  resizeLogits,
  selectStableMaskReference,
  windowAttentionReference
} from './sam2-reference';

type Harness = ReturnType<typeof createRasterTimeSeriesHarness>;

function producer(
  harness: Harness,
  name: string,
  program: SAM2Program,
  bindings: MobileSAMBindings,
  overrides: Record<string, readonly number[]> = {}
): GPUCommandNodeProducer {
  const inputs = {
    ...bindings,
    ...Object.fromEntries(
      Object.entries(packFixtureGroups(program, overrides)).map(([key, data]) => [
        key,
        harness.floats(data)
      ])
    )
  };
  const device = harness.graph.device;
  preflightSAM2Program(name, device, program, inputs);
  return {getCommandNodes: graph => getSAM2CommandNodes(graph, name, device, program, inputs)};
}

function observe<Format extends 'float32' | 'uint32'>(
  program: SAM2Program,
  harness: Harness,
  name: string,
  source: MobileSAMTensor<Format>
) {
  const destination = mobileSAMPort(name, source.length, source.format);
  program.kernel(
    name,
    {source},
    {destination},
    source.length,
    /* wgsl */ `
    destination[destinationOffset + index] = source[sourceOffset + index];
  `
  );
  return harness.output(name, source.format, source.length);
}

function expectClose(actual: readonly number[], expected: readonly number[], tolerance = 3e-5) {
  expect(actual.length).toBe(expected.length);
  let worstError = 0;
  for (let index = 0; index < expected.length; index++) {
    const error = Math.abs(actual[index] - expected[index]);
    worstError = Math.max(worstError, Number.isFinite(error) ? error : Infinity);
  }
  expect(worstError).toBeLessThanOrEqual(tolerance);
}

it('keeps K and V unpooled, includes padded projected cells, and reassembles global query batches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const side = 6;
    const source = Array.from({length: side ** 2 * 2}, (_, index) => (((index * 7) % 19) - 9) / 8);
    const rows = 130;
    const projected = Array.from({length: rows}, (_, row) => {
      const sign = row % 2 ? 1 : -1;
      return [1, sign / 2, sign / 2, 1, sign, sign, 1, sign, 2 * sign, 1, 3, -sign];
    }).flat();
    const program = new SAM2Program();
    const windows = planSAM2WindowAttention(
      program,
      'local',
      {data: mobileSAMPort('input', source.length, 'float32'), side, channels: 2},
      2,
      2,
      4,
      2
    );
    const global = attendSAM2Global(
      program,
      'global',
      mobileSAMPort('projected', projected.length, 'float32'),
      rows,
      4,
      2
    );
    const actual = await harness.run(
      producer(
        harness,
        'test-attention',
        program,
        {
          input: harness.floats(source),
          projected: harness.floats(projected),
          windows: observe(program, harness, 'windows', windows),
          global: observe(program, harness, 'global', global)
        },
        {
          'local.attn.qkv.weight': [0.5, 0, 0, -0.625, 1, 0, 0, 0.25, 2, 0, 0, -1],
          'local.attn.qkv.bias': [0.25, -0.25, 0.125, -0.125, -0.75, 0.5]
        }
      )
    );
    expectClose(actual['windows'], windowAttentionReference(source, side));
    const scaled = globalAttentionReference(projected, rows);
    const unscaled = globalAttentionReference(projected, rows, 1);
    expect(
      Math.max(...scaled.map((value, index) => Math.abs(value - unscaled[index])))
    ).toBeGreaterThan(0.01);
    expectClose(actual['global'], scaled);
  } finally {
    harness.destroy();
  }
}, 120_000);

it('antialiases nonsquare RGB while reporting an invalid source pixel outside the sampled center', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const grid = {width: 5, height: 3};
    const side = 2;
    const colors = [
      Array.from({length: 15}, (_, index) => (index === 4 ? 255 : 0)),
      Array.from({length: 15}, (_, index) => index * 4),
      Array.from({length: 15}, (_, index) => 255 - index * 8)
    ];
    const program = new SAM2Program();
    const prepared = planSAM2ImagePreparation(program, grid, side, [true, false, false]);
    const actual = await harness.run(
      producer(harness, 'test-resize', program, {
        red: harness.floats(colors[0]),
        redMask: harness.integers([0, ...new Array<number>(14).fill(1)]),
        green: harness.floats(colors[1]),
        blue: harness.floats(colors[2]),
        prepared: observe(program, harness, 'prepared', prepared.image.data),
        invalid: observe(program, harness, 'invalid', prepared.invalid)
      })
    );
    const planes = colors.map((data, channel) => resizeChannel(data, grid, side, channel));
    const expected = planes[0].flatMap((value, pixel) => [
      value,
      planes[1][pixel],
      planes[2][pixel]
    ]);
    expectClose(actual['prepared'], expected);
    expect(actual['invalid']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('encodes box corners before clicks, appends one padding token, and embeds dense mask logits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const program = new SAM2Program();
    const {tokens, keys, invalid, invalidMask} = planSAM2Prompts(program, TEST_MODEL, TEST_GRID, {
      pointCount: 2,
      hasBox: true,
      hasMask: true
    });
    const prompt = Array.from({length: 64}, (_, index) => (index - 29) / 8);
    const actual = await harness.run(
      producer(
        harness,
        'test-prompts',
        program,
        {
          'features.embedding': harness.floats(new Array<number>(64).fill(0.25)),
          'features.status.complete': harness.integers([1]),
          'points.coordinates': harness.floats([1, 0.5, 2, 0]),
          'points.labels': harness.integers([1, 0]),
          box: harness.floats([0, 0, 3, 2]),
          maskPrompt: harness.floats(prompt),
          tokens: observe(program, harness, 'tokens', tokens),
          keys: observe(program, harness, 'keys', keys),
          invalid: observe(program, harness, 'invalid', invalid),
          invalidMask: observe(program, harness, 'invalidMask', invalidMask!)
        },
        {
          'sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix': [
            0.125, 0, 0, 0, 0, 0, 0, 0, -0.25
          ],
          'sam_prompt_encoder.point_embeddings.0.weight': [0, 0, 0, 0, 0, 0, 0, 0, 0],
          'sam_prompt_encoder.point_embeddings.1.weight': [1, 0, 0, 0, 0, 0, 0, 0, 1],
          'sam_prompt_encoder.point_embeddings.2.weight': [2, 0, 0, 0, 0, 0, 0, 0, 2],
          'sam_prompt_encoder.point_embeddings.3.weight': [3, 0, 0, 0, 0, 0, 0, 0, 3],
          'sam_prompt_encoder.not_a_point_embed.weight': [9, 0, 0, 0, 0, 0, 0, 0, -3],
          'sam_prompt_encoder.mask_downscaling.0.weight': [1],
          'sam_prompt_encoder.mask_downscaling.1.weight': [1],
          'sam_prompt_encoder.mask_downscaling.3.weight': [0, 0, 0, 1],
          'sam_prompt_encoder.mask_downscaling.4.weight': [1],
          'sam_prompt_encoder.mask_downscaling.6.weight': [1],
          'sam_prompt_encoder.mask_downscaling.6.bias': [0.6]
        }
      )
    );
    expect(actual['invalid']).toEqual([0]);
    expect(actual['invalidMask']).toEqual([0]);
    const sparse = actual['tokens'];
    expect(sparse).toHaveLength(11 * 16);
    const observed = [6, 7, 8, 9, 10].flatMap(row => [sparse[row * 16], sparse[row * 16 + 8]]);
    const expected = [
      ...promptReference([0, 0], 2, TEST_GRID, 32),
      ...promptReference([3, 2], 3, TEST_GRID, 32),
      ...promptReference([1, 0.5], 1, TEST_GRID, 32),
      ...promptReference([2, 0], 0, TEST_GRID, 32),
      9,
      -3
    ];
    expectClose(observed, expected);
    expectClose(
      actual['keys'],
      [18, 22, 50, 54].flatMap(pixel => {
        const first = geluReference(normalizeFirstChannel(prompt[pixel], 2, 1e-6));
        const second = geluReference(normalizeFirstChannel(first, 8, 1e-6));
        return [0.85 + second, ...new Array<number>(15).fill(0.25)];
      })
    );
  } finally {
    harness.destroy();
  }
});

it('passes all three encoder features into SAM decoding and publishes ordered masks and stability fallback', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const sizes = getSAM2FeatureSizes(TEST_MODEL);
    const embedding = harness.output('embedding', 'float32', sizes.embedding);
    const fine = harness.output('fine', 'float32', sizes.highResolutionFeatures[0]);
    const middle = harness.output('middle', 'float32', sizes.highResolutionFeatures[1]);
    const encodeComplete = harness.output('encode-complete', 'uint32', 1);
    const encoder = planSAM2Encoder(TEST_MODEL, TEST_GRID, [false, false, false]);
    const encode = producer(
      harness,
      'test-encoder',
      encoder,
      {
        red: harness.floats(TEST_RED),
        green: harness.floats([20, 50, 100, 160, 170, 190]),
        blue: harness.floats([80, 90, 100, 120, 140, 160]),
        'output.embedding': embedding,
        'output.highResolutionFeatures[0]': fine,
        'output.highResolutionFeatures[1]': middle,
        'output.status.complete': encodeComplete
      },
      getEncoderFixtureWeights()
    );
    const points = harness.floats([1, 0]);
    const labels = harness.integers([1]);
    const decode = (name: string, multimask: boolean, certified: boolean) => {
      const program = planSAM2Decoder(TEST_MODEL, TEST_GRID, {
        pointCount: 1,
        hasBox: false,
        hasMask: false,
        multimask,
        dynamicMultimask: true
      });
      const maskCount = multimask ? 3 : 1;
      return producer(
        harness,
        name,
        program,
        {
          'features.embedding': embedding,
          'features.highResolutionFeatures[0]': fine,
          'features.highResolutionFeatures[1]': middle,
          'features.status.complete': certified ? encodeComplete : harness.integers([0]),
          'points.coordinates': points,
          'points.labels': labels,
          'output.lowResolutionLogits': harness.output(`${name}-low`, 'float32', 64 * maskCount),
          'output.maskLogits': harness.output(`${name}-grid`, 'float32', 6 * maskCount),
          'output.iou': harness.output(`${name}-iou`, 'float32', maskCount),
          'output.objectScoreLogit': harness.output(`${name}-object`, 'float32', 1),
          'output.status.complete': harness.output(`${name}-complete`, 'uint32', 1)
        },
        getDecoderFixtureWeights()
      );
    };
    const actual = await harness.run([
      encode,
      decode('multi', true, true),
      decode('single', false, true),
      decode('invalid', true, false)
    ]);
    const red = resizeChannel(TEST_RED, TEST_GRID, 32, 0);
    const patches = Array.from({length: 64}, (_, pixel) => {
      const column = pixel % 8;
      const row = Math.floor(pixel / 8);
      return (
        red[row * 128 + column * 4] +
        interpolateLearnedPosition(TEST_BACKGROUND, 8, column, row) +
        TEST_POSITION_TILE[(row % 4) * 4 + (column % 4)]
      );
    });
    const expectedFine = hieraFirstStageReference(patches, 8).flatMap(value => [value, 2]);
    const expectedMiddle = Array.from({length: 16}, () => [2, 0, 0, 0]).flat();
    expect(actual['encode-complete']).toEqual([1]);
    expectClose(
      actual['embedding'],
      Array.from({length: 64}, (_, index) => (index % 16 === 0 ? 1.5 : 0))
    );
    expectClose(actual['fine'], expectedFine);
    expectClose(actual['middle'], expectedMiddle);
    const masks = decoderReference(expectedFine, expectedMiddle, 8);
    const scores = TEST_IOU_LOGITS.map(logit => 1 / (1 + Math.exp(-logit)));
    const fallback = selectStableMaskReference(masks[0], scores);
    expect(fallback).toBe(2);
    expect(Math.max(...masks[fallback])).toBeGreaterThan(32);
    // The final cross-attention sees identical one-hot value rows and uniform attention.
    // Its normalized first channel survives both ReLUs in the object head.
    const objectScore = normalizeFirstChannel(1, TEST_MODEL.channels, 1e-5) - 7;
    expect(objectScore).toBeLessThan(0);
    for (const [name, selection] of [
      ['multi', [1, 2, 3]],
      ['single', [fallback]]
    ] as const) {
      expect(actual[`${name}-complete`]).toEqual([1]);
      expectClose(actual[`${name}-object`], [objectScore]);
      expectClose(
        actual[`${name}-iou`],
        selection.map(index => scores[index])
      );
      expectClose(
        actual[`${name}-low`],
        selection.flatMap(index => masks[index].map(value => Math.min(32, Math.max(-32, value)))),
        4e-4
      );
      expectClose(
        actual[`${name}-grid`],
        selection.flatMap(index => resizeLogits(masks[index], 8, TEST_GRID)),
        4e-4
      );
    }
    expect(actual['invalid-complete']).toEqual([0]);
    for (const [name, length] of [
      ['low', 192],
      ['grid', 18],
      ['iou', 3],
      ['object', 1]
    ] as const) {
      expect(actual[`invalid-${name}`]).toHaveLength(length);
      expect(actual[`invalid-${name}`].every(Number.isNaN)).toBe(true);
    }
  } finally {
    harness.destroy();
  }
}, 120_000);

it('withholds finite encoder features when a discarded attention row clears its certificate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const program = new SAM2Program();
    const query = mobileSAMPort('query', 1, 'float32');
    const key = mobileSAMPort('key', 1, 'float32');
    const values = mobileSAMPort('values', 1, 'float32');
    program.attention(
      'discarded-row',
      {
        windowCount: 1,
        headCount: 1,
        queryCount: 1,
        keyCount: 1,
        headWidth: 1
      },
      query,
      key,
      values
    );
    const invalidImage = mobileSAMPort('invalidImage', 1, 'uint32');
    const invalidFeature = mobileSAMPort('invalidFeature', 1, 'uint32');
    const complete = planSAM2EncodeCompletion(program, invalidImage, [invalidFeature]);
    publishSAM2Tensor(
      program,
      'output.embedding',
      mobileSAMPort('finiteFeature', 1, 'float32'),
      complete
    );
    publishSAM2Completion(program, complete);
    const actual = await harness.run(
      producer(harness, 'test-certificate', program, {
        query: harness.floats([Infinity]),
        key: harness.floats([1]),
        values: harness.floats([8]),
        invalidImage: harness.integers([0]),
        invalidFeature: harness.integers([0]),
        finiteFeature: harness.floats([42]),
        'output.embedding': harness.output('feature', 'float32', 1),
        'output.status.complete': harness.output('complete', 'uint32', 1),
        attention: observe(program, harness, 'attention', program.attentionCompletes[0])
      })
    );
    expect(actual['attention']).toEqual([0]);
    expect(actual['complete']).toEqual([0]);
    expect(actual['feature']).toEqual([NaN]);
  } finally {
    harness.destroy();
  }
});

it('keeps stable and empty token zero and breaks an unstable IoU tie by token order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {tokenZero: [0.1, 0.2, 0.3, -0.1], scores: [0.1, 0.8, 0.9, 0.2], expected: 0},
    {tokenZero: [-0.1, -0.2, -0.3, -0.05], scores: [0.1, 0.8, 0.9, 0.2], expected: 0},
    {tokenZero: [0.1, 0.05, 0, -0.05], scores: [0.1, 0.9, 0.9, 0.2], expected: 1}
  ];
  for (const {tokenZero, scores, expected} of cases) {
    const harness = createRasterTimeSeriesHarness(device);
    try {
      const program = new SAM2Program();
      const grid = {width: 2, height: 2};
      const planes = [tokenZero, [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]];
      planSAM2MaskOutputs(
        program,
        grid,
        2,
        false,
        true,
        mobileSAMPort('logits', 16, 'float32'),
        mobileSAMPort('scores', 4, 'float32'),
        mobileSAMPort('complete', 1, 'uint32')
      );
      const actual = await harness.run(
        producer(harness, 'test-fallback', program, {
          logits: harness.floats(planes.flat()),
          scores: harness.floats(scores),
          complete: harness.integers([1]),
          'output.lowResolutionLogits': harness.output('low', 'float32', 4),
          'output.maskLogits': harness.output('grid', 'float32', 4),
          'output.iou': harness.output('iou', 'float32', 1)
        })
      );
      expect(selectStableMaskReference(tokenZero, scores)).toBe(expected);
      expectClose(actual['low'], planes[expected]);
      expectClose(actual['grid'], planes[expected]);
      expectClose(actual['iou'], [scores[expected]]);
    } finally {
      harness.destroy();
    }
  }
});

it('replays a click and an image cell independently and refuses mutated weight data and oversized projections', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const addBuffer = (name: string, buffer: Buffer) => {
    buffers.push(buffer);
    return graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
  };
  const floatInput = (name: string, values: Float32Array) => {
    const buffer = createInputBuffer(device, values);
    return {
      buffer,
      view: graph.createDataView(addBuffer(name, buffer), {
        format: 'float32',
        length: values.length
      })
    };
  };
  const uintInput = (name: string, values: Uint32Array) =>
    graph.createDataView(addBuffer(name, createInputBuffer(device, values)), {
      format: 'uint32',
      length: values.length
    });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const model = {...TEST_MODEL, decoderDepth: 1};
    const program = planSAM2Decoder(model, TEST_GRID, {
      pointCount: 1,
      hasBox: false,
      hasMask: false,
      multimask: false,
      dynamicMultimask: false
    });
    const groups = Object.entries(packFixtureGroups(program, getPromptedMaskFixtureWeights()));
    const weightViews = Object.fromEntries(
      groups.map(([name, data]) => [name, floatInput(name, data)])
    );
    const embeddingValues = new Float32Array(64);
    embeddingValues[0] = 1;
    const image = floatInput('image', embeddingValues);
    const click = floatInput('click', Float32Array.of(0, 0));
    const logits = createOutputBuffer(device, 64);
    const gridLogits = createOutputBuffer(device, 6);
    const objectScore = createOutputBuffer(device, 1);
    // Both outputs have one graph handle with disjoint aligned slices at 0 and 256.
    const shared = createOutputBuffer(device, 65);
    const sharedHandle = addBuffer('shared-status-and-iou', shared);
    const binding: MobileSAMBindings = {
      ...Object.fromEntries(Object.entries(weightViews).map(([name, {view}]) => [name, view])),
      'features.embedding': image.view,
      'features.highResolutionFeatures[0]': floatInput(
        'fine',
        Float32Array.from({length: 128}, (_, index) => 1 - (index % 2))
      ).view,
      'features.highResolutionFeatures[1]': floatInput('middle', new Float32Array(64)).view,
      'features.status.complete': uintInput('feature-complete', Uint32Array.of(1)),
      'points.coordinates': click.view,
      'points.labels': uintInput('labels', Uint32Array.of(1)),
      'output.lowResolutionLogits': graph.createDataView(addBuffer('native-logits', logits), {
        format: 'float32',
        length: 64
      }),
      'output.maskLogits': graph.createDataView(addBuffer('grid-logits', gridLogits), {
        format: 'float32',
        length: 6
      }),
      'output.objectScoreLogit': graph.createDataView(addBuffer('object-score', objectScore), {
        format: 'float32',
        length: 1
      }),
      'output.status.complete': graph.createDataView(sharedHandle, {format: 'uint32', length: 1}),
      'output.iou': graph.createDataView(sharedHandle, {
        format: 'float32',
        length: 1,
        byteOffset: 256
      })
    };
    preflightSAM2Program('replay', device, program, binding);
    graph.add({
      getCommandNodes: target => getSAM2CommandNodes(target, 'replay', device, program, binding)
    });
    const executable = graph.compile();
    compiled = executable;
    const run = async () => {
      submitGraph(device, executable);
      return {
        complete: (await readUint32(shared, 1))[0],
        iou: (await readFloat32(shared, 65))[64],
        logit: (await readFloat32(logits, 1))[0]
      };
    };
    const expected = [
      promptedMaskLogitReference(0, 1),
      promptedMaskLogitReference(2, 1),
      promptedMaskLogitReference(0, -1)
    ];
    expect(Math.abs(expected[1] - expected[0])).toBeGreaterThan(0.5);
    expect(Math.abs(expected[2] - expected[0])).toBeGreaterThan(0.5);
    const original = await run();
    expect(original.complete).toBe(1);
    expect(original.iou).toBeCloseTo(0.5);
    expectClose([original.logit], [expected[0]]);
    click.buffer.write(Float32Array.of(2));
    const movedClick = await run();
    expect(movedClick.complete).toBe(1);
    expectClose([movedClick.logit], [expected[1]]);
    click.buffer.write(Float32Array.of(0));
    image.buffer.write(Float32Array.of(-1));
    const changedImage = await run();
    expect(changedImage.complete).toBe(1);
    expectClose([changedImage.logit], [expected[2]]);
    image.buffer.write(Float32Array.of(1));

    const writeWeight = (name: string, value: number) => {
      const weight = program.weights.get(name)!;
      weightViews[`weights.${weight.group}`].buffer.write(
        Float32Array.of(value),
        weight.offset * 4
      );
    };
    const hiddenBias = 'mask_decoder.pred_obj_score_head.layers.0.bias';
    // ReLU erases this nonfinite activation. Final output checks alone therefore miss it.
    writeWeight(hiddenBias, -Infinity);
    const invalidWeights = await run();
    expect(invalidWeights).toEqual({complete: 0, iou: NaN, logit: NaN});
    writeWeight(hiddenBias, 0);
    const queryBias = 'mask_decoder.transformer.final_attn_token_to_image.q_proj.bias';
    // Finite weight, but its Q projection exceeds the decoder's checked dot-product bound.
    writeWeight(queryBias, 1e20);
    expect(await run()).toEqual({complete: 0, iou: NaN, logit: NaN});
    writeWeight(queryBias, 0);
    const restored = await run();
    expect(restored.complete).toBe(1);
    expectClose([restored.logit, restored.iou], [expected[0], 0.5]);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
}, 120_000);
