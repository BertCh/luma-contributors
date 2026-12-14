// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {addInstanceSegmentationRecipe} from '../../../../src/raster-analysis/instance-segmentation/index';
import type {GPUImageObjectDetectionOutput} from '../../../../src/raster-analysis/object-detection/index';
import {ObjectDetectionGraph} from '../../../../src/raster-analysis/object-detection/object-detection-graph';
import {publishObjectDetections} from '../../../../src/raster-analysis/object-detection/object-detection-output';
import {
  getGPUImageObjectDetectionParameterValues,
  getImageObjectDetectionWeightLayout
} from '../../../../src/raster-analysis/object-detection/object-detection-parameters';
import {
  GPUTinyCLIPDetectionSelection,
  type GPUTinyCLIPDetections
} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/gpu-tinyclip-detection-selection';
import {GPUTinyCLIPEncoder} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/gpu-tinyclip-encoder';
import {getGPUTinyCLIPSelectionParameterValues} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/tinyclip-parameters';
import {addTinyCLIPPromptExtractionRecipe} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/tinyclip-prompt-extraction-recipe';
import {TinyCLIPTokenizer} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/tinyclip-tokenizer';
import {requireTestDevice} from '../../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {createInstanceRecipeFixture} from '../../instance-segmentation/instance-segmentation-fixture';
import {
  makeMinimalTextFixture,
  makePromptSensitiveMobileSAMWeights,
  makeTinyCLIPEncoderFixture,
  makeTinyCLIPSelectionOutput
} from './tinyclip-fixture';
import {
  encodeTinyCLIPReference,
  makeSeededTinyCLIPBoundaryPrompts,
  selectTinyCLIPReference,
  TINYCLIP_BYTE_BOUNDARY_CASES,
  TINYCLIP_BYTE_BOUNDARY_MERGES,
  TINYCLIP_BYTE_BOUNDARY_VOCABULARY,
  TINYCLIP_TEST_MERGES,
  TINYCLIP_TEST_VOCABULARY,
  TINYCLIP_TEST_EPSILON_PACKED
} from './tinyclip-oracle';

function makeBuffers(device: Device, graph: GPUCommandGraph) {
  const buffers = new Map<string, Buffer>();
  function add<ValueFormat extends 'float32' | 'float32x4' | 'uint32'>(
    name: string,
    format: ValueFormat,
    length: number,
    buffer: Buffer,
    byteOffset = 0
  ): GraphDataView<ValueFormat> {
    buffers.set(name, buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length, byteOffset});
  }
  return {
    floats: (name: string, values: readonly number[]) =>
      add(name, 'float32', values.length, createInputBuffer(device, Float32Array.from(values))),
    integers: (name: string, values: readonly number[]) =>
      add(name, 'uint32', values.length, createInputBuffer(device, Uint32Array.from(values))),
    boxes: (name: string, coordinates: readonly number[]) =>
      add(
        name,
        'float32x4',
        coordinates.length / 4,
        createInputBuffer(device, Float32Array.of(123, ...coordinates)),
        4
      ),
    output<ValueFormat extends 'float32' | 'float32x4' | 'uint32'>(
      name: string,
      format: ValueFormat,
      length: number
    ) {
      return add(
        name,
        format,
        length,
        createOutputBuffer(device, length * (format === 'float32x4' ? 4 : 1))
      );
    },
    writeFloat: (name: string, values: readonly number[], wordOffset = 0) =>
      buffers.get(name)!.write(Float32Array.from(values), wordOffset * 4),
    writeUint: (name: string, values: readonly number[], wordOffset = 0) =>
      buffers.get(name)!.write(Uint32Array.from(values), wordOffset * 4),
    readFloat: (name: string, length?: number) => readFloat32(buffers.get(name)!, length),
    readUint: (name: string, length?: number) => readUint32(buffers.get(name)!, length),
    destroy() {
      for (const buffer of buffers.values()) buffer.destroy();
    }
  };
}

function expectFloats(actual: readonly number[], expected: readonly number[], tolerance = 0.0003) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(tolerance);
    }
  }
}

it('feeds shared-alphabet boundary tokens into TinyCLIP embeddings and end-token pooling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tolerance = 0.0003;
  const graph = new GPUCommandGraph(device);
  const buffers = makeBuffers(device, graph);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const text = makeTinyCLIPEncoderFixture('byte-boundary', 'text', buffers, buffers.output);
    const tokenizer = new TinyCLIPTokenizer({
      contextLength: 4,
      vocabularySize: 9,
      startTokenId: 1,
      endTokenId: 2,
      paddingTokenId: 0,
      vocabulary: TINYCLIP_BYTE_BOUNDARY_VOCABULARY,
      merges: TINYCLIP_BYTE_BOUNDARY_MERGES
    });
    graph.add(new GPUTinyCLIPEncoder(text));
    compiled = graph.compile();
    const cases = [...TINYCLIP_BYTE_BOUNDARY_CASES, ...makeSeededTinyCLIPBoundaryPrompts(4)];
    for (const {text: input, tokenIds, endTokenPosition} of cases) {
      const prompt = tokenizer.tokenize(input);
      buffers.writeUint('byte-boundary-tokens', Array.from(prompt.tokenIds));
      buffers.writeUint('byte-boundary-end', Array.from(prompt.endTokenPosition));

      submitGraph(device, compiled);
      const expected = encodeTinyCLIPReference('text', true, tokenIds, endTokenPosition);
      expectFloats(await buffers.readFloat('byte-boundary-pooled'), expected.pooled, tolerance);
      expectFloats(
        await buffers.readFloat('byte-boundary-embedding'),
        expected.embedding,
        tolerance
      );
      expect(await buffers.readUint('byte-boundary-complete')).toEqual([1]);
    }

    // Substituting live ID 6 for ID 4 in ¬ keeps the end position and remains valid.
    const expected = encodeTinyCLIPReference('text', true, [1, 4, 5, 2], 3);
    const substitutedTokenIds = [1, 6, 5, 2];
    const substituted = encodeTinyCLIPReference('text', true, substitutedTokenIds, 3);
    const maximumPooledDifference = Math.max(
      ...expected.pooled.map((value, channel) => Math.abs(value - substituted.pooled[channel]))
    );
    expect(maximumPooledDifference).toBeGreaterThan(2 * tolerance);

    buffers.writeUint('byte-boundary-tokens', substitutedTokenIds);
    buffers.writeUint('byte-boundary-end', [3]);
    submitGraph(device, compiled);
    expectFloats(await buffers.readFloat('byte-boundary-pooled'), substituted.pooled, tolerance);
    expectFloats(
      await buffers.readFloat('byte-boundary-embedding'),
      substituted.embedding,
      tolerance
    );
    expect(await buffers.readUint('byte-boundary-complete')).toEqual([1]);
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('matches independent two-head, two-block text and image references and rewrites invalid status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = makeBuffers(device, graph);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const text = makeTinyCLIPEncoderFixture('text', 'text', buffers, buffers.output);
    const image = makeTinyCLIPEncoderFixture('image', 'image', buffers, buffers.output);
    const tokenizer = new TinyCLIPTokenizer({
      contextLength: 4,
      vocabularySize: 9,
      startTokenId: 1,
      endTokenId: 2,
      paddingTokenId: 0,
      vocabulary: TINYCLIP_TEST_VOCABULARY,
      merges: TINYCLIP_TEST_MERGES
    });
    const prompt = tokenizer.tokenize('RED');
    buffers.writeUint('text-tokens', Array.from(prompt.tokenIds));
    buffers.writeUint('text-end', Array.from(prompt.endTokenPosition));
    const textEncoder = new GPUTinyCLIPEncoder(text);
    const imageEncoder = new GPUTinyCLIPEncoder(image);
    graph.add(textEncoder);
    graph.add(imageEncoder);
    compiled = graph.compile();
    expect(compiled.preflight.nodes.length).toBeLessThanOrEqual(
      textEncoder.estimatedCommandNodeCount + imageEncoder.estimatedCommandNodeCount
    );
    submitGraph(device, compiled);
    const expectedText = encodeTinyCLIPReference('text');
    const expectedImage = encodeTinyCLIPReference('image');
    expectFloats(await buffers.readFloat('text-pooled'), expectedText.pooled);
    expectFloats(await buffers.readFloat('text-embedding'), expectedText.embedding);
    expectFloats(await buffers.readFloat('image-pooled'), expectedImage.pooled);
    expectFloats(await buffers.readFloat('image-embedding'), expectedImage.embedding);
    expect(await buffers.readUint('text-complete')).toEqual([1]);
    expect(await buffers.readUint('image-complete')).toEqual([1]);

    // Invalid padding is outside the pooled token's receptive field. A changed live token is not.
    buffers.writeUint('text-tokens', [0xffffffff], 3);
    submitGraph(device, compiled);
    expectFloats(await buffers.readFloat('text-embedding'), expectedText.embedding);
    expect(await buffers.readUint('text-complete')).toEqual([1]);
    buffers.writeUint('text-tokens', [9], 1);
    buffers.writeFloat('image-projection', Array<number>(12).fill(0));
    submitGraph(device, compiled);
    expect(await buffers.readFloat('text-embedding')).toEqual([0, 0, 0]);
    expect(await buffers.readFloat('image-pooled')).toEqual([0, 0, 0]);
    expect(await buffers.readFloat('image-embedding')).toEqual([0, 0, 0]);
    expect(await buffers.readUint('text-complete')).toEqual([0]);
    expect(await buffers.readUint('image-complete')).toEqual([0]);

    buffers.writeUint('text-tokens', [3], 1);
    buffers.writeUint('text-end', [4]);
    submitGraph(device, compiled);
    expect(await buffers.readFloat('text-embedding')).toEqual([0, 0, 0]);
    expect(await buffers.readUint('text-complete')).toEqual([0]);
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('scores and compacts stable IDs at an inclusive cutoff while propagating incomplete candidates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = makeBuffers(device, graph);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const ids = [700, 42, 901, 5];
    const rows = [
      [-1, 0],
      [0, 1],
      [1, 0],
      [1, 0]
    ];
    const boxes = [1, 2, 3, 4, 10, 20, 30, 40, 15, 25, 35, 45, 99, 100, 131, 151];
    const output = makeTinyCLIPSelectionOutput(buffers.output, ids.length);
    graph.add(
      new GPUTinyCLIPDetectionSelection({
        embeddingWidth: 2,
        objectIds: buffers.integers('input-ids', ids),
        imageEmbeddings: buffers.floats('crops', rows.flat()),
        imageComplete: buffers.integers('crop-complete', [1, 1, 1, 1]),
        text: {
          embedding: buffers.floats('query', [1, 0]),
          status: {complete: buffers.integers('query-complete', [1])}
        },
        detections: {
          boxes: buffers.boxes('input-boxes', boxes),
          status: {
            count: buffers.integers('input-count', [3]),
            requiredCount: buffers.integers('input-required', [3]),
            candidateOverflow: buffers.integers('input-candidate-overflow', [0]),
            complete: buffers.integers('input-complete', [1]),
            overflow: buffers.integers('input-overflow', [0]),
            invalidCount: buffers.integers('input-invalid-count', [0])
          }
        },
        parameters: buffers.floats('cutoff', [0]),
        output
      })
    );
    compiled = graph.compile();
    buffers.writeUint('selected-overflow', [0xdeadbeef]);
    submitGraph(device, compiled);
    const reference = selectTinyCLIPReference([1, 0], rows, ids, 0, 3);
    expectFloats(await buffers.readFloat('selected-scores'), reference.scores);
    expect(await buffers.readUint('selected-count')).toEqual([2]);
    expect(await buffers.readUint('selected-required-count')).toEqual([2]);
    expect(await buffers.readUint('selected-overflow')).toEqual([0]);
    expect(await buffers.readUint('selected-rows', 2)).toEqual(reference.objectRows);
    expect(await buffers.readUint('selected-ids', 2)).toEqual(reference.objectIds);
    expect(await buffers.readFloat('selected-boxes', 8)).toEqual(boxes.slice(4, 12));
    expect(await buffers.readUint('selected-complete')).toEqual([1]);

    // An incomplete source query remains evidence even when the supplied complete word is one.
    buffers.writeUint('input-invalid-count', [1]);
    submitGraph(device, compiled);
    expect(await buffers.readUint('selected-count')).toEqual([2]);
    expect(await buffers.readUint('selected-complete')).toEqual([0]);
    buffers.writeUint('input-invalid-count', [0]);

    buffers.writeFloat('cutoff', [1]);
    buffers.writeUint('input-candidate-overflow', [1]);
    submitGraph(device, compiled);
    expect(await buffers.readUint('selected-rows', 1)).toEqual([2]);
    expect(await buffers.readUint('selected-ids', 1)).toEqual([901]);
    expect(await buffers.readUint('selected-count')).toEqual([1]);
    expect(await buffers.readUint('selected-complete')).toEqual([0]);
    buffers.writeUint('input-candidate-overflow', [0]);
    buffers.writeUint('crop-complete', [0], 2);
    submitGraph(device, compiled);
    expect(await buffers.readUint('selected-count')).toEqual([0]);
    expect(await buffers.readUint('selected-complete')).toEqual([0]);
    expectFloats(await buffers.readFloat('selected-scores'), [-1, 0, NaN, NaN]);

    buffers.writeUint('crop-complete', [1], 2);
    buffers.writeFloat('cutoff', [NaN]);
    submitGraph(device, compiled);
    expect(await buffers.readUint('selected-count')).toEqual([0]);
    expect(await buffers.readUint('selected-complete')).toEqual([0]);
    expectFloats(await buffers.readFloat('selected-scores'), reference.scores);

    const diagonal = Math.fround(Math.SQRT1_2);
    buffers.writeFloat('query', [diagonal, diagonal]);
    buffers.writeFloat('crops', [diagonal, diagonal]);
    buffers.writeUint('input-count', [1]);
    buffers.writeUint('input-required', [1]);
    buffers.writeFloat('cutoff', [1]);
    buffers.writeUint('selected-overflow', [0xdeadbeef]);
    submitGraph(device, compiled);
    expect((await buffers.readFloat('selected-scores'))[0]).toBe(Math.fround(2 * diagonal ** 2));
    expect(await buffers.readUint('selected-count')).toEqual([0]);
    expect(await buffers.readUint('selected-complete')).toEqual([1]);
    expect(await buffers.readUint('selected-overflow')).toEqual([0]);
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('consumes the detector publication record and replays invalid detector and text queries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = makeBuffers(device, graph);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const grid = {
      width: 384,
      height: 384,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area'
    } as const;
    const detectorOutput: GPUImageObjectDetectionOutput = {
      boxes: buffers.output('detector-boxes', 'float32x4', 1),
      scores: buffers.output('detector-scores', 'float32', 1),
      classIds: buffers.output('detector-classes', 'uint32', 1),
      queryIds: buffers.output('detector-queries', 'uint32', 1),
      status: {
        count: buffers.output('detector-count', 'uint32', 1),
        requiredCount: buffers.output('detector-required', 'uint32', 1),
        overflow: buffers.output('detector-overflow', 'uint32', 1),
        complete: buffers.output('detector-complete', 'uint32', 1),
        invalidCount: buffers.output('detector-invalid', 'uint32', 1)
      }
    };
    const commands = new ObjectDetectionGraph(
      graph,
      'publish-detector',
      getImageObjectDetectionWeightLayout({classCount: 1}),
      []
    );
    const rawBoxes = buffers.floats('raw-boxes', [0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25]);
    publishObjectDetections(
      commands,
      {
        topology: {inputSize: 384, queryCount: 2},
        classCount: 1,
        pointPixels: false,
        parameters: buffers.floats(
          'detector-parameters',
          Array.from(getGPUImageObjectDetectionParameterValues(grid, 0.5))
        ),
        output: detectorOutput
      },
      rawBoxes,
      buffers.floats('detector-logits', [4, -4]),
      buffers.integers('frame-invalid', [0])
    );
    graph.add(commands.nodes);
    const output = makeTinyCLIPSelectionOutput(buffers.output, 1);
    graph.add(
      new GPUTinyCLIPDetectionSelection({
        embeddingWidth: 2,
        text: {
          embedding: buffers.floats('text-query', [1, 0]),
          status: {complete: buffers.integers('query-complete', [1])}
        },
        imageEmbeddings: buffers.floats('detector-crop', [1, 0]),
        imageComplete: buffers.integers('crop-complete', [1]),
        objectIds: detectorOutput.queryIds,
        // An identity area affine makes the two coordinate representations identical.
        detections: {...detectorOutput, pixelBoxes: detectorOutput.boxes},
        parameters: buffers.floats('cutoff', [0.5]),
        output
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await buffers.readUint('detector-invalid')).toEqual([0]);
    expect(await buffers.readUint('selected-ids')).toEqual([0]);
    expect(await buffers.readFloat('selected-boxes')).toEqual([96, 96, 288, 288]);
    expect(await buffers.readUint('selected-count')).toEqual([1]);
    expect(await buffers.readUint('selected-complete')).toEqual([1]);

    buffers.writeFloat('raw-boxes', [-0.25], 6);
    submitGraph(device, compiled);
    expect(await buffers.readUint('detector-invalid')).toEqual([1]);
    expect(await buffers.readUint('selected-count')).toEqual([1]);
    expect(await buffers.readUint('selected-complete')).toEqual([0]);

    buffers.writeFloat('raw-boxes', [0.25], 6);
    buffers.writeUint('query-complete', [0]);
    submitGraph(device, compiled);
    expect(await buffers.readUint('detector-invalid')).toEqual([0]);
    expect(await buffers.readUint('detector-complete')).toEqual([1]);
    expect(await buffers.readFloat('selected-scores')).toEqual([NaN]);
    expect(await buffers.readUint('selected-count')).toEqual([0]);
    expect(await buffers.readUint('selected-complete')).toEqual([0]);
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('uses an integer certificate for malformed width-one prompts and keeps the negative GELU tail', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = makeBuffers(device, graph);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const narrow = makeMinimalTextFixture('narrow', 1, [1, 2], buffers);
    buffers.writeFloat('narrow-output-shift', [0.75]);
    const tail = makeMinimalTextFixture('tail', 2, [1, 2], buffers);
    buffers.writeFloat('tail-hidden-bias', [-12]);
    buffers.writeFloat('tail-contract', [1, 0]);
    graph.add(new GPUTinyCLIPEncoder(narrow));
    graph.add(new GPUTinyCLIPEncoder(tail));
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await buffers.readUint('narrow-complete')).toEqual([1]);
    expect(await buffers.readFloat('narrow-embedding')).toEqual([1]);

    // The Gaussian tail satisfies x²/(1+x²)*pdf(x) < |GELU(-x)| < pdf(x).
    // The epsilon dominates terminal variance. The approximation is tested
    // with a relative tolerance appropriate to the complementary-erf polynomial.
    const density = Math.exp(-72) / Math.sqrt(2 * Math.PI);
    const pooledMagnitude = (density * (144 / 145)) / (2 * Math.sqrt(TINYCLIP_TEST_EPSILON_PACKED));
    const [negative, positive] = await buffers.readFloat('tail-pooled');
    expect(Math.abs(negative / -pooledMagnitude - 1)).toBeLessThan(0.07);
    expect(Math.abs(positive / pooledMagnitude - 1)).toBeLessThan(0.07);
    expectFloats(await buffers.readFloat('tail-embedding'), [-Math.SQRT1_2, Math.SQRT1_2]);
    expect(await buffers.readUint('tail-complete')).toEqual([1]);

    buffers.writeUint('narrow-tokens', [0xffffffff], 0);
    submitGraph(device, compiled);
    expect(await buffers.readFloat('narrow-pooled')).toEqual([0.75]);
    expect(await buffers.readFloat('narrow-embedding')).toEqual([0]);
    expect(await buffers.readUint('narrow-complete')).toEqual([0]);
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('decodes tile-pixel boxes on a rotated, translated grid and moves the mask when text changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createInstanceRecipeFixture(device, 4);
  const baseline = createInstanceRecipeFixture(device, 4);
  const {graph, props} = fixture;
  const buffers = makeBuffers(device, graph);
  const baselineBuffers = makeBuffers(device, baseline.graph);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  let compiledBaseline: ReturnType<typeof baseline.graph.compile> | undefined;
  try {
    const text = makeMinimalTextFixture('grounding-text', 2, [1, 3, 2, 0], buffers);
    // EOT at position 2 projects to +X. EOT at position 3 projects to -X.
    buffers.writeFloat('grounding-text-position', [0, 0, 0, 0, 1, -1, -1, 1]);
    buffers.writeFloat('grounding-text-projection', [1, 0, 0, 0]);
    const tokenizer = new TinyCLIPTokenizer({
      contextLength: 4,
      vocabularySize: 9,
      startTokenId: 1,
      endTokenId: 2,
      paddingTokenId: 0,
      vocabulary: TINYCLIP_TEST_VOCABULARY,
      merges: TINYCLIP_TEST_MERGES
    });
    const selectText = (value: string) => {
      const prompt = tokenizer.tokenize(value);
      buffers.writeUint('grounding-text-tokens', Array.from(prompt.tokenIds));
      buffers.writeUint('grounding-text-end', Array.from(prompt.endTokenPosition));
    };
    selectText('red');
    graph.add(new GPUTinyCLIPEncoder(text));
    const leftBox = [0, 0, 1, 2];
    const rightBox = [2, 0, 3, 2];
    const grid = {...props.grid, affine: [2, 1, 500000, 1, -3, 2000000]} as const;
    const localOrigin = [500000, 2000000] as const;
    // Detector tile starts at common pixel (2, 1). Its affine origin is (500005, 1999999).
    // The four corners of each tile-pixel box give these distinct world envelopes.
    const worldBoxes = [500005, 1999993, 500009, 2000000, 500009, 1999995, 500013, 2000002];
    const suppliedBoxes = buffers.boxes('grounded-pixel-boxes', [...leftBox, ...rightBox]);
    const suppliedWorldBoxes = buffers.boxes('grounded-world-boxes', worldBoxes);
    const baselineBoxes = baselineBuffers.boxes('baseline-boxes', [...rightBox, ...leftBox]);
    fixture.setDetectorCount(2);
    baseline.setDetectorCount(1);
    fixture.setThresholds(0.5, 0.1);
    baseline.setThresholds(0.5, 0.1);
    const groups = Object.entries(makePromptSensitiveMobileSAMWeights());
    const withPromptSensitiveDecoder = (
      target: typeof fixture,
      storage: ReturnType<typeof makeBuffers>,
      detections: GPUTinyCLIPDetections
    ) => {
      const [explicit, detector] = target.props.tiles;
      return {
        ...target.props,
        grid,
        localOrigin,
        tiles: [explicit, {...detector, detections}],
        weights: Object.fromEntries(
          groups.map(([name, values]) => [
            name,
            storage.floats(`sensitive-${name}`, Array.from(values))
          ])
        )
      };
    };
    const grounding = {
      embeddingWidth: 2,
      text: text.output,
      imageEmbeddings: buffers.floats('grounded-crops', [-1, 0, 1, 0]),
      imageComplete: buffers.integers('grounded-crops-complete', [1, 1]),
      objectIds: buffers.integers('object-ids', [91, 434]),
      parameters: buffers.floats(
        'grounding-cutoff',
        Array.from(getGPUTinyCLIPSelectionParameterValues(0.5))
      ),
      output: makeTinyCLIPSelectionOutput(buffers.output, 2)
    };
    const detectorInvalidCount = buffers.integers('grounded-invalid-count', [0]);
    const result = addTinyCLIPPromptExtractionRecipe(graph, {
      ...withPromptSensitiveDecoder(fixture, buffers, {
        boxes: suppliedWorldBoxes,
        pixelBoxes: suppliedBoxes,
        queryIds: buffers.integers('grounded-query-ids', [2, 5]),
        status: {...props.tiles[1].detections?.status, invalidCount: detectorInvalidCount}
      }),
      grounding: [undefined, grounding]
    });
    expect(result.status.stages[0].stage).toBe('text-selection-1');
    expect(result.outputs.selections[1]?.objectIds).toBe(grounding.output.objectIds);
    expect(result.promptTileOffsets).toEqual([0, 2, 4]);
    addInstanceSegmentationRecipe(
      baseline.graph,
      withPromptSensitiveDecoder(baseline, baselineBuffers, {
        ...baseline.props.tiles[1].detections,
        boxes: baselineBoxes
      })
    );
    compiled = graph.compile();
    compiledBaseline = baseline.graph.compile();
    const slot = result.promptTileOffsets[1] + result.callerPromptCounts[1];
    const bottomLeft = 2 * props.grid.width + 2;
    const bottomRight = bottomLeft + 2;
    async function expectBox(
      row: number,
      identity: number,
      coordinates: readonly number[],
      foreground: number,
      background: number
    ) {
      expect(await buffers.readUint('selected-count')).toEqual([1]);
      expect(await buffers.readUint('selected-rows', 1)).toEqual([row]);
      expect(await buffers.readUint('selected-ids', 1)).toEqual([identity]);
      expect(await buffers.readFloat('selected-boxes', 4)).toEqual(coordinates);
      expect(await buffers.readUint('selected-complete')).toEqual([1]);
      expect(await fixture.read('complete')).toEqual([1]);
      for (const name of [
        'labels',
        'lineage.instanceIds',
        'lineage.scores',
        'lineage.validity',
        'lineage.ownership',
        'polygons.status.count',
        'polygons.polygonArea',
        'complete'
      ]) {
        expect(await fixture.read(name)).toEqual(await baseline.read(name));
      }
      const labels = await fixture.read('labels');
      const lineage = await fixture.read('lineage.instanceIds');
      expect((await fixture.read('lineage.validity'))[slot]).toBe(1);
      expect(labels[foreground]).toBe(lineage[slot]);
      expect(labels[foreground]).not.toBe(0xffffffff);
      expect(labels[background]).toBe(0xffffffff);
      return (await fixture.read('lineage.scores'))[slot];
    }

    submitGraph(device, compiled);
    submitGraph(device, compiledBaseline);
    const rightScore = await expectBox(1, 434, rightBox, bottomRight, bottomLeft);
    expect(rightScore).toBeLessThan(0.5);

    selectText('red red');
    baselineBuffers.writeFloat('baseline-boxes', leftBox, 1);
    submitGraph(device, compiled);
    submitGraph(device, compiledBaseline);
    const leftScore = await expectBox(0, 91, leftBox, bottomLeft, bottomRight);
    expect(leftScore).toBeGreaterThan(0.5);

    buffers.writeUint('grounded-invalid-count', [1]);
    submitGraph(device, compiled);
    expect(await buffers.readUint('selected-count')).toEqual([1]);
    expect(await buffers.readUint('selected-complete')).toEqual([0]);
    expect(await fixture.read('labeling.complete')).toEqual([0]);
    expect(await fixture.read('complete')).toEqual([0]);
  } finally {
    compiled?.destroy();
    compiledBaseline?.destroy();
    buffers.destroy();
    baselineBuffers.destroy();
    fixture.destroy();
    baseline.destroy();
  }
});
