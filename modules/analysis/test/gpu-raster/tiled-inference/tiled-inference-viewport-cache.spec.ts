// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  TiledInferenceViewportCache,
  type TiledInferenceViewportValue
} from '../../../src/raster-analysis/tiled-inference/tiled-inference-viewport-cache';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createViewportSources,
  evaluateViewportTileOnCPU,
  FIRST_TILE,
  VIEWPORT_INVALID_SAMPLE,
  VIEWPORT_LEVELS,
  VIEWPORT_SCENE_WIDTH,
  VIEWPORT_STEPS,
  VIEWPORT_TILE_CELL_COUNT
} from './viewport-cache-oracle';

type Artifact = TiledInferenceViewportValue<Buffer, Buffer>;
type StageResources = {buffers: Buffer[]; graphs: CompiledGPUCommandGraph[]};

function bindWords(
  graph: GPUCommandGraph,
  name: string,
  buffer: Buffer,
  access: 'read' | 'read_write' = 'read'
) {
  return getWGSLKernelBinding(name, importGraphBuffer(graph, name, buffer, 'uint32'), access);
}

function submitStage(graph: GPUCommandGraph, resources: StageResources): void {
  const compiled = graph.compile();
  resources.graphs.push(compiled);
  submitGraph(graph.device, compiled);
}

function encodeTile(
  device: Device,
  source: Uint32Array,
  [left, top, right, bottom]: GPURasterPixelBounds,
  resources: StageResources
): Artifact {
  const graph = new GPUCommandGraph(device);
  const width = right - left;
  const packed = new Uint32Array(VIEWPORT_TILE_CELL_COUNT);
  for (let row = top; row < bottom; row++) {
    const rowStart = row * VIEWPORT_SCENE_WIDTH;
    packed.set(source.subarray(rowStart + left, rowStart + right), (row - top) * width);
  }
  const sourceBuffer = createInputBuffer(device, packed);
  const embedding = createOutputBuffer(device, 2 * packed.length);
  const validity = createOutputBuffer(device, packed.length);
  resources.buffers.push(sourceBuffer, embedding, validity);
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'synthetic-viewport-encoder',
      operation: 'SyntheticViewportEncoder',
      invocationCount: packed.length,
      bindings: [
        bindWords(graph, 'samples', sourceBuffer),
        bindWords(graph, 'embeddingWords', embedding, 'read_write'),
        bindWords(graph, 'validityWords', validity, 'read_write')
      ],
      body: /* wgsl */ `
let firstSample = f32(samples[samplesOffset]);
let sourceWord = samples[samplesOffset + index];
embeddingWords[embeddingWordsOffset + index] = bitcast<u32>(f32(sourceWord) - firstSample);
embeddingWords[embeddingWordsOffset + INVOCATION_COUNT + index] = bitcast<u32>(firstSample);
let missing = index == 2u || sourceWord == ${VIEWPORT_INVALID_SAMPLE}u;
validityWords[validityWordsOffset + index] = select(7u, 0u, missing);`
    })
  );
  submitStage(graph, resources);
  return {values: embedding, validity, byteLength: embedding.byteLength + validity.byteLength};
}

function evaluateHead(
  device: Device,
  embedding: Artifact,
  headBias: number,
  resources: StageResources
): Artifact {
  const graph = new GPUCommandGraph(device);
  const prediction = createOutputBuffer(device, VIEWPORT_TILE_CELL_COUNT);
  resources.buffers.push(prediction);
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'synthetic-viewport-head',
      operation: 'SyntheticViewportHead',
      invocationCount: VIEWPORT_TILE_CELL_COUNT,
      constants: {HEAD_BIAS: headBias},
      declarations: 'override HEAD_BIAS: u32;',
      bindings: [
        bindWords(graph, 'embeddingWords', embedding.values),
        bindWords(graph, 'validityWords', embedding.validity),
        bindWords(graph, 'predictionWords', prediction, 'read_write')
      ],
      body: /* wgsl */ `
let relativeValue = bitcast<f32>(embeddingWords[embeddingWordsOffset + index]);
let referenceValue = bitcast<f32>(embeddingWords[embeddingWordsOffset + INVOCATION_COUNT + index]);
let predictionWord = bitcast<u32>(relativeValue + 2.0 * referenceValue + f32(HEAD_BIAS));
let signedZeroWord = select(predictionWord, 0x80000000u, index == 1u);
let available = validityWords[validityWordsOffset + index] != 0u;
predictionWords[predictionWordsOffset + index] = select(0x7fc00023u, signedZeroWord, available);`
    })
  );
  submitStage(graph, resources);
  return {
    values: prediction,
    validity: embedding.validity,
    byteLength: prediction.byteLength + embedding.validity.byteLength
  };
}

function readTileWords(prediction: Artifact, embedding: Artifact) {
  return Promise.all([
    readUint32(prediction.values),
    readUint32(embedding.values),
    readUint32(prediction.validity)
  ]);
}

it('reuses resident outputs through pan and edits and runs a new head on a cached embedding', async context => {
  const availableDevice = await getWebGPUTestDevice();
  requireTestDevice(availableDevice, context);
  const device = availableDevice;
  const cache = new TiledInferenceViewportCache<Buffer, Buffer>({
    levels: VIEWPORT_LEVELS,
    maximumEntryCount: 16,
    maximumCacheByteLength: 4_096,
    maximumViewportTileCount: 3
  });
  const sources = createViewportSources();
  const resources: StageResources = {buffers: [], graphs: []};
  const cached = {encoders: 0, heads: 0};
  const uncached = {encoders: 0, heads: 0};

  function resolveViewport(
    level: number,
    outputBounds: GPURasterPixelBounds,
    modelId: string,
    headBias: number
  ) {
    const predictions = cache.requestViewport({level, outputBounds, modelId, kind: 'prediction'});
    const embeddings = cache.requestViewport({
      level,
      outputBounds,
      modelId: 'synthetic-encoder',
      kind: 'embedding'
    });
    return predictions.tiles.map((predictionRequest, index) => {
      const embeddingRequest = embeddings.tiles[index];
      let embedding = embeddingRequest.value;
      if (!embedding) {
        embedding = encodeTile(device, sources[level], embeddingRequest.tile.bounds, resources);
        cached.encoders++;
        expect(embeddingRequest.publish(embedding).accepted).toBe(true);
      }
      let prediction = predictionRequest.value;
      if (!prediction) {
        prediction = evaluateHead(device, embedding, headBias, resources);
        cached.heads++;
        expect(predictionRequest.publish(prediction).accepted).toBe(true);
      }
      return {bounds: predictionRequest.tile.bounds, prediction, embedding};
    });
  }

  let preEditValidity: Buffer[] = [];
  try {
    for (const [stepIndex, step] of VIEWPORT_STEPS.entries()) {
      const {level, outputBounds} = step;
      if ('edit' in step) {
        sources[level][0] = VIEWPORT_INVALID_SAMPLE;
        cache.invalidate(level, 1, step.edit);
      }
      const previous = {...cached};
      const tiles = resolveViewport(level, outputBounds, 'synthetic-primary-head', 0);
      expect(tiles.map(({bounds}) => bounds)).toEqual(step.expectedTiles);
      for (const [index, footprint] of step.expectedTiles.entries()) {
        const expected = evaluateViewportTileOnCPU(sources[level], footprint);
        const fullEmbedding = encodeTile(device, sources[level], footprint, resources);
        uncached.encoders++;
        const fullPrediction = evaluateHead(device, fullEmbedding, 0, resources);
        uncached.heads++;
        const {prediction, embedding} = tiles[index];
        const words = await readTileWords(prediction, embedding);
        expect(words).toEqual(await readTileWords(fullPrediction, fullEmbedding));
        expect(words).toEqual([
          Array.from(expected.prediction),
          Array.from(expected.embedding),
          Array.from(expected.validity)
        ]);
        expect(await readUint32(embedding.validity)).toEqual(Array.from(expected.validity));
      }
      if (stepIndex === 1) {
        preEditValidity = tiles.map(({prediction}) => prediction.validity);
      }
      if ('edit' in step) {
        const [editedTile, unaffectedTile] = tiles;
        expect(editedTile.prediction.validity).not.toBe(preEditValidity[0]);
        expect(unaffectedTile.prediction.validity).toBe(preEditValidity[1]);
        expect(
          await Promise.all([
            readUint32(preEditValidity[0], 1),
            readUint32(editedTile.prediction.validity, 1),
            readUint32(unaffectedTile.prediction.validity, 1)
          ])
        ).toEqual([[7], [0], [7]]);
      }
      expect(cached.encoders - previous.encoders).toBe(step.evaluations);
      expect(cached.heads - previous.heads).toBe(step.evaluations);
    }
    expect(cached).toEqual({encoders: 5, heads: 5});
    expect(uncached).toEqual({encoders: 10, heads: 10});

    // Keep the source and encoder fixed while changing the prediction head's weights.
    const headSwitchBounds = VIEWPORT_STEPS[0].outputBounds;
    const [primary] = resolveViewport(0, headSwitchBounds, 'synthetic-primary-head', 0);
    expect(cached).toEqual({encoders: 5, heads: 5});
    const [secondary] = resolveViewport(0, headSwitchBounds, 'synthetic-secondary-head', 64);
    expect(cached).toEqual({encoders: 5, heads: 6});
    expect(secondary.embedding.values).toBe(primary.embedding.values);
    expect(secondary.prediction.validity).toBe(primary.prediction.validity);
    const primaryWords = await readUint32(primary.prediction.values);
    const secondaryWords = await readUint32(secondary.prediction.values);
    expect(primaryWords[3]).toBe(0x425c0000); // 13 + 42
    expect(secondaryWords[3]).toBe(0x42ee0000); // 13 + 42 + 64
    expect(secondaryWords).toEqual(
      Array.from(evaluateViewportTileOnCPU(sources[0], FIRST_TILE, 64).prediction)
    );
  } finally {
    cache.destroy();
    for (const graph of resources.graphs) graph.destroy();
    for (const buffer of resources.buffers) buffer.destroy();
  }
}, 60_000);
