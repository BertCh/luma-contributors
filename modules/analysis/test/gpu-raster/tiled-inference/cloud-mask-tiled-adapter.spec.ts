// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {CLOUD_MASK_POSTPROCESS_WGSL} from '../../../src/raster-analysis/cloud-mask/cloud-mask-kernels';
import {GPURasterCloudMask} from '../../../src/raster-analysis/cloud-mask/gpu-raster-cloud-mask';
import {
  GPUTiledInference,
  type GPUTiledInferenceInputBand
} from '../../../src/raster-analysis/tiled-inference/gpu-tiled-inference';
import {
  TiledInferenceViewportCache,
  type TiledInferenceViewportValue
} from '../../../src/raster-analysis/tiled-inference/tiled-inference-viewport-cache';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createCloudFixture} from '../cloud-mask/cloud-mask-fixture';
import {
  SCENE_HEIGHT,
  SCENE_WIDTH,
  softmaxOnCPU,
  TILE_HALO,
  TILE_WIDTH
} from '../cloud-mask/cloud-mask-oracle';
import {
  assembleCloudTilesOnCPU,
  CLOUD_MASKED_PIXEL,
  CLOUD_NODATA_PIXEL,
  CLOUD_PERTURBED_PIXEL,
  CLOUD_PERTURBED_ROW,
  CLOUD_RED_ZERO_PIXEL,
  CLOUD_SEAM_COLUMN,
  CLOUD_TEST_TILE_ORIGINS,
  createCloudTilingScene,
  evaluateCloudTileOnCPU,
  getCloudTestHeadWeight
} from './cloud-mask-tiling-oracle';

type CloudTileLogits = TiledInferenceViewportValue<Buffer, Buffer>;
const CLOUD_GRID = {
  width: SCENE_WIDTH,
  height: SCENE_HEIGHT,
  affine: [10, 2, 700, 1, -10, 900] as const,
  pixelInterpretation: 'area' as const
};

async function evaluateCloudMask(
  device: Device,
  scene: ReturnType<typeof createCloudTilingScene>,
  headWeight: number,
  left?: number,
  snapshots?: Buffer[]
) {
  const width = left === undefined ? SCENE_WIDTH : TILE_WIDTH;
  const {graph, props, outputs, destroy, writeWeight} = createCloudFixture(device, true, {width});
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    writeWeight('segmentation_head.0', 'zero-layer');
    writeWeight('segmentation_head.0', headWeight, 16 * 9 + 4);
    writeWeight('segmentation_head.0', 12, 4 * 16 * 9 + 1);
    const cropBand = (
      name: string,
      source: Float32Array,
      sourceValidity?: Uint32Array
    ): GPUTiledInferenceInputBand => {
      const cellCount = width * SCENE_HEIGHT;
      const cropIndex = (index: number) =>
        Math.floor(index / width) * SCENE_WIDTH + (left ?? 0) + (index % width);
      const values = createInputBuffer(
        device,
        Float32Array.from({length: cellCount}, (_, index) => source[cropIndex(index)])
      );
      buffers.push(values);
      let validity;
      if (sourceValidity) {
        const mask = createInputBuffer(
          device,
          Uint32Array.from({length: cellCount}, (_, index) => sourceValidity[cropIndex(index)])
        );
        buffers.push(mask);
        validity = importGraphBuffer(graph, `cropped-${name}-validity`, mask, 'uint32');
      }
      return {
        id: name,
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, `cropped-${name}`, values, 'float32')
        },
        validity
      };
    };
    const [columnX, rowX, originX, columnY, rowY, originY] = CLOUD_GRID.affine;
    const columnOffset = left ?? 0;
    const mask = new GPURasterCloudMask({
      ...props,
      halo: left === undefined ? TILE_HALO : 0,
      grid: {
        ...CLOUD_GRID,
        width,
        affine: [
          columnX,
          rowX,
          originX + columnOffset * columnX,
          columnY,
          rowY,
          originY + columnOffset * columnY
        ]
      },
      input: [
        cropBand('red', scene.red, scene.redValidity),
        cropBand('green', scene.green, scene.greenValidity),
        cropBand('near-infrared', scene.nearInfrared, scene.nearInfraredValidity)
      ]
    });
    graph.add(mask);
    compiled = graph.compile();
    let logits: CloudTileLogits | undefined;
    if (snapshots) {
      const values = createOutputBuffer(device, 4 * width * SCENE_HEIGHT);
      const validity = createOutputBuffer(device, width * SCENE_HEIGHT);
      snapshots.push(values, validity);
      const execution = compiled.createExecution(
        {maximumInvocationCount: Number.MAX_SAFE_INTEGER, maximumNodeCount: 1},
        {publicationPolicy: 'progressive'}
      );
      const encoder = device.createCommandEncoder();
      // The final two commands are softmax and the completion checkpoint. The buffer
      // still holds finalized logits after the prefix, including the missing-value words.
      for (let step = 0; step < execution.plan.stepCount - 2; step++) {
        execution.encodeNext(encoder, {parameters: undefined});
      }
      encoder.copyBufferToBuffer({
        sourceBuffer: outputs.probabilities.buffer,
        destinationBuffer: values,
        size: values.byteLength
      });
      encoder.copyBufferToBuffer({
        sourceBuffer: outputs.validity.buffer,
        destinationBuffer: validity,
        size: validity.byteLength
      });
      execution.encodeNext(encoder, {parameters: undefined});
      execution.encodeNext(encoder, {parameters: undefined});
      device.submit(encoder.finish());
      logits = {values, validity, byteLength: values.byteLength + validity.byteLength};
    } else {
      submitGraph(device, compiled);
    }
    const [probabilityWords, labels, validity, weightSum, complete, approximation, tileCount] =
      await Promise.all([
        readUint32(outputs.probabilities.buffer),
        readUint32(outputs.labels.buffer),
        readUint32(outputs.validity.buffer),
        readFloat32(outputs.weightSum.buffer),
        readUint32(outputs.complete.buffer),
        readUint32(outputs.approximation.buffer),
        readUint32(outputs.tileCount.buffer)
      ]);
    expect(complete).toEqual([1]);
    expect(approximation).toEqual([left === undefined ? 1 : 0]);
    expect(tileCount).toEqual([left === undefined ? 2 : 1]);
    const probabilities = new Float32Array(Uint32Array.from(probabilityWords).buffer);
    return {probabilityWords, probabilities, labels, validity, weightSum, logits};
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
    destroy();
  }
}

async function stitchCloudViewport(device: Device, tiles: readonly CloudTileLogits[]) {
  const {graph, props, outputs, destroy} = createCloudFixture(device, false, {encoders: []});
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const views = tiles.map(({values, validity}, index) => ({
      values: importGraphBuffer(graph, `logits-${index}`, values, 'uint32'),
      validity: importGraphBuffer(graph, `validity-${index}`, validity, 'uint32')
    }));
    const {probabilities, labels, weightSum, validity, status} = props.output;
    const tiler = new GPUTiledInference({
      grid: CLOUD_GRID,
      tileWidth: TILE_WIDTH,
      tileHeight: SCENE_HEIGHT,
      halo: TILE_HALO,
      // The serving adapter reads persistent artifacts. Tile input extraction remains part
      // of the ordinary tiler graph, but no source samples are needed by this adapter.
      input: props.input,
      blend: 'linear',
      maximumTileBatchByteLength: props.maximumTileBatchByteLength,
      output: {values: probabilities, labels, weightSum, validity, status},
      model: {
        predictionChannelCount: 4,
        receptiveFieldRadius: 0,
        approximateTiling: true,
        maximumCommandNodeCount: 1,
        addTileToGraph(tileGraph, tile) {
          const retained = views[tile.tile.index];
          const destination = tileGraph.createDataView(tile.prediction.buffer, {
            format: 'uint32',
            length: tile.prediction.length,
            byteOffset: tile.prediction.byteOffset
          });
          tileGraph.add(
            createWGSLKernelNode(tileGraph, {
              id: `${tile.id}-load-logits`,
              operation: 'LoadCloudTileLogits',
              invocationCount: destination.length,
              constants: {TILE_CELL_COUNT: retained.validity.length},
              declarations: 'override TILE_CELL_COUNT: u32;',
              bindings: [
                getWGSLKernelBinding('logitWords', retained.values),
                getWGSLKernelBinding('validityWords', retained.validity),
                getWGSLKernelBinding('predictionWords', destination, 'read_write')
              ],
              body: /* wgsl */ `
let available = validityWords[validityWordsOffset + index % TILE_CELL_COUNT] != 0u;
let logitWord = logitWords[logitWordsOffset + index];
predictionWords[predictionWordsOffset + index] = select(0x7fc00000u, logitWord, available);`
            })
          );
        }
      }
    });
    const nodes = tiler.getCommandNodes(graph);
    const checkpoint = nodes[nodes.length - 1];
    const softmax = createWGSLKernelNode(graph, {
      id: 'cached-cloud-softmax',
      operation: 'GPURasterCloudMask',
      invocationCount: SCENE_WIDTH * SCENE_HEIGHT,
      bindings: [
        getWGSLKernelBinding('probabilities', probabilities, 'read_write'),
        getWGSLKernelBinding('validity', validity)
      ],
      body: CLOUD_MASK_POSTPROCESS_WGSL
    });
    softmax.dependsOn = checkpoint.dependsOn;
    checkpoint.dependsOn = [softmax.id];
    graph.add([...nodes.slice(0, -1), softmax, checkpoint]);
    compiled = graph.compile();
    submitGraph(device, compiled);
    const [probabilityWords, classWords, validityWords, complete] = await Promise.all([
      readUint32(outputs.probabilities.buffer),
      readUint32(outputs.labels.buffer),
      readUint32(outputs.validity.buffer),
      readUint32(outputs.complete.buffer)
    ]);
    expect(complete).toEqual([1]);
    return {probabilityWords, labels: classWords, validity: validityWords};
  } finally {
    compiled?.destroy();
    destroy();
  }
}

async function evaluateMixedCloudViewport(
  device: Device,
  scene: ReturnType<typeof createCloudTilingScene>,
  headWeight: number
) {
  const cache = new TiledInferenceViewportCache<Buffer, Buffer>({
    levels: [
      {
        grid: CLOUD_GRID,
        tileWidth: TILE_WIDTH,
        tileHeight: SCENE_HEIGHT,
        halo: TILE_HALO,
        inputRevision: 0
      }
    ],
    maximumEntryCount: 2,
    maximumCacheByteLength: 64 * 1024,
    maximumViewportTileCount: 2
  });
  const snapshots: Buffer[] = [];
  const request = {level: 0, modelId: 'synthetic-v4-cloud-logits', kind: 'prediction'} as const;
  try {
    const firstViewport = cache.requestViewport({
      ...request,
      outputBounds: [0, 0, CLOUD_SEAM_COLUMN, SCENE_HEIGHT]
    });
    expect(firstViewport.tiles.map(({tile}) => tile.bounds[0])).toEqual([0]);
    const {logits: leftLogits, ...left} = await evaluateCloudMask(
      device,
      scene,
      headWeight,
      0,
      snapshots
    );
    expect(firstViewport.tiles[0].publish(leftLogits!).accepted).toBe(true);

    const expandedViewport = cache.requestViewport({
      ...request,
      outputBounds: [0, 0, SCENE_WIDTH, SCENE_HEIGHT]
    });
    expect(expandedViewport.tiles.map(({tile}) => tile.bounds[0])).toEqual(CLOUD_TEST_TILE_ORIGINS);
    const [hit, miss] = expandedViewport.tiles;
    expect(hit.value?.values).toBe(leftLogits!.values);
    expect(hit.value?.validity).toBe(leftLogits!.validity);
    expect(miss.value).toBeUndefined();
    const {logits: rightLogits, ...right} = await evaluateCloudMask(
      device,
      scene,
      headWeight,
      CLOUD_SEAM_COLUMN,
      snapshots
    );
    expect(miss.publish(rightLogits!).accepted).toBe(true);

    const tileCellCount = TILE_WIDTH * SCENE_HEIGHT;
    const leftWords = await readFloat32(hit.value!.values);
    const rightWords = await readFloat32(rightLogits!.values);
    expect(leftWords[tileCellCount + CLOUD_SEAM_COLUMN]).toBeCloseTo(-1, 3);
    expect(rightWords[tileCellCount]).toBe(12);
    const stitched = await stitchCloudViewport(device, [hit.value!, rightLogits!]);
    return {standalone: [left, right], stitched};
  } finally {
    cache.destroy();
    for (const buffer of snapshots) buffer.destroy();
  }
}

it('compares freshly inferred cloud tiles with an independent assembly and a mixed-hit GPU mosaic', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const scene = createCloudTilingScene();
  const headWeight = getCloudTestHeadWeight(scene);
  const mosaic = await evaluateCloudMask(device, scene, headWeight);
  const {standalone: independentRuns, stitched} = await evaluateMixedCloudViewport(
    device,
    scene,
    headWeight
  );
  expect(stitched.probabilityWords).toEqual(mosaic.probabilityWords);
  expect(stitched.labels).toEqual(mosaic.labels);
  expect(stitched.validity).toEqual(mosaic.validity);
  expect(stitched.labels[CLOUD_SEAM_COLUMN]).toBe(1);
  expect(stitched.validity[CLOUD_SEAM_COLUMN]).toBe(1);
  expect(stitched.labels[CLOUD_NODATA_PIXEL]).toBe(0xffffffff);
  expect(stitched.validity[CLOUD_NODATA_PIXEL]).toBe(0);
  expect(stitched.labels[CLOUD_MASKED_PIXEL]).toBe(0xffffffff);
  expect(stitched.validity[CLOUD_MASKED_PIXEL]).toBe(0);
  const tileCellCount = TILE_WIDTH * SCENE_HEIGHT;
  const cellCount = SCENE_WIDTH * SCENE_HEIGHT;
  const expectedTiles = CLOUD_TEST_TILE_ORIGINS.map(left =>
    evaluateCloudTileOnCPU(scene, left, headWeight)
  );
  const expected = assembleCloudTilesOnCPU(expectedTiles);
  expect(mosaic.labels).toEqual(Array.from(expected.labels));
  expect(mosaic.validity).toEqual(Array.from(expected.validity));
  expect(mosaic.validity[CLOUD_RED_ZERO_PIXEL]).toBe(1);
  expect(mosaic.labels[CLOUD_PERTURBED_PIXEL]).toBe(0);
  expect(mosaic.validity[CLOUD_PERTURBED_PIXEL]).toBe(1);
  expect(mosaic.probabilities[cellCount + CLOUD_PERTURBED_PIXEL]).toBeLessThan(1e-6);
  expect(mosaic.probabilities[cellCount + CLOUD_SEAM_COLUMN]).toBeGreaterThan(0.3);
  let maximumWeightError = 0;
  for (const [index, weight] of mosaic.weightSum.entries()) {
    maximumWeightError = Math.max(maximumWeightError, Math.abs(weight - expected.weightSum[index]));
  }
  expect(maximumWeightError).toBeLessThan(1e-6);
  let maximumProbabilityError = 0;
  for (const [index, probability] of mosaic.probabilities.entries()) {
    if (Number.isNaN(expected.probabilities[index])) {
      expect(probability).toBeNaN();
    } else {
      maximumProbabilityError = Math.max(
        maximumProbabilityError,
        Math.abs(probability - expected.probabilities[index])
      );
    }
  }
  expect(maximumProbabilityError).toBeLessThan(2e-4);

  for (const [tileIndex, left] of CLOUD_TEST_TILE_ORIGINS.entries()) {
    const standalone = independentRuns[tileIndex];
    let maximumTileError = 0;
    for (const [index, logit] of expectedTiles[tileIndex].entries()) {
      const valid = Number.isFinite(logit);
      expect(standalone.validity[index]).toBe(Number(valid));
      expect(standalone.labels[index]).toBe(valid ? Number(logit > 0) : 0xffffffff);
      const probabilities = softmaxOnCPU([0, logit, 0, 0]);
      const column = left + (index % TILE_WIDTH);
      const mosaicIndex = Math.floor(index / TILE_WIDTH) * SCENE_WIDTH + column;
      const onlyOneContributor = column < CLOUD_SEAM_COLUMN || column >= TILE_WIDTH;
      if (onlyOneContributor) {
        expect(mosaic.labels[mosaicIndex]).toBe(standalone.labels[index]);
        expect(mosaic.validity[mosaicIndex]).toBe(standalone.validity[index]);
      }
      for (const [channel, probability] of probabilities.entries()) {
        const tileAddress = channel * tileCellCount + index;
        if (valid) {
          maximumTileError = Math.max(
            maximumTileError,
            Math.abs(standalone.probabilities[tileAddress] - probability)
          );
        } else {
          expect(standalone.probabilities[tileAddress]).toBeNaN();
        }
        if (onlyOneContributor) {
          expect(mosaic.probabilityWords[channel * cellCount + mosaicIndex]).toBe(
            standalone.probabilityWords[tileAddress]
          );
        }
      }
    }
    expect(maximumTileError).toBeLessThan(2e-4);
    const standaloneSeam = CLOUD_SEAM_COLUMN - left;
    expect(standalone.labels[standaloneSeam]).toBe(tileIndex === 0 ? 0 : 1);
  }
  const leftStandalone = independentRuns[0];
  const perturbedTileIndex = CLOUD_PERTURBED_ROW * TILE_WIDTH + CLOUD_SEAM_COLUMN;
  expect(leftStandalone.probabilities[tileCellCount + perturbedTileIndex]).toBeLessThan(1e-6);
  expect(leftStandalone.probabilities[tileCellCount + CLOUD_SEAM_COLUMN]).toBeGreaterThan(0.1);
  expect(mosaic.labels[CLOUD_SEAM_COLUMN]).toBe(1);
  expect(
    mosaic.probabilities[cellCount + CLOUD_SEAM_COLUMN] / mosaic.probabilities[CLOUD_SEAM_COLUMN]
  ).toBeCloseTo(Math.exp(0.3), 3);
}, 60_000);
