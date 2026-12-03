// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import type {
  RasterCloudMaskEncoder,
  RasterCloudMaskModelVersion
} from '../../../src/raster-analysis/cloud-mask/cloud-mask-parameters';
import {planRasterCloudMaskWeights} from '../../../src/raster-analysis/cloud-mask/cloud-mask-weights';
import type {GPURasterCloudMaskProps} from '../../../src/raster-analysis/cloud-mask/gpu-raster-cloud-mask';
import {createInputBuffer, createOutputBuffer} from '../../utils/gpu-contributor-test-utils';
import {
  createCloudScene,
  SCENE_HEIGHT,
  SCENE_WIDTH,
  TILE_HALO,
  TILE_WIDTH
} from './cloud-mask-oracle';

type FixtureOptions = {
  width?: number;
  modelVersion?: RasterCloudMaskModelVersion;
  encoders?: readonly RasterCloudMaskEncoder[];
  configureWeights?: (
    encoder: RasterCloudMaskEncoder,
    layer: (name: string) => Float32Array
  ) => void;
};

export function createCloudFixture(
  device: Device,
  uploadWeights = false,
  options: FixtureOptions = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function input<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, format, values.length);
  }
  function output<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  }

  const grid = {
    width: options.width ?? SCENE_WIDTH,
    height: SCENE_HEIGHT,
    affine: [10, 2, 700, 1, -10, 900] as const,
    pixelInterpretation: 'area' as const
  };
  const modelVersion = options.modelVersion ?? 4;
  const encoders: readonly RasterCloudMaskEncoder[] = options.encoders ?? ['regnety_004'];
  const models = encoders.map(encoder => {
    const layout = planRasterCloudMaskWeights({modelVersion, encoder});
    const weights = layout.bufferLengths.map((length, index) => {
      const buffer = device.createBuffer({
        byteLength: length * Float32Array.BYTES_PER_ELEMENT,
        usage: Buffer.STORAGE | Buffer.COPY_DST
      });
      buffers.push(buffer);
      return {
        buffer,
        view: importGraphBuffer(graph, `${encoder}-weights-${index}`, buffer, 'float32', length)
      };
    });
    if (uploadWeights || options.configureWeights) {
      const values = layout.bufferLengths.map(length => new Float32Array(length));
      function layer(name: string) {
        const {bufferIndex, offset, length} = layout.layers.find(entry => entry.name === name)!;
        return values[bufferIndex].subarray(offset, offset + length);
      }
      if (options.configureWeights) options.configureWeights(encoder, layer);
      else setOverlappingSceneWeights(layer);
      for (const [index, {buffer}] of weights.entries()) buffer.write(values[index]);
    }
    return {encoder, layout, weights};
  });
  function writeWeight(name: string, value: number | 'zero-layer', index = 0) {
    const {layout, weights} = models[0];
    const {bufferIndex, offset, length} = layout.layers.find(entry => entry.name === name)!;
    const buffer = weights[bufferIndex].buffer;
    if (value === 'zero-layer') buffer.write(new Float32Array(length), offset * 4);
    else buffer.write(Float32Array.of(value), (offset + index) * 4);
  }

  const scene = createCloudScene();
  const length = grid.width * grid.height;
  const sceneIndex = (index: number) =>
    Math.floor(index / grid.width) * SCENE_WIDTH + ((index % grid.width) % SCENE_WIDTH);
  const resizeBand = (values: Float32Array) =>
    grid.width === SCENE_WIDTH
      ? values
      : Float32Array.from({length}, (_, index) => values[sceneIndex(index)]);
  const redValidity =
    grid.width === SCENE_WIDTH
      ? scene.redValidity
      : Uint32Array.from({length}, (_, index) => scene.redValidity[sceneIndex(index)]);
  const probabilities = output('probabilities', 'float32', 4 * length);
  const labels = output('labels', 'uint32', length);
  const validity = output('validity', 'uint32', length);
  const weightSum = output('weight-sum', 'float32', length);
  const complete = output('complete', 'uint32', 1);
  const approximation = output('approximation', 'uint32', 1);
  const tileCount = output('tile-count', 'uint32', 1);
  const batchCount = output('batch-count', 'uint32', 1);
  const budgetLimitedBatchCount = output('budget-limited-batch-count', 'uint32', 1);
  const props: GPURasterCloudMaskProps = {
    device,
    grid,
    modelVersion,
    tileWidth: TILE_WIDTH,
    tileHeight: SCENE_HEIGHT,
    halo: TILE_HALO,
    maximumTileBatchByteLength: 8 * 1024 ** 2,
    weights: models.map(({encoder, weights}) => ({
      encoder,
      buffers: weights.map(({view}) => view)
    })),
    input: [
      {
        id: 'red',
        format: 'float32',
        storage: {kind: 'buffer', values: input('red', 'float32', resizeBand(scene.red))},
        validity: input('red-validity', 'uint32', redValidity)
      },
      {
        id: 'green',
        format: 'float32',
        storage: {kind: 'buffer', values: input('green', 'float32', resizeBand(scene.green))}
      },
      {
        id: 'near-infrared',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: input('near-infrared', 'float32', resizeBand(scene.nearInfrared))
        }
      }
    ],
    output: {
      probabilities: probabilities.view,
      labels: labels.view,
      validity: validity.view,
      weightSum: weightSum.view,
      status: {
        complete: complete.view,
        approximation: approximation.view,
        tileCount: tileCount.view,
        batchCount: batchCount.view,
        budgetLimitedBatchCount: budgetLimitedBatchCount.view
      }
    }
  };
  return {
    graph,
    props,
    scene,
    writeWeight,
    outputs: {
      probabilities,
      labels,
      validity,
      weightSum,
      complete,
      approximation,
      tileCount,
      batchCount,
      budgetLimitedBatchCount
    },
    destroy: () => {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function setOverlappingSceneWeights(layer: (name: string) => Float32Array) {
  const stem = layer('encoder.model.stem.conv');
  // Stem stores channels as R, NIR, G so a wrong band order changes class probabilities.
  stem[4] = 1;
  stem[(3 + 2) * 9 + 4] = 1;
  stem[(6 + 1) * 9 + 4] = 1;
  const halfDecoder = layer('decoder.blocks.3.conv1.0');
  const halfRefine = layer('decoder.blocks.3.conv2.0');
  const fullDecoder = layer('decoder.blocks.4.conv1.0');
  const fullRefine = layer('decoder.blocks.4.conv2.0');
  for (let channel = 0; channel < 3; channel++) {
    halfDecoder[(channel * 96 + 64 + channel) * 9 + 4] = 1;
    halfRefine[(channel * 32 + channel) * 9 + 4] = 1;
    fullDecoder[(channel * 32 + channel) * 9 + 4] = 1;
    fullRefine[(channel * 16 + channel) * 9 + 4] = 1;
  }
  const head = layer('segmentation_head.0');
  head[4 * 16 * 9] = 0.25;
  head[(1 * 16 + 0) * 9 + 4] = 2;
  head[(2 * 16 + 2) * 9 + 4] = 1.25;
  head[(3 * 16 + 1) * 9 + 4] = 1;
  head[4 * 16 * 9 + 3] = -0.5;
}
