// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getImageGeometryWeightLayout,
  GPUImageGeometryEstimate,
  type ImageGeometryModel,
  type ImageGeometryWeightLayout
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getPixelAt, getPixelBox} from './_lib/embedding';
import {parameters} from './image-geometry-estimate.parameters';

// Reduced topology and rectangular RGB fixture from the GPU comparison spec.
const GRID = {width: 43, height: 19};
const RASTER = {columns: GRID.width, rows: GRID.height};
const PIXEL_COUNT = GRID.width * GRID.height;
const MODEL: ImageGeometryModel = {
  embeddingWidth: 8,
  headCount: 2,
  blockCount: 2,
  feedForwardWidth: 13,
  positionGridSize: 3,
  featureBlocks: [0, 1],
  decoderWidths: [6, 5, 4, 3, 4],
  scaleHiddenWidth: 5
};

function createIllustrativeWeights(layout: ImageGeometryWeightLayout, random: () => number) {
  const buffers = layout.bufferLengths.map(length => new Float32Array(length));
  const tensor = (name: string) => {
    const {buffer, offset, shape} = layout.tensors[name];
    const length = shape.reduce((product, axis) => product * axis, 1);
    return buffers[buffer].subarray(offset, offset + length);
  };
  for (const [name, {shape}] of Object.entries(layout.tensors)) {
    const values = tensor(name);
    const normGain = /\.norm[12]?\.weight$/.test(name);
    const residualGain = name.endsWith('.gamma');
    const matrixWeight = name.endsWith('.weight') && shape.length > 1;
    const transposeConvolution = name.includes('.resamplers.') && name.endsWith('.0.weight');
    const fanIn = shape.length === 2 || transposeConvolution ? shape[0] : values.length / shape[0];
    const center = normGain ? 1 : residualGain ? 0.625 : 0;
    const spread = matrixWeight ? 0.47 / Math.sqrt(fanIn) : residualGain ? 0.375 : 0.045;
    for (let index = 0; index < values.length; index++) {
      values[index] = center + (2 * random() - 1) * spread;
    }
  }

  tensor('encoder.image_mean').set([0.485, 0.456, 0.406]);
  tensor('encoder.image_std').set([0.229, 0.224, 0.225]);
  tensor('scale_head.4.bias').set([0.27]);

  // As in the fixture, preserve a view-plane signal and vary Z so the camera fit is identifiable.
  tensor('neck.input_blocks.4.weight').set([1, 0, 0, 1, 0.4, -0.2, -0.1, 0.3]);
  tensor('neck.input_blocks.4.bias').fill(0);
  tensor('neck.resamplers.3.1.bias').fill(0);
  for (const head of ['points_head', 'mask_head']) {
    const weights = tensor(`${head}.input_blocks.4.weight`);
    for (let index = 0; index < weights.length; index++) {
      weights[index] = (index % 5 === 0 ? 1 : 0) + (2 * random() - 1) * 0.01;
    }
    tensor(`${head}.input_blocks.4.bias`).fill(0);
    tensor(`${head}.resamplers.3.1.bias`).fill(0);
  }
  tensor('points_head.output_blocks.4.weight').set([
    1.1, 0, 0.01, 0, 0, 1.1, 0, -0.01, 0.4, -0.22, 0.15, 0
  ]);
  tensor('points_head.output_blocks.4.bias').set([0, 0, 0.05]);
  tensor('mask_head.output_blocks.4.weight').set([0.6, 0.15, 0, 0]);
  tensor('mask_head.output_blocks.4.bias').set([0.18]);
  return buffers;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['tokenBudget', 'maximumIterations'],
  caption: 'Camera-space depth on synthetic RGB with illustrative weights.',
  createInputs({random}) {
    const layout = getImageGeometryWeightLayout(MODEL, 24_576);
    return {layout, buffers: createIllustrativeWeights(layout, random)};
  },
  build(builder, {layout, buffers}, values) {
    const colors = new Float32Array(4 * PIXEL_COUNT);
    const band = (
      id: string,
      channel: number,
      horizontal: number,
      vertical: number,
      offset: number
    ) => {
      const samples = Float32Array.from({length: PIXEL_COUNT}, (_, pixel) => {
        const column = pixel % GRID.width;
        const row = Math.floor(pixel / GRID.width);
        const sample = ((horizontal * column + vertical * row + offset) % 79) / 78;
        colors[4 * pixel + channel] = sample;
        colors[4 * pixel + 3] = 1;
        return sample;
      });
      return {
        id,
        format: 'float32',
        storage: {kind: 'buffer', values: builder.upload(id, 'float32', samples).view}
      } as const;
    };
    const image = [
      band('red', 0, 17, 7, 5),
      band('green', 1, 9, 19, 2),
      band('blue', 2, 3, 29, 37)
    ] as const;
    const weightViews = buffers.map(
      (shard, index) => builder.upload(`weights-${index}`, 'float32', shard).view
    );
    const depth = builder.allocate('depth', 'float32', PIXEL_COUNT);
    const fieldOfView = builder.allocate('field-of-view', 'float32x2', 1);
    const status = (id: string) => builder.allocate(id, 'uint32', 1);
    builder.graph.add(
      new GPUImageGeometryEstimate({
        device: builder.device,
        grid: GRID,
        model: MODEL,
        tokenBudget: values.tokenBudget,
        maximumIterations: values.maximumIterations,
        image,
        weights: {layout, buffers: weightViews},
        output: {
          pointMap: builder.allocate('points', 'float32x3', PIXEL_COUNT).view,
          depth: depth.view,
          normals: builder.allocate('normals', 'float32x3', PIXEL_COUNT).view,
          validity: builder.allocate('validity', 'uint32', PIXEL_COUNT).view,
          fieldOfView: fieldOfView.view,
          cameraBoundary: status('camera-boundary').view,
          status: {
            complete: status('complete').view,
            approximation: status('approximation').view,
            converged: status('converged').view,
            iterationCount: status('iteration-count').view,
            iterationLimitReached: status('iteration-limit').view
          }
        }
      })
    );
    return {outputs: {depth, fieldOfView, colors: builder.upload('rgb', 'float32x4', colors)}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe pixel depth',
    rest: [0.5, 0.5],
    resolve(pointer, {world, outputs, peek}) {
      const {index} = getPixelAt(RASTER, world, pointer.x, pointer.y);
      const depth = peek(outputs.depth)?.[index];
      const horizontalFieldOfView = peek(outputs.fieldOfView)?.[0];
      let readout = 'Depth and camera field of view';
      if (depth !== undefined) {
        readout = Number.isFinite(depth)
          ? `Depth ${depth.toFixed(2)}`
          : 'Masked or unavailable depth';
      }
      if (horizontalFieldOfView !== undefined && Number.isFinite(horizontalFieldOfView)) {
        readout += ` · HFOV ${horizontalFieldOfView.toFixed(1)}°`;
      }
      return {glyphs: [getPixelBox(RASTER, world, index)], readout};
    }
  },
  draw: ({outputs}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER},
    {
      layer: 'raster',
      values: outputs.depth,
      ...RASTER,
      ramp: 'sequential',
      range: [1, 2.5],
      bands: 12,
      smoothing: true
    }
  ]
});
