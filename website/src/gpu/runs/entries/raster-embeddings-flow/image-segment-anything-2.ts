// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSAM2OutputSizes,
  getSAM2WeightLayout,
  GPUImageSegmentAnything2
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './image-segment-anything-2.parameters';

const [columnParameter, rowParameter, labelParameter] = parameters;
const GRID = {width: columnParameter.max + 1, height: rowParameter.max + 1};
const RASTER = {columns: GRID.width, rows: GRID.height};
const SIZES = getSAM2OutputSizes(GRID, false);
const NATIVE_SIDE = Math.sqrt(SIZES.lowResolutionLogits);
const FINE_CHANNEL_COUNT = SIZES.highResolutionFeatures[0] / SIZES.lowResolutionLogits;
const LABEL_CHANNEL = 2;
// The sparse prompt stores 128 sine components before the 128 cosine components.
const TOKEN_CHANNELS = [0, 1, 128, 129, LABEL_CHANNEL];
const FOURIER_FREQUENCY = 0.25;
const FINAL_NORM_BIAS = 20;

// As in the prompted-mask replay fixture, a sparse path carries the point token through
// self-attention and the mask head. Only four Fourier coordinates and one label coefficient
// are active. All coefficients are illustrative and generated in packed order.
function createIllustrativeWeights() {
  const {groupLengths, tensors} = getSAM2WeightLayout('decode');
  const groups = Object.fromEntries(
    Object.entries(groupLengths).map(([name, length]) => [name, new Float32Array(length)])
  );
  const transformer = 'sam_mask_decoder.transformer';
  const maskHead = 'sam_mask_decoder.output_hypernetworks_mlps.0.layers';
  for (const {name, group, offset, length, shape, transpose} of tensors) {
    const data = groups[group].subarray(offset, offset + length);
    const write = (row: number, column: number, value: number) => {
      const index = transpose ? column * shape[0] + row : row * (length / shape[0]) + column;
      data[index] = value;
    };
    if (name.endsWith('positional_encoding_gaussian_matrix')) {
      write(0, 0, FOURIER_FREQUENCY);
      write(1, 1, FOURIER_FREQUENCY);
    } else if (/point_embeddings\.[01]\.weight$/.test(name)) {
      write(0, LABEL_CHANNEL, name.endsWith('.0.weight') ? -2.25 : -1.2);
    } else if (name.startsWith(transformer) && /\.norm(?:[1-4]|_final_attn)\.weight$/.test(name)) {
      data.fill(1);
    } else if (name === `${transformer}.norm_final_attn.bias`) {
      for (const channel of TOKEN_CHANNELS) data[channel] = FINAL_NORM_BIAS;
    } else if (
      name === `${transformer}.layers.0.self_attn.v_proj.weight` ||
      name === `${transformer}.layers.0.self_attn.out_proj.weight` ||
      name === `${maskHead}.0.weight` ||
      name === `${maskHead}.1.weight`
    ) {
      for (const channel of TOKEN_CHANNELS) write(channel, channel, 1);
    } else if (name === `${maskHead}.2.weight`) {
      TOKEN_CHANNELS.forEach((channel, basis) => {
        write(2 * basis, channel, 1);
        write(2 * basis + 1, channel, -1);
      });
    } else if (name === `${maskHead}.2.bias`) {
      TOKEN_CHANNELS.forEach((_, basis) => {
        data[2 * basis] = -FINAL_NORM_BIAS;
        data[2 * basis + 1] = FINAL_NORM_BIAS;
      });
    }
  }
  return groups;
}

function sceneShade(horizontal: number, vertical: number) {
  const streamCenter = 0.58 + 0.13 * Math.sin(7 * horizontal);
  const streamDistance = Math.abs(vertical - streamCenter);
  const ridge = 0.5 + 0.5 * Math.cos(22 * horizontal - 13 * vertical);
  return {streamDistance, ridge};
}

export default defineOperationRun({
  parameters,
  caption: 'Point-prompt logits from synthetic features and illustrative weights.',
  createInputs() {
    const colors = new Float32Array(GRID.width * GRID.height * 4);
    for (let pixel = 0; pixel < GRID.width * GRID.height; pixel++) {
      const horizontal = ((pixel % GRID.width) + 0.5) / GRID.width;
      const vertical = (Math.floor(pixel / GRID.width) + 0.5) / GRID.height;
      const {streamDistance, ridge} = sceneShade(horizontal, vertical);
      colors.set(
        streamDistance < 0.07
          ? [0.035, 0.16 + 0.07 * ridge, 0.21 + 0.09 * ridge, 1]
          : [0.15 + 0.14 * ridge, 0.21 + 0.12 * ridge, 0.09 + 0.07 * ridge, 1],
        pixel * 4
      );
    }
    const fineFeatures = new Float32Array(SIZES.highResolutionFeatures[0]);
    const phase = (fraction: number) => 2 * Math.PI * FOURIER_FREQUENCY * (2 * fraction - 1);
    for (let row = 0; row < NATIVE_SIDE; row++) {
      for (let column = 0; column < NATIVE_SIDE; column++) {
        const horizontal = (column + 0.5) / NATIVE_SIDE;
        const vertical = (row + 0.5) / NATIVE_SIDE;
        const {streamDistance, ridge} = sceneShade(horizontal, vertical);
        const strength = streamDistance < 0.07 ? 0.54 : 0.39 + 0.1 * ridge;
        const basisValues = [
          strength * Math.sin(phase(horizontal)),
          strength * Math.sin(phase(vertical)),
          strength * Math.cos(phase(horizontal)),
          strength * Math.cos(phase(vertical)),
          0.38
        ];
        const offset = (row * NATIVE_SIDE + column) * FINE_CHANNEL_COUNT;
        basisValues.forEach((basis, index) => {
          fineFeatures[offset + 2 * index] = 1 + basis;
          fineFeatures[offset + 2 * index + 1] = 1 - basis;
        });
      }
    }
    return {colors, fineFeatures};
  },
  build(builder, inputs) {
    const floatBuffer = (id: string, length: number) => builder.allocate(id, 'float32', length);
    const weights = Object.fromEntries(
      Object.entries(createIllustrativeWeights()).map(([name, data]) => [
        name,
        builder.upload(name, 'float32', data).view
      ])
    );
    const coordinates = floatBuffer('coordinates', 2);
    const labels = builder.allocate('labels', 'uint32', 1);
    const maskLogits = floatBuffer('mask-logits', SIZES.maskLogits);
    builder.graph.add(
      new GPUImageSegmentAnything2({
        stage: 'decode',
        device: builder.device,
        grid: GRID,
        weights,
        features: {
          embedding: floatBuffer('embedding', SIZES.embedding).view,
          highResolutionFeatures: [
            builder.upload('fine-features', 'float32', inputs.fineFeatures).view,
            floatBuffer('middle-features', SIZES.highResolutionFeatures[1]).view
          ],
          status: {
            complete: builder.upload('synthetic-feature-complete', 'uint32', Uint32Array.of(1)).view
          }
        },
        points: {count: 1, coordinates: coordinates.view, labels: labels.view},
        multimask: false,
        dynamicMultimask: false,
        output: {
          maskLogits: maskLogits.view,
          lowResolutionLogits: floatBuffer('native-logits', SIZES.lowResolutionLogits).view,
          iou: floatBuffer('iou', SIZES.iou).view,
          objectScoreLogit: floatBuffer('object-score-logit', SIZES.objectScoreLogit).view,
          status: {complete: builder.allocate('decoder-complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {maskLogits, colors: builder.upload('rgb', 'float32x4', inputs.colors)},
      update(values) {
        coordinates.write(Float32Array.of(values[columnParameter.id], values[rowParameter.id]));
        labels.write(Uint32Array.of(values[labelParameter.id]));
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move point prompt',
    rest: [
      (columnParameter.default + 0.5) / GRID.width,
      (rowParameter.default + 0.5) / GRID.height
    ],
    resolve(pointer, {values, world}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row} = getRasterCell(GRID.width, GRID.height, bounds, pointer.x, pointer.y);
      const label = values[labelParameter.id] === 1 ? 'positive' : 'negative';
      return {
        values: {[columnParameter.id]: column, [rowParameter.id]: row},
        glyphs: [
          {
            shape: 'crosshair',
            at: getRasterCellCenter(GRID.width, GRID.height, bounds, column, row)
          }
        ],
        readout: `${label} point (${column}, ${row}) px`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER},
    {
      layer: 'raster',
      values: outputs.maskLogits,
      ...RASTER,
      ramp: 'diverging',
      range: [-12, 12],
      smoothing: true,
      alpha: 0.73
    }
  ]
});
