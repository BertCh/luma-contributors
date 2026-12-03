// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterGalileoEncoder,
  getGalileoEncoderGroupBands,
  getGPURasterGalileoEncoderParameterValues,
  loadGalileoEncoderSafetensors,
  type GalileoEncoderGroup
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {formatNumber} from '../../interaction';
import {getPixelAt, getPixelBox} from './_lib/embedding';
import {addComponentExtract} from './_lib/kernels';
import {parameters, patchSizes} from './raster-galileo-encoder.parameters';

const WIDTH = 24;
const DIMENSIONS = 128;
const MONTHS = [1, 5, 9] as const;
const RESOLUTION = 10;
const SPACE_TIME_GROUPS = [
  'S1',
  'S2_RGB',
  'S2_Red_Edge',
  'S2_NIR_10m',
  'S2_NIR_20m',
  'S2_SWIR',
  'NDVI'
] as const;
const SPACE_GROUPS = ['SRTM', 'DW', 'WC'] as const;

/** Small, deterministic coefficients in the published Nano tensor shapes. */
function makeIllustrativeCheckpoint() {
  const tensors: Float32Array[] = [];
  const entries: Record<string, {dtype: 'F32'; shape: number[]; data_offsets: [number, number]}> =
    {};
  let byteLength = 0;
  function addTensor(name: string, shape: number[], value?: (index: number) => number) {
    const tensor = new Float32Array(shape.reduce((product, size) => product * size, 1));
    if (value) {
      for (let index = 0; index < tensor.length; index++) tensor[index] = value(index);
    }
    entries[name] = {
      dtype: 'F32',
      shape,
      data_offsets: [byteLength, byteLength + tensor.byteLength]
    };
    byteLength += tensor.byteLength;
    tensors.push(tensor);
  }
  function addLayer(name: string, shape: number[], weight?: (index: number) => number) {
    addTensor(`${name}.weight`, [DIMENSIONS, ...shape], weight);
    addTensor(`${name}.bias`, [DIMENSIONS]);
  }

  addTensor('pos_embed', [24, 32], index => 0.2 * Math.sin(index * 1.3));
  addTensor('month_embed.weight', [12, 32], index => 0.35 * Math.cos(index * 0.7));
  addTensor('s_t_channel_embed', [7, 32]);
  addTensor('sp_channel_embed', [3, 32]);
  addTensor('t_channel_embed', [3, 32]);
  addTensor('st_channel_embed', [4, 32]);
  for (const [family, groups] of [
    ['space_time', SPACE_TIME_GROUPS],
    ['space', SPACE_GROUPS],
    ['time', ['ERA5', 'TC', 'VIIRS']],
    ['static', ['LS', 'location', 'DW_static', 'WC_static']]
  ] as const) {
    const spatial = family === 'space_time' || family === 'space';
    for (const group of groups) {
      const bandCount = getGalileoEncoderGroupBands(group).length;
      const illustrated = group === 'S1' || group === 'NDVI' || group === 'SRTM';
      addLayer(
        `${family}_embed.${group}${spatial ? '.proj' : ''}`,
        spatial ? [bandCount, 8, 8] : [bandCount],
        illustrated ? index => 0.04 * Math.cos(Math.floor(index / 64) * 1.7) : undefined
      );
    }
  }
  for (let layer = 0; layer < 4; layer++) {
    const name = `blocks.${layer}`;
    addLayer(`${name}.norm1`, [], () => 1);
    const diagonal = (index: number) => (index % (DIMENSIONS + 1) === 0 ? 0.25 : 0);
    for (const kind of ['q', 'k', 'v', 'proj']) {
      addLayer(`${name}.attn.${kind}`, [DIMENSIONS], diagonal);
    }
    addLayer(`${name}.norm2`, [], () => 1);
    addTensor(`${name}.mlp.fc1.weight`, [4 * DIMENSIONS, DIMENSIONS]);
    addTensor(`${name}.mlp.fc1.bias`, [4 * DIMENSIONS]);
    addLayer(`${name}.mlp.fc2`, [4 * DIMENSIONS]);
  }
  addLayer('norm', [], () => 1);

  const header = JSON.stringify(entries);
  const headerLength = Math.ceil(header.length / 8) * 8;
  const checkpoint = new Uint8Array(8 + headerLength + byteLength);
  new DataView(checkpoint.buffer).setBigUint64(0, BigInt(headerLength), true);
  checkpoint.fill(0x20, 8, 8 + headerLength);
  checkpoint.set(new TextEncoder().encode(header), 8);
  const payload = new Float32Array(checkpoint.buffer, 8 + headerLength);
  let offset = 0;
  for (const tensor of tensors) {
    payload.set(tensor, offset);
    offset += tensor.length;
  }
  return checkpoint;
}

function makeTile() {
  const surface = Float32Array.from({length: WIDTH ** 2}, (_, index) => {
    const column = index % WIDTH;
    const row = Math.floor(index / WIDTH);
    return Math.tanh((column - 11 - 5 * Math.sin(row / 4)) / 2);
  });
  return {surface, checkpoint: makeIllustrativeCheckpoint()};
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['patchSize', 'timeCount'],
  caption: 'Galileo Nano component 1 from a synthetic tile and illustrative weights.',
  createInputs: makeTile,
  build(builder, {surface, checkpoint}, values) {
    const patchSize = patchSizes[values.patchSize];
    const timeCount = values.timeCount;
    const patchWidth = WIDTH / patchSize;
    const patchCount = patchWidth ** 2;
    const temporalLength = WIDTH ** 2 * timeCount;
    const uploadBand = (id: string, data: Float32Array): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: builder.upload(id, 'float32', data).view}
    });
    const temporalGroup = (group: 'S1' | 'NDVI') =>
      getGalileoEncoderGroupBands(group).map((id, band) =>
        uploadBand(
          id,
          Float32Array.from({length: temporalLength}, (_, index) => {
            const pixel = Math.floor(index / timeCount);
            const date = index % timeCount;
            const season = Math.sin(date * 1.6 + (pixel % WIDTH) / 6);
            return group === 'NDVI'
              ? surface[pixel] * (0.6 + season * 0.5) + season * 0.35
              : (band ? -0.35 : 0.45) * surface[pixel] + 0.2 * season;
          })
        )
      );
    const groups = {
      S1: temporalGroup('S1'),
      NDVI: temporalGroup('NDVI'),
      SRTM: [
        uploadBand('elevation', surface),
        uploadBand(
          'slope',
          surface.map(value => 1 - value ** 2)
        )
      ]
    } satisfies Partial<Record<GalileoEncoderGroup, GPURasterBufferBand<'float32'>[]>>;
    const vectors = builder.allocate('patch-vectors', 'float32', patchCount * DIMENSIONS);
    builder.graph.add(
      new GPURasterGalileoEncoder({
        model: 'nano',
        grid: {
          width: WIDTH,
          height: WIDTH,
          affine: [RESOLUTION, 0, 100, 0, -RESOLUTION, 200],
          pixelInterpretation: 'area'
        },
        patchSize,
        timeCount,
        groups,
        months: builder.upload('months', 'uint32', Uint32Array.from(MONTHS.slice(0, timeCount)))
          .view,
        parameters: builder.upload(
          'parameters',
          'float32',
          getGPURasterGalileoEncoderParameterValues(RESOLUTION)
        ).view,
        weights: builder.upload(
          'weights',
          'float32',
          loadGalileoEncoderSafetensors(checkpoint, 'nano', patchSize)
        ).view,
        output: {
          patches: {
            vectors: vectors.view,
            validity: builder.allocate('patch-validity', 'uint32', patchCount).view
          },
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    const componentIndex = builder.upload('component-index', 'uint32', Uint32Array.of(0));
    const component = builder.allocate('component-1', 'float32', patchCount);
    addComponentExtract(
      builder,
      'extract-component',
      vectors,
      DIMENSIONS,
      componentIndex,
      component
    );
    return {
      outputs: {
        terrain: builder.upload('terrain-context', 'float32', surface),
        component,
        grid: {columns: patchWidth, rows: patchWidth}
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a patch',
    rest: [0.58, 0.42],
    resolve(pointer, {world, outputs, peek}) {
      const {grid, component} = outputs;
      const {index} = getPixelAt(grid, world, pointer.x, pointer.y);
      const value = peek(component)?.[index];
      return {
        spotlight: null,
        glyphs: [getPixelBox(grid, world, index)],
        readout:
          value === undefined
            ? 'Component 1'
            : Number.isFinite(value)
              ? `Component 1  ${formatNumber(value, 3)}`
              : 'NoData patch'
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'raster', values: outputs.terrain, columns: WIDTH, rows: WIDTH, context: true},
    {layer: 'raster', values: outputs.component, ...outputs.grid, ramp: 'diverging', range: [-3, 3]}
  ]
});
