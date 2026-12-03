// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterPrithviEncoder,
  getPrithviEncoderWeightLayout,
  packPrithviEncoderWeights,
  type PrithviHLSBand,
  type PrithviRasterFrame
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {getPixelBox, getPixelCenter} from './_lib/embedding';
import {addComponentExtract} from './_lib/kernels';
import {parameters} from './prithvi-encoder.parameters';

const PATCH_EDGE = 16;
const PATCHES = {columns: 4, rows: 3};
const PATCH_COUNT = PATCHES.columns * PATCHES.rows;
const RASTER = {columns: PATCHES.columns * PATCH_EDGE, rows: PATCHES.rows * PATCH_EDGE};
const BANDS = [
  'blue',
  'green',
  'red',
  'narrowNir',
  'swir1',
  'swir2'
] as const satisfies readonly PrithviHLSBand[];
const FRAME_COUNT = 2;
const EMBEDDING_WIDTH = 192;
const DISPLAY_CHANNEL = 115;

function createIllustrativeWeights() {
  const {tensors} = getPrithviEncoderWeightLayout();
  const checkpoint = Object.fromEntries(
    Object.entries(tensors)
      .filter(([name]) => name !== 'pos_embed')
      .map(([name, {shape}]) => [
        name,
        new Float32Array(shape.reduce((length, size) => length * size, 1)).fill(
          /norm[12]?\.weight$/.test(name) ? 1 : 0
        )
      ])
  );
  checkpoint['temporal_embed_enc.scale'][0] = 1.1;
  checkpoint['location_embed_enc.scale'][0] = 0.8;
  checkpoint['patch_embed.proj.bias'][DISPLAY_CHANNEL] = 1;
  const projection = checkpoint['patch_embed.proj.weight'];
  const patchArea = PATCH_EDGE ** 2;
  // Sparse checkpoint-native coefficients, following the encoder's headless fixture.
  for (let bandIndex = 0; bandIndex < BANDS.length; bandIndex++) {
    for (const sample of [51, 61, 211, 221]) {
      const channel = DISPLAY_CHANNEL + bandIndex;
      projection[(channel * BANDS.length + bandIndex) * patchArea + sample] = 0.2;
      projection[(DISPLAY_CHANNEL * BANDS.length + bandIndex) * patchArea + sample] = [
        0.05, 0.05, -0.1, 0.32, -0.08, -0.06
      ][bandIndex];
    }
  }
  for (let blockIndex = 0; blockIndex < 12; blockIndex++) {
    const prefix = `blocks.${blockIndex}`;
    const queryKeyValue = checkpoint[`${prefix}.attn.qkv.weight`];
    for (const projectionIndex of [0, 1, 2]) {
      queryKeyValue[
        (projectionIndex * EMBEDDING_WIDTH + DISPLAY_CHANNEL) * EMBEDDING_WIDTH + DISPLAY_CHANNEL
      ] = 0.4;
    }
    checkpoint[`${prefix}.attn.proj.weight`][DISPLAY_CHANNEL * EMBEDDING_WIDTH + DISPLAY_CHANNEL] =
      0.08;
  }
  return packPrithviEncoderWeights(checkpoint);
}

export default defineOperationRun({
  parameters,
  caption: 'Synthetic HLS, illustrative weights. Probe channel 116 of the second acquisition.',
  createInputs({world}) {
    const frames = Array.from({length: FRAME_COUNT}, (_, frameIndex) =>
      BANDS.map((_, bandIndex) =>
        Float32Array.from({length: RASTER.columns * RASTER.rows}, (_, pixel) => {
          const column = pixel % RASTER.columns;
          const row = Math.floor(pixel / RASTER.columns);
          const bank = Math.tanh((column - 28 - 9 * Math.sin(row / 10)) / 5);
          const field = Math.sin(column / 10 + frameIndex + bandIndex / 2) * Math.cos(row / 12);
          return (
            [1150, 1450, 1550, 2950, 2050, 1450][bandIndex] +
            (bandIndex === 3 ? 1700 : 500) * bank +
            700 * field
          );
        })
      )
    );
    const patchCenters = new Float32Array(PATCH_COUNT * 2);
    for (let patchIndex = 0; patchIndex < PATCH_COUNT; patchIndex++) {
      patchCenters.set(getPixelCenter(PATCHES, world, patchIndex), patchIndex * 2);
    }
    return {
      frames,
      weights: createIllustrativeWeights(),
      patchIndex: createPointIndex(patchCenters),
      probedPatch: -1
    };
  },
  build(builder, inputs) {
    const uploadedFrames = inputs.frames.map(
      (frame, frameIndex) =>
        Object.fromEntries(
          BANDS.map((bandName, bandIndex) => {
            const id = `frame-${frameIndex}-${bandName}`;
            const band = builder.upload(id, 'float32', frame[bandIndex]);
            return [
              bandName,
              {id, format: 'float32', storage: {kind: 'buffer', values: band.view}}
            ];
          })
        ) as PrithviRasterFrame
    );
    const nearInfrared = builder.upload('nir-context', 'float32', inputs.frames[1][3]);
    const temporalCoordinates = builder.allocate('time', 'float32', 2 * FRAME_COUNT);
    const locationCoordinates = builder.allocate('location', 'float32', 2);
    const weights = inputs.weights.map(
      (shard, index) => builder.upload(`weights-${index}`, 'float32', shard).view
    );
    const dimensions = FRAME_COUNT * EMBEDDING_WIDTH;
    const vectors = builder.allocate('vectors', 'float32', PATCH_COUNT * dimensions);
    const validity = builder.allocate('validity', 'uint32', PATCH_COUNT);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPURasterPrithviEncoder({
        grid: {
          width: RASTER.columns,
          height: RASTER.rows,
          affine: [30, 0, 568000, 0, -30, 4194000],
          pixelInterpretation: 'area',
          coordinateReferenceSystem: {authority: 'EPSG:32611'}
        },
        frames: uploadedFrames,
        weights,
        temporalCoordinates: temporalCoordinates.view,
        locationCoordinates: locationCoordinates.view,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', datum: 'EPSG:4326'},
        output: {vectors: vectors.view, validity: validity.view, status: {complete: complete.view}}
      })
    );
    const component = builder.upload(
      'component-index',
      'uint32',
      Uint32Array.of(EMBEDDING_WIDTH + DISPLAY_CHANNEL)
    );
    const features = builder.allocate('patch-feature', 'float32', PATCH_COUNT);
    addComponentExtract(
      builder,
      'prithvi-component-extract',
      vectors,
      dimensions,
      component,
      features
    );
    return {
      outputs: {features, nearInfrared},
      update(values) {
        temporalCoordinates.write(
          Float32Array.of(2020, 35, 2021, values['temporalCoordinates.dayOfYear'])
        );
        locationCoordinates.write(Float32Array.of(37.9, values['locationCoordinates.longitude']));
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a patch',
    rest: [0.42, 0.48],
    resolve(pointer, {inputs, world, outputs, peek}) {
      const patch = chooseSticky(inputs.patchIndex, pointer.x, pointer.y, inputs.probedPatch);
      inputs.probedPatch = patch;
      const value = peek(outputs.features)?.[patch];
      return {
        glyphs: [getPixelBox(PATCHES, world, patch)],
        readout:
          value === undefined
            ? 'Channel 116'
            : Number.isFinite(value)
              ? `Channel 116  ${value.toFixed(2)}`
              : 'NoData patch'
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'raster', context: true, values: outputs.nearInfrared, ...RASTER, range: [500, 5300]},
    {layer: 'raster', values: outputs.features, ...PATCHES, ramp: 'diverging', range: [-3.5, 3.5]}
  ]
});
