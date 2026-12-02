// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUTesseraNanoEncoder,
  getTesseraNanoWeightLayout,
  TESSERA_NANO_EMBEDDING_DIMENSIONS
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {formatNumber} from '../../interaction';
import {getPixelAt, getPixelBox} from './_lib/embedding';
import {addComponentExtract} from './_lib/kernels';
import {parameters} from './tessera-nano-encoder.parameters';

const COLUMNS = 8;
const ROWS = 5;
const PIXEL_COUNT = COLUMNS * ROWS;
const DIMENSIONS = TESSERA_NANO_EMBEDDING_DIMENSIONS;
const OPTICAL_DAYS = [28, 70, 112, 154, 196, 238, 280, 322];
const ASCENDING_DAYS = [54, 171, 289];
const DESCENDING_DAYS = [97, 185, 241, 346];

function createObservations(
  days: readonly number[],
  bandLevels: readonly number[],
  contrast: number
) {
  const stride = bandLevels.length + 1;
  const observations = new Float32Array(PIXEL_COUNT * days.length * stride);
  for (let pixel = 0; pixel < PIXEL_COUNT; pixel++) {
    const column = pixel % COLUMNS;
    const row = Math.floor(pixel / COLUMNS);
    const cover = Math.tanh(column - 3.5 + 1.6 * Math.sin(row));
    for (const [observation, day] of days.entries()) {
      const offset = (pixel * days.length + observation) * stride;
      const season = Math.sin((2 * Math.PI * (day - 100)) / 365 + row / 3);
      for (const [band, level] of bandLevels.entries()) {
        observations[offset + band] =
          pixel === 0 ? 0 : level + contrast * (cover * Math.cos(band) + 0.8 * season);
      }
      observations[offset + bandLevels.length] = day;
    }
  }
  return observations;
}

function takeObservations<TypedArray extends Float32Array | Uint32Array>(
  source: TypedArray,
  slots: number,
  observationCount: number,
  stride: number
) {
  const packed = source.slice(0, PIXEL_COUNT * observationCount * stride);
  for (let pixel = 0; pixel < PIXEL_COUNT; pixel++) {
    const start = pixel * slots * stride;
    packed.set(
      source.subarray(start, start + observationCount * stride),
      pixel * observationCount * stride
    );
  }
  return packed;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['sentinel2.observationCount', 'sentinel1Descending.observationCount'],
  caption:
    'Synthetic annual histories encoded with illustrative weights. Hover to read component 1.',
  createInputs: ({random}) => {
    const weightLayout = getTesseraNanoWeightLayout();
    const weights = new Float32Array(weightLayout.elementCount);
    for (const [name, {offset, shape}] of Object.entries(weightLayout.tensors)) {
      const length = shape.reduce((product, dimension) => product * dimension, 1);
      const gain = /norm\.weight$/i.test(name);
      const amplitude = shape.length === 2 ? 0.7 / Math.sqrt(shape[0]) : gain ? 0.15 : 0.08;
      for (let index = offset; index < offset + length; index++) {
        weights[index] = Number(gain) + amplitude * (2 * random() - 1);
      }
    }
    return {
      weightLayout,
      weights,
      optical: createObservations(
        OPTICAL_DAYS,
        [1600, 1350, 1540, 3050, 3100, 2000, 2700, 2950, 2270, 1660],
        620
      ),
      mask: Uint32Array.from({length: PIXEL_COUNT * OPTICAL_DAYS.length}, (_, index) => {
        const hasOpticalHistory = index >= OPTICAL_DAYS.length;
        const firstObservation = index % OPTICAL_DAYS.length === 0;
        const cloudy = index % 7 === 0 && !firstObservation;
        return Number(hasOpticalHistory && !cloudy);
      }),
      ascending: createObservations(ASCENDING_DAYS, [5900, 3400], 900),
      descending: createObservations(DESCENDING_DAYS, [5800, 3280], 750)
    };
  },
  build(builder, inputs, values) {
    const opticalCount = values['sentinel2.observationCount'];
    const descendingCount = values['sentinel1Descending.observationCount'];
    const optical = takeObservations(inputs.optical, OPTICAL_DAYS.length, opticalCount, 11);
    const mask = takeObservations(inputs.mask, OPTICAL_DAYS.length, opticalCount, 1);
    const vectors = builder.allocate('vectors', 'float32', PIXEL_COUNT * DIMENSIONS);
    const validity = builder.allocate('validity', 'uint32', PIXEL_COUNT);
    const invalidCount = builder.allocate('invalid-count', 'uint32', 1);
    builder.graph.add(
      new GPUTesseraNanoEncoder({
        pixelCount: PIXEL_COUNT,
        weightLayout: inputs.weightLayout,
        weights: builder.upload('weights', 'float32', inputs.weights).view,
        sentinel2: {
          observationCount: opticalCount,
          observations: builder.upload('optical', 'float32', optical).view,
          mask: builder.upload('cloud-mask', 'uint32', mask).view
        },
        sentinel1Ascending: {
          observationCount: ASCENDING_DAYS.length,
          observations: builder.upload('ascending', 'float32', inputs.ascending).view
        },
        sentinel1Descending: descendingCount
          ? {
              observationCount: descendingCount,
              observations: builder.upload(
                'descending',
                'float32',
                takeObservations(inputs.descending, DESCENDING_DAYS.length, descendingCount, 3)
              ).view
            }
          : undefined,
        output: {
          vectors: vectors.view,
          validity: validity.view,
          status: {invalidCount: invalidCount.view}
        }
      })
    );
    const component = builder.upload('component-index', 'uint32', Uint32Array.of(0));
    const band = builder.allocate('component-1', 'float32', PIXEL_COUNT);
    addComponentExtract(builder, 'component-extract', vectors, DIMENSIONS, component, band);
    return {outputs: {band}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe an embedding',
    rest: [0.55, 0.5],
    resolve(pointer, {world, outputs, peek}) {
      const grid = {columns: COLUMNS, rows: ROWS};
      const {index} = getPixelAt(grid, world, pointer.x, pointer.y);
      const band = peek(outputs.band);
      const value = band?.[index];
      return {
        spotlight: null,
        glyphs: [getPixelBox(grid, world, index)],
        readout:
          value === undefined
            ? 'Component 1'
            : Number.isFinite(value)
              ? `Component 1  ${formatNumber(value, 3)}`
              : 'NoData pixel'
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.band,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'sequential'
    }
  ]
});
