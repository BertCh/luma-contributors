// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterSpectralClassification,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './raster-spectral-classification.parameters';
import {drawRaster} from './support/bands';
import {getCellAt, getCellBox} from './support/gestures';

const NO_CLASS = 0xffffffff;

export default defineOperationRun({
  parameters,
  rebuildOn: ['method', 'classCount'],
  buildCache: 4,
  caption: 'Synthetic spectra vary in brightness and direction. Probe a pixel for its GPU result.',
  createInputs() {
    const columns = 40;
    const rows = 26;
    const cellCount = columns * rows;
    const zones = new Uint32Array(cellCount).fill(NO_CLASS);
    const firstBand = new Float32Array(cellCount);
    const secondBand = new Float32Array(cellCount);
    const bandValidity = new Uint32Array(cellCount).fill(1);
    for (let cell = 0; cell < cellCount; cell++) {
      const column = cell % columns;
      const row = Math.floor(cell / columns);
      const brightness = 0.4 + (8 * column) / (columns - 1);
      const direction = Math.abs(row - 14) <= 2 ? 0 : (row - 14) / rows;
      firstBand[cell] = brightness;
      secondBand[cell] = brightness * direction;
      // Expand the headless fixture's (1, -1), (1, 1), (8, 2) and (0, 0) training samples.
      if (row >= 2 && row < 5 && column >= 3 && column < 7) {
        zones[cell] = 0;
        firstBand[cell] = 1;
        secondBand[cell] = column % 2 === 0 ? -1 : 1;
      } else if (row >= 2 && row < 5 && column >= 33 && column < 37) {
        zones[cell] = 1;
        firstBand[cell] = 8;
        secondBand[cell] = 2;
      } else if (row >= 19 && row < 23 && column >= 7 && column < 12) {
        zones[cell] = 2;
        firstBand[cell] = 0;
        secondBand[cell] = 0;
      }
      if ((column - 30) ** 2 + (row - 18) ** 2 <= 9) bandValidity[cell] = 0;
    }
    return {columns, rows, cellCount, zones, firstBand, secondBand, bandValidity};
  },
  build(builder, inputs, values) {
    const {columns, rows, cellCount, zones, firstBand, secondBand, bandValidity} = inputs;
    const {classCount, method} = values;
    const grid = makeGPURasterMetadata({width: columns, height: rows});
    const first = builder.upload('first-band', 'float32', firstBand);
    const second = builder.upload('second-band', 'float32', secondBand);
    const mask = builder.upload('band-validity', 'uint32', bandValidity);
    const trainingZones = builder.upload('training-zones', 'uint32', zones);
    const labels = builder.allocate('labels', 'uint32', cellCount);
    const distance = builder.allocate('distance', 'float32', cellCount);
    builder.graph.add(
      new GPURasterSpectralClassification({
        grid,
        bands: [
          makeGPURasterBand(first.view, grid, {id: 'first-band'}),
          makeGPURasterBand(second.view, grid, {id: 'second-band', validity: mask.view})
        ],
        zones: trainingZones.view,
        classCount,
        method: method === 0 ? 'minimum-distance' : 'spectral-angle',
        output: {
          labels: labels.view,
          distance: distance.view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          mean: builder.allocate('mean', 'float32', classCount * 2).view,
          classCounts: builder.allocate('class-counts', 'uint32', classCount).view
        }
      })
    );
    return {outputs: {first, labels, distance}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a spectrum',
    rest: [0.72, 0.52],
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const {column, row, index} = getCellAt(inputs, world, pointer);
      const glyphs = [getCellBox(inputs, world, column, row)];
      const label = peek(outputs.labels)?.[index];
      const distance = peek(outputs.distance)?.[index];
      if (!inputs.bandValidity[index]) return {glyphs, readout: 'Masked spectrum'};
      if (label === NO_CLASS) return {glyphs, readout: 'No eligible class'};
      if (label === undefined || distance === undefined) return {glyphs, readout: 'Classifying'};
      const units = values.method === 0 ? 'band units' : 'rad';
      return {glyphs, readout: `Class ${label} · ${distance.toFixed(2)} ${units}`};
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.first, {context: true, ramp: 'grey', range: [0, 8.4]}),
    drawRaster(inputs, outputs.labels, {ramp: 'categorical', alpha: 0.88})
  ]
});
