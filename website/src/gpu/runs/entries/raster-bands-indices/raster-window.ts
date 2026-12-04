// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  describeRasterWindow,
  GPURasterWindow,
  type GPURasterWindowProps,
  type RasterWindowOptions
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './raster-window.parameters';
import {drawRaster} from './support/bands';
import {getCellAt, getCellBox} from './support/gestures';

export default defineOperationRun({
  parameters,
  rebuildOn: ['window.bands', 'window.alphaBand'],
  buildCache: 4,
  caption: 'The first band of a synthetic decoded window, with invalid samples shaded.',
  createInputs() {
    // Enlarge the headless mixed-plane case with a nodata patch, strided mask and alpha strip.
    const width = 28;
    const height = 19;
    const count = width * height;
    const first = new Float32Array(count);
    const second = new Float64Array(count);
    const alpha = new Uint8Array(count);
    const rowStride = 2 * width + 2;
    const mask = new Uint8Array(rowStride * height);
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const cell = row * width + column;
        first[cell] = 0.5 + 0.48 * Math.cos(column * 0.39 - row * 0.22);
        second[cell] = 0.5 + 0.48 * Math.sin(row * 0.52 + 0.65 * Math.cos(column * 0.35));
        if ((column - 8) ** 2 + (row - 6) ** 2 < 10) second[cell] = -9999;
        alpha[cell] = Math.abs(column - 12 - 0.43 * row) < 2.5 ? 0 : 255;
        mask[row * rowStride + 1 + 2 * column] = (column - 22) ** 2 + (row - 8) ** 2 < 8 ? 0 : 1;
      }
    }
    const raster: GPURasterWindowProps['raster'] = {
      dtype: 'mixed',
      interleaved: false,
      width,
      height,
      bandCount: 3,
      data: [first, second, alpha],
      bands: [
        {index: 5, dtype: 'float32'},
        {index: 2, dtype: 'float64', noData: -9999},
        {index: 8, dtype: 'uint8', colorInterpretation: 'alpha'}
      ],
      transform: [2, 0.5, 100, 0.25, -3, 200],
      pixelRegistration: 'point',
      crs: 'EPSG:32631',
      overview: 2,
      validityMasks: [{width, height, data: mask, offset: 1, pixelStride: 2, rowStride}]
    };
    return {raster};
  },
  build(builder, {raster}, values) {
    const window: RasterWindowOptions = {
      bands: values['window.bands'] === 0 ? [1, 0] : [0, 1],
      alphaBand: values['window.alphaBand'] === 0 ? undefined : null,
      pixelBounds: [3, -2, raster.width + 3, raster.height - 2],
      corePixelBounds: [5, 1, raster.width - 2, raster.height - 4]
    };
    const description = describeRasterWindow(raster, window);
    const bands = description.bands.map(({id, format}) => ({
      values: builder.allocate(`${id}-values`, format, description.pixelCount),
      validity: builder.allocate(`${id}-validity`, 'uint32', description.pixelCount)
    }));
    const complete = builder.allocate('complete', 'uint32', 1);
    const contributor = new GPURasterWindow({
      raster,
      window,
      output: {
        bands: bands.map(band => ({values: band.values.view, validity: band.validity.view})),
        status: {complete: complete.view}
      }
    });
    builder.graph.add(contributor);
    const {width: columns, height: rows} = contributor.raster.metadata;
    return {
      outputs: {grid: {columns, rows}, bands, complete, description: contributor.description}
    };
  },
  draw: ({outputs}) => {
    const {
      grid,
      bands: [band]
    } = outputs;
    return [
      drawRaster(grid, band.values, {range: [0, 1]}),
      drawRaster(grid, band.values, {
        highlight: {id: 0, ids: band.validity, color: [0.15, 0.19, 0.27, 1]}
      })
    ];
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a sample',
    rest: [0.54, 0.45],
    resolve(pointer, {outputs, world, peek}) {
      const {
        grid,
        bands: [band],
        complete,
        description
      } = outputs;
      const {column, row, index} = getCellAt(grid, world, pointer);
      const glyphs = [getCellBox(grid, world, column, row)];
      const finished = peek(complete)?.[0] === 1;
      const validity = peek(band.validity)?.[index];
      const value = peek(band.values)?.[index];
      const label = `Band ${description.bands[0].sourceBandIndex + 1}`;
      if (!finished || validity === undefined || value === undefined) {
        return {glyphs, readout: 'Publishing window'};
      }
      const readout = validity ? `${label} · ${value.toFixed(2)}` : `${label} · invalid`;
      return {glyphs, readout};
    }
  }
});
