// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterBandCalibration,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './raster-band-calibration.parameters';
import {drawRaster} from './support/bands';
import {getCellAt, getCellBox} from './support/gestures';

export default defineOperationRun({
  parameters,
  rebuildOn: ['scale', 'offset'],
  caption: 'Calibrate synthetic Sentinel-style DN. Probe negative reflectance, zero and nodata.',
  createInputs() {
    const columns = 56;
    const rows = 36;
    const digitalNumbers = new Uint32Array(columns * rows);
    const sourceValidity = new Uint32Array(digitalNumbers.length);
    for (let cell = 0; cell < digitalNumbers.length; cell++) {
      const x = ((cell % columns) + 0.5) / columns;
      const y = (Math.floor(cell / columns) + 0.5) / rows;
      // Enlarge the fixture's DN 0, 500, 1000 and masked nonzero samples into probeable patches.
      const dark = ((x - 0.22) / 0.16) ** 2 + ((y - 0.57) / 0.24) ** 2 < 1;
      const zeroReflectance = ((x - 0.5) / 0.09) ** 2 + ((y - 0.5) / 0.13) ** 2 < 1;
      const nodata = ((x - 0.32) / 0.1) ** 2 + ((y - 0.24) / 0.12) ** 2 < 1;
      const masked = ((x - 0.77) / 0.09) ** 2 + ((y - 0.68) / 0.17) ** 2 < 1;
      const landscape = Math.round(650 + 2200 * x + 450 * Math.sin(3 * Math.PI * (y + x)));
      digitalNumbers[cell] = nodata
        ? 0
        : masked
          ? 5000
          : dark
            ? 500
            : zeroReflectance
              ? 1000
              : landscape;
      sourceValidity[cell] = masked ? 0 : 1;
    }
    return {columns, rows, digitalNumbers, sourceValidity};
  },
  build(builder, {columns, rows, digitalNumbers, sourceValidity}, {scale, offset}) {
    const grid = makeGPURasterMetadata({width: columns, height: rows, cellSize: 10});
    const cellCount = digitalNumbers.length;
    const raw = builder.upload('source-dn', 'uint32', digitalNumbers);
    const sourceMask = builder.upload('source-validity', 'uint32', sourceValidity);
    const reflectance = builder.allocate('reflectance', 'float32', cellCount);
    const validity = builder.allocate('reflectance-validity', 'uint32', cellCount);
    builder.graph.add(
      new GPURasterBandCalibration({
        grid,
        input: makeGPURasterBand(raw.view, grid, {
          noDataValue: 0,
          scale,
          offset,
          validity: sourceMask.view
        }),
        encoding: {kind: 'asset-scale-offset'},
        output: {values: reflectance.view, validity: validity.view}
      })
    );
    return {outputs: {raw, reflectance, validity}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe reflectance',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {column, row, index} = getCellAt(inputs, world, pointer);
      const digitalNumber = inputs.digitalNumbers[index];
      const reflectance = peek(outputs.reflectance)?.[index];
      const valid = peek(outputs.validity)?.[index];
      const result =
        reflectance === undefined || valid === undefined
          ? ''
          : valid === 0
            ? ' · nodata'
            : ` · reflectance ${reflectance.toFixed(3)}`;
      return {
        glyphs: [getCellBox(inputs, world, column, row)],
        readout: `DN ${digitalNumber}${result}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.raw, {context: true, ramp: 'sequential', range: [0, 3600]}),
    drawRaster(inputs, outputs.reflectance, {ramp: 'diverging', range: [-0.3, 0.3]})
  ]
});
