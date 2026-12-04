// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPURasterBackscatter} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-backscatter.parameters';
import {drawRaster, makeWorldGrid} from './support/bands';

export default defineOperationRun({
  parameters,
  rebuildOn: ['encoding'],
  caption: 'Probe linear power on a synthetic band with masked cells and a finite nodata marker.',
  createInputs({world}) {
    const raster = makeWorldGrid(world, 48);
    const noDataValue = -999;
    const samples = Float32Array.from({length: raster.cellCount}, (_, cell) => {
      const column = cell % raster.columns;
      const row = Math.floor(cell / raster.columns);
      return row < 4 && column < 6
        ? noDataValue
        : -12 + (17 * column) / 47 + 3 * Math.sin(row * 0.45);
    });
    const mask = Uint32Array.from(samples, (_, cell) => {
      const x = (cell % raster.columns) / raster.columns;
      const y = Math.floor(cell / raster.columns) / raster.rows;
      return Number((x - 0.71) ** 2 + (y - 0.66) ** 2 > 0.007);
    });
    return {...raster, samples, mask, noDataValue};
  },
  build(builder, inputs, values) {
    const samples = builder.upload('source', 'float32', inputs.samples);
    const mask = builder.upload('source-validity', 'uint32', inputs.mask);
    const inputComplete = builder.allocate('input-complete', 'uint32', 1);
    const result = builder.allocate('power', 'float32', inputs.cellCount);
    const validity = builder.allocate('validity', 'uint32', inputs.cellCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPURasterBackscatter({
        grid: inputs.grid,
        input: {
          id: 'samples',
          format: 'float32',
          storage: {kind: 'buffer', values: samples.view},
          validity: mask.view,
          noDataValue: inputs.noDataValue
        },
        inputComplete: inputComplete.view,
        encoding: values.encoding === 1 ? 'decibels' : 'intensity',
        output: {values: result.view, validity: validity.view, status: {complete: complete.view}}
      })
    );
    return {
      outputs: {samples, result},
      update: values => inputComplete.write(Uint32Array.of(values.inputComplete))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe linear power',
    rest: [0.65, 0.42],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {columns, rows} = inputs;
      const {column, row, index} = getRasterCell(columns, rows, bounds, pointer.x, pointer.y);
      const center = getRasterCellCenter(columns, rows, bounds, column, row);
      const power = peek(outputs.result)?.[index];
      return {
        glyphs: [{shape: 'crosshair', at: center}],
        readout:
          power === undefined
            ? 'Reading power…'
            : Number.isFinite(power)
              ? `${inputs.samples[index].toFixed(2)} in · ${power.toFixed(3)} power`
              : 'Nodata'
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.samples, {context: true, range: [-15, 8]}),
    drawRaster(inputs, outputs.result, {range: [0, 4]})
  ]
});
