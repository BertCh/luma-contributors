// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUH3ToRaster} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {createH3ExchangeInputs, spatialContext, uploadH3ExchangeInputs} from './raster-to-h3';
import {parameters} from './h3-to-raster.parameters';

const CELL_VALUES = [36, 57, 19, 45, 27, 12, 67, 31, 51];

export default defineOperationRun({
  parameters,
  caption: 'A target pixel takes the value of the first eligible H3 cell covering its center.',
  createInputs: ({world}) => createH3ExchangeInputs(world, 34, 24),
  build(builder, inputs) {
    const {grid, count} = inputs;
    const pixels = grid.width * grid.height;
    const values = builder.allocate('cell-values', 'float32', count);
    const mask = builder.allocate('cell-mask', 'uint32', count);
    const band = builder.allocate('burned-band', 'float32', pixels);
    const cellRows = builder.allocate('source-rows', 'uint32', pixels);
    builder.graph.add(
      new GPUH3ToRaster({
        ...uploadH3ExchangeInputs(builder, inputs),
        grid,
        spatialContext,
        values: values.view,
        mask: mask.view,
        crossingCapacity: count * grid.height * 6,
        output: {
          values: band.view,
          cellRows: cellRows.view,
          validity: builder.allocate('validity', 'uint32', pixels).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            candidateOverflow: builder.allocate('candidate-overflow', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {band, cellRows, outlines: builder.upload('outlines', 'float32x4', inputs.segments)},
      update: settings => {
        values.write(Float32Array.from(CELL_VALUES, value => value * settings.values));
        mask.write(Uint32Array.from(CELL_VALUES, (_, row) => Number(row < settings.mask)));
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect pixel ownership',
    rest: [0.5, 0.47],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {width, height} = inputs.grid;
      const bounds = [0, 0, world.width, world.height] as const;
      const pixel = getRasterCell(width, height, bounds, pointer.x, pointer.y);
      const center = getRasterCellCenter(width, height, bounds, pixel.column, pixel.row);
      const row = peek(outputs.cellRows)?.[pixel.index];
      const value = peek(outputs.band)?.[pixel.index];
      if (row !== undefined && row < inputs.count && value !== undefined) {
        return {
          focus: row,
          glyphs: [{shape: 'crosshair', at: center}],
          readout: `${value.toFixed(1)} · H3 row ${row + 1}`
        };
      }
      return {
        glyphs: [{shape: 'crosshair', at: center}],
        readout: row === undefined ? 'Source row …' : 'Unassigned pixel'
      };
    }
  },
  draw: ({inputs, outputs, interaction}) => [
    {layer: 'lines', context: true, segments: outputs.outlines},
    {
      layer: 'raster',
      values: outputs.band,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      range: [0, 100]
    },
    {
      layer: 'raster',
      values: outputs.band,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      highlight: {
        id: typeof interaction.focus === 'number' ? interaction.focus : undefined,
        ids: outputs.cellRows,
        color: [1, 0.78, 0.32, 0.7]
      }
    }
  ]
});
