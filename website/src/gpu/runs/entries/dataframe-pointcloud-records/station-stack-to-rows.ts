// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUStationStackToRows} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {
  addStationDemoStack,
  createStationObservations,
  formatReading,
  PERIOD_COUNT,
  pickStationCell,
  RESULT_PANEL,
  STACK_PANEL,
  STATION_COUNT
} from './station-stack';
import {addStationDemoLag} from './station-stack-lag-difference';
import {parameters} from './station-stack-to-rows.parameters';

export default defineOperationRun({
  parameters,
  caption:
    'The same synthetic station differences in period order above and original observation order below.',
  createInputs: createStationObservations,
  build(builder, inputs, values) {
    const stack = addStationDemoStack(builder, inputs, values.duplicateObservations);
    const {difference, validity, writeLag} = addStationDemoLag(builder, stack);
    const rowCount = inputs.observations.length;
    const rows = builder.allocate('source-differences', 'float32', rowCount);
    builder.graph.add(
      new GPUStationStackToRows({
        values: difference.view,
        mask: validity.view,
        rowSlots: stack.rowSlots.view,
        output: {
          values: rows.view,
          validity: builder.allocate('source-validity', 'uint32', rowCount).view
        }
      })
    );
    return {outputs: {difference, rows}, update: current => writeLag(current.lag)};
  },
  rebuildOn: ['duplicateObservations'],
  interaction: {
    kind: 'probe',
    hint: 'inspect an observation',
    rest: [0.59, 0.73],
    resolve(pointer, {inputs, world, outputs, peek}) {
      if (pointer.y >= world.height / 2) {
        const {cell, glyphs} = pickStationCell(pointer, world);
        const value = peek(outputs.difference)?.[cell.index];
        return {glyphs, readout: `S${cell.row} P${cell.column} · Δ ${formatReading(value)}`};
      }
      const bounds = [0, 0, world.width, RESULT_PANEL[3] * world.height] as const;
      const columns = inputs.observations.length;
      const {column} = getRasterCell(columns, 1, bounds, pointer.x, pointer.y);
      const center = getRasterCellCenter(columns, 1, bounds, column, 0);
      const value = peek(outputs.rows)?.[column];
      return {
        glyphs: [{shape: 'crosshair', at: center}],
        readout: `Row ${column + 1} · S${inputs.stations[column]} · Δ ${formatReading(value)}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.difference,
      columns: PERIOD_COUNT,
      rows: STATION_COUNT,
      panel: STACK_PANEL,
      ramp: 'diverging',
      range: [-20, 20]
    },
    {
      layer: 'raster',
      values: outputs.rows,
      columns: inputs.observations.length,
      rows: 1,
      panel: RESULT_PANEL,
      ramp: 'diverging',
      range: [-20, 20]
    }
  ]
});
