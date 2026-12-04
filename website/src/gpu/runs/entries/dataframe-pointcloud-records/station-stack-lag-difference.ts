// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUStationStackLagParameterValues,
  GPU_STATION_STACK_LAG_PARAMETER_LENGTH,
  GPUStationStackLagDifference
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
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
import {parameters} from './station-stack-lag-difference.parameters';

export function addStationDemoLag(
  builder: RunBuilder,
  stack: ReturnType<typeof addStationDemoStack>
) {
  const slotCount = STATION_COUNT * PERIOD_COUNT;
  const lag = builder.allocate('lag-values', 'float32', slotCount);
  const difference = builder.allocate('differences', 'float32', slotCount);
  const validity = builder.allocate('difference-validity', 'uint32', slotCount);
  const lagParameter = builder.allocate(
    'lag-parameter',
    'uint32',
    GPU_STATION_STACK_LAG_PARAMETER_LENGTH
  );
  builder.graph.add(
    new GPUStationStackLagDifference({
      stationCount: STATION_COUNT,
      periodCount: PERIOD_COUNT,
      parameters: lagParameter.view,
      values: stack.values.view,
      mask: stack.validity.view,
      output: {lag: lag.view, difference: difference.view, validity: validity.view}
    })
  );
  return {
    lag,
    difference,
    validity,
    writeLag: (periods: number) =>
      lagParameter.write(getGPUStationStackLagParameterValues(periods, PERIOD_COUNT))
  };
}

export default defineOperationRun({
  parameters,
  caption: 'Synthetic station readings above, current minus lagged readings below.',
  createInputs: createStationObservations,
  build(builder, inputs, values) {
    const stack = addStationDemoStack(builder, inputs, values.duplicateObservations);
    const {writeLag, ...result} = addStationDemoLag(builder, stack);
    return {outputs: {stack: stack.values, ...result}, update: current => writeLag(current.lag)};
  },
  rebuildOn: ['duplicateObservations'],
  interaction: {
    kind: 'probe',
    hint: 'inspect a period',
    rest: [0.59, 0.73],
    resolve(pointer, {world, outputs, peek}) {
      const {cell, upper, glyphs} = pickStationCell(pointer, world);
      const reading = peek(upper ? outputs.stack : outputs.difference)?.[cell.index];
      const lagged = upper ? undefined : peek(outputs.lag)?.[cell.index];
      return {
        glyphs,
        readout: upper
          ? `S${cell.row} P${cell.column} · ${formatReading(reading)}`
          : `S${cell.row} P${cell.column} · Δ ${formatReading(reading)} · lag ${formatReading(lagged)}`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.stack,
      columns: PERIOD_COUNT,
      rows: STATION_COUNT,
      panel: STACK_PANEL,
      range: [6, 38]
    },
    {
      layer: 'raster',
      values: outputs.difference,
      columns: PERIOD_COUNT,
      rows: STATION_COUNT,
      panel: RESULT_PANEL,
      ramp: 'diverging',
      range: [-20, 20]
    }
  ]
});
