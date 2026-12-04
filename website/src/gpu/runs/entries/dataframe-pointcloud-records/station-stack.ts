// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addStationStackRecipe,
  type GPUStationStackProps
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './station-stack.parameters';

export const STATION_COUNT = 6;
export const PERIOD_COUNT = 16;
const PERIOD_ORIGIN = (1n << 55n) - 8n;
const PERIOD_WIDTH = 8n;
const SLOT_COUNT = STATION_COUNT * PERIOD_COUNT;
const DUPLICATE_POLICIES = ['mean', 'first', 'last'] as const;
export const STACK_PANEL = [0, 0.54, 1, 1] as const;
export const RESULT_PANEL = [0, 0, 1, 0.46] as const;

export function createStationObservations() {
  const stations: number[] = [];
  const timestamps: number[] = [];
  const observations: number[] = [];
  const mask: number[] = [];
  function addObservation(
    station: number,
    period: number,
    offset: number,
    value: number,
    valid: number
  ) {
    const time = PERIOD_ORIGIN + BigInt(period) * PERIOD_WIDTH + BigInt(offset);
    stations.push(station);
    timestamps.push(Number(BigInt.asUintN(32, time)), Number(time >> 32n));
    observations.push(value);
    mask.push(valid);
  }
  // As in the GPU fixture, arrivals are out of time order, there are gaps and an empty
  // station, and duplicate endpoints can tie on either side of the low-word rollover.
  for (let arrival = 0; arrival < PERIOD_COUNT; arrival++) {
    const period = (arrival * 7 + 1) % PERIOD_COUNT;
    for (let station = 0; station < STATION_COUNT - 1; station++) {
      const reading = 18 + 7 * Math.sin(period * 0.55 + station * 0.65) + station;
      const valid = Number((period + 3 * station) % 13 !== 4);
      addObservation(station, period, 3, reading, valid);
      if ((station + period) % 3 === 1 && valid) {
        addObservation(station, period, 0, reading - 6, 1);
        addObservation(station, period, 6, reading + 8, 1);
        addObservation(station, period, 6, reading + 10, 1);
      }
    }
  }
  return {
    stations: Uint32Array.from(stations),
    timestamps: Uint32Array.from(timestamps),
    observations: Float32Array.from(observations),
    mask: Uint32Array.from(mask)
  };
}

export function addStationDemoStack(
  builder: RunBuilder,
  inputs: ReturnType<typeof createStationObservations>,
  duplicatePolicy: number,
  rollingMean?: GPUStationStackProps['rollingMean']
) {
  const rowCount = inputs.observations.length;
  const values = builder.allocate('stack-values', 'float32', SLOT_COUNT);
  const validity = builder.allocate('stack-validity', 'uint32', SLOT_COUNT);
  const validCount = builder.allocate('stack-count', 'uint32', SLOT_COUNT);
  const rowSlots = builder.allocate('source-row-slots', 'uint32', rowCount);
  addStationStackRecipe(builder.graph, {
    stationCount: STATION_COUNT,
    stationIds: builder.upload('stations', 'uint32', inputs.stations).view,
    timestamps: builder.upload('timestamps', 'uint32x2', inputs.timestamps).view,
    temporalContext: {
      encoding: 'int64-words',
      unit: 'nanosecond',
      epoch: 'unix',
      axis: {kind: 'irregular'}
    },
    periodAxis: {kind: 'fixed', origin: PERIOD_ORIGIN, width: PERIOD_WIDTH, count: PERIOD_COUNT},
    values: builder.upload('observations', 'float32', inputs.observations).view,
    duplicateObservations: DUPLICATE_POLICIES[duplicatePolicy],
    mask: builder.upload('observation-mask', 'uint32', inputs.mask).view,
    output: {
      values: values.view,
      validity: validity.view,
      validCount: validCount.view,
      rowSlots: rowSlots.view,
      status: {invalidCount: builder.allocate('invalid-count', 'uint32', 1).view}
    },
    rollingMean
  });
  return {values, validity, validCount, rowSlots};
}

export function pickStationCell(
  pointer: {x: number; y: number},
  world: {width: number; height: number}
) {
  const upper = pointer.y >= world.height / 2;
  const panel = upper ? STACK_PANEL : RESULT_PANEL;
  const bounds = [0, panel[1] * world.height, world.width, panel[3] * world.height] as const;
  const cell = getRasterCell(PERIOD_COUNT, STATION_COUNT, bounds, pointer.x, pointer.y);
  const center = getRasterCellCenter(PERIOD_COUNT, STATION_COUNT, bounds, cell.column, cell.row);
  return {cell, upper, glyphs: [{shape: 'crosshair' as const, at: center}]};
}

export function formatReading(value: number | undefined) {
  return value === undefined ? '…' : Number.isFinite(value) ? value.toFixed(1) : 'missing';
}

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic readings by station (rows) and period (columns). Binned readings above, trailing means below.',
  createInputs: createStationObservations,
  build(builder, inputs, values) {
    const rowCount = inputs.observations.length;
    const rollingValues = builder.allocate('rolling-values', 'float32', SLOT_COUNT);
    const stack = addStationDemoStack(builder, inputs, values.duplicateObservations, {
      windowLength: values.windowLength,
      values: rollingValues.view,
      rows: {
        values: builder.allocate('rolling-source-values', 'float32', rowCount).view,
        validity: builder.allocate('rolling-source-validity', 'uint32', rowCount).view
      }
    });
    return {
      outputs: {values: stack.values, validCount: stack.validCount, rollingValues}
    };
  },
  rebuildOn: ['duplicateObservations', 'windowLength'],
  interaction: {
    kind: 'probe',
    hint: 'inspect a period',
    rest: [0.59, 0.73],
    resolve(pointer, {world, outputs, peek}) {
      const {cell, upper, glyphs} = pickStationCell(pointer, world);
      const reading = peek(upper ? outputs.values : outputs.rollingValues)?.[cell.index];
      const count = upper ? peek(outputs.validCount)?.[cell.index] : undefined;
      return {
        glyphs,
        readout: upper
          ? `S${cell.row} P${cell.column} · ${formatReading(reading)} · n ${count ?? '…'}`
          : `S${cell.row} P${cell.column} · mean ${formatReading(reading)}`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.values,
      columns: PERIOD_COUNT,
      rows: STATION_COUNT,
      panel: STACK_PANEL,
      range: [6, 38]
    },
    {
      layer: 'raster',
      values: outputs.rollingValues,
      columns: PERIOD_COUNT,
      rows: STATION_COUNT,
      panel: RESULT_PANEL,
      range: [6, 38]
    }
  ]
});
