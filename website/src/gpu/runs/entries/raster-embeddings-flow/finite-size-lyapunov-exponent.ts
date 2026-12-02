// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUFiniteSizeLyapunovExponentParameterValues,
  GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH,
  GPU_FINITE_SIZE_LYAPUNOV_STATUS,
  GPUFiniteSizeLyapunovExponent
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './finite-size-lyapunov-exponent.parameters';

const FIELD_COLUMNS = 96;
const FIELD_ROWS = 48;
const SEED_COLUMNS = 64;
const SEED_ROWS = 32;
const SEED_COUNT = SEED_COLUMNS * SEED_ROWS;
const FIELD_BOUNDS = [0, 0, 2, 1] as const;
const FIELD_PLACEMENT = {origin: [0, 1], cellSize: [1 / 48, -1 / 48]} as const;
const STATUS_LABELS: Readonly<Partial<Record<number, string>>> = {
  [GPU_FINITE_SIZE_LYAPUNOV_STATUS.timeLimitReached]: 'time budget reached',
  [GPU_FINITE_SIZE_LYAPUNOV_STATUS.leftDomain]: 'left velocity field',
  [GPU_FINITE_SIZE_LYAPUNOV_STATUS.invalidParameters]: 'invalid parameters',
  [GPU_FINITE_SIZE_LYAPUNOV_STATUS.numericalFailure]: 'unresolved crossing'
};

export default defineOperationRun({
  parameters,
  caption: 'The steady double gyre shows where particles reach the target separation fastest.',
  createInputs() {
    // The headless double-gyre fixture uses this same north-up sampling and steady velocity.
    const velocities = new Float32Array(2 * FIELD_COLUMNS * FIELD_ROWS);
    const amplitude = 0.1 * Math.PI;
    for (let cell = 0; cell < FIELD_COLUMNS * FIELD_ROWS; cell++) {
      const [x, y] = getRasterCellCenter(
        FIELD_COLUMNS,
        FIELD_ROWS,
        FIELD_BOUNDS,
        cell % FIELD_COLUMNS,
        Math.floor(cell / FIELD_COLUMNS)
      );
      velocities[2 * cell] = -amplitude * Math.sin(Math.PI * x) * Math.cos(Math.PI * y);
      velocities[2 * cell + 1] = amplitude * Math.cos(Math.PI * x) * Math.sin(Math.PI * y);
    }
    const seeds = new Float32Array(2 * SEED_COUNT);
    for (let cell = 0; cell < SEED_COUNT; cell++) {
      seeds.set(
        getRasterCellCenter(
          SEED_COLUMNS,
          SEED_ROWS,
          FIELD_BOUNDS,
          cell % SEED_COLUMNS,
          Math.floor(cell / SEED_COLUMNS)
        ),
        2 * cell
      );
    }
    return {velocities, seeds};
  },
  build(builder, {velocities, seeds}) {
    const settings = builder.own(
      new GPUParameterBuffer(builder.device, {
        id: 'fsle-settings',
        format: 'float32',
        length: GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH
      })
    );
    const exponent = builder.allocate('fsle', 'float32', SEED_COUNT);
    const status = builder.allocate('fsle-status', 'uint32', SEED_COUNT);
    builder.graph.add(
      new GPUFiniteSizeLyapunovExponent({
        seeds: builder.upload('seeds', 'float32x2', seeds).view,
        velocitiesStart: builder.upload('double-gyre-velocity', 'float32x2', velocities).view,
        fieldWidth: FIELD_COLUMNS,
        fieldHeight: FIELD_ROWS,
        maximumSteps: 96,
        temporalContext: {
          unit: 'second',
          epoch: 0n,
          encoding: 'float32-relative',
          axis: {kind: 'irregular'}
        },
        parameters: settings.importToGraph(builder.graph),
        output: {fsle: exponent.view, status: status.view}
      })
    );
    return {
      outputs: {exponent, status},
      update: ({timeBudget, separationRatio}) =>
        settings.write(
          getGPUFiniteSizeLyapunovExponentParameterValues({
            fieldPlacement: FIELD_PLACEMENT,
            initialSeparation: 0.015625,
            timeBudget,
            separationRatio
          })
        )
    };
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.exponent,
      columns: SEED_COLUMNS,
      rows: SEED_ROWS,
      ramp: 'sequential',
      range: [0, 1]
    }
  ],
  interaction: bindAxes<unknown, {exponent: RunBuffer<'float32'>; status: RunBuffer<'uint32'>}>(
    parameters,
    {
      kind: 'pad',
      hint: 'set time and separation',
      x: 'timeBudget',
      y: 'separationRatio',
      decorate(_values, pointer, {world, outputs, peek}) {
        const bounds = [0, 0, world.width, world.height] as const;
        const {column, row, index} = getRasterCell(
          SEED_COLUMNS,
          SEED_ROWS,
          bounds,
          pointer.x,
          pointer.y
        );
        const at = getRasterCellCenter(SEED_COLUMNS, SEED_ROWS, bounds, column, row);
        const exponent = peek(outputs.exponent)?.[index];
        const status = peek(outputs.status)?.[index];
        return {
          glyphs: [{shape: 'crosshair', at}],
          readout:
            exponent !== undefined && Number.isFinite(exponent)
              ? `FSLE ${exponent.toFixed(2)} s⁻¹`
              : status === undefined
                ? undefined
                : STATUS_LABELS[status]
        };
      }
    }
  )
});
