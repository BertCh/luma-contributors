// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUParticleFootprintParameterValues,
  GPUParticleFootprint,
  GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './particle-footprint.parameters';

const COLUMNS = 72;
const ROWS = 48;
const CELL_COUNT = COLUMNS * ROWS;
const GRID = {
  width: COLUMNS,
  height: ROWS,
  affine: [1, 0, 0, 0, -1, ROWS],
  pixelInterpretation: 'area'
} as const;
const SLICE_SPACING = 24;
const MAXIMUM_STEPS = 40;
const RECEPTOR_RADIUS = 2;
const RECEPTOR_WIDTH = 2 * RECEPTOR_RADIUS + 1;
const REST = [52.5 / COLUMNS, 28.5 / ROWS] as const;

export default defineOperationRun({
  parameters,
  caption: 'Color shows backward dwell per release in a synthetic rotating current.',
  createInputs({world}) {
    const bounds = [0, 0, world.width, world.height] as const;
    const centers = new Float32Array(2 * CELL_COUNT).fill(NaN);
    const speed = new Float32Array(CELL_COUNT);
    // Combine the rotation and time-slice fixtures on a north-up raster.
    const slices = [0.035, 0.13].map(angularSpeed => ({
      angularSpeed,
      horizontal: new Float32Array(CELL_COUNT),
      vertical: new Float32Array(CELL_COUNT)
    }));
    for (let row = 0; row < ROWS; row++) {
      for (let column = 0; column < COLUMNS; column++) {
        const cell = row * COLUMNS + column;
        const east = column + 0.5 - COLUMNS / 2;
        const north = ROWS / 2 - row - 0.5;
        for (const {angularSpeed, horizontal, vertical} of slices) {
          horizontal[cell] = -angularSpeed * north;
          vertical[cell] = angularSpeed * east;
        }
        speed[cell] = slices[1].angularSpeed * Math.hypot(east, north);
        if (
          column >= RECEPTOR_RADIUS &&
          column < COLUMNS - RECEPTOR_RADIUS &&
          row >= RECEPTOR_RADIUS &&
          row < ROWS - RECEPTOR_RADIUS
        ) {
          centers.set(getRasterCellCenter(COLUMNS, ROWS, bounds, column, row), 2 * cell);
        }
      }
    }
    const receptorIndex = createPointIndex(centers);
    return {
      bounds,
      receptorIndex,
      slices,
      speed,
      receptor: receptorIndex.nearest(REST[0] * world.width, (1 - REST[1]) * world.height)
    };
  },
  build(builder, inputs) {
    const speed = builder.upload('late-slice-speed', 'float32', inputs.speed);
    const receptorCells = builder.allocate('receptor-cells', 'uint32', RECEPTOR_WIDTH ** 2);
    const receptorValues = new Uint32Array(receptorCells.length);
    const timing = builder.allocate(
      'footprint-timing',
      'float32',
      GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH
    );
    const sensitivity = builder.allocate('sensitivity', 'float32', CELL_COUNT);
    const band = (id: string, values: Float32Array) => ({
      id,
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: builder.upload(id, 'float32', values).view}
    });
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUParticleFootprint({
        grid: GRID,
        temporalContext: {
          epoch: 0n,
          unit: 'second',
          encoding: 'float32-relative',
          axis: {kind: 'regular', step: SLICE_SPACING}
        },
        velocitySlices: inputs.slices.map(({horizontal, vertical}, index) => ({
          horizontal: band(`horizontal-${index}`, horizontal),
          vertical: band(`vertical-${index}`, vertical)
        })),
        release: {kind: 'cells', receptorCells: receptorCells.view},
        maximumSteps: MAXIMUM_STEPS,
        parameters: timing.view,
        output: {
          dwellTime: builder.allocate('dwell-time', 'float32', CELL_COUNT).view,
          visitDensity: builder.allocate('visit-density', 'float32', CELL_COUNT).view,
          sensitivity: sensitivity.view,
          status: {
            particleCount: scalar('particle-count'),
            escapedCount: scalar('escaped-count'),
            invalidCount: scalar('invalid-count'),
            stepCount: scalar('step-count'),
            unresolvedCount: scalar('unresolved-count'),
            complete: scalar('complete'),
            approximation: scalar('approximation')
          }
        }
      })
    );
    return {
      outputs: {sensitivity, speed},
      update({timeStep, releaseTime}) {
        timing.write(
          getGPUParticleFootprintParameterValues({
            timeStep,
            releaseTime,
            affine: GRID.affine,
            sliceSpacing: SLICE_SPACING
          })
        );
        let particle = 0;
        for (let row = -RECEPTOR_RADIUS; row <= RECEPTOR_RADIUS; row++) {
          for (let column = -RECEPTOR_RADIUS; column <= RECEPTOR_RADIUS; column++) {
            receptorValues[particle++] = inputs.receptor + row * COLUMNS + column;
          }
        }
        receptorCells.write(receptorValues);
      }
    };
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.speed,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'grey',
      range: [0, 6],
      alpha: 0.25
    },
    {
      layer: 'raster',
      values: outputs.sensitivity,
      columns: COLUMNS,
      rows: ROWS,
      // Keep a fixed seconds-per-release scale across changes to the integration.
      range: [0, 0.18],
      fade: true
    }
  ],
  interaction: {
    kind: 'place',
    hint: 'move the receptor',
    rest: REST,
    resolve(pointer, {inputs, values}) {
      const receptor = chooseSticky(inputs.receptorIndex, pointer.x, pointer.y, inputs.receptor);
      const rerun = receptor !== inputs.receptor;
      inputs.receptor = receptor;
      const column = receptor % COLUMNS;
      const row = Math.floor(receptor / COLUMNS);
      const [centerX, centerY] = getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, column, row);
      const halfWidth = (RECEPTOR_WIDTH / (2 * COLUMNS)) * inputs.bounds[2];
      const halfHeight = (RECEPTOR_WIDTH / (2 * ROWS)) * inputs.bounds[3];
      return {
        rerun,
        glyphs: [
          {
            shape: 'box',
            minimum: [centerX - halfWidth, centerY - halfHeight],
            maximum: [centerX + halfWidth, centerY + halfHeight]
          }
        ],
        readout: `Receptor ${column}, ${row} · up to ${(MAXIMUM_STEPS * values.timeStep).toFixed(0)} s back`
      };
    }
  }
});
