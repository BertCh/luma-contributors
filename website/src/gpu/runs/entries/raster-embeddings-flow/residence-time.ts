// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUResidenceTimeParameterValues,
  GPUResidenceTime,
  GPU_RESIDENCE_TIME_PARAMETER_LENGTH
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './residence-time.parameters';

const COLUMNS = 72;
const ROWS = 42;
const CELL_COUNT = COLUMNS * ROWS;
const MAXIMUM_HORIZON = 7;

export default defineOperationRun({
  parameters,
  caption:
    'Color shows total time inside the mask. Move across it to compare exposure and first exit.',
  createInputs() {
    // As in the reversing-flow fixture, opposite slices send particles out and back.
    const mask = new Uint32Array(CELL_COUNT);
    const velocitiesStart = new Float32Array(2 * CELL_COUNT);
    const velocitiesEnd = new Float32Array(2 * CELL_COUNT);
    for (let row = 0; row < ROWS; row++) {
      const latitude = (row + 0.5) / ROWS;
      const speed = 16 + 6 * Math.sin(Math.PI * latitude);
      const channel = 0.58 + 0.035 * Math.cos(2 * Math.PI * latitude);
      for (let column = 0; column < COLUMNS; column++) {
        const longitude = (column + 0.5) / COLUMNS;
        const cell = row * COLUMNS + column;
        const inside = ((longitude - 0.46) / 0.31) ** 2 + ((latitude - 0.5) / 0.39) ** 2 < 1;
        const inChannel = latitude > 0.24 && Math.abs(longitude - channel) < 0.035;
        mask[cell] = Number(inside && !inChannel);
        velocitiesStart[2 * cell] = speed;
        velocitiesEnd[2 * cell] = -speed;
      }
    }
    return {mask, velocitiesStart, velocitiesEnd};
  },
  build(builder, inputs) {
    const mask = builder.upload('roi-mask', 'uint32', inputs.mask);
    const velocitiesStart = builder.upload('velocity-start', 'float32x2', inputs.velocitiesStart);
    const velocitiesEnd = builder.upload('velocity-end', 'float32x2', inputs.velocitiesEnd);
    const timing = builder.own(
      new GPUParameterBuffer(builder.device, {
        id: 'residence-timing',
        format: 'float32',
        length: GPU_RESIDENCE_TIME_PARAMETER_LENGTH
      })
    );
    const residence = builder.allocate('first-exit', 'float32', CELL_COUNT);
    const exposure = builder.allocate('exposure', 'float32', CELL_COUNT);
    const censored = builder.allocate('censored', 'uint32', CELL_COUNT);
    builder.graph.add(
      new GPUResidenceTime({
        grid: {
          width: COLUMNS,
          height: ROWS,
          affine: [1, 0, 0, 0, -1, ROWS],
          pixelInterpretation: 'area'
        },
        temporalContext: {
          epoch: 0n,
          unit: 'second',
          encoding: 'float32-relative',
          axis: {kind: 'irregular'}
        },
        mask: {id: 'roi', format: 'uint32', storage: {kind: 'buffer', values: mask.view}},
        velocitiesStart: {values: velocitiesStart.view},
        velocitiesEnd: {values: velocitiesEnd.view},
        maximumIterations: 32,
        parameters: timing.importToGraph(builder.graph),
        output: {
          residenceTime: residence.view,
          exposureTime: exposure.view,
          validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
          censored: censored.view,
          status: {
            iterationCount: builder.allocate('iterations', 'uint32', CELL_COUNT).view,
            iterationLimitReached: builder.allocate('iteration-limit', 'uint32', CELL_COUNT).view
          },
          traversalLimitReached: builder.allocate('traversal-limit', 'uint32', CELL_COUNT).view
        }
      })
    );
    return {
      outputs: {mask, residence, exposure, censored},
      update: ({timeHorizon, startTime}) =>
        timing.write(
          getGPUResidenceTimeParameterValues({
            timeStep: 0.25,
            timeHorizon,
            startTime,
            sliceTimes: [0, 4]
          })
        )
    };
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.mask,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1],
      ramp: 'grey'
    },
    {
      layer: 'raster',
      values: outputs.exposure,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, MAXIMUM_HORIZON]
    }
  ],
  interaction: bindAxes<
    {mask: Uint32Array},
    {residence: RunBuffer<'float32'>; exposure: RunBuffer<'float32'>; censored: RunBuffer<'uint32'>}
  >(parameters, {
    kind: 'time',
    hint: 'scrub observation time',
    x: 'timeHorizon',
    decorate(_values, pointer, {inputs, outputs, world, peek}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const cell = getRasterCell(COLUMNS, ROWS, bounds, pointer.x, pointer.y);
      const at = getRasterCellCenter(COLUMNS, ROWS, bounds, cell.column, cell.row);
      const glyphs = [{shape: 'crosshair' as const, at}];
      if (inputs.mask[cell.index] === 0) return {glyphs, readout: 'Outside the release mask'};
      const residence = peek(outputs.residence)?.[cell.index];
      const exposure = peek(outputs.exposure)?.[cell.index];
      const censored = peek(outputs.censored)?.[cell.index];
      if (residence === undefined || exposure === undefined || censored === undefined)
        return {glyphs};
      if (!Number.isFinite(residence) || !Number.isFinite(exposure)) {
        return {glyphs, readout: 'No usable duration'};
      }
      return {
        glyphs,
        readout: `Exit ${censored ? '≥' : ''}${residence.toFixed(2)} s · In ${exposure.toFixed(2)} s`
      };
    }
  })
});
