// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainNoisePropagationParameterValues,
  GPU_TERRAIN_NOISE_PARAMETER_LENGTH,
  GPUTerrainNoisePropagation
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './terrain-noise-propagation.parameters';

const SOURCE_REST = [0.28, 0.56] as const;
const SOURCE_HEIGHT = 2;
const SOUND_POWER = Float32Array.of(87, 91, 97, 101, 103, 98, 91, 86);
const ATMOSPHERIC_ABSORPTION = Float32Array.of(0.1, 0.3, 0.8, 2.1, 4.8, 13, 25, 33);

export default defineOperationRun({
  parameters,
  createInputs({world, aspect}) {
    const rows = 42;
    const columns = Math.max(16, Math.min(120, Math.round(rows * aspect)));
    const cellSize = 10;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize,
      origin: [0, rows * cellSize]
    });
    const bounds = [0, 0, world.width, world.height] as const;
    const elevation = Float32Array.from({length: columns * rows}, (_, index) => {
      // Widen the screening fixture's wall into a low pass on a curved ridge.
      const row = Math.floor(index / columns) / (rows - 1);
      const column = (index % columns) / (columns - 1);
      const ridge = (column - (0.55 + 0.05 * Math.sin(row * Math.PI * 2))) / 0.043;
      const pass = (row - 0.29) / 0.14;
      return (18 - 14 * Math.exp(-(pass ** 2))) * Math.exp(-(ridge ** 2));
    });
    const source = getRasterCell(
      columns,
      rows,
      bounds,
      SOURCE_REST[0] * world.width,
      (1 - SOURCE_REST[1]) * world.height
    );
    return {grid, bounds, elevation, source};
  },
  build(builder, inputs) {
    const {grid} = inputs;
    const cellCount = grid.width * grid.height;
    const elevation = builder.upload('elevation', 'float32', inputs.elevation);
    const sourcePositions = builder.allocate('source-positions', 'float32x3', 1);
    const sourceSoundPowerLevels = builder.upload('sound-power', 'float32', SOUND_POWER);
    const settings = builder.allocate('parameters', 'float32', GPU_TERRAIN_NOISE_PARAMETER_LENGTH);
    const levels = builder.allocate('receiver-levels', 'float32', cellCount);
    const validity = builder.allocate('receiver-validity', 'uint32', cellCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    const approximation = builder.allocate('approximation', 'uint32', 1);
    builder.graph.add(
      new GPUTerrainNoisePropagation({
        grid,
        elevation: makeGPURasterBand(elevation.view, grid),
        sourcePositions: sourcePositions.view,
        sourceSoundPowerLevels: sourceSoundPowerLevels.view,
        parameters: settings.view,
        output: {
          soundPressureLevel: levels.view,
          validity: validity.view,
          status: {complete: complete.view, approximation: approximation.view}
        }
      })
    );
    return {
      outputs: {elevation, levels},
      update({groundFactor, receiverHeight}) {
        sourcePositions.write(
          Float32Array.of(inputs.source.column, inputs.source.row, SOURCE_HEIGHT)
        );
        settings.write(
          getGPUTerrainNoisePropagationParameterValues(
            {groundFactor, receiverHeight, atmosphericAbsorption: ATMOSPHERIC_ABSORPTION},
            grid
          )
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the source',
    rest: SOURCE_REST,
    resolve(pointer, {inputs, values}) {
      const {width, height} = inputs.grid;
      const source = getRasterCell(width, height, inputs.bounds, pointer.x, pointer.y);
      const changed = source.index !== inputs.source.index;
      inputs.source = source;
      return {
        rerun: changed,
        glyphs: [
          {
            shape: 'crosshair',
            at: getRasterCellCenter(width, height, inputs.bounds, source.column, source.row)
          }
        ],
        readout: `Source [${source.column}, ${source.row}] · receiver ${values.receiverHeight} m`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.elevation,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      ramp: 'grey',
      range: [0, 18],
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.levels,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      range: [26, 86],
      ramp: 'sequential',
      alpha: 0.82,
      smoothing: true
    }
  ]
});
