// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainRadioCoverageParameterValues,
  GPU_TERRAIN_RADIO_PARAMETER_LENGTH,
  GPUTerrainRadioCoverage
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './terrain-radio-coverage.parameters';

const TRANSMITTER_REST = [0.15, 0.52] as const;
const TRANSMITTER_HEIGHT = 10;
const TRANSMITTER_SIGNAL = Float32Array.of(50, 1e9);

export default defineOperationRun({
  parameters,
  rebuildOn: ['diffractionMethod'],
  buildCache: 2,
  createInputs({world, aspect}) {
    const rows = 34;
    const columns = Math.max(18, Math.min(80, Math.round(rows * aspect)));
    const cellSize = 100;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize,
      origin: [0, rows * cellSize]
    });
    const bounds = [0, 0, world.width, world.height] as const;
    const elevation = Float32Array.from({length: columns * rows}, (_, index) => {
      // Extend the test's three knife edges into ridges with curved profiles.
      const row = Math.floor(index / columns) / (rows - 1);
      const column = (index % columns) / (columns - 1);
      const bend = 0.035 * Math.sin(2 * Math.PI * row);
      const leading = (column - 0.31 - bend) / 0.031;
      const main = (column - 0.51 + bend) / 0.038;
      const trailing = (column - 0.73 - bend) / 0.032;
      return (
        35 * Math.exp(-(leading ** 2)) +
        50 * Math.exp(-(main ** 2)) +
        30 * Math.exp(-(trailing ** 2))
      );
    });
    const transmitter = getRasterCell(
      columns,
      rows,
      bounds,
      TRANSMITTER_REST[0] * world.width,
      (1 - TRANSMITTER_REST[1]) * world.height
    );
    return {grid, bounds, elevation, transmitter};
  },
  build(builder, inputs, values) {
    const {grid} = inputs;
    const cellCount = grid.width * grid.height;
    const elevation = builder.upload('elevation', 'float32', inputs.elevation);
    const transmitterPositions = builder.allocate('transmitter-positions', 'float32x3', 1);
    const transmitterSignals = builder.upload(
      'transmitter-signals',
      'float32x2',
      TRANSMITTER_SIGNAL
    );
    const settings = builder.allocate('parameters', 'float32', GPU_TERRAIN_RADIO_PARAMETER_LENGTH);
    const receivedPower = builder.allocate('received-power', 'float32', cellCount);
    builder.graph.add(
      new GPUTerrainRadioCoverage({
        grid,
        elevation: makeGPURasterBand(elevation.view, grid),
        transmitterPositions: transmitterPositions.view,
        transmitterSignals: transmitterSignals.view,
        parameters: settings.view,
        diffractionMethod: values.diffractionMethod === 0 ? 'deygout' : 'single-knife-edge',
        output: {
          receivedPower: receivedPower.view,
          bestServerIndex: builder.allocate('best-server', 'uint32', cellCount).view,
          lineOfSight: builder.allocate('line-of-sight', 'uint32', cellCount).view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {elevation, receivedPower},
      update({receiverHeight}) {
        const {column, row} = inputs.transmitter;
        transmitterPositions.write(Float32Array.of(column, row, TRANSMITTER_HEIGHT));
        settings.write(getGPUTerrainRadioCoverageParameterValues({receiverHeight}, grid));
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the transmitter',
    rest: TRANSMITTER_REST,
    resolve(pointer, {inputs, values}) {
      const {width, height} = inputs.grid;
      const transmitter = getRasterCell(width, height, inputs.bounds, pointer.x, pointer.y);
      const changed = transmitter.index !== inputs.transmitter.index;
      inputs.transmitter = transmitter;
      return {
        rerun: changed,
        glyphs: [
          {
            shape: 'crosshair',
            at: getRasterCellCenter(
              width,
              height,
              inputs.bounds,
              transmitter.column,
              transmitter.row
            )
          }
        ],
        readout: `Transmitter [${transmitter.column}, ${transmitter.row}] · receiverHeight ${values.receiverHeight} m`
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
      range: [0, 50],
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.receivedPower,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      ramp: 'sequential',
      range: [-120, -55],
      alpha: 0.82,
      smoothing: true
    }
  ]
});
