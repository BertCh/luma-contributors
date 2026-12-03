// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterStructureTensorParameterValues,
  GPURasterStructureTensor,
  GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './raster-structure-tensor.parameters';
import {getCellCenter} from './support/gestures';

const GRID = {columns: 65, rows: 41};
const CELL_COUNT = GRID.columns * GRID.rows;

export default defineOperationRun({
  parameters,
  rebuildOn: ['integrationSigma'],
  caption: 'Harris response at synthetic checkerboard junctions. Probe the local gradient axis.',
  createInputs({world}) {
    const centers = new Float32Array(2 * CELL_COUNT);
    // Repeat the headless checkerboard fixture's signed steps across both axes.
    const values = Float32Array.from({length: CELL_COUNT}, (_, cell) => {
      const column = cell % GRID.columns;
      const row = Math.floor(cell / GRID.columns);
      centers.set(getCellCenter(GRID, world, column, row), cell * 2);
      const columnSign = Math.sign(column - 16) * Math.sign(column - 32) * Math.sign(column - 48);
      const rowSign = Math.sign(row - 10) * Math.sign(row - 20) * Math.sign(row - 30);
      return columnSign * rowSign;
    });
    return {values, centers: createPointIndex(centers), probeCell: -1};
  },
  build(builder, inputs, values) {
    const grid = makeGPURasterMetadata({
      width: GRID.columns,
      height: GRID.rows,
      origin: [0, GRID.rows]
    });
    const input = builder.upload('input', 'float32', inputs.values);
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH
    );
    const tensor = builder.allocate('tensor', 'float32x3', CELL_COUNT);
    const eigenvalues = builder.allocate('eigenvalues', 'float32x2', CELL_COUNT);
    const coherence = builder.allocate('coherence', 'float32', CELL_COUNT);
    const orientation = builder.allocate('orientation', 'float32', CELL_COUNT);
    const harrisResponse = builder.allocate('harris-response', 'float32', CELL_COUNT);
    const validity = builder.allocate('validity', 'uint32', CELL_COUNT);
    builder.graph.add(
      new GPURasterStructureTensor({
        grid,
        input: {
          id: 'checkerboard',
          format: 'float32',
          storage: {kind: 'buffer', values: input.view}
        },
        integrationSigma: values.integrationSigma,
        parameters: settings.view,
        output: {
          tensor: tensor.view,
          eigenvalues: eigenvalues.view,
          coherence: coherence.view,
          orientation: orientation.view,
          harrisResponse: harrisResponse.view,
          validity: validity.view
        }
      })
    );
    return {
      outputs: {input, harrisResponse, orientation, coherence},
      update: current =>
        settings.write(getGPURasterStructureTensorParameterValues({harrisK: current.harrisK}, grid))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe gradient axis',
    rest: [35.5 / GRID.columns, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const index = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = index;
      const center = getCellCenter(
        GRID,
        world,
        index % GRID.columns,
        Math.floor(index / GRID.columns)
      );
      const orientation = peek(outputs.orientation)?.[index];
      const coherence = peek(outputs.coherence)?.[index];
      if (orientation === undefined || coherence === undefined) {
        return {glyphs: [{shape: 'crosshair', at: center}], readout: 'Reading tensor…'};
      }
      if (!Number.isFinite(orientation) || !Number.isFinite(coherence)) {
        return {glyphs: [{shape: 'crosshair', at: center}], readout: 'Invalid tensor'};
      }
      if (coherence < 0.01) {
        return {
          glyphs: [{shape: 'dot', at: center}],
          readout: `Coherence ${coherence.toFixed(2)} · no clear axis`
        };
      }
      // Scale each world-axis component by the displayed cell size.
      const halfWidth = (2 * Math.cos(orientation) * world.width) / GRID.columns;
      const halfHeight = (2 * Math.sin(orientation) * world.height) / GRID.rows;
      return {
        glyphs: [
          {
            shape: 'line',
            from: [center[0] - halfWidth, center[1] - halfHeight],
            to: [center[0] + halfWidth, center[1] + halfHeight]
          }
        ],
        readout: `Axis ${Math.round((orientation * 180) / Math.PI)}° · coherence ${coherence.toFixed(2)}`
      };
    }
  },
  draw: ({outputs}) => [
    {...GRID, layer: 'raster', context: true, values: outputs.input, range: [-1, 1], ramp: 'grey'},
    {
      ...GRID,
      layer: 'raster',
      values: outputs.harrisResponse,
      range: [-100, 100],
      ramp: 'diverging',
      alpha: 0.88
    }
  ]
});
