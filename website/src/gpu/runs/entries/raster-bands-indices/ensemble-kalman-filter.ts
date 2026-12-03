// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getGPUEnsembleKalmanFilterParameterValues,
  GPUEnsembleKalmanFilter
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './ensemble-kalman-filter.parameters';

const WIDTH = 24;
const HEIGHT = 16;
const CELL_COUNT = WIDTH * HEIGHT;
const MEMBER_COUNT = 4;
const REST_COLUMN = 11;
const REST_ROW = 6;
const MOVING_MEASUREMENT = 2.4;
const GRID = {columns: WIDTH, rows: HEIGHT};

export default defineOperationRun({
  parameters,
  caption: 'LETKF mean change from three point measurements on a synthetic forecast.',
  createInputs({world}) {
    const bounds = [0, 0, world.width, world.height] as const;
    const background = new Float32Array(CELL_COUNT * MEMBER_COUNT);
    const forecastMean = new Float32Array(CELL_COUNT);
    const centers = new Float32Array(CELL_COUNT * 2);
    // Extend the GPU fixture's correlated forecast members and sparse, unequal-error observations.
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = cell % WIDTH;
      const row = Math.floor(cell / WIDTH);
      centers.set(getRasterCellCenter(WIDTH, HEIGHT, bounds, column, row), cell * 2);
      const horizontalMode = Math.cos((column - 6) / 11);
      const verticalMode = Math.sin((row + column) / 11);
      const mean = 0.45 * Math.sin(column / 4) * Math.cos(row / 5);
      forecastMean[cell] = mean;
      background.set(
        [mean - horizontalMode, mean + horizontalMode, mean - verticalMode, mean + verticalMode],
        cell * MEMBER_COUNT
      );
    }
    return {
      background,
      forecastMean,
      centers,
      cellIndex: createPointIndex(centers),
      cellRows: Uint32Array.of(REST_ROW * WIDTH + REST_COLUMN, 4 * WIDTH + 4, 11 * WIDTH + 18),
      measurements: Float32Array.of(MOVING_MEASUREMENT, 0.65, -2.2, 0.8, -1.7, 1.1)
    };
  },
  build(builder, inputs) {
    const background = builder.upload('background', 'float32', inputs.background);
    const forecastMean = builder.upload('forecast-mean', 'float32', inputs.forecastMean);
    const cellRows = builder.upload('observation-cells', 'uint32', inputs.cellRows);
    const measurements = builder.upload('measurements', 'float32x2', inputs.measurements);
    const controls = builder.allocate('parameters', 'float32', 2);
    const analysis = builder.allocate('analysis', 'float32', CELL_COUNT * MEMBER_COUNT);
    const validity = builder.allocate('validity', 'uint32', CELL_COUNT);
    const meanChange = builder.allocate('mean-change', 'float32', CELL_COUNT);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUEnsembleKalmanFilter({
        method: 'letkf',
        width: WIDTH,
        height: HEIGHT,
        memberCount: MEMBER_COUNT,
        background: background.view,
        observations: {cellRows: cellRows.view, values: measurements.view},
        parameters: controls.view,
        output: {
          values: analysis.view,
          validity: validity.view,
          status: {
            approximation: status('approximation'),
            complete: status('complete'),
            converged: status('converged'),
            invalidCount: status('invalid-count'),
            iterationCount: status('iteration-count'),
            iterationLimitReached: status('iteration-limit-reached'),
            unresolvedCount: status('unresolved-count')
          }
        }
      })
    );
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'ensemble-mean-change',
          operation: 'EnsembleKalmanFilterDisplay',
          invocationCount: CELL_COUNT,
          bindings: [
            {name: 'analysis', view: analysis.view, type: 'f32', access: 'read'},
            {name: 'forecast', view: forecastMean.view, type: 'f32', access: 'read'},
            {name: 'change', view: meanChange.view, type: 'f32', access: 'read_write'}
          ],
          body: `
var total = 0.0;
for (var member = 0u; member < ${MEMBER_COUNT}u; member += 1u) {
  total += analysis[analysisOffset + index * ${MEMBER_COUNT}u + member];
}
change[changeOffset + index] = total / ${MEMBER_COUNT}.0 - forecast[forecastOffset + index];
`
        })
      ]
    });
    return {
      outputs: {forecastMean, meanChange},
      update: ({inflation, localizationRadius}) => {
        controls.write(getGPUEnsembleKalmanFilterParameterValues({inflation, localizationRadius}));
        cellRows.write(inputs.cellRows);
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the sensor',
    rest: [(REST_COLUMN + 0.5) / WIDTH, (REST_ROW + 0.5) / HEIGHT],
    resolve(pointer, {inputs}) {
      const previous = inputs.cellRows[0];
      const cell = chooseSticky(inputs.cellIndex, pointer.x, pointer.y, previous);
      inputs.cellRows[0] = cell;
      return {
        rerun: cell !== previous,
        glyphs: Array.from(inputs.cellRows, (row, index) => ({
          shape: index === 0 ? 'crosshair' : 'dot',
          at: [inputs.centers[row * 2], inputs.centers[row * 2 + 1]]
        })),
        readout: `Sensor +${MOVING_MEASUREMENT} at ${cell % WIDTH}, ${Math.floor(cell / WIDTH)}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'raster', ...GRID, values: outputs.forecastMean, context: true, range: [-0.5, 0.5]},
    {
      layer: 'raster',
      ...GRID,
      values: outputs.meanChange,
      ramp: 'diverging',
      range: [-1.4, 1.4],
      alpha: 0.88
    }
  ]
});
