// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUEnsembleFold,
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldPercentileValues,
  getGPUEnsembleFoldStateLengths
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './ensemble-fold.parameters';

const COLUMNS = 36;
const ROWS = 22;
const CONFIGURATION = {
  cellCount: COLUMNS * ROWS,
  maximumIterations: 12,
  binCount: 32,
  thresholdCount: 1
};

function createInputs({random, world}: {random: () => number; world: {width: number}}) {
  const bounds = [0, 0, world.width, 1] as const;
  const positions = new Float32Array(CONFIGURATION.cellCount * 2);
  for (let row = 0; row < ROWS; row++) {
    for (let column = 0; column < COLUMNS; column++) {
      positions.set(
        getRasterCellCenter(COLUMNS, ROWS, bounds, column, row),
        2 * (row * COLUMNS + column)
      );
    }
  }
  const scenarios = Array.from({length: CONFIGURATION.maximumIterations}, () => {
    const centerX = 0.35 + 0.24 * random();
    const centerY = 0.37 + 0.23 * random();
    const intensity = 42 + 36 * random();
    return Float32Array.from({length: CONFIGURATION.cellCount}, (_, cell) => {
      const x = ((cell % COLUMNS) + 0.5) / COLUMNS;
      const y = (Math.floor(cell / COLUMNS) + 0.5) / ROWS;
      const acrossFront = (x - centerX + 0.32 * (y - centerY)) / 0.23;
      const alongFront = (y - centerY) / 0.35;
      const mainBand = intensity * Math.exp(-(acrossFront ** 2) - alongFront ** 2);
      const secondaryBand = 14 * Math.exp(-(((x - 0.77) / 0.15) ** 2) - ((y - 0.72) / 0.23) ** 2);
      return 3 + 3 * random() + mainBand + secondaryBand;
    });
  });
  return {bounds, positions, scenarios};
}

type Inputs = ReturnType<typeof createInputs>;
type Outputs = {
  firstScenario: RunBuffer<'float32'>;
  positions: RunBuffer<'float32x2'>;
  probabilities: RunBuffer<'float32'>;
  percentile: RunBuffer<'float32'>;
};

export default defineOperationRun<Inputs, Outputs>({
  parameters,
  createInputs,
  caption:
    '12 synthetic rainfall forecasts. Shading shows percentile rain, dots show exceedance chance.',
  build(builder, inputs) {
    const {cellCount} = CONFIGURATION;
    const lengths = getGPUEnsembleFoldStateLengths(CONFIGURATION);
    const state = {
      moments: builder.allocate('moments', 'uint32', lengths.moments).view,
      histogram: builder.allocate('histogram', 'uint32', lengths.histogram).view,
      exceedanceCounts: builder.allocate('exceedance-counts', 'uint32', lengths.exceedanceCounts)
        .view,
      control: builder.allocate('control', 'uint32', lengths.control).view,
      parameters: builder.allocate('ensemble-settings', 'uint32', lengths.parameters).view
    };
    const resetParameters = builder.allocate('reset-settings', 'uint32', lengths.parameters);
    const percentileParameters = builder.allocate('percentile-queries', 'uint32', 1);
    const probabilities = builder.allocate('exceedance-probability', 'float32', cellCount);
    const percentile = builder.allocate('percentile', 'float32', cellCount);
    builder.graph.add(
      new GPUEnsembleFold({
        id: 'reset',
        phase: 'reset',
        configuration: CONFIGURATION,
        state,
        parameters: resetParameters.view
      })
    );
    const scenarioBuffers = inputs.scenarios.map((scenario, index) => {
      const values = builder.upload(`scenario-${index}`, 'float32', scenario);
      builder.graph.add(
        new GPUEnsembleFold({
          id: `fold-${index}`,
          phase: 'fold',
          configuration: CONFIGURATION,
          state,
          values: values.view
        })
      );
      return values;
    });
    builder.graph.add(
      new GPUEnsembleFold({
        id: 'finalize',
        phase: 'finalize',
        configuration: CONFIGURATION,
        state,
        percentileParameters: percentileParameters.view,
        output: {
          validCount: builder.allocate('valid-count', 'uint32', cellCount).view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          minimum: builder.allocate('minimum', 'float32', cellCount).view,
          maximum: builder.allocate('maximum', 'float32', cellCount).view,
          mean: builder.allocate('mean', 'float32', cellCount).view,
          variance: builder.allocate('variance', 'float32', cellCount).view,
          standardDeviation: builder.allocate('standard-deviation', 'float32', cellCount).view,
          exceedanceProbability: probabilities.view,
          percentiles: percentile.view,
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        firstScenario: scenarioBuffers[0],
        positions: builder.upload('cell-centers', 'float32x2', inputs.positions),
        probabilities,
        percentile
      },
      update(current) {
        resetParameters.write(
          getGPUEnsembleFoldParameterValues(CONFIGURATION, {
            histogramRange: [0, 100],
            momentUnitExponent: -8,
            thresholds: [{name: 'rainfall', value: current.threshold}]
          })
        );
        percentileParameters.write(getGPUEnsembleFoldPercentileValues([current.percentile / 100]));
      }
    };
  },
  rebuildOn: [],
  interaction: bindAxes<Inputs, Outputs>(parameters, {
    kind: 'pad',
    hint: 'threshold right, percentile up',
    x: 'threshold',
    y: 'percentile',
    decorate(values, pointer, {inputs, outputs, peek}) {
      const {column, row, index} = getRasterCell(
        COLUMNS,
        ROWS,
        inputs.bounds,
        pointer.x,
        pointer.y
      );
      const probability = peek(outputs.probabilities)?.[index];
      const percentile = peek(outputs.percentile)?.[index];
      const chance = probability === undefined ? '…' : `${Math.round(100 * probability)}%`;
      const rainfall = percentile === undefined ? '…' : `${percentile.toFixed(1)} mm`;
      return {
        glyphs: [
          {shape: 'crosshair', at: getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, column, row)}
        ],
        readout: `>${values.threshold} mm ${chance} · P${values.percentile} ${rainfall}`
      };
    }
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.firstScenario,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 90]
    },
    {
      layer: 'raster',
      values: outputs.percentile,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 90],
      ramp: 'grey',
      smoothing: true
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.probabilities,
      radius: 2.4,
      range: [0, 1],
      fade: true,
      sizeByValue: true
    }
  ]
});
