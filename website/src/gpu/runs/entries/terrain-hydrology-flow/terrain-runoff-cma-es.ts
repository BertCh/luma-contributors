// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUEnsembleCMAESBatch} from '@luma-contributors/analysis/analysis-core';
import {
  createGPUTerrainRunoffCMAESModel,
  getGPUTerrainRunoffForcingParameterValues
} from '@luma-contributors/analysis/gpu-terrain';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes, formatNumber} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './terrain-runoff-cma-es.parameters';
import {buildRunoffBasin} from './terrain-runoff-multilevel-monte-carlo';

const PLOT = [0.15, 0.26, 0.91, 0.85] as const;
const MULTIPLIER_RANGE = [0.6, 1.8] as const;
const SCORE_RANGE = [0, 0.65] as const;

export default defineOperationRun({
  parameters,
  caption: 'Seven rainfall multipliers scored against two observed basin volumes.',
  createInputs: () => ({
    multipliers: Float32Array.of(0.6, 0.8, 1, 1.2, 1.4, 1.6, 1.8),
    observedVolume: Float32Array.of(0.25, 0.375)
  }),
  build(builder, inputs) {
    const multipliers = builder.upload('multipliers', 'float32', inputs.multipliers);
    const seed = builder.upload('batch-seed', 'uint32', Uint32Array.of(0));
    const scores = builder.allocate('scores', 'float32', inputs.multipliers.length);
    const level = buildRunoffBasin(builder, 'calibration', false, [1, 2]);
    const forcing = builder.allocate('forcing', 'float32', 2);
    const observedVolume = builder.upload('observed-volume', 'float32', inputs.observedVolume);
    builder.graph.add(
      new GPUEnsembleCMAESBatch({
        populationSize: inputs.multipliers.length,
        parameterCount: 1,
        maximumModelCommandNodes: 1536,
        parameters: multipliers.view,
        seed: seed.view,
        scores: scores.view,
        addModelNodes: createGPUTerrainRunoffCMAESModel(
          () => ({level, forcing: forcing.view, observedVolume: observedVolume.view}),
          789
        )
      })
    );
    return {
      outputs: {multipliers, scores},
      update: ({rainfallRate, rainfallRateRange}) =>
        forcing.write(getGPUTerrainRunoffForcingParameterValues({rainfallRate, rainfallRateRange}))
    };
  },
  interaction: bindAxes<{multipliers: Float32Array}, {scores: RunBuffer<'float32'>}>(parameters, {
    kind: 'pad',
    hint: 'vary calibration rainfall',
    x: 'rainfallRate',
    y: 'rainfallRateRange',
    decorate(_values, pointer, {inputs, outputs, peek}) {
      const scores = peek(outputs.scores);
      let bestIndex = -1;
      let bestScore = Infinity;
      scores?.forEach((score, index) => {
        if (Number.isFinite(score) && score < bestScore) {
          bestIndex = index;
          bestScore = score;
        }
      });
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          bestIndex < 0
            ? 'Reading candidate scores…'
            : `Best ${formatNumber(inputs.multipliers[bestIndex], 1)}× · ${formatNumber(bestScore, 3)} m⁶`
      };
    }
  }),
  draw: ({outputs, world, theme}) => {
    const {grid, ...axes} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {range: MULTIPLIER_RANGE, ticks: [0.6, 1, 1.4, 1.8], title: 'Rainfall multiplier'},
      y: {range: SCORE_RANGE, ticks: [0, 0.2, 0.4, 0.6], title: 'Mean squared error (m⁶)'}
    });
    return [
      {layer: 'text', context: true, ...grid},
      {
        layer: 'chart',
        kind: 'scatter',
        xValues: outputs.multipliers,
        xRange: MULTIPLIER_RANGE,
        values: outputs.scores,
        rectangle: PLOT,
        range: SCORE_RANGE,
        radius: 10,
        color: [...theme.categories[0], 1]
      },
      {layer: 'text', context: true, ...axes}
    ];
  }
});
