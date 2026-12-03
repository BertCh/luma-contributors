// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSegregationChangeValueCount,
  GPUSegregationChange
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getGPUSegregationLayout,
  getGPUSegregationParameterValues,
  GPU_SEGREGATION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text/index';
import {addFloatCopy} from './_lib/convert';
import {parameters} from './segregation-change.parameters';

const GROUP_COUNT = 2;
const UNIT_COUNT = 3;
const REPLICATES = 8;
const DISSIMILARITY = getGPUSegregationLayout(GROUP_COUNT).dissimilarity;
const MODELS = ['paired-support-label-exchange', 'pooled-row-permutation'] as const;
const COMPONENT_PLOT = [0.1, 0.25, 0.46, 0.85] as const;
const DRAW_PLOT = [0.61, 0.25, 0.97, 0.85] as const;
const COMPONENT_RANGE = [0, 0.6] as const;
const DRAW_RANGE = [-0.6, 0.6] as const;

type SegregationChangeRunOutputs = {
  components: RunBuffer;
  draws: RunBuffer;
  drawNumbers: RunBuffer<'float32'>;
  pValue: RunBuffer<'float32'>;
};

export default defineOperationRun({
  parameters,
  caption:
    'Three synthetic units. Compare the Shapley contributions to dissimilarity change with eight null draws.',
  // The headless spec's binary fixture, with one cyclic neighbor per unit for live smoothing.
  createInputs: () =>
    [
      Float32Array.of(5, 5, 5, 5, 5, 5),
      Float32Array.of(7, 3, 4, 6, 4, 6),
      Float32Array.of(6, 4, 4, 6, 5, 5),
      Float32Array.of(9, 1, 2, 8, 4, 6)
    ] as const,
  build(builder, [baseline, compositionOnly, spatialOnly, finalPopulation], values) {
    const valueCount = getGPUSegregationChangeValueCount('global', UNIT_COUNT, GROUP_COUNT);
    const settings = builder.allocate('settings', 'float32', GPU_SEGREGATION_PARAMETER_LENGTH);
    const decomposition = builder.allocate('decomposition', 'float32x4', valueCount);
    const distribution = builder.allocate('distribution', 'float32', REPLICATES * valueCount);
    const pValue = builder.allocate('p-value', 'float32', valueCount);
    builder.graph.add(
      new GPUSegregationChange({
        populations: [
          builder.upload('baseline', 'float32', baseline).view,
          builder.upload('composition-only', 'float32', compositionOnly).view,
          builder.upload('spatial-only', 'float32', spatialOnly).view,
          builder.upload('final-population', 'float32', finalPopulation).view
        ],
        groupCount: GROUP_COUNT,
        supportId: 'three-synthetic-units',
        counterfactualMethod: 'illustrative-supplied-tables',
        spatialForm: 'smoothed-population',
        scales: [
          {
            offsets: builder.upload('offsets', 'uint32', Uint32Array.of(0, 1, 2, 3)).view,
            neighbors: builder.upload('neighbors', 'uint32', Uint32Array.of(1, 2, 0)).view,
            weights: builder.upload('weights', 'float32', Float32Array.of(1, 1, 1)).view
          }
        ],
        parameters: settings.view,
        randomization: {
          model: MODELS[values['randomization.model']],
          replicates: REPLICATES,
          seed: 7
        },
        output: {
          indices: builder.allocate('indices', 'float32', 4 * valueCount).view,
          validity: builder.allocate('validity', 'uint32', 4 * valueCount).view,
          decomposition: decomposition.view,
          randomization: {
            distribution: distribution.view,
            pValue: pValue.view,
            validCount: builder.allocate('valid-count', 'uint32', valueCount).view,
            extremeCount: builder.allocate('extreme-count', 'uint32', valueCount).view
          },
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {
        components: addFloatCopy(builder, 'dissimilarity-components', decomposition, 3, {
          offset: 4 * DISSIMILARITY,
          stride: 1
        }),
        draws: addFloatCopy(builder, 'dissimilarity-draws', distribution, REPLICATES, {
          offset: DISSIMILARITY,
          stride: valueCount
        }),
        drawNumbers: builder.upload(
          'draw-numbers',
          'float32',
          Float32Array.from({length: REPLICATES}, (_, index) => index + 1)
        ),
        pValue
      },
      update: ({selfWeight}) => settings.write(getGPUSegregationParameterValues({selfWeight}))
    };
  },
  rebuildOn: ['randomization.model'],
  interaction: bindAxes<unknown, SegregationChangeRunOutputs>(parameters, {
    kind: 'level',
    hint: 'vary self weight',
    x: 'selfWeight',
    decorate({selfWeight}, _pointer, {outputs, world, peek}) {
      const change = peek(outputs.components)?.[0];
      const pValue = peek(outputs.pValue)?.[DISSIMILARITY];
      const [left, bottom, right, top] = getChartRectangle(world, DRAW_PLOT);
      const y =
        bottom +
        ((top - bottom) * ((change ?? 0) - DRAW_RANGE[0])) / (DRAW_RANGE[1] - DRAW_RANGE[0]);
      return {
        glyphs: change === undefined ? [] : [{shape: 'line', from: [left, y], to: [right, y]}],
        readout: `ΔD ${change?.toFixed(2) ?? '…'} · p ${pValue?.toFixed(2) ?? '…'} · selfWeight ${selfWeight}`
      };
    }
  }),
  draw: ({outputs, world}) => {
    const {grid: componentGrid, ...componentLabels} = createChartAxes({
      rectangle: getChartRectangle(world, COMPONENT_PLOT),
      x: {categories: ['Total', 'Mix', 'Place']},
      y: {range: COMPONENT_RANGE, ticks: [0, 0.3, 0.6], title: 'Change in D'}
    });
    const {grid: drawGrid, ...drawLabels} = createChartAxes({
      rectangle: getChartRectangle(world, DRAW_PLOT),
      x: {range: [0.5, REPLICATES + 0.5], ticks: [1, REPLICATES]},
      y: {range: DRAW_RANGE, ticks: [-0.6, 0, 0.6], title: 'Null draws'}
    });
    return [
      {layer: 'text', ...componentGrid},
      {layer: 'text', ...drawGrid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.components,
        range: COMPONENT_RANGE,
        rectangle: COMPONENT_PLOT
      },
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.draws,
        xValues: outputs.drawNumbers,
        xRange: [0.5, REPLICATES + 0.5],
        range: DRAW_RANGE,
        rectangle: DRAW_PLOT
      },
      {layer: 'text', ...componentLabels},
      {layer: 'text', ...drawLabels}
    ];
  }
});
