// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSpatialDurbinImpacts,
  GPUSpatialWeightsTraces,
  GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {uploadSpatialWeights} from '../../inputs';
import {getChartPosition, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle, mergeText} from '../../text';
import {createBarNames} from './shared/labels';
import {drawSignedBars} from './shared/regression';
import {parameters} from './spatial-durbin-impacts.parameters';

const ORDINARY_COEFFICIENTS = [2, -3, 0.75];
const LAGGED_COEFFICIENTS = [-0.75, 0, 1.25];
const LAGGED_SELECTIONS = [[2, 0], [0], [2]] as const;
const EFFECTS = ['direct', 'indirect', 'total'];
const BAR_NAMES = ORDINARY_COEFFICIENTS.flatMap((_, column) =>
  ['D', 'I', 'T'].map(effect => `X${column + 1} ${effect}`)
);
const CHART = [0.09, 0.18, 0.96, 0.94] as const;
const IMPACT_LIMIT = 6;

export default defineOperationRun({
  parameters,
  caption: 'Direct (D), indirect (I) and total (T) effects from illustrative fit coefficients.',
  // The headless replay fixture has a directed return path and an edge to an island.
  createInputs: () => ({
    rowCount: 3,
    offsets: Uint32Array.of(0, 1, 3, 3),
    neighbors: Uint32Array.of(1, 0, 2),
    weights: Float32Array.of(2, 0.5, 0.5),
    distances: new Float32Array(3)
  }),
  build(builder, inputs, values) {
    const laggedPredictorColumns = LAGGED_SELECTIONS[values.laggedPredictorColumns];
    const maximumPower = values.maximumPower;
    const estimates = [
      99,
      ...ORDINARY_COEFFICIENTS,
      ...laggedPredictorColumns.map(column => LAGGED_COEFFICIENTS[column]),
      0.4375
    ];
    const tableWords = new Float32Array(
      estimates.length * GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE
    ).fill(NaN);
    estimates.forEach((estimate, row) => {
      tableWords[row * GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE] = estimate;
    });
    const table = builder.upload('fit-table', 'float32', tableWords);
    const code = builder.upload('fit-code', 'uint32', Uint32Array.of(0));
    const moments = {
      powerTraces: builder.allocate('power-traces', 'float32', maximumPower).view,
      powerSums: builder.allocate('power-sums', 'float32', maximumPower).view,
      infinityNorm: builder.allocate('infinity-norm', 'float32', 1).view
    };
    builder.graph.add(
      new GPUSpatialWeightsTraces({
        weights: uploadSpatialWeights(builder, inputs),
        maximumPower,
        mode: 'exact',
        output: moments
      })
    );
    const impacts = builder.allocate('impacts', 'float32', BAR_NAMES.length);
    builder.graph.add(
      new GPUSpatialDurbinImpacts({
        fit: {table: table.view, status: {code: code.view}, ...moments},
        predictorCount: ORDINARY_COEFFICIENTS.length,
        laggedPredictorColumns,
        rowCount: inputs.rowCount,
        maximumPower,
        output: {impacts: impacts.view}
      })
    );
    return {outputs: {impacts}};
  },
  rebuildOn: ['maximumPower', 'laggedPredictorColumns'],
  interaction: {
    kind: 'probe',
    hint: 'inspect an effect',
    rest: [0.24, 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const {u} = getChartPosition(CHART, world, pointer.x, pointer.y);
      const bar = Math.min(BAR_NAMES.length - 1, Math.floor(u * BAR_NAMES.length));
      const x = getChartWorldX(CHART, world, (bar + 0.5) / BAR_NAMES.length);
      const impact = peek(outputs.impacts)?.[bar];
      const effect = EFFECTS[bar % EFFECTS.length];
      return {
        glyphs: [
          {shape: 'line', from: [x, CHART[1] * world.height], to: [x, CHART[3] * world.height]}
        ],
        readout: `X${Math.floor(bar / EFFECTS.length) + 1} ${effect} ${impact?.toFixed(3) ?? '—'}`
      };
    }
  },
  draw: ({outputs, world}) => {
    const rectangle = getChartRectangle(world, CHART);
    const axes = createChartAxes({
      rectangle,
      y: {range: [-IMPACT_LIMIT, IMPACT_LIMIT]},
      references: [{value: 0}]
    });
    return [
      {layer: 'text', ...axes.grid},
      ...drawSignedBars(outputs.impacts, CHART, IMPACT_LIMIT),
      {layer: 'text', ...mergeText(axes, createBarNames(rectangle, BAR_NAMES, 'top'))}
    ];
  }
});
