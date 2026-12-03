// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSpatialLaggedRegression,
  type GPUSpatialLaggedRegressionModel
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH,
  GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_LENGTH,
  GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {uploadSpatialWeights} from '../../inputs';
import {createChartAxes, getChartRectangle, mergeText} from '../../text';
import {createBarNames} from './shared/labels';
import {addTableColumn} from './shared/weights';
import {parameters} from './spatial-lagged-regression.parameters';

const FIRST = [-3, 1, -4, 2, 5, -2, 4, 0, -1, 3, -5, 1];
const SECOND = [4, -2, -5, 0, 5, 3, 1, -4, 6, -1, 2, 0];
const NOISE = [1, -1, -1.5, 0.5, 1.5, -0.25, 0.125, 1, -0.5, 0.25, -1, -0.125];
const DISPLAY_RANGE: [number, number] = [-4, 9];
const COEFFICIENT_RANGE: [number, number] = [-3, 8];
const CHART_FRACTIONS = [0.09, 0.34, 0.96, 0.94] as const;

export default defineOperationRun({
  parameters,
  caption: 'Estimated coefficients for a synthetic weighted path with one isolated observation.',
  createInputs({world}) {
    const rowCount = FIRST.length;
    const offsets = [0];
    const neighbors: number[] = [];
    const weights: number[] = [];
    for (let row = 0; row < rowCount; row++) {
      for (const neighbor of [row - 1, row + 1]) {
        if (neighbor >= 0 && Math.max(row, neighbor) < rowCount - 1) {
          neighbors.push(neighbor);
          weights.push(Math.min(row, neighbor) % 2 === 0 ? 0.5 : 0.25);
        }
      }
      offsets.push(neighbors.length);
    }
    // Synthetic response from the headless fixture: approximate (I - 0.4 W)y = signal.
    const lag = (column: number[], row: number) =>
      weights
        .slice(offsets[row], offsets[row + 1])
        .reduce((sum, weight, edge) => sum + weight * column[neighbors[offsets[row] + edge]], 0);
    const signal = FIRST.map((value, row) => 4 + 0.75 * value - 1.5 * lag(FIRST, row) + NOISE[row]);
    let response = signal;
    for (let iteration = 0; iteration < 24; iteration++) {
      response = signal.map((value, row) => value + 0.4 * lag(response, row));
    }
    const positions = Float32Array.from(
      FIRST.flatMap((_, row) => [(0.08 + (0.84 * row) / (rowCount - 1)) * world.width, 0.19])
    );
    return {
      response: Float32Array.from(response),
      predictors: Float32Array.from(FIRST.flatMap((value, row) => [value, SECOND[row]])),
      positions,
      csr: {
        rowCount,
        offsets: Uint32Array.from(offsets),
        neighbors: Uint32Array.from(neighbors),
        weights: Float32Array.from(weights),
        distances: new Float32Array(neighbors.length).fill(1)
      },
      probe: {row: 6, change: 0}
    };
  },
  rebuildOn: ['model', 'laggedPredictorColumns'],
  build(builder, inputs, values) {
    const rowCount = inputs.csr.rowCount;
    const response = builder.allocate('response', 'float32', rowCount);
    const code = builder.allocate('solver-code', 'uint32', 1);
    const isSlx = values.model === 0;
    const fit = builder.allocate(
      'fit',
      'float32',
      isSlx ? 4 : 5 * GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE
    );
    const model: GPUSpatialLaggedRegressionModel = isSlx
      ? {
          kind: 'slx',
          output: {
            coefficients: fit.view,
            standardErrors: builder.allocate('standard-errors', 'float32', 4).view,
            tStatistics: builder.allocate('t-statistics', 'float32', 4).view,
            summary: builder.allocate(
              'ols-summary',
              'float32',
              GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH
            ).view,
            status: {code: code.view}
          }
        }
      : {
          kind: values.model === 1 ? 'durbin' : 'sdem',
          maximumPower: 64,
          traceMode: 'exact',
          output: {
            table: fit.view,
            summary: builder.allocate(
              'ml-summary',
              'float32',
              GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_LENGTH
            ).view,
            status: {code: code.view}
          }
        };
    builder.graph.add(
      new GPUSpatialLaggedRegression({
        weights: uploadSpatialWeights(builder, inputs.csr),
        predictors: builder.upload('predictors', 'float32', inputs.predictors).view,
        predictorCount: 2,
        response: response.view,
        laggedPredictorColumns: [values.laggedPredictorColumns],
        model,
        output: {
          laggedPredictors: builder.allocate('lags', 'float32', rowCount * 2).view,
          design: builder.allocate('design', 'float32', rowCount * 3).view
        }
      })
    );
    return {
      outputs: {
        estimates: isSlx
          ? fit
          : addTableColumn(
              builder,
              'estimates',
              fit,
              GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE,
              0,
              5
            ),
        positions: builder.upload('positions', 'float32x2', inputs.positions),
        response
      },
      update() {
        const next = inputs.response.slice();
        next[inputs.probe.row] += inputs.probe.change;
        response.write(next);
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'perturb a response',
    rest: [0.54, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const row = Math.max(
        0,
        Math.min(FIRST.length - 1, Math.round(((pointer.unitX - 0.08) / 0.84) * (FIRST.length - 1)))
      );
      const change = Math.round((0.5 - pointer.unitY) * 16) / 4;
      const rerun = row !== inputs.probe.row || change !== inputs.probe.change;
      inputs.probe.row = row;
      inputs.probe.change = change;
      const estimate = peek(outputs.estimates)?.[3];
      return {
        rerun,
        glyphs: [{shape: 'dot', at: [inputs.positions[row * 2], inputs.positions[row * 2 + 1]]}],
        readout: `response ${(inputs.response[row] + change).toFixed(2)} · WX slope ${estimate?.toFixed(2) ?? '—'}`
      };
    }
  },
  draw: ({world, outputs, values}) => {
    const rectangle = getChartRectangle(world, CHART_FRACTIONS);
    const names = ['Intercept', 'X1', 'X2', values.laggedPredictorColumns === 0 ? 'WX1' : 'WX2'];
    if (values.model !== 0) names.push(values.model === 1 ? 'rho' : 'lambda');
    const axes = createChartAxes({
      rectangle,
      y: {range: COEFFICIENT_RANGE, title: 'Coefficient'},
      references: [{value: 0}]
    });
    return [
      {
        layer: 'dots',
        context: true,
        positions: outputs.positions,
        values: outputs.response,
        range: DISPLAY_RANGE,
        radius: 4
      },
      {layer: 'text', ...axes.grid},
      {
        layer: 'chart',
        kind: 'bars',
        rectangle: CHART_FRACTIONS,
        values: outputs.estimates,
        range: COEFFICIENT_RANGE,
        ramp: 'diverging'
      },
      {layer: 'text', ...mergeText(axes, createBarNames(rectangle, names, 'top'))}
    ];
  }
});
