// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DYNAMIC_PANEL_STATUS,
  GPUDynamicSpatialPanelRegression
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {createChartAxes, getChartRectangle, mergeText} from '../../text';
import {parameters} from './dynamic-spatial-panel-regression.parameters';
import {createBarNames} from './shared/labels';

const ENTITY_COUNT = 3;
const FIRST_EQUATION_ROW = 2 * ENTITY_COUNT;
const EDITED_INSTRUMENT_ROW = 3 * ENTITY_COUNT + 1;
const OBSERVED_RECTANGLE = [0.09, 0.24, 0.45, 0.81] as const;
const COEFFICIENT_RECTANGLE = [0.55, 0.24, 0.96, 0.81] as const;
const OBSERVED_RANGE = [0, 40] as const;
const COEFFICIENT_RANGE = [-4, 4] as const;
// The headless first-difference IV fixture uses identity rows at t=2 and a fourth instrument at t=3.
const EQUATION_INSTRUMENTS = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
  [0, 0, 0, 0],
  [0, 0, 0, 1]
];

const STATUS_LABELS: Partial<Record<number, string>> = {
  [DYNAMIC_PANEL_STATUS.INSUFFICIENT_PERIODS]: 'Need three periods',
  [DYNAMIC_PANEL_STATUS.RANK_DEFICIENT_INSTRUMENTS]: 'Rank-deficient instruments',
  [DYNAMIC_PANEL_STATUS.UNDERIDENTIFIED]: 'Underidentified fit',
  [DYNAMIC_PANEL_STATUS.INVALID_INPUT]: 'Invalid panel data',
  [DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE]: 'Incomplete weights',
  [DYNAMIC_PANEL_STATUS.NUMERICAL_FAILURE]: 'Numerical failure'
};

export default defineOperationRun({
  parameters,
  rebuildOn: ['periodCount', 'instrumentCount'],
  caption:
    'Synthetic three-entity panel. Move across the chart to change one instrument entry in the fourth period.',
  createInputs: () => ({
    response: Float32Array.of(10, 20, 30, 12, 19, 33, 15, 23, 32, 14, 25, 37),
    predictors: Float32Array.of(0, 0, 0, 5, 8, -2, 5, 9, 0, 7, 6, 1),
    instrumentEntry: 0
  }),
  build(builder, inputs, {periodCount, instrumentCount}) {
    const levelRowCount = periodCount * ENTITY_COUNT;
    const response = builder.upload(
      'response',
      'float32',
      inputs.response.subarray(0, levelRowCount)
    );
    const instrumentValues = new Float32Array(levelRowCount * instrumentCount);
    for (let row = FIRST_EQUATION_ROW; row < levelRowCount; row++) {
      instrumentValues.set(
        EQUATION_INSTRUMENTS[row - FIRST_EQUATION_ROW].slice(0, instrumentCount),
        row * instrumentCount
      );
    }
    const instruments = builder.upload('instruments', 'float32', instrumentValues);
    const coefficients = builder.allocate('coefficients', 'float32', 3);
    const rows = builder.allocate('row-count', 'uint32', 1);
    const code = builder.allocate('code', 'uint32', 1);
    builder.graph.add(
      new GPUDynamicSpatialPanelRegression({
        periodCount,
        predictorCount: 1,
        instrumentCount,
        weights: {
          offsets: builder.upload('offsets', 'uint32', Uint32Array.of(0, 1, 2, 2)).view,
          neighbors: builder.upload('neighbors', 'uint32', Uint32Array.of(1, 2)).view,
          weights: builder.upload('weights', 'float32', Float32Array.of(2, 0.5)).view
        },
        response: response.view,
        predictors: builder.upload(
          'predictors',
          'float32',
          inputs.predictors.subarray(0, levelRowCount)
        ).view,
        instruments: instruments.view,
        output: {
          coefficients: coefficients.view,
          rowCount: rows.view,
          status: {code: code.view, validity: builder.allocate('validity', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {response, coefficients, rows, code},
      update: () => {
        if (levelRowCount > EDITED_INSTRUMENT_ROW) {
          // Set the last instrument column on the middle entity's final-period equation.
          const index = (EDITED_INSTRUMENT_ROW + 1) * instrumentCount - 1;
          instrumentValues[index] = inputs.instrumentEntry;
          instruments.write(instrumentValues);
        }
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'adjust instrument entry',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, values, peek}) {
      const code = peek(outputs.code)?.[0];
      const rows = peek(outputs.rows)?.[0];
      if (values.periodCount * ENTITY_COUNT <= EDITED_INSTRUMENT_ROW) {
        return {readout: STATUS_LABELS[code ?? -1] ?? `${rows ?? '…'} equations`};
      }
      const entry = Math.round((2 * pointer.unitX - 1) * 20) / 20;
      const rerun = entry !== inputs.instrumentEntry;
      inputs.instrumentEntry = entry;
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          STATUS_LABELS[code ?? -1] ??
          `Instrument ${entry.toFixed(2)} · ${rows ?? '…'} equations`
      };
    }
  },
  draw({outputs, world}) {
    const observed = createChartAxes({
      rectangle: getChartRectangle(world, OBSERVED_RECTANGLE),
      y: {range: OBSERVED_RANGE, ticks: [0, 20, 40], title: 'Observed response'}
    });
    const coefficientRectangle = getChartRectangle(world, COEFFICIENT_RECTANGLE);
    const coefficients = createChartAxes({
      rectangle: coefficientRectangle,
      y: {range: COEFFICIENT_RANGE, ticks: [-4, 0, 4], title: 'Fitted coefficients'}
    });
    return [
      {layer: 'text', ...mergeText(observed.grid, coefficients.grid)},
      {
        layer: 'chart',
        kind: 'bars',
        context: true,
        values: outputs.response,
        rectangle: OBSERVED_RECTANGLE,
        range: OBSERVED_RANGE
      },
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.coefficients,
        rectangle: COEFFICIENT_RECTANGLE,
        range: COEFFICIENT_RANGE,
        ramp: 'diverging'
      },
      {
        layer: 'text',
        ...mergeText(
          mergeText(observed, coefficients),
          createBarNames(coefficientRectangle, ['Temporal lag', 'Spatial lag', 'Predictor'])
        )
      }
    ];
  }
});
