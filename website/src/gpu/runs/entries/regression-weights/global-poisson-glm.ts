// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUGlobalPoissonGLMParameterValues,
  GPUGlobalPoissonGLM
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getChartPosition, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './global-poisson-glm.parameters';

const OBSERVED_COUNTS = [0, 8, 7, 5, 2, 4, 3, 9, 10];
const BASE_EXPOSURES = [1, 3, 2, 1, 1, 5, 2, 4, 1];
const DESIGN = [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1];
const ADMITTED_COUNT = 8;
const ROW_COUNT = OBSERVED_COUNTS.length;
const REST_ROW = 1;
const EXPOSURE_MINIMUM = 1;
const EXPOSURE_MAXIMUM = 6;
const PLOT = [0.13, 0.26, 0.96, 0.86] as const;
const COUNT_RANGE = [0, 16] as const;

function exposureHeight(exposure: number): number {
  const fraction = (exposure - EXPOSURE_MINIMUM) / (EXPOSURE_MAXIMUM - EXPOSURE_MINIMUM);
  return PLOT[1] + fraction * (PLOT[3] - PLOT[1]);
}

export default defineOperationRun({
  parameters,
  caption:
    'Bars show observed counts and dots show fitted counts from the GPU. Move across rows and up or down to change one exposure. The last row is masked.',
  createInputs({world}) {
    // The unequal-exposure headless fixture contributes eight admitted rows and a masked example.
    const centers = OBSERVED_COUNTS.map((_, row) =>
      getChartWorldX(PLOT, world, (row + 0.5) / ROW_COUNT)
    );
    return {
      centers,
      index: createPointIndex(centers.slice(0, ADMITTED_COUNT).flatMap(center => [center, 0])),
      logExposures: Float32Array.from(BASE_EXPOSURES, exposure => Math.log(exposure)),
      selectedRow: REST_ROW,
      exposure: BASE_EXPOSURES[REST_ROW]
    };
  },
  build(builder, inputs, values) {
    const {predictorCount, maximumIterations} = values;
    const response = builder.upload('response', 'float32', Float32Array.from(OBSERVED_COUNTS));
    const offset = builder.upload('log-exposure', 'float32', inputs.logExposures);
    const fittedMeans = builder.allocate('fitted-means', 'float32', ROW_COUNT);
    const rowIndices = builder.upload(
      'row-indices',
      'float32',
      Float32Array.from(OBSERVED_COUNTS, (_, row) => row + 0.5)
    );
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUGlobalPoissonGLM({
        response: response.view,
        predictorCount,
        predictors: predictorCount
          ? builder.upload(
              'predictors',
              'float32',
              Float32Array.from(DESIGN.filter((_, index) => index % 2 < predictorCount))
            ).view
          : undefined,
        offset: offset.view,
        mask: builder.upload(
          'mask',
          'uint32',
          Uint32Array.from(OBSERVED_COUNTS, (_, row) => Number(row < ADMITTED_COUNT))
        ).view,
        parameters: builder.upload('parameters', 'float32', getGPUGlobalPoissonGLMParameterValues())
          .view,
        maximumIterations,
        output: {
          coefficients: builder.allocate('coefficients', 'float32', predictorCount + 1).view,
          fittedMeans: fittedMeans.view,
          validity: status('validity'),
          status: {
            validCount: status('valid-count'),
            invalidCount: status('invalid-count'),
            iterationCount: status('iteration-count'),
            converged: status('converged'),
            iterationLimitReached: status('iteration-limit-reached'),
            code: status('code')
          }
        }
      })
    );
    return {
      outputs: {response, fittedMeans, rowIndices},
      update: () => offset.write(inputs.logExposures)
    };
  },
  rebuildOn: ['predictorCount', 'maximumIterations'],
  interaction: {
    kind: 'drag',
    hint: 'adjust row exposure',
    rest: ({inputs, world, toUnit}) =>
      toUnit([inputs.centers[REST_ROW], exposureHeight(BASE_EXPOSURES[REST_ROW]) * world.height]),
    resolve(pointer, {inputs, outputs, world, peek}) {
      const row = chooseSticky(inputs.index, pointer.x, 0, inputs.selectedRow);
      const {v} = getChartPosition(PLOT, world, pointer.x, pointer.y);
      const exposure =
        EXPOSURE_MINIMUM + Math.round(v * (EXPOSURE_MAXIMUM - EXPOSURE_MINIMUM) * 4) / 4;
      const rerun = row !== inputs.selectedRow || exposure !== inputs.exposure;
      if (rerun) {
        inputs.logExposures[inputs.selectedRow] = Math.log(BASE_EXPOSURES[inputs.selectedRow]);
        inputs.logExposures[row] = Math.log(exposure);
        inputs.selectedRow = row;
        inputs.exposure = exposure;
      }
      const fitted = peek(outputs.fittedMeans)?.[row];
      return {
        rerun,
        glyphs: [
          {
            shape: 'ring',
            at: [inputs.centers[row], exposureHeight(exposure) * world.height],
            radius: 0.017
          }
        ],
        readout:
          !rerun && fitted !== undefined && Number.isFinite(fitted)
            ? `Exposure ${exposure} · fit ${fitted.toFixed(1)}`
            : `Exposure ${exposure}`
      };
    }
  },
  draw: ({outputs, theme, world}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: OBSERVED_COUNTS.map((_, row) => String(row + 1)), title: 'Observation'},
      y: {range: COUNT_RANGE, ticks: [0, 4, 8, 12, 16], title: 'Count'}
    });
    return [
      {layer: 'text', context: true, ...grid},
      {
        layer: 'chart',
        kind: 'bars',
        context: true,
        values: outputs.response,
        rectangle: PLOT,
        range: COUNT_RANGE,
        color: [...theme.muted, 0.7]
      },
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.fittedMeans,
        xValues: outputs.rowIndices,
        xRange: [0, ROW_COUNT],
        rectangle: PLOT,
        range: COUNT_RANGE,
        radius: 10,
        color: [...theme.categories[0], 1]
      },
      {layer: 'text', ...labels}
    ];
  }
});
