// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import {
  GPUOrdinaryLeastSquares,
  GPU_ORDINARY_LEAST_SQUARES_STATUS_SINGULAR,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ROW_COUNT,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_R_SQUARED
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapDataset} from '../../session';
import {reportProgress} from '../motion-progress';
import {asNumber} from '../statistics-input';
import type {ToolImplementation, ToolRun} from '../types';
import {
  checkMotionCapacity,
  checkMotionOutput,
  MAXIMUM_MOTION_ROWS,
  requireMotionDevice,
  runMotionGraph
} from './gm-2-graph';
import {packMeasurements, packTimedGroups, type Series, type TimedRow} from './gm-2-series';
import {getFloat32Summary} from './gv-7-precision';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const OPERATION = 'Trend by series';
const CONTRIBUTOR = 'GPUOrdinaryLeastSquares';
const MILLISECONDS_PER_DAY = 86_400_000;
const NO_FIT = 'No series has two different observation times with valid measurements.';
const OUTPUT_FIELDS = [
  'name',
  'series',
  'observations',
  'valid',
  'start',
  'end',
  'changePerDay',
  'rSquared'
];

type TrendFit = {valid: number; slope: number | null; rSquared: number | null};

/** Equal replication gives OLS residual degrees of freedom while preserving the two-point fit. */
export function packTrendDesign(
  rows: readonly TimedRow[],
  measurements: Float32Array,
  capacity: number
) {
  const predictors = new Float32Array(capacity);
  const response = new Float32Array(capacity).fill(NaN);
  const copies = rows.length === 2 ? 2 : 1;
  for (const [index, {index: selection, time}] of rows.entries()) {
    const days = (time - rows[0].time) / MILLISECONDS_PER_DAY;
    for (let copy = 0; copy < copies; copy++) {
      const target = index * copies + copy;
      predictors[target] = days;
      response[target] = measurements[selection];
    }
  }
  return {predictors, response, copies};
}

export function assembleTrends(
  input: ToolRun,
  series: readonly Series[],
  fits: readonly TrendFit[]
): MapDataset {
  let fitted = 0;
  const features = series.map(({identifier, rows}, index) => {
    const first = rows[0];
    const last = rows[rows.length - 1];
    const {valid, slope, rSquared} = fits[index];
    if (slope !== null) fitted++;
    return {
      type: 'Feature' as const,
      geometry: input.layer.features[input.rows[last.index]].geometry,
      properties: {
        name: String(identifier),
        series: identifier,
        observations: rows.length,
        valid,
        start: new Date(first.time).toISOString(),
        end: new Date(last.time).toISOString(),
        changePerDay: slope,
        rSquared
      }
    };
  });
  if (!fitted) throw new Error(NO_FIT);
  const {time, group, measurement} = input.values;
  const precision = getFloat32Summary({...input.layer, keys: []}, ['changePerDay', 'rSquared']);
  return {
    name: 'Time trends · ' + input.layer.name,
    source: `${input.layer.name} · ${measurement} by ${time} · least squares by ${group} · WebGPU (${CONTRIBUTOR})`,
    summary: [
      {label: 'Series', value: series.length},
      {label: 'Observations', value: input.rows.length},
      {label: 'Fitted', value: fitted},
      ...(precision ?? [])
    ],
    style: {field: 'changePerDay', palette: 'Diverging', method: 'symmetric'},
    features
  };
}

const seriesTrend: ToolImplementation = {
  contributors: [CONTRIBUTOR],
  difference:
    'WebGPU fits float32 measurements and elapsed days; small trends can disappear when nearby measurements round to the same value.',
  async run(input) {
    const device = requireMotionDevice(input, OPERATION);
    const {signal, rows} = input;
    checkMotionCapacity(
      device.limits,
      OPERATION,
      'rows',
      rows.length,
      MAXIMUM_MOTION_ROWS,
      Math.max(4, rows.length * 2) * 4,
      rows.length * 128
    );
    const series = await packTimedGroups(input, String(input.values['group'] || ''));
    checkMotionOutput(input.outputLimits, input.layer, series.length, OUTPUT_FIELDS);
    const measurements = packMeasurements(input);
    const fits: TrendFit[] = [];
    const batches = new Map<number, {seriesIndex: number; validRows: TimedRow[]}[]>();
    for (const [seriesIndex, group] of series.entries()) {
      const validRows = group.rows.filter(row => Number.isFinite(measurements[row.index]));
      fits.push({valid: validRows.length, slope: null, rSquared: null});
      if (validRows.length < 2) continue;
      // Reuse the compiled graph within each power-of-two buffer size.
      const capacity = 2 ** Math.ceil(Math.log2(Math.max(4, validRows.length)));
      const batch = batches.get(capacity) ?? [];
      batch.push({seriesIndex, validRows});
      batches.set(capacity, batch);
    }
    let processed = 0;
    for (const [capacity, batch] of batches) {
      await reportProgress(
        input,
        0.25 + (0.65 * processed) / series.length,
        'Fitting time series on WebGPU'
      );
      await runMotionGraph(device, signal, 'time-trends', async ({graph, storage, submit}) => {
        const predictors = storage('elapsed-days', 'float32', capacity);
        const response = storage('measurement', 'float32', capacity);
        const coefficients = storage('coefficients', 'float32', 2);
        const summary = storage('summary', 'float32', GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH);
        const status = storage('fit-status', 'uint32', 1);
        graph.add(
          new GPUOrdinaryLeastSquares({
            predictorCount: 1,
            predictors: predictors.view,
            response: response.view,
            output: {
              coefficients: coefficients.view,
              summary: summary.view,
              status: {code: status.view},
              standardErrors: createTransientView(graph, 'standard-errors', 'float32', 2),
              tStatistics: createTransientView(graph, 't-statistics', 'float32', 2)
            }
          })
        );
        for (const {seriesIndex, validRows} of batch) {
          signal.throwIfAborted();
          const design = packTrendDesign(validRows, measurements, capacity);
          predictors.buffer.write(design.predictors);
          response.buffer.write(design.response);
          await submit();
          const [[code], fit, model] = await Promise.all([
            readUint32Buffer(status.buffer, signal, 1),
            readFloat32Buffer(coefficients.buffer, signal, 2),
            readFloat32Buffer(summary.buffer, signal, GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH)
          ]);
          const valid = model[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ROW_COUNT] / design.copies;
          if (valid !== validRows.length)
            throw new Error(`${CONTRIBUTOR} returned an incomplete fit.`);
          if (
            code !== GPU_ORDINARY_LEAST_SQUARES_STATUS_SINGULAR ||
            validRows[0].time !== validRows[valid - 1].time
          ) {
            checkStatusWord(
              code,
              `${CONTRIBUTOR} fit. Choose the CPU engine if the series cannot be fit in float32`
            );
            const slope = asNumber(fit[1]);
            const rSquared = model[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_R_SQUARED];
            if (
              slope === null ||
              (Number.isFinite(rSquared) && (rSquared < -1e-5 || rSquared > 1 + 1e-5))
            )
              throw new RangeError(
                'Trend exceeds float32 numerical limits. Choose the CPU engine.'
              );
            fits[seriesIndex] = {
              valid,
              slope,
              rSquared: Number.isFinite(rSquared) ? Math.min(1, Math.max(0, rSquared)) : null
            };
          }
          processed++;
          if (processed % 32 === 0)
            await reportProgress(
              input,
              0.25 + (0.65 * processed) / series.length,
              'Fitting time series on WebGPU'
            );
        }
      });
    }
    const result = assembleTrends(input, series, fits);
    input.progress?.(1, 'Read WebGPU time trends');
    return result;
  }
};

export default seriesTrend;
