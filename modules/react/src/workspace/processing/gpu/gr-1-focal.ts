// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUGraphDataView} from '@luma.gl/graph/api';
import {
  getGPUFocalStatisticsParameterValues,
  GPUFocalStatistics,
  type GPUFocalStatisticsOutput
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getGPURasterArithmeticParameterValues,
  GPURasterArithmetic,
  GPURasterRankFilter,
  makeGPURasterBand
} from '@luma-contributors/analysis/raster-analysis';
import type {RasterGrid} from '../raster-grid';
import {focalResult} from '../raster-local';
import type {ToolRun} from '../types';
import {publishGridPrecision} from './gr-1-precision';
import type {createRasterStorage} from './raster-graph';
import type {ResidentRasterStep} from './resident-raster';

type Storage = ReturnType<typeof createRasterStorage>;
type FloatBand = GPUGraphDataView<'float32'>;
type FocalStep = Extract<ResidentRasterStep, {kind: 'focal'}>;
export type FocalStatistic = FocalStep['statistic'] | 'Relative position';
export type FocalOperation = Omit<FocalStep, 'statistic'> & {statistic: FocalStatistic};

export const FOCAL_CONTRIBUTORS = [
  'GPUFocalStatistics',
  'GPURasterRankFilter',
  'GPURasterArithmetic'
] as const;

export function buildFocal(
  {graph, grid, cellCount, storage, parameters, temporary, prefix}: Storage,
  source: FloatBand,
  {radius, statistic}: FocalOperation,
  publish: boolean,
  last: boolean
) {
  const summary =
    publish || last
      ? storage('summary', 'float32')
      : {view: temporary('summary'), buffer: undefined};
  const mean = statistic === 'Mean' ? summary.view : publish ? temporary('mean') : undefined;
  const counts = publish ? storage('counts', 'uint32') : undefined;
  const position =
    !publish || statistic === 'Relative position'
      ? summary
      : storage('relative-position', 'float32');
  let ports: GPUFocalStatisticsOutput | undefined;
  switch (statistic) {
    case 'Minimum':
      ports = {min: summary.view};
      break;
    case 'Maximum':
      ports = {max: summary.view};
      break;
    case 'Range':
      ports = {range: summary.view};
      break;
    case 'Standard deviation':
      ports = {standardDeviation: summary.view};
      break;
  }
  if (mean) ports = {...ports, mean, counts: counts?.view};
  if (ports)
    graph.add(
      new GPUFocalStatistics({
        id: prefix + 'focal',
        grid,
        values: source,
        maximumRadius: radius,
        parameters: parameters(
          'window',
          getGPUFocalStatisticsParameterValues({radius, propagateCenterNoData: true})
        ),
        output: ports
      })
    );
  if (statistic === 'Median') {
    const rank = (id: string, quantile: number) => {
      const result = temporary(id + '-rank');
      graph.add(
        new GPURasterRankFilter({
          id: prefix + id,
          grid,
          input: makeGPURasterBand(source, grid),
          radius,
          quantile,
          borderMode: 'nodata',
          noDataPolicy: 'ignore',
          output: {
            values: result,
            validity: createTransientView(graph, prefix + id + '-validity', 'uint32', cellCount)
          }
        })
      );
      return result;
    };
    // floor(q*n) gives the lower middle for even n and the same middle as q=0.5
    // for odd n when 0 < (0.5-q)*n < 0.5.
    const lower = rank('lower', 0.5 - 0.5 / ((2 * radius + 1) ** 2 + 1));
    const upper = rank('upper', 0.5);
    graph.add(
      new GPURasterArithmetic({
        id: prefix + 'midpoint',
        cellCount,
        a: lower,
        b: upper,
        parameters: parameters(
          'midpoint-settings',
          getGPURasterArithmeticParameterValues({operation: 'add', scaleA: 0.5, scaleB: 0.5})
        ),
        output: {values: summary.view}
      })
    );
  }
  if (counts && mean) {
    const countBand = makeGPURasterBand(counts.view, grid);
    const correction = temporary('center-exclusion');
    const difference = temporary('with-center');
    const arithmetic = [
      {
        id: 'center-exclusion',
        operation: 'divide',
        a: countBand,
        b: countBand,
        offsetB: -1,
        values: correction
      },
      {id: 'with-center', operation: 'subtract', a: source, b: mean, values: difference},
      {
        id: 'without-center',
        operation: 'multiply',
        a: difference,
        b: correction,
        values: position.view
      }
    ] as const;
    for (const {id, operation, a, b, values, ...settings} of arithmetic)
      graph.add(
        new GPURasterArithmetic({
          id: prefix + id,
          grid,
          cellCount,
          a,
          b,
          parameters: parameters(
            id + '-settings',
            getGPURasterArithmeticParameterValues({
              operation,
              ...settings
            })
          ),
          output: {values}
        })
      );
  }
  return {summary, position, counts};
}

export function prepareFocalCounts(
  {statistic, radius}: FocalOperation,
  source: Float32Array | Float64Array,
  summary: Float32Array,
  position: Float32Array,
  counts: Uint32Array
) {
  const relative = statistic === 'Relative position';
  const windowSize = (radius * 2 + 1) ** 2;
  // Counts fit exactly in float32. Reuse the readback storage to represent missing centers.
  const count = new Float32Array(counts.buffer, counts.byteOffset, counts.length);
  for (let index = 0; index < counts.length; index++) {
    const size = counts[index];
    if (!Number.isFinite(source[index])) {
      count[index] = NaN;
      continue;
    }
    if (!size || size > windowSize)
      throw new Error('GPUFocalStatistics returned an invalid window count.');
    if (
      ((!relative || size > 1) && !Number.isFinite(summary[index])) ||
      (size > 1 && !Number.isFinite(position[index]))
    )
      throw new Error('A focal statistic exceeds float32 range. Choose CPU or smaller values.');
    count[index] = size;
  }
  return count;
}

export function assembleFocal(
  input: ToolRun,
  layout: RasterGrid,
  summary: Float32Array,
  position: Float32Array,
  count: Float32Array
) {
  const statistic = String(input.values['statistic']);
  const contributors =
    input.values['statistic'] === 'Median'
      ? FOCAL_CONTRIBUTORS
      : FOCAL_CONTRIBUTORS.filter(name => name !== 'GPURasterRankFilter');
  const result = focalResult(input, layout, summary, position, count);
  result.source += ' · WebGPU (' + contributors.join(', ') + ')';
  const relative = statistic === 'Relative position';
  const field = relative ? statistic : 'Focal ' + statistic.toLowerCase();
  const float32Fields = relative ? [field] : [field, 'Relative position'];
  return publishGridPrecision(
    result,
    layout,
    [...float32Fields, 'Window count'],
    float32Fields,
    input.layer
  );
}
