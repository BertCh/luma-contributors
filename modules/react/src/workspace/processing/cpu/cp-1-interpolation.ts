// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUKrigingSettings} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Coordinate} from '../../../map/projection';
import {checkPredictions} from '../points-interpolation';
import {collectObservations, createPointGrid, gridResult, type PointGrid} from '../points-grid';
import type {ToolRun} from '../types';

export function prepareInterpolation(input: ToolRun) {
  input.signal.throwIfAborted();
  const field = String(input.values['field']);
  if (!field) throw new Error('Choose a numeric observation.');
  const {observations, skipped} = collectObservations(input.layer, input.rows, {field, gpu: true});
  const grid = createPointGrid(observations, Number(input.values['resolution']));
  const minimumNeighborCount = Number(input.values['minimum']);
  if (minimumNeighborCount > observations.length)
    throw new Error('Reduce the sample minimum to ' + observations.length + ' or fewer.');
  const searchRadius = Number(input.values['radius']) * 1000;
  if (!(searchRadius >= 0)) throw new RangeError('Interpolation searchRadius must be nonnegative');
  return {field, observations, skipped, grid, searchRadius, minimumNeighborCount};
}

export function getInterpolationMetadata({bounds, width, height}: PointGrid) {
  const [west, south, east, north] = bounds;
  return {
    width,
    height,
    affine: [(east - west) / width, 0, west, 0, (south - north) / height, north],
    pixelInterpretation: 'area'
  } as const;
}

export function createQueryCenters(
  {width, height}: PointGrid,
  [west, north, east, south]: Float32Array,
  positiveRowOffsets: boolean
) {
  const columnStep = Math.fround(Math.fround(east - west) / width);
  const rowStart = positiveRowOffsets ? south : north;
  const rowEnd = positiveRowOffsets ? north : south;
  const rowStep = Math.fround(Math.fround(rowEnd - rowStart) / height);
  return (index: number): Coordinate => {
    const column = index % width;
    const row = Math.floor(index / width);
    const offsetRow = positiveRowOffsets ? height - 1 - row : row;
    return [
      Math.fround(west + Math.fround((column + 0.5) * columnStep)),
      Math.fround(rowStart + Math.fround((offsetRow + 0.5) * rowStep))
    ];
  };
}

export function getQueryBatchSize(sampleCount: number) {
  return Math.max(1, Math.min(128, Math.floor(250_000 / sampleCount)));
}

type FittedVariogram = {variogram: GPUKrigingSettings['variogram']; note: string};

type InterpolationResult = {
  predictions: Float32Array;
} & (
  | {counts: Uint32Array}
  | {
      fitted: FittedVariogram;
      variance: Float32Array;
      heldOut: Float32Array;
      heldOutVariance: Float32Array;
      invalidCount: number;
      unresolvedCount: number;
      candidateVisits: number;
    }
);

function finiteValue(value: number) {
  return Number.isFinite(value) ? value : null;
}

function formatModelValue(value: number) {
  return Number.isFinite(value) ? Number(value.toPrecision(5)) : 'Unavailable';
}

export function publishInterpolation(
  input: ToolRun,
  {field, observations, skipped, grid}: ReturnType<typeof prepareInterpolation>,
  result: InterpolationResult
) {
  input.signal.throwIfAborted();
  const supported = result.predictions.reduce(
    (count, value) => count + Number(Number.isFinite(value)),
    0
  );
  if (!supported) {
    if ('unresolvedCount' in result && result.unresolvedCount)
      throw new Error(
        `No supported raster predictions. ${result.unresolvedCount} cells had numerically unresolved kriging systems. ` +
          'Review closely spaced sites, the nugget and the variogram range.' +
          (result.invalidCount
            ? ` ${result.invalidCount} cells lacked support or had invalid settings. Check the search radius and minimum neighbors.`
            : '')
      );
    throw new Error(
      'No supported predictions. Increase the radius, reduce the minimum, or review the sample distribution.'
    );
  }
  const {values} = input;
  const model = 'fitted' in result ? result.fitted.variogram : undefined;
  const details =
    model && 'fitted' in result
      ? [
          result.fitted.note,
          model.model,
          'range ' + formatModelValue(model.range / 1000) + ' km',
          'sill ' + formatModelValue(model.sill),
          'nugget ' + formatModelValue(model.nugget),
          values['neighbors'] + ' nearest'
        ].join(' · ')
      : 'power ' + values['power'] + (values['fade'] ? ' · modified Shepard' : '');
  const name = (model ? 'Kriging' : 'IDW') + ' · ' + field;
  const data = gridResult(
    grid,
    input,
    name,
    'Estimate',
    [
      name,
      'CPU',
      observations.length + ' samples',
      skipped + ' skipped',
      values['radius'] + ' km radius',
      'minimum ' + values['minimum'],
      details
    ].join(' · '),
    (index): Record<string, number | null> =>
      'counts' in result
        ? {
            Estimate: finiteValue(result.predictions[index]),
            'Sample count': result.counts[index]
          }
        : {
            Estimate: finiteValue(result.predictions[index]),
            Variance: finiteValue(result.variance[index]),
            'Standard error': finiteValue(Math.sqrt(result.variance[index]))
          },
    false,
    'counts' in result ? ['Estimate'] : ['Estimate', 'Variance']
  );
  const diagnostics =
    'heldOut' in result && checkPredictions(observations, result.heldOut, result.heldOutVariance);
  return {
    ...data,
    table: diagnostics ? diagnostics.table : undefined,
    summary: [
      {label: 'Supported cells', value: supported + ' / ' + grid.size},
      {label: 'Method', value: details},
      ...(diagnostics ? diagnostics.summary : []),
      ...('heldOut' in result
        ? [
            {label: 'Raster cells lacking support or valid settings', value: result.invalidCount},
            {label: 'Numerically unresolved raster cells', value: result.unresolvedCount},
            {label: 'Candidate-visit upper bound', value: result.candidateVisits}
          ]
        : []),
      ...(data.summary ?? [])
    ]
  };
}
