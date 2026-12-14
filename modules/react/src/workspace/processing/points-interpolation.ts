// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {acquireSharedDevice} from './gpu/device';
import type {VariogramModelType} from '@luma-contributors/analysis/dataframe-analysis';
import {destroyResources, rollbackResources, type OwnedResource} from '../../core/resources';
import {submitSurface, surfaceLink} from './gpu/surface';
import type {IDWInput, KrigingInput, KrigingResult} from '../../interpolation/session';
import {measureDistance} from '../../map/projection';
import type {MapDataset} from '../session';
import {readFloat32Buffer, readUint32Buffer} from './gpu/pack';
import {
  collectObservations,
  createPointGrid,
  gridResult,
  yieldPointWork,
  type Observation,
  type PointGrid
} from './points-grid';
import type {ToolInput, ToolRun, ToolValues} from './types';

// Keep only the last selected field per immutable row snapshot. Changing power, radius or
// neighborhood size need not re-extract float32 locations or scan a wide input table.
const selectedSamples = new WeakMap<
  readonly number[],
  {
    layer: ToolInput['layer'];
    field: string;
    sample: ReturnType<typeof collectObservations>;
  }
>();

function getSamples({layer, rows}: ToolInput, field: string) {
  const cached = selectedSamples.get(rows);
  if (cached?.layer === layer && cached.field === field) return cached.sample;
  if (!field) throw new Error('Choose a numeric observation.');
  const sample = collectObservations(layer, rows, {field, gpu: true});
  selectedSamples.set(rows, {layer, field, sample});
  return sample;
}

const MAXIMUM_KRIGING_CANDIDATE_VISITS = 100_000_000;

/** Match the packed geographic grid corners and the center arithmetic of each interpolator. */
export function validateInterpolationGrid(
  {
    bounds: [west, south, east, north],
    width,
    height
  }: Pick<PointGrid, 'bounds' | 'width' | 'height'>,
  kriging: boolean
) {
  const packedWest = Math.fround(west);
  const packedEast = Math.fround(west + ((east - west) / width) * width);
  const packedNorth = Math.fround(north);
  const packedSouth = Math.fround(north + ((south - north) / height) * height);

  function hasDistinctCenters(start: number, end: number, count: number) {
    const step = Math.fround(Math.fround(end - start) / count);
    if (!Number.isFinite(step) || step === 0) return false;
    let previous = Math.fround(start + Math.fround(step / 2));
    for (let index = 1; index < count; index++) {
      const center = Math.fround(start + Math.fround((index + 0.5) * step));
      if (center === previous) return false;
      previous = center;
    }
    return true;
  }

  const [rowStart, rowEnd] = kriging ? [packedNorth, packedSouth] : [packedSouth, packedNorth];
  if (
    !hasDistinctCenters(packedWest, packedEast, width) ||
    !hasDistinctCenters(rowStart, rowEnd, height)
  )
    throw new RangeError(
      'Interpolation grid cells share a center at float32 precision. Choose a coarser resolution or a larger extent.'
    );
}

function checkKrigingWork(sampleCount: number, cellCount: number) {
  // A wrapped geographic search can visit every indexed sample for each raster cell and
  // each leave-one-out query. The nearest-neighbor limit only bounds the solve.
  const candidateVisits = sampleCount * (cellCount + sampleCount);
  if (candidateVisits > MAXIMUM_KRIGING_CANDIDATE_VISITS)
    throw new RangeError(
      `Kriging could visit ${candidateVisits.toLocaleString()} candidates, above the ` +
        `${MAXIMUM_KRIGING_CANDIDATE_VISITS.toLocaleString()} visit limit for the grid and ` +
        'leave-one-out validation. Filter the sample or use a coarser grid.'
    );
  return candidateVisits;
}

export function checkInterpolation(input: ToolInput, values: ToolValues, kriging = false) {
  try {
    const {observations} = getSamples(input, String(values['field']));
    const grid = createPointGrid(observations, Number(values['resolution']));
    validateInterpolationGrid(grid, kriging);
    if (kriging) checkKrigingWork(observations.length, grid.size);
    if (observations.length < Number(values['minimum']))
      return 'Reduce the sample minimum to ' + observations.length + ' or fewer.';
    if (
      values['manual'] === false &&
      !observations.some(item => item.value !== observations[0].value)
    )
      return 'Choose varying observations or supply a manual variogram.';
    return undefined;
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
}

type Variogram = KrigingInput['settings']['variogram'];
const MODELS: VariogramModelType[] = ['exponential', 'spherical', 'gaussian'];

/** Bound the fit only. All measurements remain in the GPU index and cross-validation. */
export async function fitPointVariogram(observations: Observation[], run: ToolRun) {
  const sampleCount = Math.min(observations.length, 512);
  const sample = Array.from(
    {length: sampleCount},
    (_, index) => observations[Math.floor((index * observations.length) / sampleCount)]
  );
  const pairs: {distance: number; semivariance: number}[] = [];
  let longest = 0;
  for (const [index, first] of sample.entries()) {
    if (index % 128 === 0)
      await yieldPointWork(run, (0.2 * index) / sampleCount, 'Estimating semivariance');
    for (let other = index + 1; other < sampleCount; other++) {
      const second = sample[other];
      const distance = measureDistance([first.point, second.point]);
      if (distance === 0) continue;
      longest = Math.max(longest, distance);
      pairs.push({distance, semivariance: (first.value - second.value) ** 2 / 2});
    }
  }
  const distances = new Float64Array(16);
  const semivariances = new Float64Array(16);
  const pairCounts = new Uint32Array(16);
  for (const {distance, semivariance} of pairs) {
    const bin = Math.min(15, Math.floor((16 * distance) / longest));
    pairCounts[bin]++;
    distances[bin] += (distance - distances[bin]) / pairCounts[bin];
    semivariances[bin] += (semivariance - semivariances[bin]) / pairCounts[bin];
  }
  if (pairCounts.filter(Boolean).length < 3 || !semivariances.some(value => value > 0))
    throw new Error(
      'Fitting needs varying values and at least three occupied distance bins. Supply a manual variogram instead.'
    );
  const {fitVariogramModelWithDiagnostics} = await import(
    '@luma-contributors/analysis/dataframe-analysis'
  );
  run.signal.throwIfAborted();
  const [best] = MODELS.map(model =>
    fitVariogramModelWithDiagnostics(
      {distances, semivariances, pairCounts},
      {model, weighting: 'pairs'}
    )
  ).sort((first, second) => first.model.residual - second.model.residual);
  const {nugget, sill, range} = best.model;
  const weak = !best.converged || range > Math.max(...distances) || sill < 0.01 * (sill + nugget);
  return {
    variogram: best.model as Variogram,
    note: 'Fit on ' + sampleCount + ' samples' + (weak ? ' · weakly identified' : '')
  };
}

async function predict(
  run: ToolRun,
  observations: Observation[],
  grid: PointGrid,
  variogram?: Variogram
) {
  const {values, progress, device: sharedDevice} = run;
  const [{createIDWSession, createKrigingSession}, {Buffer}] = await Promise.all([
    import('../../interpolation/session'),
    import('@luma.gl/core/api')
  ]);
  run.signal.throwIfAborted();
  const sampleCount = observations.length;
  const setup = {
    width: grid.width,
    height: grid.height,
    bounds: grid.bounds,
    sampleCount,
    geographic: true
  };
  const settings = {
    searchRadius: Number(values['radius']) * 1000,
    minimumNeighborCount: Number(values['minimum'])
  };
  if (settings.minimumNeighborCount > sampleCount)
    throw new Error('Reduce the sample minimum to ' + sampleCount + ' or fewer.');
  const coordinates = new Float32Array(sampleCount * 2);
  observations.forEach(({point}, index) => coordinates.set(point, 2 * index));
  const lease = sharedDevice
    ? {device: sharedDevice, release() {}, signal: undefined}
    : await acquireSharedDevice(run.signal);
  const {device} = lease;
  const resources: OwnedResource[] = [{destroy: () => lease.release()}];
  const signal = lease.signal ? AbortSignal.any([run.signal, lease.signal]) : run.signal;
  async function runPrediction() {
    signal.throwIfAborted();
    const usage = Buffer.STORAGE | Buffer.COPY_DST;
    const positions = device.createBuffer({usage, data: coordinates});
    resources.push(positions);
    const measurements = device.createBuffer({
      usage,
      data: Float32Array.from(observations, item => item.value)
    });
    resources.push(measurements);
    const input = {positions, values: measurements};
    const link = grid.width >= 3 && grid.height >= 3 ? run[surfaceLink] : undefined;
    progress?.(0.35, 'Preparing WebGPU');
    if (variogram) {
      const neighborCount = Number(values['neighbors']);
      const session = await createKrigingSession(device, {
        ...setup,
        maximumNeighborCount: neighborCount,
        diagnostics: true,
        crossValidation: true
      });
      resources.push(session);
      signal.throwIfAborted();
      progress?.(0.65, 'Predicting surface and checking held-out observations');
      signal.throwIfAborted();
      const frame = {...input, settings: {...settings, neighborCount, variogram}};
      const result: KrigingResult = link
        ? await submitSurface(link, device, signal, encoder => session.encode(encoder, frame))
        : session.run(frame);
      const validation = result.crossValidation!;
      const predictions = await readFloat32Buffer(result.values, signal, grid.size);
      const variance = await readFloat32Buffer(result.variance, signal, grid.size);
      const heldOut = await readFloat32Buffer(validation.predictions, signal, sampleCount);
      const heldOutVariance = await readFloat32Buffer(validation.variance, signal, sampleCount);
      const status = result.status && {
        invalidCount: (await readUint32Buffer(result.status.invalidCount, signal, 1))[0],
        unresolvedCount: (await readUint32Buffer(result.status.unresolvedCount, signal, 1))[0]
      };
      return {predictions, variance, heldOut, heldOutVariance, status};
    }
    const session = await createIDWSession(device, setup);
    resources.push(session);
    signal.throwIfAborted();
    progress?.(0.65, 'Interpolating sample values');
    signal.throwIfAborted();
    const frame: IDWInput = {
      ...input,
      settings: {
        ...settings,
        power: Number(values['power']),
        taper: values['fade'] ? 'modified-shepard' : 'none'
      }
    };
    const result = link
      ? await submitSurface(link, device, signal, encoder => session.encode(encoder, frame))
      : session.run(frame);
    const predictions = await readFloat32Buffer(result.values, signal, grid.size);
    const counts = await readUint32Buffer(result.counts, signal, grid.size);
    return {predictions, counts};
  }
  const result = await runPrediction().catch(error =>
    rollbackResources('Point interpolation', resources, error, 'prediction')
  );
  destroyResources('Point interpolation', resources);
  signal.throwIfAborted();
  return result;
}

const finite = (value: number) => (Number.isFinite(value) ? value : null);
const concise = (value: number) =>
  Number.isFinite(value) ? Number(value.toPrecision(5)) : 'Unavailable';

export function checkPredictions(
  observations: Observation[],
  predictions: Float32Array,
  variance: Float32Array
) {
  let valid = 0;
  let standardized = 0;
  let bias = 0;
  let squares = 0;
  let standardizedBias = 0;
  let standardizedSquares = 0;
  const table = observations.map(({row, point, value}, index) => {
    const prediction = predictions[index];
    const error = value - prediction;
    const score = variance[index] > 0 ? error / Math.sqrt(variance[index]) : NaN;
    if (Number.isFinite(error)) {
      valid++;
      bias += error;
      squares += error ** 2;
    }
    if (Number.isFinite(score)) {
      standardized++;
      standardizedBias += score;
      standardizedSquares += score ** 2;
    }
    return {
      'Input row': row + 1,
      Longitude: point[0],
      Latitude: point[1],
      Observed: value,
      'Held-out estimate': finite(prediction),
      Variance: finite(variance[index]),
      Error: finite(error),
      'Standardized error': finite(score)
    };
  });
  return {
    table,
    summary: [
      {label: 'Held-out predictions', value: valid + ' / ' + observations.length},
      {label: 'Mean error', value: concise(bias / valid)},
      {label: 'Root mean square error', value: concise(Math.sqrt(squares / valid))},
      {label: 'Standardized errors', value: standardized},
      {label: 'Mean standardized error', value: concise(standardizedBias / standardized)},
      {
        label: 'RMS standardized error (target 1)',
        value: concise(Math.sqrt(standardizedSquares / standardized))
      }
    ]
  };
}

export async function interpolatePoints(run: ToolRun, kriging: boolean): Promise<MapDataset> {
  run.signal.throwIfAborted();
  const {values} = run;
  const field = String(values['field']);
  const {observations, skipped} = getSamples(run, field);
  const grid = createPointGrid(observations, Number(values['resolution']));
  validateInterpolationGrid(grid, kriging);
  const candidateVisits = kriging ? checkKrigingWork(observations.length, grid.size) : undefined;
  const fitted = kriging
    ? !values['manual']
      ? await fitPointVariogram(observations, run)
      : {
          variogram: {
            model: values['model'] as VariogramModelType,
            range: Number(values['range']) * 1000,
            sill: Number(values['sill']),
            nugget: Number(values['nugget'])
          },
          note: 'Manual model'
        }
    : undefined;
  const result = await predict(run, observations, grid, fitted?.variogram);
  run.signal.throwIfAborted();
  const supported = result.predictions.reduce(
    (count, value) => count + Number(Number.isFinite(value)),
    0
  );
  const status = result.status;
  if (!supported && status?.unresolvedCount)
    throw new Error(
      `No supported raster predictions. ${status.unresolvedCount} cells had numerically unresolved kriging systems. ` +
        'Review closely spaced sites, the nugget and the variogram range.' +
        (status.invalidCount
          ? ` ${status.invalidCount} cells lacked support or had invalid settings. Check the search radius and minimum neighbors.`
          : '')
    );
  if (!supported && kriging && !status)
    throw new Error(
      'No supported raster predictions. Check neighborhood support and variogram settings, including the nugget and range.'
    );
  if (!supported)
    throw new Error(
      'No supported predictions. Increase the radius, reduce the minimum, or review the sample distribution.'
    );
  const model = fitted?.variogram;
  const details = model
    ? [
        fitted?.note,
        model.model,
        'range ' + concise(model.range / 1000) + ' km',
        'sill ' + concise(model.sill),
        'nugget ' + concise(model.nugget),
        values['neighbors'] + ' nearest'
      ].join(' · ')
    : 'power ' + values['power'] + (values['fade'] ? ' · modified Shepard' : '');
  const name = (kriging ? 'Kriging' : 'IDW') + ' · ' + field;
  const data = gridResult(
    grid,
    run,
    name,
    'Estimate',
    [
      name,
      'WebGPU',
      observations.length + ' samples',
      skipped + ' skipped',
      values['radius'] + ' km radius',
      'minimum ' + values['minimum'],
      details
    ].join(' · '),
    (index): Record<string, number | null> =>
      result.counts
        ? {Estimate: finite(result.predictions[index]), 'Sample count': result.counts[index]}
        : {
            Estimate: finite(result.predictions[index]),
            Variance: finite(result.variance[index]),
            'Standard error': finite(Math.sqrt(result.variance[index]))
          },
    false,
    result.counts ? ['Estimate'] : ['Estimate', 'Variance']
  );
  const diagnostics =
    result.heldOut && checkPredictions(observations, result.heldOut, result.heldOutVariance);
  return {
    ...data,
    table: diagnostics?.table,
    summary: [
      {label: 'Supported cells', value: supported + ' / ' + grid.size},
      {label: 'Method', value: details},
      ...(diagnostics?.summary ?? []),
      ...(status
        ? [
            {label: 'Raster cells lacking support or valid settings', value: status.invalidCount},
            {label: 'Numerically unresolved raster cells', value: status.unresolvedCount}
          ]
        : []),
      ...(candidateVisits === undefined
        ? []
        : [{label: 'Candidate-visit upper bound', value: candidateVisits}]),
      ...(data.summary ?? [])
    ]
  };
}
