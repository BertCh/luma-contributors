// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {IDWInput, InterpolationSetup} from '@luma-contributors/react/interpolation';
import type {MapFeature} from '@luma-contributors/react/map';
import type {MapDataset, MapLayer} from '@luma-contributors/react/workspace';
import * as React from 'react';
import {getInlinePrecisionSummary, runInlineAnalysis} from './inline-analysis';
import {WebGPUNotice} from './gpu-fields';
import {
  describeGrid,
  hasDistinctCenters,
  inspectSamples,
  MAXIMUM_SAMPLES,
  packSamples,
  preparePointRows,
  type Samples
} from './point-samples';
import './point-surface.css';

const RESOLUTIONS = [24, 48, 72, 96];
type SurfaceLayer = Pick<MapLayer, 'features' | 'columns' | 'name' | 'source'> & {
  style: Pick<MapLayer['style'], 'field'>;
};

type Prediction = {estimates: Float32Array; counts: Uint32Array};

async function predict(
  samples: Samples,
  grid: InterpolationSetup,
  settings: IDWInput['settings'],
  signal: AbortSignal,
  publish: (result: Prediction) => void
) {
  const [{createIDWSession}, {Buffer}, {acquireSharedDevice}] = await Promise.all([
    import('@luma-contributors/react/interpolation'),
    import('@luma.gl/core/api'),
    import('@luma-contributors/react/workspace')
  ]);
  await runInlineAnalysis(
    signal,
    acquireSharedDevice,
    async (device, active, own) => {
      const usage = Buffer.STORAGE | Buffer.COPY_DST;
      const positions = device.createBuffer({data: samples.positions, usage});
      own(positions);
      const values = device.createBuffer({data: samples.values, usage});
      own(values);
      const session = await createIDWSession(device, grid);
      own(session);
      active.throwIfAborted();
      const result = session.run({positions, values, settings});
      const cells = grid.width * grid.height;
      const [estimates, counts] = await Promise.all([
        result.values.readAsync(0, cells * 4),
        result.counts.readAsync(0, cells * 4)
      ]);
      return {
        estimates: new Float32Array(estimates.buffer, estimates.byteOffset, cells),
        counts: new Uint32Array(counts.buffer, counts.byteOffset, cells)
      };
    },
    publish
  );
}

function createSurface(
  layer: Pick<MapLayer, 'name' | 'source'>,
  field: string,
  grid: InterpolationSetup,
  settings: IDWInput['settings'],
  result: Prediction
): MapDataset {
  const {width, height, bounds} = grid;
  const [west, south, east, north] = bounds;
  const longitude = (column: number) => west + (east - west) * (column / width);
  const latitude = (row: number) => north - (north - south) * (row / height);
  const metric = 'IDW · ' + field;
  const features: MapFeature[] = [];
  for (let index = 0; index < result.estimates.length; index++) {
    const estimate = result.estimates[index];
    if (!Number.isFinite(estimate) || !result.counts[index]) continue;
    const row = Math.floor(index / width);
    const column = index % width;
    const left = longitude(column);
    const right = longitude(column + 1);
    const top = latitude(row);
    const bottom = latitude(row + 1);
    features.push({
      type: 'Feature',
      id: index,
      geometry: {
        type: 'Polygon',
        coordinates: [
          [
            [left, bottom],
            [right, bottom],
            [right, top],
            [left, top],
            [left, bottom]
          ]
        ]
      },
      properties: {
        name: `Cell ${row + 1}, ${column + 1}`,
        [metric]: estimate,
        'Sample count': result.counts[index]
      }
    });
  }
  if (!features.length)
    throw new Error('No supported cell centers. Increase the radius or reduce the sample minimum.');
  return {
    name: metric,
    summary: [
      ...getInlinePrecisionSummary([metric]),
      {
        label: 'grid',
        value: JSON.stringify({
          width,
          height,
          spacing: [(east - west) / width, (north - south) / height],
          firstCenter: [longitude(0.5), latitude(0.5)],
          float32Bands: [metric]
        })
      }
    ],
    features,
    style: {field: metric, palette: 'Viridis', outline: false, opacity: 0.94},
    source: [
      `${layer.name} · ${grid.sampleCount} samples`,
      `WebGPU IDW · ${features.length} of ${width} × ${height} cells`,
      `${settings.searchRadius / 1000} km radius · power ${settings.power} · minimum ${settings.minimumNeighborCount}`,
      'Coordinates and observations packed as float32. Missing and overflowing observations excluded.',
      settings.taper === 'modified-shepard' ? 'Modified Shepard taper' : 'Hard cutoff',
      layer.source
    ]
      .filter(Boolean)
      .join(' · ')
  };
}

function WeightPreview({radius, power, fade}: {radius: number; power: number; fade: boolean}) {
  if (!(radius >= 0.01 && radius <= 20016)) return null;
  // The common radius factor cancels when normalizing these three illustrative weights.
  const fractions = [0.25, 0.5, 0.75];
  const weights = fractions.map(fraction => (1 / fraction - (fade ? 1 : 0)) ** power);
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  return (
    <figure className="point-surface-weights">
      <figcaption>Example weights for three samples</figcaption>
      {fractions.map((fraction, index) => {
        const percent = (100 * weights[index]) / total;
        const kilometers = fraction * radius;
        const meters = kilometers < 1;
        const distance = meters ? kilometers * 1000 : kilometers;
        return (
          <div key={fraction}>
            <span>
              {distance.toLocaleString(undefined, {maximumSignificantDigits: 4})}{' '}
              {meters ? 'm' : 'km'}
            </span>
            <span aria-hidden="true">
              <span style={{width: percent + '%'}} />
            </span>
            <strong>{percent < 0.1 ? '<0.1' : percent.toFixed(1)}%</strong>
          </div>
        );
      })}
    </figure>
  );
}

export function PointSurface({
  layer,
  rows,
  add
}: {
  layer: SurfaceLayer;
  rows: readonly number[];
  add: (dataset: MapDataset) => void;
}) {
  const [resolution, setResolution] = React.useState(48);
  const [radius, setRadius] = React.useState('75');
  const [minimumOverride, setMinimum] = React.useState<string>();
  const [power, setPower] = React.useState(2);
  const [fade, setFade] = React.useState(false);
  const [pending, setPending] = React.useState(false);
  const [error, setError] = React.useState('');
  const request = React.useRef<AbortController | null>(null);
  const gpu = Boolean(globalThis.navigator?.gpu);
  const pointRows = React.useMemo(
    () => preparePointRows(layer.features, rows),
    [layer.features, rows]
  );
  const [field, setField] = React.useState(
    () =>
      layer.columns.find(column => column.key === layer.style.field)?.key ?? layer.columns[0]?.key
  );
  const column = layer.columns.find(candidate => candidate.key === field);
  const selected = React.useMemo(
    () => (column && gpu ? inspectSamples(pointRows, column.values) : null),
    [column, gpu, pointRows]
  );
  const grid = selected?.bounds ? describeGrid(selected.bounds, selected.count, resolution) : null;
  const issueId = React.useId();
  const picker = (
    <label>
      Surface field
      <select
        value={field ?? ''}
        disabled={pending}
        onChange={event => setField(event.target.value)}
        aria-describedby={selected?.issue || !column ? issueId : undefined}
      >
        {!column && (
          <option value={field ?? ''} disabled>
            {field ?? 'Choose a numeric field'}
          </option>
        )}
        {layer.columns.map(candidate => (
          <option key={candidate.key} value={candidate.key}>
            {candidate.key}
          </option>
        ))}
      </select>
    </label>
  );
  const precision = selected && (
    <div role="status">
      {selected.missing > 0 && (
        <small>
          Skipped {selected.missing.toLocaleString()} {selected.missing === 1 ? 'row' : 'rows'}{' '}
          without finite observations.
        </small>
      )}
      {selected.overflow > 0 && (
        <small>
          Rows excluded because values exceed float32 range: {selected.overflow.toLocaleString()}
        </small>
      )}
      {selected.rounded > 0 && (
        <small>Rows with values rounded to float32: {selected.rounded.toLocaleString()}</small>
      )}
    </div>
  );
  const minimum = minimumOverride ?? String(Math.min(3, grid?.sampleCount ?? 3));
  const maximum = grid?.sampleCount ?? MAXIMUM_SAMPLES;
  const issue = !(Number(radius) >= 0.01 && Number(radius) <= 20016)
    ? 'Enter a search radius between 0.01 and 20,016 km.'
    : !Number.isInteger(Number(minimum)) || Number(minimum) < 1 || Number(minimum) > maximum
      ? `Enter a whole number of samples between 1 and ${maximum.toLocaleString()}.`
      : grid && !hasDistinctCenters(grid)
        ? 'Adjacent cell centers coincide at float32 precision. Lower the resolution or choose a wider area.'
        : '';

  React.useLayoutEffect(() => {
    setError('');
    setPending(false);
    return () => {
      request.current?.abort();
      request.current = null;
    };
  }, [selected, resolution, radius, minimum, power, fade]);

  if (!globalThis.navigator?.gpu) return <WebGPUNotice title="Point surface · WebGPU" />;
  if (!selected?.bounds || !grid)
    return (
      <div className="gis-form gis-statistics gis-point-surface">
        <strong>Point surface · WebGPU</strong>
        {picker}
        <small id={issueId} role="status">
          {selected?.issue ?? 'Choose a numeric field.'}
          {layer.columns.length > 1 && ' You can choose another field.'}
        </small>
        {precision}
      </div>
    );

  async function run(event: React.FormEvent) {
    event.preventDefault();
    if (!grid || !column || issue || request.current) return;
    const settings: IDWInput['settings'] = {
      power,
      searchRadius: Number(radius) * 1000,
      minimumNeighborCount: Number(minimum),
      taper: fade ? 'modified-shepard' : 'none'
    };
    const controller = new AbortController();
    request.current = controller;
    setPending(true);
    setError('');
    try {
      const input = packSamples(pointRows, column.values, grid.sampleCount);
      await predict(input, grid, settings, controller.signal, result =>
        add(createSurface(layer, column.key, grid, settings, result))
      );
    } catch (problem) {
      if (!controller.signal.aborted)
        setError(problem instanceof Error ? problem.message : String(problem));
    } finally {
      if (!controller.signal.aborted) {
        request.current = null;
        setPending(false);
      }
    }
  }

  return (
    <form className="gis-form gis-statistics gis-point-surface" onSubmit={run}>
      <strong>Point surface · WebGPU</strong>
      <small>
        Estimate values at cell centers by inverse distance weighting (IDW). Higher powers give
        nearby samples more influence.
      </small>
      {picker}
      <label>
        Grid resolution
        <select
          value={resolution}
          disabled={pending}
          onChange={event => setResolution(Number(event.target.value))}
        >
          {RESOLUTIONS.map(size => (
            <option key={size} value={size}>
              {size} cells on longer side
            </option>
          ))}
        </select>
      </label>
      <label>
        Search radius (km)
        <input
          type="number"
          required
          min="0.01"
          max="20016"
          step="any"
          value={radius}
          disabled={pending}
          onChange={event => setRadius(event.target.value)}
        />
      </label>
      <label>
        Minimum samples
        <input
          type="number"
          required
          min="1"
          max={maximum}
          step="1"
          value={minimum}
          disabled={pending}
          onChange={event => setMinimum(event.target.value)}
        />
      </label>
      <label>
        Distance power
        <select
          value={power}
          disabled={pending}
          onChange={event => setPower(Number(event.target.value))}
        >
          {[0, 1, 1.5, 2, 2.5, 3, 4].map(value => (
            <option key={value} value={value}>
              {value || '0 · Equal weights'}
            </option>
          ))}
        </select>
      </label>
      <label>
        <input
          type="checkbox"
          style={{width: 'auto'}}
          checked={fade}
          disabled={pending}
          onChange={event => setFade(event.target.checked)}
        />{' '}
        Fade at radius
      </label>
      <WeightPreview radius={Number(radius)} power={power} fade={fade} />
      <div role="status">
        <strong>
          {grid.sampleCount.toLocaleString()} samples → {grid.width} × {grid.height} grid
        </strong>
      </div>
      {precision}
      <small>
        Uses great-circle distances and float32 coordinates and observations. Each point in a
        multipoint repeats its value. Exact hits bypass the minimum. Only supported estimates and
        their sample counts become map cells.
      </small>
      {issue && <small role="status">{issue}</small>}
      <button type="submit" className="gis-primary" disabled={pending || Boolean(issue)}>
        {pending ? 'Interpolating…' : 'Interpolate surface'}
      </button>
      {error && <p role="alert">{error}</p>}
    </form>
  );
}
