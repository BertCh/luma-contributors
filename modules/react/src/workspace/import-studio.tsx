// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import {getFeatureBounds, type MapFeature} from '../map/features';
import {createMapStyle} from '../map/layers';
import {fitBounds} from '../map/projection';
import {renderMap, type MapContext} from '../map/render';
import {MapIcon} from '../map/toolbar';
import {DELIMITERS, prepareImport, type ImportPreview} from './import-preview';
import type {ImportMapping, ImportResponse} from './import-file';
import type {MapDataset} from './session';
import './import-studio.css';

type ImportStudioProps = {
  files: readonly File[];
  context?: MapContext;
  onImport: (datasets: MapDataset[]) => void;
  onClose: () => void;
};

type Draft = {
  index: number;
  file: File;
  name: string;
  mapping: ImportMapping;
  epsg: string;
  progress?: {fraction: number; message: string};
  confirmed?: boolean;
  preview?: ImportPreview;
  skipInvalid: boolean;
  error?: string;
};

function createDrafts(files: readonly File[]): Draft[] {
  return files.map((file, index) => ({
    index,
    file,
    mapping: {},
    epsg: '4326',
    name: file.name.replace(/\.[^.]+$/, '') || file.name,
    skipInvalid: false
  }));
}

function SpatialPreview({features, context}: {features: MapFeature[]; context?: MapContext}) {
  const canvas = React.useRef<HTMLCanvasElement>(null);
  const bounds = React.useMemo(() => getFeatureBounds(features), [features]);
  const geometry = React.useMemo(
    () => Array.from(new Set(features.map(feature => feature.geometry.type))).join(', '),
    [features]
  );
  React.useLayoutEffect(() => {
    const size = {width: 260, height: 120};
    const camera = fitBounds(bounds, size, 16);
    camera.zoom = Math.min(camera.zoom, 12);
    // Keep the inset responsive on large clouds. Bounds still cover every valid point.
    const stride = Math.ceil(features.length / 12000);
    renderMap(canvas.current!, {
      camera,
      context,
      size,
      basemap: 'Light',
      showGrid: !context,
      showLabels: Boolean(context),
      layers: [
        {
          id: 'import',
          features: stride === 1 ? features : features.filter((_, index) => index % stride === 0),
          fills: [],
          style: {...createMapStyle(), color: '#3455dc', size: 3, opacity: 0.82}
        }
      ]
    });
  }, [bounds, features, context]);
  const [west, south, east, north] = bounds;
  function degrees(start: number, end: number) {
    const format = (value: number) => Number(value.toFixed(5)) + '°';
    return start === end ? format(start) : format(start) + ' to ' + format(end);
  }
  return (
    <div className="gis-import-preview">
      <div>
        <canvas
          ref={canvas}
          width={520}
          height={240}
          role="img"
          aria-label="Valid features on map"
        />
        {context?.credit && <small>{context.credit}</small>}
        {features.length > 12000 && <small>Sampled preview · full extent</small>}
      </div>
      <div>
        <strong>
          {features.length.toLocaleString()} valid {features.length === 1 ? 'feature' : 'features'}
        </strong>
        <div>{geometry}</div>
        <dl>
          <dt>Longitude</dt>
          <dd>{degrees(west, east)}</dd>
          <dt>Latitude</dt>
          <dd>{degrees(south, north)}</dd>
        </dl>
      </div>
    </div>
  );
}

function displayValue(value: unknown) {
  if (value == null || value === '') return '—';
  return (typeof value === 'object' ? JSON.stringify(value) : String(value)).slice(0, 180);
}

function SampleTable({table, features}: ImportPreview) {
  const sample = features.slice(0, 4);
  const keys = table?.columns ?? [
    ...new Set(sample.flatMap(feature => Object.keys(feature.properties)))
  ];
  const columns = table ? keys : ['Geometry', ...keys];
  const rows = table
    ? table.data.slice(1, 5)
    : sample.map(feature => [feature.geometry.type, ...keys.map(key => feature.properties[key])]);
  if (!rows.length) return null;
  return (
    <div>
      <div className="gis-import-label">
        {table ? 'Source preview' : 'Valid features'} · {columns.length.toLocaleString()}{' '}
        {columns.length === 1 ? 'column' : 'columns'}
      </div>
      <div className="gis-import-table">
        <table aria-label="Sample data">
          <thead>
            <tr>
              {columns.map((column, index) => (
                <th
                  key={index}
                  scope="col"
                  data-mapped={column === table?.latitude || column === table?.longitude}
                >
                  {column || 'Unnamed field'}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={index}>
                {columns.map((_, position) => (
                  <td key={position} title={displayValue(row[position])}>
                    {displayValue(row[position])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ReviewFile({
  draft,
  context,
  onChange
}: {
  draft: Draft;
  context?: MapContext;
  onChange: (changes: Partial<Draft>) => void;
}) {
  const {preview, skipInvalid, name, progress, error} = draft;
  if (error) return <div role="alert">{error}</div>;
  if (!preview)
    return (
      <div className="gis-import-progress" role="status">
        {progress?.message ?? 'Queued'} ·{' '}
        {(draft.file.size / 1024).toLocaleString(undefined, {maximumFractionDigits: 1})} KB
        <progress aria-label="Import progress" max={1} value={progress?.fraction ?? 0} />
      </div>
    );
  const {table, delimiter, features, rejected, issues} = preview;
  const restart = (mapping: ImportMapping) =>
    onChange({
      mapping,
      preview: undefined,
      progress: undefined,
      confirmed: false,
      skipInvalid: false
    });
  const remap = (longitude: string, latitude: string) =>
    restart({...draft.mapping, longitude, latitude, delimiter});
  const projected = draft.mapping.epsg && draft.mapping.epsg !== '4326';
  return (
    <>
      <div className="gis-form gis-import-fields">
        <label>
          Layer name
          <input value={name} required onChange={event => onChange({name: event.target.value})} />
        </label>
        {delimiter && (
          <label>
            Delimiter
            <select
              aria-label="Delimiter"
              value={delimiter}
              onChange={event => restart({delimiter: event.target.value, epsg: draft.mapping.epsg})}
            >
              {Object.entries(DELIMITERS).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      {preview.details && (
        <div className="gis-import-info">
          {preview.details}
          {preview.confirmation && (
            <label>
              <input
                type="checkbox"
                checked={Boolean(draft.confirmed)}
                onChange={event => onChange({confirmed: event.target.checked})}
              />
              {preview.confirmation}
            </label>
          )}
        </div>
      )}
      {table && (
        <form
          className="gis-form gis-import-crs"
          onSubmit={event => {
            event.preventDefault();
            restart({
              ...draft.mapping,
              longitude: table.longitude,
              latitude: table.latitude,
              delimiter,
              epsg: draft.epsg
            });
          }}
        >
          <label>
            Source CRS · EPSG
            <input
              name="epsg"
              required
              pattern="[1-9][0-9]{2,5}"
              inputMode="numeric"
              value={draft.epsg}
              onChange={event => onChange({epsg: event.target.value})}
            />
          </label>
          <button
            disabled={draft.epsg === (draft.mapping.epsg ?? '4326')}
            type="submit"
            className="gis-action"
          >
            Apply CRS
          </button>
          <small>
            {draft.epsg === (draft.mapping.epsg ?? '4326')
              ? '4326 for longitude and latitude, 3857 for Web Mercator or a supported projected code.'
              : 'Apply the new EPSG code before importing.'}
          </small>
        </form>
      )}
      {table && (
        <div className="gis-form gis-import-coordinates">
          {(['longitude', 'latitude'] as const).map(axis => {
            const label =
              axis === 'longitude'
                ? projected
                  ? 'Easting'
                  : 'Longitude'
                : projected
                  ? 'Northing'
                  : 'Latitude';
            return (
              <label key={axis}>
                {label}
                <select
                  aria-label={label + ' column'}
                  value={table[axis]}
                  onChange={event =>
                    axis === 'longitude'
                      ? remap(event.target.value, table.latitude)
                      : remap(table.longitude, event.target.value)
                  }
                >
                  <option value="">Select column</option>
                  {table.columns.map(column => (
                    <option key={column}>{column}</option>
                  ))}
                </select>
              </label>
            );
          })}
          <button
            type="button"
            className="gis-action"
            onClick={() => remap(table.latitude, table.longitude)}
            disabled={!table.latitude || !table.longitude || table.longitude === table.latitude}
          >
            Swap axes
          </button>
        </div>
      )}
      {(preview.error || rejected > 0 || preview.hasUnnamedFields) && (
        <div className="gis-import-warning">
          <div role="status">
            {preview.error && <strong>{preview.error}</strong>}
            {preview.hasUnnamedFields && (
              <div>Unnamed fields are unavailable for styling and comparison.</div>
            )}
            {issues.length > 0 && (
              <ul>
                {issues.map((message, index) => (
                  <li key={index}>{message}</li>
                ))}
                {rejected > issues.length && (
                  <li>{(rejected - issues.length).toLocaleString()} more invalid records</li>
                )}
              </ul>
            )}
          </div>
          {features.length > 0 && rejected > 0 && (
            <label>
              <input
                type="checkbox"
                checked={skipInvalid}
                onChange={event => onChange({skipInvalid: event.target.checked})}
              />
              Skip {rejected.toLocaleString()} invalid {rejected === 1 ? 'record' : 'records'} in
              this file
            </label>
          )}
        </div>
      )}
      {features.length > 0 && <SpatialPreview features={features} context={context} />}
      <SampleTable {...preview} />
    </>
  );
}

export function ImportStudio({files, context, onImport, onClose}: ImportStudioProps) {
  const [queue, setQueue] = React.useState(() => createDrafts(files));
  const [selected, setSelected] = React.useState(0);
  const active = queue[selected];
  const batch = React.useRef(files);
  React.useEffect(() => {
    if (batch.current === files) return;
    batch.current = files;
    setQueue(createDrafts(files));
    setSelected(0);
  }, [files]);

  // One worker at a time. Removing a file, changing the mapping, or closing the dialog
  // terminates even a synchronous decoder. Ignore messages for superseded mappings.
  const pending = queue.find(draft => !draft.preview && !draft.error);
  const file = pending?.file;
  const mapping = pending?.mapping;
  React.useEffect(() => {
    if (!file || !mapping) return;
    let cancelled = false;
    const update = (changes: Partial<Draft>) => {
      if (!cancelled)
        setQueue(current =>
          current.map(draft =>
            draft.file === file && draft.mapping === mapping ? {...draft, ...changes} : draft
          )
        );
    };
    let worker: Worker | undefined;
    try {
      worker = new Worker(new URL('./import-worker.ts', import.meta.url), {type: 'module'});
      worker.onmessage = ({data}: MessageEvent<ImportResponse>) => {
        update('fraction' in data ? {progress: data} : data);
      };
      worker.onerror = event =>
        update({error: event.message || 'Could not start the local import worker.'});
      worker.onmessageerror = () => update({error: 'Could not transfer the file preview.'});
      worker.postMessage({file, mapping});
    } catch (error) {
      update({error: error instanceof Error ? error.message : String(error)});
    }
    return () => {
      cancelled = true;
      worker?.terminate();
    };
  }, [file, mapping]);

  const prepared = queue.map(({file, name, preview, skipInvalid, confirmed, epsg, mapping}) =>
    preview?.table && epsg !== (mapping.epsg ?? '4326')
      ? undefined
      : prepareImport(file.name, name, preview, skipInvalid, confirmed)
  );
  const ready = prepared.filter(dataset => dataset !== undefined);
  const multiple = queue.length > 1;
  return (
    <div className="gis-import">
      <header>
        <div>
          <h2>Import data</h2>
          <small>
            Files stay in this browser. Review coordinates and source fields before import.
          </small>
        </div>
        <button type="button" className="gis-action" aria-label="Close import" onClick={onClose}>
          <MapIcon name="close" size={19} />
        </button>
      </header>
      <div className="gis-import-body">
        {multiple && (
          <div className="gis-import-queue" role="group" aria-label="Files to import">
            {queue.map((draft, index) => (
              <button
                key={draft.index}
                type="button"
                aria-pressed={index === selected}
                onClick={() => setSelected(index)}
              >
                <span>{draft.file.name}</span>
                <small>
                  {prepared[index] ? 'Ready' : draft.preview || draft.error ? 'Review' : 'Reading…'}
                </small>
              </button>
            ))}
          </div>
        )}
        {active && (
          <>
            <div className="gis-line">
              <strong>{active.file.name}</strong>
              {multiple && (
                <button
                  type="button"
                  className="gis-action"
                  onClick={() => {
                    setSelected(Math.min(queue.length - 2, selected));
                    setQueue(current => current.filter(draft => draft.index !== active.index));
                  }}
                >
                  Remove file
                </button>
              )}
            </div>
            <ReviewFile
              key={active.index}
              draft={active}
              context={context}
              onChange={changes =>
                setQueue(current =>
                  current.map(draft =>
                    draft.index === active.index ? {...draft, ...changes} : draft
                  )
                )
              }
            />
          </>
        )}
      </div>
      <footer>
        <small role="status">
          {ready.length} of {queue.length} ready
        </small>
        <button type="button" className="gis-action" onClick={onClose}>
          Cancel
        </button>
        <button
          type="button"
          className="gis-primary"
          disabled={!ready.length || ready.length !== queue.length}
          onClick={() => onImport(ready)}
        >
          {multiple ? 'Import ' + queue.length + ' layers' : 'Import layer'}
        </button>
      </footer>
    </div>
  );
}
