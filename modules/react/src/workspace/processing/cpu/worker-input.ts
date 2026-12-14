// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import type {MapLayer} from '../../session';
import {isFieldActive} from '../parameters';
import type {ProcessingTool, ToolRun} from '../types';

type WorkerLayer = Pick<
  MapLayer,
  | 'bounds'
  | 'columns'
  | 'count'
  | 'dates'
  | 'features'
  | 'id'
  | 'keys'
  | 'kind'
  | 'labels'
  | 'name'
  | 'source'
  | 'style'
  | 'summary'
>;
export type WorkerInput = Pick<ToolRun, 'rows' | 'kind' | 'values' | 'outputLimits'> & {
  layer: WorkerLayer;
  layers: WorkerLayer[];
  projected: boolean;
  /** Coordinates needed to infer a point lattice, indexed by original row. */
  pointLattice?: readonly (number[] | null)[];
};

const POINT_LATTICE_TOOLS = new Set([
  'band-math',
  'drainage-network',
  'raster-change',
  'raster-contours',
  'raster-fill',
  'raster-focal',
  'raster-patches',
  'raster-zones',
  'stream-reaches',
  'terrain-derivatives'
]);

function projectLayer(layer: MapLayer, rows?: readonly number[]): WorkerLayer {
  function selectColumns(columns: MapLayer['columns']) {
    return rows
      ? columns.map(({key, values}) => ({key, values: rows.map(row => values[row])}))
      : columns;
  }
  return {
    id: layer.id,
    name: layer.name,
    source: layer.source,
    keys: layer.keys,
    columns: selectColumns(layer.columns),
    dates: selectColumns(layer.dates),
    labels: rows ? rows.map(row => layer.labels[row]) : layer.labels,
    kind: layer.kind,
    count: layer.count,
    style: layer.style,
    bounds: layer.bounds,
    summary: layer.summary?.filter(
      item =>
        item.label === 'grid' || item.label === 'float32Fields' || item.label === 'float32Rows'
    ),
    features: rows ? rows.map(row => layer.features[row]) : layer.features
  };
}

/** Keep source row indices. A separate bound layer is consumed in its original row order. */
export function projectWorkerInput(
  tool: Pick<ProcessingTool, 'id' | 'fields'>,
  run: ToolRun
): WorkerInput {
  const {layer, rows, kind, values, outputLimits} = run;
  const bindings = new Set(
    tool.fields
      .filter(field => field.type === 'layer' && isFieldActive(field, values))
      .map(field => values[field.key])
  );
  const selection =
    rows.length === layer.count && rows.every((row, index) => row === index) ? undefined : rows;
  const source = projectLayer(layer, selection);
  const pointLattice =
    selection &&
    kind === 'point' &&
    POINT_LATTICE_TOOLS.has(tool.id) &&
    !source.summary?.some(item => item.label === 'grid')
      ? layer.features.map(({geometry}) =>
          geometry.type === 'Point' ? geometry.coordinates : null
        )
      : undefined;
  return {
    layer: source,
    rows,
    kind,
    values,
    ...(outputLimits && {outputLimits}),
    projected: selection !== undefined,
    pointLattice,
    layers: [
      source,
      ...run.layers
        .filter(item => item.id !== layer.id && bindings.has(item.id))
        .map(item => projectLayer(item))
    ]
  };
}

/** Reconstruct original row indexing inside the worker from the packed selection. */
export function restoreWorkerInput(
  input: WorkerInput
): Pick<ToolRun, 'layer' | 'layers' | 'rows' | 'kind' | 'values' | 'outputLimits'> {
  const {projected, pointLattice, rows, kind, values, outputLimits} = input;
  const {count} = input.layer;
  function restoreRows<Value>(selected: readonly Value[], original: Value[] = []): Value[] {
    if (original.length < count) {
      // Grow the sparse result to its original logical length before placing selected rows.
      original[count - 1] = selected[0];
      delete original[count - 1];
    }
    for (const [index, row] of rows.entries()) original[row] = selected[index];
    return original;
  }
  function restoreColumns(columns: WorkerLayer['columns']) {
    return columns.map(({key, values}) => ({key, values: restoreRows(values)}));
  }
  const features = pointLattice?.map<MapFeature>(coordinates => ({
    type: 'Feature',
    properties: {},
    geometry: coordinates ? {type: 'Point', coordinates} : {type: 'MultiPoint', coordinates: []}
  }));
  const source: WorkerLayer = projected
    ? {
        ...input.layer,
        features: restoreRows(input.layer.features, features),
        columns: restoreColumns(input.layer.columns),
        dates: restoreColumns(input.layer.dates),
        labels: restoreRows(input.layer.labels)
      }
    : input.layer;
  // The wire format omits map display state. CPU implementations read analysis inputs only.
  const layer = source as MapLayer;
  const layers = input.layers.map(item => (item === input.layer ? layer : (item as MapLayer)));
  return {layer, layers, rows, kind, values, ...(outputLimits && {outputLimits})};
}
