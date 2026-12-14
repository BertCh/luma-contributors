// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readProcessing, saveProcessing, type ProcessingState} from './processing/history';
import {isCameraValid} from '../map/navigation';
import {type MapCamera} from '../map/projection';
import type {Basemap} from '../map/render';
import {
  filterRows,
  getTimeColumn,
  layerDocument,
  parseWorkspaceDocument,
  readLayerDocument,
  stringifyWorkspaceDocument,
  type Filters,
  type MapLayer
} from './session';

export type MapViewSettings = {
  camera: MapCamera;
  basemap: Basemap;
  showLabels: boolean;
  showGrid: boolean;
  comparison: string;
  split: number;
};

type WorkspaceSnapshot = {
  processing?: ProcessingState;
  layers: readonly MapLayer[];
  active: string;
  filters: Filters;
  selected: number | null;
};

/** Store indices into this document only. Controller IDs are local to each session. */
export function saveMapProject(
  {layers, active, filters, selected, processing}: WorkspaceSnapshot,
  view: MapViewSettings
) {
  const activeIndex = layers.findIndex(layer => layer.id === active);
  if (activeIndex === -1) throw new Error('Choose a layer before saving a project.');
  return stringifyWorkspaceDocument({
    type: 'luma-project',
    version: 1,
    map: layerDocument(layers),
    processing: processing && saveProcessing(processing, layers),
    activeIndex,
    filters: {
      ...filters,
      spatial: filters.spatial ? [...filters.spatial] : null,
      focus: filters.focus
        ? {label: filters.focus.label, indices: [...filters.focus.indices]}
        : null
    },
    selected,
    view
  });
}

function inRange(value: number, minimum: number, maximum: number) {
  return Number.isFinite(value) && value >= minimum && value <= maximum;
}

function readView(view: MapViewSettings, layer: MapLayer): MapViewSettings {
  if (
    !view?.camera ||
    !isCameraValid(view.camera) ||
    !['Light', 'Dark', 'Paper', 'None'].includes(view.basemap) ||
    typeof view.showLabels !== 'boolean' ||
    typeof view.showGrid !== 'boolean' ||
    !inRange(view.split, 0, 1) ||
    (view.comparison !== '' &&
      (!layer.style.field ||
        view.comparison === layer.style.field ||
        !layer.columns.some(column => column.key === view.comparison)))
  )
    throw new Error('Invalid project camera, basemap or comparison.');
  return view;
}

function isAttributeRuleValid(value: unknown): boolean {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const rule = value as Record<string, unknown>;
  if (typeof rule['field'] !== 'string') return false;
  const fields = Object.keys(rule);
  if (fields.some(field => field !== 'field' && field !== 'operator' && field !== 'value'))
    return false;
  switch (rule['operator']) {
    case 'missing':
    case 'present':
      return !Object.hasOwn(rule, 'value');
    case 'equals':
    case 'notEqual':
    case 'contains':
    case 'startsWith':
      return typeof rule['value'] === 'string';
    case 'below':
    case 'atMost':
    case 'above':
    case 'atLeast':
      return Number.isFinite(rule['value']);
    case 'between':
      return (
        Array.isArray(rule['value']) &&
        rule['value'].length === 2 &&
        rule['value'].every(Number.isFinite) &&
        rule['value'][0] <= rule['value'][1]
      );
    default:
      return false;
  }
}

function readFilters(
  filters: Omit<Filters, 'spatial' | 'focus'> & {
    spatial: number[] | null;
    focus?: {label: string; indices: number[]} | null;
  },
  layer: MapLayer
): Filters {
  function validRows(indices: number[]) {
    return (
      Array.isArray(indices) &&
      indices.every(index => Number.isInteger(index) && layer.features[index])
    );
  }
  if (
    typeof filters?.query !== 'string' ||
    typeof filters.timeField !== 'string' ||
    (filters.timeExact !== undefined && typeof filters.timeExact !== 'boolean') ||
    ((filters.time !== null || filters.timeField !== '') &&
      !getTimeColumn(layer, filters.timeField)) ||
    (filters.range !== null && !layer.columns.length) ||
    [filters.range, filters.time].some(
      bounds =>
        bounds !== null &&
        (!Array.isArray(bounds) ||
          bounds.length !== 2 ||
          !bounds.every(Number.isFinite) ||
          bounds[0] > bounds[1])
    ) ||
    (filters.category !== null &&
      (!Number.isInteger(filters.category) || !layer.encoding.classes[filters.category])) ||
    (filters.spatial !== null && !validRows(filters.spatial)) ||
    (filters.focus != null &&
      (typeof filters.focus.label !== 'string' || !validRows(filters.focus.indices))) ||
    (filters.attributes != null &&
      ((filters.attributes.match !== 'all' && filters.attributes.match !== 'any') ||
        !Array.isArray(filters.attributes.rules) ||
        !filters.attributes.rules.every(isAttributeRuleValid)))
  )
    throw new Error('Invalid project filters.');
  return {
    ...filters,
    spatial: filters.spatial === null ? null : new Set(filters.spatial),
    focus: filters.focus
      ? {label: filters.focus.label, indices: new Set(filters.focus.indices)}
      : null
  };
}

/** Validate the complete document before replacing the live workspace. */
export function loadMapProject(text: string, nextId?: () => string) {
  const document = parseWorkspaceDocument(text);
  if (
    document?.type !== 'luma-project' ||
    document.version !== 1 ||
    !Number.isInteger(document.activeIndex)
  )
    throw new Error('Choose a Luma project file.');
  const layers = readLayerDocument(document.map, nextId);
  const layer = layers[document.activeIndex];
  if (!layer) throw new Error('Missing active project layer.');
  const view = readView(document.view, layer);
  const filters = readFilters(document.filters, layer);
  // filterRows compiles and checks the attribute operators, fields and operands.
  const rows = filterRows(layer, filters);
  const selected: number | null = document.selected;
  if (selected !== null && !rows.includes(selected))
    throw new Error('Project selection is outside the filtered rows.');
  return {
    layers,
    active: layer.id,
    filters,
    rows,
    selected,
    view,
    processing: readProcessing(document.processing, layers)
  };
}
