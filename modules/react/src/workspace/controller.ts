// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {NaturalBreaksError} from '../charts/distribution';
import type {MapFeature} from '../map/features';
import {validateMapStyle, type MapStyle} from '../map/style';
import {createMapBrush} from './gpu-filter-brush';
import {indexTimeRows} from './panels';
import {matchesRunSource, newProcessingState, type ProcessingState} from './processing/history';
import {loadMapProject} from './project';
import {
  checkWorkspaceDocumentSize,
  createLayer,
  DEFAULT_FILTERS,
  encode,
  filterRows,
  LayerCellBudgetError,
  loadLayers,
  resolveWorkspaceTimeRange,
  snapshotFilters,
  type Filters,
  type Interval,
  type MapDataset,
  type MapLayer
} from './session';

type ProcessingSource = {layerId: string; dataVersion: MapLayer['dataVersion']};
type ProcessingSources = ReadonlyMap<string, ProcessingSource>;

type Project = {
  /** Changes whenever a different project replaces this one. Consent and editors reset on change. */
  projectGeneration: number;
  processing: ProcessingState;
  processingSources: ProcessingSources;
  layers: readonly MapLayer[];
  active: string;
  filters: Filters;
  selected: number | null;
  rows: readonly number[];
};
type History = {
  present: Project;
  past: Project[];
  future: Project[];
  drawError?: string;
  styleError?: string;
};
type Action =
  | {type: 'processing'; update: React.SetStateAction<ProcessingState>}
  | {type: 'add'; layer: MapLayer; sourceId?: string}
  | {type: 'restore'; layers: MapLayer[]; generation: number}
  | {
      type: 'project';
      snapshot: Omit<Project, 'projectGeneration' | 'processingSources'>;
      generation: number;
    }
  | {type: 'batch'; layers: MapLayer[]}
  | {type: 'draw'; feature: MapFeature; id: string}
  | {type: 'activate' | 'focus' | 'toggle' | 'remove'; id: string}
  | {type: 'rename'; id: string; name: string}
  | {type: 'move'; id: string; direction: -1 | 1}
  | {type: 'style'; id: string; style: MapStyle}
  | {type: 'select'; id: string; row: number | null}
  | {
      type: 'filter';
      id: string;
      change: Partial<Filters>;
      resolved?: {layer: MapLayer; filters: Filters; rows: readonly number[]};
    }
  | {type: 'undo' | 'redo'};

function openLayer(
  layers: readonly MapLayer[],
  layer = layers[0],
  processing = newProcessingState(),
  projectGeneration = 0,
  processingSources: ProcessingSources = new Map()
): Project {
  return {
    projectGeneration,
    processing,
    processingSources,
    layers,
    active: layer?.id ?? '',
    selected: null,
    filters: DEFAULT_FILTERS,
    rows: layer ? filterRows(layer) : []
  };
}

export function createWorkspaceState(datasets: readonly MapDataset[]): History {
  const layers = datasets.map((dataset, index) => createLayer(dataset, String(index + 1)));
  return {present: openLayer(layers), past: [], future: []};
}

type FilterPopulation = {
  filters: Omit<Filters, 'time' | 'timeField' | 'timeExact'>;
  rows: readonly number[];
  timeIndex?: {field: string; select: ReturnType<typeof indexWorkspaceTimeRows>};
};

const filterPopulations = new WeakMap<MapLayer, FilterPopulation>();

/** Reuse the same precision-aware timeline selection for the map and reference population. */
export function indexWorkspaceTimeRows(
  layer: MapLayer,
  rows: readonly number[],
  field: string | undefined
) {
  let select: ReturnType<typeof indexTimeRows> | undefined;
  return (window: Interval, exact?: boolean) => {
    const time =
      field === undefined ? undefined : resolveWorkspaceTimeRange(layer, field, window, exact);
    if (!time) return [];
    select ??= indexTimeRows(rows, time.values);
    return select(time.bounds, time.exact);
  };
}

function filterWorkspaceRows(layer: MapLayer, {time, timeField, timeExact, ...filters}: Filters) {
  let population = filterPopulations.get(layer);
  if (
    !population ||
    population.filters.range !== filters.range ||
    population.filters.spatial !== filters.spatial ||
    population.filters.focus !== filters.focus ||
    population.filters.category !== filters.category ||
    population.filters.query !== filters.query ||
    population.filters.attributes !== filters.attributes
  ) {
    population = {filters, rows: filterRows(layer, filters)};
    filterPopulations.set(layer, population);
  }
  if (!time) return population.rows;
  if (population.timeIndex?.field !== timeField) {
    population.timeIndex = {
      field: timeField,
      select: indexWorkspaceTimeRows(layer, population.rows, timeField)
    };
  }
  return population.timeIndex.select(time, timeExact);
}

function filterProject(
  project: Project,
  layer: MapLayer,
  change: Partial<Filters>,
  resolved?: readonly number[]
): Project {
  const filters = {...project.filters, ...snapshotFilters(change)};
  const rows = resolved ?? filterWorkspaceRows(layer, filters);
  const selected =
    project.selected !== null && rows.includes(project.selected) ? project.selected : null;
  return {...project, filters, rows, selected};
}

function getProcessingSources(
  {layers, processing}: Pick<Project, 'layers' | 'processing'>,
  previous: ProcessingSources
): ProcessingSources {
  const sources = new Map<string, ProcessingSource>();
  for (const record of processing.history) {
    const known = previous.get(record.id);
    if (known && (!record.layerId || record.layerId === known.layerId)) {
      sources.set(record.id, known);
      continue;
    }
    const layer = layers.find(layer => layer.id === record.layerId);
    if (layer && matchesRunSource(record, layer))
      sources.set(record.id, {layerId: layer.id, dataVersion: layer.dataVersion});
  }
  return sources;
}

function bindProcessing(project: Project): Project {
  const {processing, processingSources, layers} = project;
  let changed = false;
  const history = processing.history.map(record => {
    const source = processingSources.get(record.id);
    const layer = source && layers.find(layer => layer.id === source.layerId);
    const layerId = layer && source?.dataVersion === layer.dataVersion ? layer.id : '';
    if (layerId === record.layerId) return record;
    changed = true;
    return {...record, layerId};
  });
  return changed ? {...project, processing: {...processing, history}} : project;
}

export function reduceWorkspace(state: History, action: Action): History {
  const {present, past, future} = state;
  const {layers, active} = present;
  function commit(next: Project): History {
    return {present: bindProcessing(next), past: [...past.slice(-24), present], future: []};
  }
  function open(layers: readonly MapLayer[], layer = layers[0]) {
    return openLayer(
      layers,
      layer,
      present.processing,
      present.projectGeneration,
      present.processingSources
    );
  }
  switch (action.type) {
    case 'processing': {
      // Analysis settings belong to a project, independently of undoing a layer edit.
      const processing =
        typeof action.update === 'function' ? action.update(present.processing) : action.update;
      const processingSources = getProcessingSources(
        {layers, processing},
        present.processingSources
      );
      const update = (snapshot: Project) =>
        snapshot.projectGeneration === present.projectGeneration
          ? bindProcessing({...snapshot, processing, processingSources})
          : snapshot;
      return {present: update(present), past: past.map(update), future: future.map(update)};
    }
    case 'undo':
      return past.length
        ? {present: past[past.length - 1], past: past.slice(0, -1), future: [...future, present]}
        : state;
    case 'redo':
      return future.length
        ? {
            present: future[future.length - 1],
            past: [...past, present],
            future: future.slice(0, -1)
          }
        : state;
    case 'project':
      return commit({
        ...action.snapshot,
        projectGeneration: action.generation,
        processingSources: getProcessingSources(action.snapshot, new Map())
      });
    case 'batch':
      return commit(open([...action.layers, ...layers]));
    case 'restore':
      return commit(openLayer(action.layers, undefined, undefined, action.generation));
    case 'add': {
      const previous = action.sourceId
        ? layers.map(layer => (layer.id === action.sourceId ? {...layer, visible: false} : layer))
        : layers;
      return commit(open([action.layer, ...previous]));
    }
    case 'draw': {
      const existing = layers.find(layer => layer.isSketch);
      try {
        const drawing = createLayer(
          {
            name: existing?.name ?? 'Sketches',
            source: 'Map drawing',
            features: [...(existing?.features ?? []), action.feature],
            style: existing?.style ?? {field: '', color: '#f05b32', size: 5, opacity: 0.8}
          },
          existing?.id ?? action.id
        );
        return commit({
          ...open([{...drawing, isSketch: true}, ...layers.filter(layer => layer !== existing)]),
          selected: drawing.count - 1
        });
      } catch (problem) {
        if (problem instanceof LayerCellBudgetError) return {...state, drawError: problem.message};
        throw problem;
      }
    }
  }
  const index = layers.findIndex(item => item.id === action.id);
  const layer = layers[index];
  if (!layer) return state;
  function replace(next: MapLayer) {
    return {...present, layers: layers.map(item => (item === layer ? next : item))};
  }
  switch (action.type) {
    case 'focus': {
      // Put a previously hidden source above its results so it is visible and pickable again.
      const first = {...layer, visible: true};
      const ordered = [first, ...layers.filter(item => item !== layer)];
      return commit(active === layer.id ? {...present, layers: ordered} : open(ordered, first));
    }
    case 'activate':
      return active === layer.id ? state : {...state, present: open(layers, layer)};
    case 'select':
      if (
        active !== layer.id ||
        action.row === present.selected ||
        (action.row !== null && !present.rows.includes(action.row))
      )
        return state;
      return {...state, present: {...present, selected: action.row}};
    case 'filter': {
      if (active !== layer.id) return state;
      const {resolved} = action;
      // A queued React action can change the source before this one is reduced.
      const rows =
        resolved?.layer === layer && resolved.filters === present.filters
          ? resolved.rows
          : undefined;
      return {...state, present: filterProject(present, layer, action.change, rows)};
    }
    case 'toggle':
      return commit(replace({...layer, visible: !layer.visible}));
    case 'remove': {
      const remaining = layers.filter(item => item !== layer);
      return commit(active === layer.id ? open(remaining) : {...present, layers: remaining});
    }
    case 'rename': {
      const name = action.name.trim();
      return !name || name === layer.name ? state : commit(replace({...layer, name}));
    }
    case 'move': {
      const target = index + action.direction;
      if (!layers[target]) return state;
      const reordered = layers.slice();
      reordered.splice(index, 1);
      reordered.splice(target, 0, layer);
      return commit({...present, layers: reordered});
    }
    case 'style': {
      let style: MapStyle;
      try {
        style = validateMapStyle({...action.style});
      } catch (problem) {
        if (problem instanceof TypeError || problem instanceof RangeError)
          return {...state, styleError: problem.message};
        throw problem;
      }
      if (style.field && !layer.columns.some(column => column.key === style.field))
        return {...state, styleError: `Unknown numeric style field: ${style.field}.`};
      const previous = layer.style;
      const fieldChanged = style.field !== previous.field;
      const classificationChanged =
        fieldChanged || style.classes !== previous.classes || style.method !== previous.method;
      const recolor =
        classificationChanged ||
        style.palette !== previous.palette ||
        style.reversed !== previous.reversed ||
        style.color !== previous.color;
      let encoding = layer.encoding;
      if (recolor) {
        try {
          encoding = encode(layer.columns, layer.count, style);
        } catch (problem) {
          if (problem instanceof NaturalBreaksError) return {...state, styleError: problem.message};
          throw problem;
        }
      }
      const next = {...layer, style, encoding};
      const project = replace(next);
      if (active !== layer.id || !classificationChanged) return commit(project);
      return commit(
        filterProject(
          project,
          next,
          fieldChanged ? {category: null, range: null} : {category: null}
        )
      );
    }
  }
}

export function createWorkspaceCommands(
  dispatch: (action: Action) => void,
  initialLayerCount: number,
  brush?: ReturnType<typeof createMapBrush>
) {
  let counter = initialLayerCount;
  let generation = 0;
  let editRevision = 0;
  const nextId = () => String(++counter);
  function send(action: Action) {
    editRevision++;
    brush?.flush();
    dispatch(action);
  }
  function restoreProject(text: string) {
    const {view, ...snapshot} = loadMapProject(text, nextId);
    send({type: 'project', snapshot, generation: ++generation});
    return view;
  }
  function restoreLayers(text: string) {
    const restored = loadLayers(text, nextId);
    send({type: 'restore', layers: restored, generation: ++generation});
    return restored[0];
  }
  async function restoreFromFile<Result>(
    file: Pick<File, 'size' | 'text'>,
    restore: (text: string) => Result
  ) {
    checkWorkspaceDocumentSize(file.size);
    const revision = ++editRevision;
    const text = await file.text();
    if (revision !== editRevision)
      throw new Error(
        'The workspace changed while opening this file. Open it again to replace the current project.'
      );
    return restore(text);
  }
  return {
    setProcessing: (update: React.SetStateAction<ProcessingState>) =>
      send({type: 'processing', update}),
    addLayer(dataset: MapDataset, sourceId?: string) {
      const layer = createLayer(dataset, nextId());
      send({type: 'add', layer, sourceId});
      return layer;
    },
    addLayers(datasets: readonly MapDataset[]) {
      if (!datasets.length) throw new Error('Choose at least one dataset.');
      const added = datasets.map(dataset => createLayer(dataset, nextId()));
      send({type: 'batch', layers: added});
      return added;
    },
    restoreProject,
    restoreLayers,
    restoreProjectFromFile: (file: Pick<File, 'size' | 'text'>) =>
      restoreFromFile(file, restoreProject),
    restoreLayersFromFile: (file: Pick<File, 'size' | 'text'>) =>
      restoreFromFile(file, restoreLayers),
    drawFeature: (feature: MapFeature) => send({type: 'draw', feature, id: nextId()}),
    focusLayer: (id: string) => send({type: 'focus', id}),
    activateLayer: (id: string) => send({type: 'activate', id}),
    toggleLayer: (id: string) => send({type: 'toggle', id}),
    removeLayer: (id: string) => send({type: 'remove', id}),
    renameLayer: (id: string, name: string) => send({type: 'rename', id, name}),
    moveLayer: (id: string, direction: -1 | 1) => send({type: 'move', id, direction}),
    setLayerStyle: (id: string, style: MapStyle) => send({type: 'style', id, style: {...style}}),
    undo: () => send({type: 'undo'}),
    redo: () => send({type: 'redo'}),
    selectRow: (id: string, row: number | null) => send({type: 'select', id, row}),
    brushFilters(layer: MapLayer, filters: Filters, next: Partial<Filters>) {
      const change = snapshotFilters(next);
      const id = layer.id;
      if (!brush) return send({type: 'filter', id, change});
      editRevision++;
      brush.update(
        layer,
        filters,
        change,
        (applied, rows) => {
          const resolved = rows && {layer, filters, rows};
          dispatch({type: 'filter', id, change: applied, resolved});
        },
        // Let the reducer reuse its warmed time index when GPU rows are unavailable.
        {delegateHostFiltering: true}
      );
    },
    updateFilters: (id: string, change: Partial<Filters>) =>
      send({type: 'filter', id, change: snapshotFilters(change)})
  };
}

export type MapWorkspace = ReturnType<typeof useMapWorkspace>;

export function useMapWorkspace(initialLayers: readonly MapDataset[] = []) {
  const [{present, past, future, drawError, styleError}, dispatch] = React.useReducer(
    reduceWorkspace,
    initialLayers,
    createWorkspaceState
  );
  const [brush] = React.useState(() => createMapBrush());
  const [commands] = React.useState(() =>
    createWorkspaceCommands(dispatch, initialLayers.length, brush)
  );
  const {processingSources: _processingSources, ...workspace} = present;
  const {layers, active, filters, rows} = workspace;
  const current = layers.find(layer => layer.id === active);
  React.useLayoutEffect(() => brush.destroy, [brush, current?.dataVersion]);
  const included = React.useMemo<ReadonlySet<number>>(() => new Set(rows), [rows]);
  const selection = React.useMemo(
    () => ({
      selectRow: (row: number | null) => commands.selectRow(active, row),
      updateFilters: (change: Partial<Filters>) => commands.updateFilters(active, change),
      clearFilters: () => commands.updateFilters(active, DEFAULT_FILTERS)
    }),
    [active, commands]
  );
  return {
    ...workspace,
    ...commands,
    ...selection,
    /** Live range controls can defer a large selection. Filters and matching rows commit together. */
    brushFilters(change: Pick<Partial<Filters>, 'range' | 'time' | 'timeField' | 'timeExact'>) {
      if (current) commands.brushFilters(current, filters, change);
    },
    current,
    included,
    drawError,
    styleError,
    filtered: Boolean(
      filters.query.trim() ||
        filters.range ||
        filters.spatial ||
        filters.focus ||
        filters.category !== null ||
        filters.time ||
        filters.attributes?.rules.length
    ),
    canUndo: Boolean(past.length),
    canRedo: Boolean(future.length)
  };
}
