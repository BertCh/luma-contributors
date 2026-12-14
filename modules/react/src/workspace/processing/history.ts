// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapDataset, MapLayer} from '../session';
import {getPointJoinLayerConflict} from '../operations';
import {describeFindings} from './findings';
import {isFieldActive} from './parameters';
import {processingTools} from './tools';
import type {ProcessingTool, ToolEngine, ToolInput, ToolValues} from './types';
import {readWorkflow, type WorkflowDocument} from './workflow-model';

type LayerVersion = {
  dataVersion: MapLayer['dataVersion'];
  layout?: string;
};

type RunVersions = {
  source?: LayerVersion;
  bindings: Record<string, LayerVersion | null>;
};

export type RunRecord = {
  id: string;
  toolId: string;
  source: string;
  layerId: string;
  /** Project fingerprints, independent of session IDs and display settings. */
  sourceRevision?: string;
  bindingRevisions?: Record<string, string | null>;
  /** In-session input identity, replaced by fingerprints when saving. */
  inputVersions?: RunVersions;
  /** The chosen mode. Older projects only recorded the execution engine. */
  requestedEngine?: ToolEngine | 'Automatic';
  engine?: ToolEngine;
  outputId?: string;
  sourceRunId?: string;
  inputCount: number;
  outputCount: number;
  rows?: readonly number[];
  values: ToolValues;
  milliseconds: number;
  date: number;
  dataset?: MapDataset;
  /** Bounded, session-only findings captured when the full result is evicted. */
  retainedFindings?: ReturnType<typeof describeFindings>;
};

export type ProcessingState = {
  history: RunRecord[];
  pinned: string[];
  workflow?: WorkflowDocument;
};

export function newProcessingState(): ProcessingState {
  return {history: [], pinned: []};
}

export function getToolInput(
  layer: MapLayer,
  layers: readonly MapLayer[],
  active?: ToolInput
): ToolInput {
  return active?.layer === layer
    ? active
    : {layer, layers, kind: layer.kind, rows: layer.features.map((_, row) => row)};
}

const revisions = new WeakMap<MapLayer['features'], string>();
const REVISION_PATTERN = /^[0-9a-f]{16}$/;

function hashParts(parts: Iterable<string>): string {
  let low = 0x811c9dc5;
  let high = 0x9e3779b9;
  for (const content of parts) {
    for (let index = 0; index < content.length; index++) {
      const character = content.charCodeAt(index);
      low = Math.imul(low ^ character, 0x01000193);
      high = Math.imul(high ^ character, 0x5bd1e995);
    }
  }
  return (high >>> 0).toString(16).padStart(8, '0') + (low >>> 0).toString(16).padStart(8, '0');
}

function* getFeatureContent(features: MapLayer['features']) {
  for (const {id, geometry, properties} of features)
    yield JSON.stringify([id, geometry.type, geometry.coordinates, properties]);
}

export function getRequestedRunEngine(record: RunRecord): ToolEngine | undefined {
  return record.requestedEngine === 'Automatic'
    ? undefined
    : (record.requestedEngine ?? record.engine);
}

function canonicalNames(value: unknown) {
  return Array.isArray(value) ? [...new Set(value)].sort() : value;
}

function getLayoutKey(value: number | string | undefined): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== 'string') return JSON.stringify(value);
  try {
    const {
      width,
      height,
      spacing,
      firstCenter,
      float32Bands = [],
      float32Cells
    } = JSON.parse(value);
    const cells =
      float32Cells &&
      Object.entries(float32Cells)
        .sort(([first], [second]) => (first < second ? -1 : first > second ? 1 : 0))
        .map(([field, indices]) => [
          field,
          Array.isArray(indices)
            ? [...new Set(indices)].sort((first, second) => first - second)
            : indices
        ]);
    return JSON.stringify([
      width,
      height,
      spacing,
      firstCenter,
      canonicalNames(float32Bands),
      ...(cells?.length ? [cells] : [])
    ]);
  } catch {
    return value;
  }
}

function getFieldPrecisionKey(summary: NonNullable<MapLayer['summary']>) {
  const layout = getLayoutKey(summary.find(item => item.label === 'grid')?.value);
  const fields = summary.find(item => item.label === 'float32Fields')?.value;
  if (typeof fields !== 'string') return layout;
  try {
    const names = canonicalNames(JSON.parse(fields));
    if (Array.isArray(names) && names.length) return JSON.stringify([layout, names]);
  } catch {
    // Malformed field metadata has no effect on computation.
  }
  return layout;
}

function getRowPrecisionKey(value: string | number | undefined) {
  if (typeof value !== 'string') return undefined;
  try {
    const declarations: unknown = JSON.parse(value);
    if (!declarations || typeof declarations !== 'object' || Array.isArray(declarations))
      return undefined;
    const fields = Object.entries(declarations).flatMap(([field, indices]) => {
      if (!Array.isArray(indices)) return [];
      const preciseRows = indices.filter(
        (row): row is number => typeof row === 'number' && Number.isSafeInteger(row) && row >= 0
      );
      const rows = [...new Set(preciseRows)].sort((first, second) => first - second);
      return rows.length ? [[field, rows] as const] : [];
    });
    return fields.length
      ? fields.sort(([first], [second]) => (first < second ? -1 : first > second ? 1 : 0))
      : undefined;
  } catch {
    return undefined;
  }
}

const precisionKeys = new WeakMap<NonNullable<MapLayer['summary']>, string | undefined>();

function getPrecisionKey({summary}: MapLayer) {
  if (!summary) return undefined;
  if (precisionKeys.has(summary)) return precisionKeys.get(summary);
  const fields = getFieldPrecisionKey(summary);
  const rows = getRowPrecisionKey(summary.find(item => item.label === 'float32Rows')?.value);
  const key = rows ? JSON.stringify([fields, rows]) : fields;
  precisionKeys.set(summary, key);
  return key;
}

export function getSourceRevision(layer: MapLayer): string {
  const {features} = layer;
  let revision = revisions.get(features);
  if (revision === undefined) {
    revision = hashParts(getFeatureContent(features));
    revisions.set(features, revision);
  }
  const layout = getPrecisionKey(layer);
  return layout === undefined ? revision : hashParts([revision, layout]);
}

function getLayerVersion(layer: MapLayer): LayerVersion {
  return {dataVersion: layer.dataVersion, layout: getPrecisionKey(layer)};
}

function matchesVersion(layer: MapLayer, version: LayerVersion | null): boolean {
  return (
    version !== null &&
    layer.dataVersion === version.dataVersion &&
    getPrecisionKey(layer) === version.layout
  );
}

export function captureRunInputs(
  tool: ProcessingTool,
  layer: MapLayer | undefined,
  values: ToolValues,
  resolve: (id: string) => MapLayer | undefined
): RunVersions {
  const bindings: RunVersions['bindings'] = {};
  for (const field of tool.fields) {
    const id = values[field.key];
    if (field.type !== 'layer' || !isFieldActive(field, values) || typeof id !== 'string' || !id)
      continue;
    const target = id === layer?.id ? layer : resolve(id);
    bindings[field.key] = target ? getLayerVersion(target) : null;
  }
  return {source: layer && getLayerVersion(layer), bindings};
}

export function matchesRunSource(record: RunRecord, layer: MapLayer): boolean {
  return (
    record.layerId === layer.id &&
    (record.inputVersions
      ? matchesVersion(layer, record.inputVersions.source ?? null)
      : record.sourceRevision === undefined ||
        record.sourceRevision === getSourceRevision(layer)) &&
    (record.rows === undefined
      ? record.inputCount === layer.count
      : record.rows.every(row => row < layer.count))
  );
}

export function getReplaySource(
  record: RunRecord,
  layers: readonly MapLayer[]
): MapLayer | undefined {
  const source = layers.find(layer => matchesRunSource(record, layer));
  if (!source) return undefined;
  const findBinding = (field: string) => layers.find(layer => layer.id === record.values[field]);
  if (record.inputVersions) {
    for (const [field, version] of Object.entries(record.inputVersions.bindings)) {
      const target = findBinding(field);
      if (!target || !matchesVersion(target, version)) return undefined;
    }
  } else if (record.bindingRevisions) {
    for (const [field, revision] of Object.entries(record.bindingRevisions)) {
      const target = findBinding(field);
      if (!target || revision === null || revision !== getSourceRevision(target)) return undefined;
    }
  }
  if (!record.inputVersions) {
    // Loaded and legacy records lack a validated session snapshot. Only point joins
    // need to recheck permission to refresh generated fields on the polygon side.
    if (record.toolId === 'join' && getPointJoinLayerConflict(source, record.rows))
      return undefined;
    if (record.toolId === 'join-areas') {
      const target = findBinding('target');
      if (!target || getPointJoinLayerConflict(target)) return undefined;
    }
  }
  return source;
}

export function recordRuns(history: RunRecord[], added: RunRecord[]): RunRecord[] {
  // Bound retained results, keep parameters longer so earlier runs remain reproducible.
  let remaining = 180000;
  return [...added, ...history].slice(0, 40).map((record, index) => {
    if (index < 6 && remaining >= record.outputCount) {
      remaining -= record.outputCount;
      return record;
    }
    const {dataset, ...settings} = record;
    return dataset ? {...settings, retainedFindings: describeFindings(dataset, record)} : settings;
  });
}

function mapBindings(toolId: string, values: ToolValues, resolve: (id: string) => string) {
  const tool = processingTools.find(item => item.id === toolId);
  if (!tool || !values || typeof values !== 'object' || Array.isArray(values))
    throw new Error('Invalid processing history.');
  const mapped: ToolValues = {};
  for (const [key, value] of Object.entries(values)) {
    const field = tool.fields.find(item => item.key === key);
    if (
      !field ||
      (typeof value !== 'string' && typeof value !== 'boolean' && !Number.isFinite(value))
    )
      throw new Error('Invalid processing setting.');
    mapped[key] = field.type === 'layer' && value !== '' ? resolve(String(value)) : value;
  }
  return mapped;
}

/** Translate session IDs to project indices. A deleted source stays unbound. */
export function saveProcessing(state: ProcessingState, layers: readonly MapLayer[]) {
  function position(id: string) {
    const index = layers.findIndex(layer => layer.id === id);
    return index < 0 ? '' : String(index);
  }
  return {
    pinned: state.pinned,
    workflow: state.workflow,
    history: state.history.map(entry => {
      const {dataset, retainedFindings, values, layerId, inputVersions, ...record} = entry;
      const source = layers.find(layer => matchesRunSource(entry, layer));
      const bindingRevisions = inputVersions
        ? Object.fromEntries(
            Object.entries(inputVersions.bindings).map(([field, version]) => {
              const layer = layers.find(item => item.id === values[field]);
              return [
                field,
                layer && matchesVersion(layer, version) ? getSourceRevision(layer) : null
              ];
            })
          )
        : record.bindingRevisions;
      return {
        ...record,
        sourceRevision: source && inputVersions ? getSourceRevision(source) : record.sourceRevision,
        bindingRevisions,
        layerId: getReplaySource(entry, layers) ? position(layerId) : '',
        outputId: record.outputId && position(record.outputId),
        values: mapBindings(record.toolId, values, position)
      };
    })
  };
}

function readBindingRevisions(record: RunRecord): RunRecord['bindingRevisions'] {
  const revisions = record.bindingRevisions;
  if (revisions === undefined) return undefined;
  if (!revisions || typeof revisions !== 'object' || Array.isArray(revisions))
    throw new Error('Invalid analysis input revisions.');
  const tool = processingTools.find(item => item.id === record.toolId);
  const fields = tool?.fields.filter(
    field => field.type === 'layer' && isFieldActive(field, record.values)
  );
  for (const [field, revision] of Object.entries(revisions)) {
    if (
      !fields?.some(item => item.key === field) ||
      (revision !== null && (typeof revision !== 'string' || !REVISION_PATTERN.test(revision)))
    )
      throw new Error('Invalid analysis input revisions.');
  }
  return revisions;
}

export function readProcessing(value: unknown, layers: readonly MapLayer[]): ProcessingState {
  if (value === undefined) return newProcessingState();
  const state = value as ProcessingState;
  if (
    !Array.isArray(state?.pinned) ||
    !state.pinned.every(id => processingTools.some(tool => tool.id === id)) ||
    !Array.isArray(state.history) ||
    state.history.length > 40
  )
    throw new Error('Invalid project analysis settings.');
  const resolve = (index: string) => {
    if (index === '') return '';
    if (typeof index !== 'string' || !/^\d+$/.test(index) || !layers[Number(index)])
      throw new Error('Unknown analysis layer.');
    return layers[Number(index)].id;
  };
  const seen = new Set<string>();
  return {
    pinned: [...new Set(state.pinned)],
    workflow:
      state.workflow === undefined
        ? undefined
        : readWorkflow(JSON.stringify(state.workflow), processingTools),
    history: state.history.map(record => {
      if (
        !record ||
        typeof record.id !== 'string' ||
        seen.has(record.id) ||
        typeof record.source !== 'string' ||
        !Number.isSafeInteger(record.inputCount) ||
        !Number.isSafeInteger(record.outputCount) ||
        record.inputCount < 0 ||
        record.outputCount < 0 ||
        !Number.isFinite(record.milliseconds) ||
        !Number.isFinite(new Date(record.date).valueOf()) ||
        typeof record.date !== 'number' ||
        (record.engine !== undefined && record.engine !== 'CPU' && record.engine !== 'WebGPU') ||
        (record.requestedEngine !== undefined &&
          record.requestedEngine !== 'Automatic' &&
          record.requestedEngine !== 'CPU' &&
          record.requestedEngine !== 'WebGPU') ||
        (record.sourceRevision !== undefined &&
          (typeof record.sourceRevision !== 'string' ||
            !REVISION_PATTERN.test(record.sourceRevision)))
      )
        throw new Error('Invalid analysis history.');
      seen.add(record.id);
      const layerId = resolve(record.layerId);
      if (
        record.rows !== undefined &&
        (!Array.isArray(record.rows) ||
          record.rows.length !== record.inputCount ||
          new Set(record.rows).size !== record.rows.length ||
          record.rows.some(row => !Number.isSafeInteger(row) || row < 0))
      )
        throw new Error('Invalid analysis row selection.');
      const {
        id,
        source,
        toolId,
        inputCount,
        outputCount,
        rows,
        milliseconds,
        date,
        engine,
        requestedEngine,
        sourceRevision
      } = record;
      const parsed = {
        id,
        source,
        toolId,
        inputCount,
        outputCount,
        rows,
        milliseconds,
        date,
        engine,
        requestedEngine,
        sourceRevision,
        layerId,
        sourceRunId: typeof record.sourceRunId === 'string' ? record.sourceRunId : undefined,
        outputId: record.outputId === undefined ? undefined : resolve(record.outputId),
        values: mapBindings(toolId, record.values, resolve),
        bindingRevisions: readBindingRevisions(record)
      };
      return getReplaySource(parsed, layers) ? parsed : {...parsed, layerId: ''};
    })
  };
}
