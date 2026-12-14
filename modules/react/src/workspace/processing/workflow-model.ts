// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {columnLink, type ColumnLink} from './gpu/column-link';
import {
  planResidentRaster,
  residentRasterLink,
  type ResidentRasterPlan
} from './gpu/resident-raster-plan';
import {getResultField} from '../operations';
import {planSurfaceLink, surfaceLink, type SurfaceLink} from './gpu/surface';
import {createLayer, type MapDataset, type MapLayer} from '../session';
import {activeSettings, getToolDefaults, isFieldActive, withPrimaryLayer} from './parameters';
import {getGrid} from './raster-grid';
import {getReportFields} from './result-data';
import type {ProcessingTool, ToolEngine, ToolInput, ToolRun, ToolValues} from './types';

export type WorkflowStep = {
  id: string;
  name: string;
  keep: boolean;
  toolId: string;
  engine?: ToolEngine;
  /** 'active' uses the current selection. Named layers and earlier steps use all rows. */
  source: string;
  values: ToolValues;
};

export type WorkflowDocument = {
  type: 'luma-workflow';
  version: 1;
  name: string;
  steps: WorkflowStep[];
};

export type WorkflowRuntime = {
  processingTools: readonly ProcessingTool[];
  runTool: (tool: ProcessingTool, input: ToolRun) => Promise<MapDataset>;
};
export type WorkflowResult = {
  layer: MapLayer;
  rows: readonly number[];
  inputCount: number;
  values: ToolValues;
  milliseconds: number;
};

export type WorkflowResults = ReadonlyMap<string, WorkflowResult>;
export const MAXIMUM_WORKFLOW_STEPS = 32;
export const MAXIMUM_WORKFLOW_LENGTH = 512 * 1024;

export function emptyWorkflow(name = 'New workflow'): WorkflowDocument {
  return {type: 'luma-workflow', version: 1, name, steps: []};
}

/** Defer dynamic field choices until execution produces the actual input schema. */
export function newStepValues(tool: ProcessingTool, input?: ToolInput): ToolValues {
  return input
    ? getToolDefaults(tool, input)
    : Object.fromEntries(
        tool.fields.filter(field => field.type === 'layer').map(field => [field.key, ''])
      );
}

export function nextStepId(steps: readonly WorkflowStep[]) {
  let number = 1;
  while (steps.some(step => step.id === 'step-' + number)) number++;
  return 'step-' + number;
}

export function getStepTool(step: WorkflowStep, tools: readonly ProcessingTool[]) {
  const result = tools.find(tool => tool.id === step.toolId);
  if (!result) throw new Error('Unknown workflow tool: ' + step.toolId);
  return result;
}

export function getStepInputs(step: WorkflowStep, tool: ProcessingTool) {
  const links = new Set([step.source]);
  for (const field of tool.fields) {
    const value = step.values[field.key];
    if (field.type === 'layer' && value && value !== 'self' && isFieldActive(field, step.values))
      links.add(String(value));
  }
  return [...links];
}

function isRecord(value: unknown, keys?: string[]): value is Record<string, unknown> {
  return Boolean(
    value &&
      typeof value === 'object' &&
      !Array.isArray(value) &&
      (!keys || Object.keys(value).every(key => keys.includes(key)))
  );
}

/** Validate links, ordering and the parameter schema before replacing any part of the editor. */
export function readWorkflow(text: string, tools: readonly ProcessingTool[]): WorkflowDocument {
  if (text.length > MAXIMUM_WORKFLOW_LENGTH) throw new Error('Workflow file is too large.');
  const data = JSON.parse(text);
  if (
    !isRecord(data, ['type', 'version', 'name', 'steps']) ||
    data['type'] !== 'luma-workflow' ||
    data['version'] !== 1 ||
    typeof data['name'] !== 'string' ||
    data['name'].length > 256 ||
    !Array.isArray(data['steps']) ||
    data['steps'].length > MAXIMUM_WORKFLOW_STEPS
  )
    throw new Error('Open a version 1 Luma workflow with up to 32 steps.');
  const earlier = new Set<string>();
  for (const step of data['steps'] as WorkflowStep[]) {
    if (
      !isRecord(step, ['id', 'source', 'values', 'name', 'keep', 'toolId', 'engine']) ||
      typeof step.id !== 'string' ||
      !/^step-[1-9]\d{0,5}$/.test(step.id) ||
      earlier.has(step.id) ||
      typeof step.source !== 'string' ||
      typeof step.name !== 'string' ||
      step.name.length > 256 ||
      typeof step.keep !== 'boolean' ||
      typeof step.toolId !== 'string' ||
      (step.engine !== undefined && step.engine !== 'CPU' && step.engine !== 'WebGPU') ||
      !isRecord(step.values)
    )
      throw new Error('Invalid step or duplicate identifier.');
    const tool = getStepTool(step, tools);
    if (step.engine && step.engine !== tool.engine && !tool.engines?.[step.engine])
      throw new Error(tool.name + ' has no ' + step.engine + ' engine.');
    for (const field of tool.fields) {
      if (
        field.type === 'layer' &&
        isFieldActive(field, step.values) &&
        !field.optional &&
        !Object.hasOwn(step.values, field.key)
      ) {
        throw new Error('Missing workflow binding: ' + field.label);
      }
    }
    for (const [key, value] of Object.entries(step.values)) {
      const field = tool.fields.find(item => item.key === key);
      const valid =
        field &&
        (value === '' ||
          (field.type === 'boolean'
            ? typeof value === 'boolean'
            : field.type === 'number'
              ? typeof value === 'number' && Number.isFinite(value)
              : typeof value === 'string' &&
                (field.type !== 'select' ||
                  field.options?.some(option => option.value === value)) &&
                (field.type !== 'layer' ||
                  (value !== 'active' &&
                    (value !== 'self' || field.allowSelf) &&
                    isFieldActive(field, step.values)))));
      if (!valid) throw new Error('Invalid workflow parameter: ' + key);
    }
    for (const input of getStepInputs(step, tool)) {
      if (input !== 'active' && !isWorkflowLayerReference(input) && !earlier.has(input))
        throw new Error('Connect each input to a map layer or an earlier step.');
    }
    earlier.add(step.id);
  }
  return data as WorkflowDocument;
}

export function layerKey(name: string) {
  return 'layer:' + name;
}

const SESSION_LAYER_REFERENCE = /^session-layer:[1-9]\d*:/;

export function isWorkflowLayerReference(id: string) {
  return (id.startsWith('layer:') && id.length > 6) || SESSION_LAYER_REFERENCE.test(id);
}

export function getWorkflowLayerName(reference: string) {
  return reference.replace(/^(layer:|session-layer:[1-9]\d*:)/, '');
}

const workflowLayerBindings = new WeakMap<WorkflowDocument, ReadonlyMap<string, string>>();

/** Session layer IDs stay outside the serialized workflow and its portable references. */
export function setWorkflowLayerBindings(
  model: WorkflowDocument,
  bindings: ReadonlyMap<string, string> | undefined
) {
  if (bindings?.size) workflowLayerBindings.set(model, bindings);
  else workflowLayerBindings.delete(model);
  return model;
}

export function getWorkflowLayerBindings(model: WorkflowDocument) {
  return workflowLayerBindings.get(model);
}

export function getWorkflowLayerReference(
  target: MapLayer,
  layers: readonly MapLayer[],
  bindings?: Map<string, string>,
  reservedReferences?: ReadonlySet<string>
) {
  if (target.name && !layers.some(layer => layer.id !== target.id && layer.name === target.name))
    return layerKey(target.name);
  if (!bindings)
    throw new Error('Choose a unique replacement for ' + (target.name || 'the layer') + '.');
  for (const [reference, layerId] of bindings) {
    if (layerId === target.id && SESSION_LAYER_REFERENCE.test(reference)) return reference;
  }
  let index = bindings.size + 1;
  const name = target.name || 'Unnamed layer';
  let reference = `session-layer:${index}:${name}`;
  while (bindings.has(reference) || reservedReferences?.has(reference))
    reference = `session-layer:${++index}:${name}`;
  bindings.set(reference, target.id);
  return reference;
}

const rawWorkflowInputs = new WeakMap<ToolInput, ToolInput>();
const sessionLayerIds = new WeakMap<MapLayer, string>();

function bindLayer(layer: MapLayer, id: string): MapLayer {
  const bound = {...layer, id};
  sessionLayerIds.set(bound, sessionLayerIds.get(layer) ?? layer.id);
  return bound;
}

/** Resolve portable names. A session may explicitly bind any reference to a map layer ID. */
export function prepareWorkflowInput(
  input: ToolInput,
  bindings?: ReadonlyMap<string, string>
): ToolInput {
  const raw = rawWorkflowInputs.get(input);
  if (raw && !bindings) return input;
  input = raw ?? input;
  const names = new Map<string, number>();
  for (const layer of input.layers) names.set(layer.name, (names.get(layer.name) ?? 0) + 1);
  const resolved = new Map<string, MapLayer>();
  for (const layer of input.layers) {
    if (layer.name && names.get(layer.name) === 1) resolved.set(layerKey(layer.name), layer);
  }
  for (const [reference, id] of bindings ?? []) {
    if (!isWorkflowLayerReference(reference))
      throw new Error('Bind a named workflow layer to a map layer ID.');
    const layer = input.layers.find(layer => layer.id === id);
    if (layer) resolved.set(reference, layer);
    else resolved.delete(reference);
  }
  const prepared: ToolInput = {
    kind: input.kind,
    rows: input.rows,
    layer: bindLayer(
      input.layer,
      [...resolved].find(([, layer]) => layer.id === input.layer.id)?.[0] ?? 'active'
    ),
    layers: [...resolved].map(([id, layer]) => bindLayer(layer, id))
  };
  rawWorkflowInputs.set(prepared, input);
  return prepared;
}

export function portableValues(
  tool: ProcessingTool,
  values: ToolValues,
  layers: readonly MapLayer[],
  bindings?: Map<string, string>,
  reservedReferences?: ReadonlySet<string>
) {
  const result: ToolValues = {};
  for (const field of tool.fields) {
    if (!Object.hasOwn(values, field.key)) continue;
    const value = values[field.key];
    if (field.type === 'layer' && !isFieldActive(field, values)) result[field.key] = '';
    else if (field.type === 'layer' && value && value !== 'self') {
      const target = layers.find(layer => layer.id === value);
      if (!target) throw new Error('Choose a map layer for ' + field.label + '.');
      result[field.key] = getWorkflowLayerReference(target, layers, bindings, reservedReferences);
    } else result[field.key] = value;
  }
  return result;
}

/** Keep same-layer proximity searches relative to the primary input after rebinding. */
export function normalizeLinks(
  tool: ProcessingTool,
  values: ToolValues,
  primary?: string
): ToolValues {
  const result = {...values};
  for (const field of tool.fields) {
    if (field.type !== 'layer') continue;
    if (!isFieldActive(field, values)) result[field.key] = '';
    else if (primary && field.allowSelf && values[field.key] === primary)
      result[field.key] = 'self';
  }
  return result;
}

/** Layer inputs are always explicit, including imported workflows and deferred steps. */
export function bindStepValues(step: WorkflowStep, tool: ProcessingTool, input: ToolInput) {
  const values = {...step.values};
  const primary = sessionLayerIds.get(input.layer);
  for (const field of tool.fields) {
    if (field.type !== 'layer') continue;
    if (!Object.hasOwn(step.values, field.key)) values[field.key] = '';
    else if (values[field.key] === 'self') values[field.key] = input.layer.id;
    else if (primary !== undefined) {
      const layer = input.layers.find(layer => layer.id === values[field.key]);
      if (layer && sessionLayerIds.get(layer) === primary) values[field.key] = input.layer.id;
    }
  }
  return getToolDefaults(tool, input, values);
}

/** Resolve primary geometry and all available secondary layers using the same IDs as the form. */
export function getStepInput(
  source: string,
  project: ToolInput,
  previous: readonly WorkflowStep[],
  results: WorkflowResults
): ToolInput | undefined {
  const layers = [...project.layers];
  for (const step of previous) {
    const output = results.get(step.id);
    if (output) layers.push(output.layer);
  }
  if (source === 'active') {
    const {layer, rows, kind} = project;
    return withPrimaryLayer({layer, rows, kind, layers});
  }
  const layer = layers.find(item => item.id === source);
  if (!layer) return undefined;
  return {
    layer,
    layers,
    kind: layer.kind,
    rows: results.get(source)?.rows ?? Array.from({length: layer.count}, (_, index) => index)
  };
}

/** Layout and publication edits can reuse all data. Only changed computations and consumers expire. */
export function retainWorkflowResults(
  before: WorkflowDocument,
  after: WorkflowDocument,
  results: WorkflowResults,
  tools: readonly ProcessingTool[]
): WorkflowResults {
  const kept = new Map<string, WorkflowResult>();
  for (const step of after.steps) {
    const old = before.steps.find(item => item.id === step.id);
    const output = results.get(step.id);
    if (
      !old ||
      !output ||
      old.source !== step.source ||
      old.toolId !== step.toolId ||
      old.engine !== step.engine ||
      old.name !== step.name ||
      JSON.stringify(old.values) !== JSON.stringify(step.values)
    )
      continue;
    const inputs = getStepInputs(step, getStepTool(step, tools));
    if (inputs.every(input => !input.startsWith('step-') || kept.has(input)))
      kept.set(step.id, output);
  }
  return kept;
}

export function workflowOutputs(model: WorkflowDocument, results: WorkflowResults): MapDataset[] {
  if (!model.steps.every(step => results.has(step.id))) throw new Error('Run all steps first.');
  const outputs = model.steps
    .filter(step => step.keep)
    .reverse()
    .map(step => results.get(step.id)!.layer);
  if (!outputs.length) throw new Error('Keep at least one result.');
  return outputs;
}

type WorkflowSize = {rows: number; cells: number; estimatedBytes: number};
type WorkflowFootprint = Pick<WorkflowSize, 'rows' | 'cells'>;

const DEFAULT_WORKFLOW_LIMITS: WorkflowSize = {
  rows: 1_000_000,
  cells: 8_000_000,
  estimatedBytes: 128 * 1024 * 1024
};

export function createWorkflowBudget(limits: Partial<WorkflowSize> = {}) {
  const maximum = {...DEFAULT_WORKFLOW_LIMITS, ...limits};
  for (const limit of Object.values(maximum)) {
    if (!Number.isSafeInteger(limit) || limit < 1)
      throw new Error('Workflow output limits must be positive safe integers.');
  }
  let usedRows = 0;
  let usedCells = 0;
  let usedBytes = 0;
  function check(rows: number, cells: number, getExactCells?: () => number) {
    // Approximate row objects, property slots and indexed columns. Geometry and value
    // payloads are also subject to the tools' individual limits.
    if (usedRows + rows > maximum.rows)
      throw new Error(`Workflow exceeds its ${maximum.rows.toLocaleString()}-row output budget.`);
    const rowBytes = rows * 64;
    if (
      getExactCells &&
      (usedCells + cells > maximum.cells ||
        usedBytes + rowBytes + cells * 16 > maximum.estimatedBytes)
    )
      cells = getExactCells();
    const bytes = rowBytes + cells * 16;
    if (usedCells + cells > maximum.cells)
      throw new Error(`Workflow exceeds its ${maximum.cells.toLocaleString()}-cell output budget.`);
    if (usedBytes + bytes > maximum.estimatedBytes)
      throw new Error('Workflow exceeds its estimated output memory budget.');
    return bytes;
  }
  return {
    check,
    remaining(): WorkflowSize {
      return {
        rows: maximum.rows - usedRows,
        cells: maximum.cells - usedCells,
        estimatedBytes: maximum.estimatedBytes - usedBytes
      };
    },
    add({rows, cells}: WorkflowFootprint) {
      usedBytes += check(rows, cells);
      usedRows += rows;
      usedCells += cells;
    }
  };
}

export function measureWorkflowOutput(layer: MapLayer): WorkflowFootprint {
  const reportRows = layer.table?.length ?? 0;
  const rows = layer.count + reportRows;
  const cells =
    rows + 2 * layer.count * layer.keys.length + reportRows * getReportFields(layer.table).length;
  return {rows, cells};
}

export function checkWorkflowStepOutput(
  toolId: string,
  {layer, layers, rows}: ToolInput,
  values: ToolValues,
  budget: ReturnType<typeof createWorkflowBudget>
) {
  budget.check(1, 1);
  if (toolId === 'merge-layers') {
    const target = layers.find(layer => layer.id === values['target']);
    if (!target) return;
    const outputRows = rows.length + target.count;
    const fields = new Set([...layer.keys, ...target.keys]);
    // Merge adds three provenance fields under a fresh prefix.
    budget.check(outputRows, outputRows * (1 + 2 * (fields.size + 3)), () => {
      const selectedFields = new Set(target.keys);
      for (const row of rows) {
        for (const key of Object.keys(layer.features[row].properties)) selectedFields.add(key);
      }
      return outputRows * (1 + 2 * (selectedFields.size + 3));
    });
  } else if (toolId === 'explode') {
    let outputRows = 0;
    for (const row of rows) {
      const {geometry} = layer.features[row];
      outputRows +=
        geometry.type === 'MultiPoint' ||
        geometry.type === 'MultiLineString' ||
        geometry.type === 'MultiPolygon'
          ? geometry.coordinates.length
          : 1;
    }
    // Both engines produce one row per top-level part and add three provenance fields.
    budget.check(outputRows, outputRows * (1 + 2 * (layer.keys.length + 3)), () => {
      const fields = new Set<string>();
      for (const row of rows) {
        for (const key of Object.keys(layer.features[row].properties)) fields.add(key);
      }
      return outputRows * (1 + 2 * (fields.size + 3));
    });
  }
}

const LATTICE_PRESERVING_TOOLS = new Set([
  'extract',
  'filter',
  'rank',
  'standardize',
  'lag',
  'measure',
  'nearest',
  'catchment',
  'count-within-distance',
  'select-intersecting'
]);
const MAXIMUM_INFERRED_RASTER_ROWS = 65_536;

function recoverGridSummary(input: ToolInput) {
  if (
    input.layer.count > MAXIMUM_INFERRED_RASTER_ROWS ||
    (input.kind !== 'point' && input.kind !== 'polygon')
  )
    return;
  try {
    const grid =
      input.kind === 'point'
        ? getGrid(input)
        : getGrid({
            ...input,
            rows: [...input.layer.features.keys()].filter(
              row => input.layer.features[row].geometry.type === 'Polygon'
            )
          });
    // -1 means there was no source observation. -2 is an observed point omitted by the filter.
    if (grid.rows.includes(-1)) return;
    const {width, height, firstCenter, spacing} = grid;
    return {label: 'grid', value: JSON.stringify({width, height, firstCenter, spacing})};
  } catch {
    // Extract and the other row tools also accept scattered observations.
    return;
  }
}

function getWorkflowSummary(toolId: string, input: ToolInput, dataset: MapDataset) {
  const {summary} = dataset;
  if (!LATTICE_PRESERVING_TOOLS.has(toolId) || summary?.some(item => item.label === 'grid'))
    return summary;
  const grid =
    input.layer.summary?.find(item => item.label === 'grid') ??
    (dataset.features.length < input.layer.count ? recoverGridSummary(input) : undefined);
  return grid ? [...(summary ?? []), grid] : summary;
}

function describeLayer(layer: MapLayer) {
  return [
    layer.id,
    sessionLayerIds.get(layer),
    layer.dataVersion,
    layer.features,
    layer.name,
    layer.style,
    layer.summary?.find(item => item.label === 'grid')?.value,
    layer.summary?.find(item => item.label === 'float32Fields')?.value
  ];
}

type WorkflowProvenance = {
  runTool: WorkflowRuntime['runTool'];
  tool: ProcessingTool;
  settings: string;
  rows: readonly number[];
  inputs: readonly (readonly unknown[])[];
  dependencies: readonly WorkflowResult[];
};

const resultProvenance = new WeakMap<
  WorkflowResult,
  WorkflowProvenance & {size: WorkflowFootprint}
>();

function sameValues<Value>(first: readonly Value[], second: readonly Value[]) {
  return (
    first === second ||
    (first.length === second.length && first.every((value, index) => value === second[index]))
  );
}

function getReusableSize(result: WorkflowResult, current: WorkflowProvenance) {
  const previous = resultProvenance.get(result);
  if (
    previous?.runTool === current.runTool &&
    previous.tool === current.tool &&
    previous.settings === current.settings &&
    sameValues(previous.rows, current.rows) &&
    sameValues(previous.dependencies, current.dependencies) &&
    previous.inputs.length === current.inputs.length &&
    previous.inputs.every((layer, index) => sameValues(layer, current.inputs[index]))
  )
    return previous.size;
  return undefined;
}

type Execution = {
  signal: AbortSignal;
  results?: WorkflowResults;
  /** Explicit session bindings take precedence over a document's portable names. */
  layerBindings?: ReadonlyMap<string, string>;
  /** Cumulative projected output limits, including cached results and unkept steps. */
  outputLimits?: Partial<WorkflowSize>;
  /** Execute this stage and its prerequisites only. */
  target?: string;
  onStep?: (step: WorkflowStep, index: number, progress: number, message: string) => void;
  onResult?: (results: WorkflowResults) => void;
};

/** Execute in topological order. Map mutations are deferred until explicit publication by the caller. */
export async function runWorkflow(
  model: WorkflowDocument,
  source: ToolInput,
  runtime: WorkflowRuntime,
  {signal, results, layerBindings, outputLimits = {}, target, onStep, onResult}: Execution
): Promise<WorkflowResults> {
  signal.throwIfAborted();
  const {processingTools, runTool} = runtime;
  const {steps} = readWorkflow(JSON.stringify(model), processingTools);
  const prepared = prepareWorkflowInput(source, layerBindings ?? getWorkflowLayerBindings(model));
  const project = {...prepared, rows: [...prepared.rows]};
  const budget = createWorkflowBudget(outputLimits);
  if (target && !steps.some(step => step.id === target)) throw new Error('Unknown preview step.');
  const requested = new Set(target ? [target] : steps.map(step => step.id));
  for (const step of [...steps].reverse()) {
    if (!requested.has(step.id)) continue;
    for (const input of getStepInputs(step, getStepTool(step, processingTools)))
      requested.add(input);
  }
  const completed = new Map<string, WorkflowResult>();
  let pending: SurfaceLink | undefined;
  let raster: ResidentRasterPlan | undefined;
  let columns: {target: string; link: ColumnLink} | undefined;
  for (const [index, step] of steps.entries()) {
    const needed = requested.has(step.id);
    const cached = results?.get(step.id);
    if (!needed && !cached) continue;
    const tool = getStepTool(step, processingTools);
    const references = getStepInputs(step, tool);
    const missing = references.find(
      reference =>
        isWorkflowLayerReference(reference) && !project.layers.some(layer => layer.id === reference)
    );
    const input = getStepInput(step.source, project, steps.slice(0, index), completed);
    if (missing || !input) {
      if (!needed) continue;
      onStep?.(step, index, 0, tool.name);
      if (missing)
        throw new Error('Choose a unique replacement for ' + getWorkflowLayerName(missing) + '.');
      throw new Error('Missing step input.');
    }
    const values = bindStepValues(step, tool, input);
    const dependencies = references.filter(reference => reference.startsWith('step-'));
    if (dependencies.some(reference => !completed.has(reference))) continue;
    const inputs = [describeLayer(input.layer)];
    for (const field of tool.fields) {
      if (field.type !== 'layer' || !isFieldActive(field, values) || !values[field.key]) continue;
      const bound = input.layers.find(layer => layer.id === values[field.key]);
      inputs.push(bound ? describeLayer(bound) : []);
    }
    const provenance: WorkflowProvenance = {
      runTool,
      tool,
      settings: JSON.stringify([
        step.id,
        step.source,
        step.name,
        step.engine,
        input.kind,
        activeSettings(tool, values)
      ]),
      rows: input.rows,
      inputs,
      dependencies: dependencies.map(reference => completed.get(reference)!)
    };
    const cachedSize = cached && getReusableSize(cached, provenance);
    if (cached && cachedSize) {
      budget.add(cachedSize);
      completed.set(step.id, cached);
      continue;
    }
    if (!needed) continue;
    onStep?.(step, index, 0, tool.name);
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    signal.throwIfAborted();
    checkWorkflowStepOutput(step.toolId, input, values, budget);
    const next = steps[index + 1];
    const incoming = pending?.target === step.id ? pending : undefined;
    const adjacent = next && requested.has(next.id) && !results?.has(next.id);
    if (!raster?.targets.includes(step.id))
      raster = adjacent
        ? planResidentRaster(steps, index, values, requested, results ?? completed)
        : undefined;
    pending = adjacent ? planSurfaceLink(step, values, next) : undefined;
    if (raster?.terrain?.target === next?.id && raster?.terrain) pending = raster.terrain;
    const previousColumn = columns?.target === step.id ? columns.link : undefined;
    columns = undefined;
    if (
      adjacent &&
      step.toolId === 'rank' &&
      next.toolId === 'standardize' &&
      step.engine !== 'CPU' &&
      next.engine !== 'CPU' &&
      next.source === step.id
    ) {
      const field = getResultField({type: 'rank', field: String(values['field'])});
      if (next.values['field'] === field) columns = {target: next.id, link: {field}};
    }
    const column = previousColumn ?? columns?.link;
    const link = incoming ?? pending;
    const start = performance.now();
    const dataset = await runTool(tool, {
      ...(link && {[surfaceLink]: link}),
      ...(column && {[columnLink]: column}),
      ...(raster && {[residentRasterLink]: {plan: raster, target: step.id}}),
      ...input,
      ...(step.engine && {engine: step.engine}),
      values,
      signal,
      outputLimits: budget.remaining(),
      progress: (fraction, message) => {
        if (!signal.aborted) onStep?.(step, index, fraction, message);
      }
    });
    signal.throwIfAborted();
    if (raster?.publish.has(step.id)) {
      // A deferred consumer ran independently (for example after losing its device).
      // Subsequent steps must use the result that was actually published.
      if (pending === raster.terrain) pending = undefined;
      raster = undefined;
    }
    const outputRows = dataset.features.length + (dataset.table?.length ?? 0);
    budget.check(outputRows, outputRows);
    const summary = getWorkflowSummary(step.toolId, input, dataset);
    const layer = createLayer(
      {...dataset, name: step.name.trim() || dataset.name, summary},
      step.id
    );
    const size = measureWorkflowOutput(layer);
    budget.add(size);
    const output: WorkflowResult = {
      layer,
      inputCount: input.rows.length,
      values,
      rows: Array.from({length: layer.count}, (_, index) => index),
      milliseconds: performance.now() - start
    };
    resultProvenance.set(output, {...provenance, size});
    completed.set(step.id, output);
    onResult?.(new Map(completed));
    signal.throwIfAborted();
  }
  return completed;
}
