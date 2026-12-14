// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {prepareTool} from './assistant-tools';
import type {MapLayer} from '../session';
import {captureRunInputs, type RunRecord} from './history';
import {activeSettings, isFieldActive} from './parameters';
import {getResultEngine, processingTools, runTool} from './registry';
import type {ToolEngine, ToolInput, ToolValues} from './types';
import {
  emptyWorkflow,
  getWorkflowLayerBindings,
  getWorkflowLayerReference,
  layerKey,
  MAXIMUM_WORKFLOW_STEPS,
  normalizeLinks,
  portableValues,
  readWorkflow,
  runWorkflow,
  setWorkflowLayerBindings,
  type WorkflowDocument,
  type WorkflowResults
} from './workflow-model';

export type AnalysisStep = {
  toolId: string;
  engine?: ToolEngine;
  values?: ToolValues;
  name?: string;
  source?: string;
  keep?: boolean;
};

export function preparePipeline(input: ToolInput, steps: AnalysisStep[], name = 'Custom pipeline') {
  if (!Array.isArray(steps) || !steps.length || steps.length > MAXIMUM_WORKFLOW_STEPS)
    throw new Error('Choose between 1 and 32 analysis steps.');
  const model = emptyWorkflow(name);
  const bindings = new Map<string, string>();
  for (const [index, step] of steps.entries()) {
    const tool = processingTools.find(item => item.id === step?.toolId);
    if (!tool) throw new Error('Choose a tool from the Toolbox list.');
    let source = step.source === undefined ? (index ? 'step-' + index : 'active') : step.source;
    const connected = model.steps.some(item => item.id === source);
    const named =
      !connected && source !== 'active'
        ? input.layers.find(layer => layer.id === source)
        : undefined;
    if (source !== 'active' && !connected && !named)
      throw new Error('Choose active, an available layer ID, or an earlier step as the source.');
    const primary = named
      ? {
          layer: named,
          layers: input.layers,
          kind: named.kind,
          rows: named.features.map((_, row) => row)
        }
      : input;
    if (named) source = getWorkflowLayerReference(named, input.layers, bindings);
    const supplied = step.values === undefined ? {} : step.values;
    if (!supplied || Array.isArray(supplied) || typeof supplied !== 'object')
      throw new Error('Provide settings as an object.');
    let values: ToolValues;
    if (!connected) {
      const overrides = {...supplied};
      for (const field of tool.fields)
        if (field.type === 'layer' && field.allowSelf && overrides[field.key] === 'self')
          overrides[field.key] = primary.layer.id;
      const draft = prepareTool(primary, tool.id, overrides);
      values = portableValues(
        tool,
        normalizeLinks(tool, activeSettings(tool, draft.values), primary.layer.id),
        input.layers,
        bindings
      );
    } else {
      // Output columns only exist after the preceding step finishes.
      values = {...supplied};
      for (const field of tool.fields) {
        if (field.type !== 'layer' || !values[field.key]) continue;
        const binding = values[field.key];
        if (binding === 'self' || model.steps.some(item => item.id === binding)) continue;
        const layer = input.layers.find(item => item.id === binding);
        if (!layer) throw new Error('Choose an available layer for ' + field.label + '.');
        values[field.key] = getWorkflowLayerReference(layer, input.layers, bindings);
      }
    }
    model.steps.push({
      id: 'step-' + (index + 1),
      source,
      toolId: tool.id,
      ...(step.engine && {engine: step.engine}),
      values,
      name: step.name === undefined ? '' : step.name,
      keep: step.keep === undefined ? index === steps.length - 1 : step.keep
    });
  }
  const validated = readWorkflow(JSON.stringify(model), processingTools);
  if (!validated.steps.some(step => step.keep)) throw new Error('Keep at least one result.');
  return setWorkflowLayerBindings(validated, bindings);
}

export async function executePipeline(
  input: ToolInput,
  model: WorkflowDocument,
  signal: AbortSignal,
  progress: (message: string) => void
) {
  let position = 0;
  try {
    const results = await runWorkflow(
      model,
      input,
      {
        processingTools,
        async runTool(tool, run) {
          const step = model.steps[position];
          const {values} = run;
          for (const field of tool.fields) {
            if (
              Object.hasOwn(step.values, field.key) &&
              step.values[field.key] !== '' &&
              !isFieldActive(field, values)
            )
              throw new Error(field.label + ' is inactive with these settings.');
          }
          return runTool(tool, run);
        }
      },
      {
        signal,
        onStep: (_step, index, _fraction, message) => {
          position = index;
          progress('Step ' + (index + 1) + ' of ' + model.steps.length + ' · ' + message);
        }
      }
    );
    return results;
  } catch (error) {
    signal.throwIfAborted();
    throw new Error(
      'Step ' + (position + 1) + ' · ' + (error instanceof Error ? error.message : String(error))
    );
  }
}

/** Resolve portable inputs and step links to the IDs actually assigned by the map. */
export function workflowHistory(
  model: WorkflowDocument,
  results: WorkflowResults,
  layers: readonly MapLayer[],
  source: ToolInput,
  added: readonly MapLayer[]
): RunRecord[] {
  const bindings = new Map<string, string>();
  for (const layer of layers) {
    if (!layer.name) continue;
    const reference = layerKey(layer.name);
    bindings.set(reference, bindings.has(reference) ? '' : layer.id);
  }
  for (const [reference, layerId] of getWorkflowLayerBindings(model) ?? [])
    bindings.set(reference, layerId);
  bindings.set('active', source.layer.id);
  const kept = model.steps.filter(step => step.keep).reverse();
  kept.forEach((step, index) => bindings.set(step.id, added[index]?.id ?? ''));
  const available = [...layers, ...added];
  function resolveSource(reference: string) {
    const layerId = bindings.get(reference);
    return (
      (layerId && layerId === source.layer.id
        ? source.layer
        : available.find(layer => layer.id === layerId)) ?? results.get(reference)?.layer
    );
  }
  const ids = new Map(
    model.steps.map(step => [
      step.id,
      crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join('-')
    ])
  );
  return model.steps.map(step => {
    const result = results.get(step.id)!;
    const tool = processingTools.find(item => item.id === step.toolId)!;
    const values = {...result.values};
    for (const field of tool.fields) {
      if (field.type === 'layer') values[field.key] = bindings.get(String(values[field.key])) ?? '';
    }
    const layerId = bindings.get(step.source) ?? '';
    const original = resolveSource(step.source);
    return {
      id: ids.get(step.id)!,
      sourceRunId: ids.get(step.source),
      values,
      toolId: step.toolId,
      source: original?.name ?? source.layer.name,
      layerId,
      inputVersions: captureRunInputs(tool, original, result.values, resolveSource),
      requestedEngine: step.engine ?? 'Automatic',
      engine: getResultEngine(result.layer),
      outputId: bindings.get(step.id),
      dataset: result.layer,
      rows:
        step.source === 'active' &&
        (source.rows.length !== source.layer.count ||
          source.rows.some((row, index) => row !== index))
          ? [...source.rows]
          : undefined,
      inputCount: result.inputCount,
      outputCount: result.layer.count,
      date: Date.now(),
      milliseconds: result.milliseconds
    };
  });
}
