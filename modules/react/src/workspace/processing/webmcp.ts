// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import type {MapWorkspace} from '../controller';
import {definitions, isReadOnly, toolSchema} from './agent-actions';
import {
  type DataRequest,
  describeInput,
  describeTool,
  prepareTool,
  readAssistantData
} from './assistant-tools';
import {getToolInput, type RunRecord} from './history';
import type {MapRuns} from './map-runs';
import {activeSettings, getToolIssue} from './parameters';
import {type AnalysisStep, preparePipeline} from './pipeline';
import {getReportFields} from './result-data';
import {findCompatibleInput, searchTools} from './tool-search';
import {processingTools} from './tools';
import type {ToolEngine, ToolInput} from './types';
import {
  getStepTool,
  getWorkflowLayerBindings,
  layerKey,
  type WorkflowDocument
} from './workflow-model';

type ToolArguments = DataRequest & {
  toolId?: unknown;
  values?: unknown;
  engine?: unknown;
  layerId?: unknown;
  query?: unknown;
  steps?: AnalysisStep[];
  name?: string;
  save?: boolean;
};

type BrowserTool = {
  name: string;
  description: string;
  inputSchema: object;
  annotations: {readOnlyHint: boolean; untrustedContentHint: boolean};
  execute: (args: ToolArguments, options?: {signal?: AbortSignal}) => Promise<unknown>;
};

type ModelContext = {
  registerTool: (tool: BrowserTool, options: {signal: AbortSignal}) => void | Promise<void>;
  unregisterTool?: (name: string) => void;
};

type ToolOptions = {
  enabled?: boolean;
  workspace?: Pick<MapWorkspace, 'projectGeneration' | 'processing' | 'setProcessing'>;
};

// Keep one previous model recoverable when the assistant is closed or moved to the Toolbox.
const savedWorkflows = new WeakMap<WorkflowDocument, {previous?: WorkflowDocument}>();

function isToolEngine(value: unknown): value is ToolEngine {
  return value === 'WebGPU' || value === 'CPU';
}

function getContext() {
  return (
    (document as Document & {modelContext?: ModelContext}).modelContext ??
    (navigator as Navigator & {modelContext?: ModelContext}).modelContext
  );
}

function approveAction(fromChat: boolean, action: string, source: ToolInput, details = '') {
  const assistant = fromChat ? 'The analysis assistant' : 'A browser assistant';
  return window.confirm(
    `${assistant} requests permission to ${action}. Layer ${JSON.stringify(source.layer.name)} [${source.layer.id}], ${source.rows.length} rows.${details}`
  );
}

export function useAnalysisTools(
  input: ToolInput | undefined,
  active: ToolInput | undefined,
  onPrepare: ((draft: ReturnType<typeof prepareTool>, source: ToolInput) => void) | undefined,
  runner: MapRuns,
  history: RunRecord[],
  allowRows: boolean,
  {enabled = false, workspace}: ToolOptions = {}
) {
  const projectGeneration = workspace?.projectGeneration;
  const [status, setStatus] = React.useState('Checking WebMCP support…');
  const saveWorkflow = React.useEffectEvent(
    (model: WorkflowDocument, generation: number | undefined, signal: AbortSignal) => {
      signal.throwIfAborted();
      if (generation !== projectGeneration || !workspace) return false;
      const name = JSON.stringify(model.name);
      const existing = workspace.processing.workflow;
      const question = existing
        ? `Replace the current workflow ${JSON.stringify(existing.name)} with ${name}?`
        : `Save ${name} in the Model builder?`;
      if (!window.confirm(question)) return false;
      signal.throwIfAborted();
      if (existing) savedWorkflows.delete(existing);
      savedWorkflows.set(model, {previous: existing});
      workspace.setProcessing(state => ({...state, workflow: model}));
      return true;
    }
  );
  const invoke = React.useEffectEvent(
    async (name: string, args: ToolArguments, signal: AbortSignal, chat: boolean) => {
      signal.throwIfAborted();
      if (
        !definitions.some(item => item.name === name) ||
        (chat && name === 'prepare_analysis_tool')
      )
        throw new Error('Unknown analysis action.');
      if (!input) return {error: 'Add a layer to the Toolbox first.'};
      const layer =
        args.layerId === undefined
          ? input.layer
          : input.layers.find(item => item.id === args.layerId);
      if (!layer) return {error: 'Choose a layerId from list_analysis_layers.'};
      const source = layer === input.layer ? input : getToolInput(layer, input.layers, active);
      const selection = {layerId: layer.id, rowCount: source.rows.length, totalRows: layer.count};
      const offset = args.offset ?? 0;
      if (!Number.isSafeInteger(offset) || offset < 0)
        throw new Error('Choose a nonnegative offset.');
      if (name === 'list_analysis_layers') {
        return {
          layers: input.layers
            .filter(
              item =>
                !args.query ||
                (typeof args.query === 'string' &&
                  item.name.toLowerCase().includes(args.query.toLowerCase()))
            )
            .slice(offset, offset + 40)
            .map(item => ({
              layerId: item.id,
              kind: item.kind,
              totalRows: item.count,
              selected: item === input.layer
            })),
          runs: history
            .slice(offset, offset + 12)
            .map(({id, toolId, engine, layerId, outputId, sourceRunId}) => ({
              sourceRunId,
              runId: id,
              toolId,
              engine,
              sourceId: layerId,
              outputId
            }))
        };
      }
      if (name === 'read_analysis_schema') {
        const schema = describeInput(source);
        const fields = schema.fields.slice(offset, offset + 40);
        return {
          ...selection,
          kind: schema.kind,
          fields,
          totalFields: schema.fields.length,
          numericFields: schema.numericFields.filter(field => fields.includes(field)),
          dateFields: schema.dateFields.filter(field => fields.includes(field)),
          colorField: layer.style.field,
          tableFields: getReportFields(layer.table).slice(offset, offset + 40)
        };
      }
      if (
        name === 'read_analysis_findings' ||
        name === 'read_analysis_rows' ||
        name === 'summarize_analysis_field'
      )
        return readAssistantData(name, source, args, history, allowRows);
      if (name === 'list_analysis_tools') {
        if (args.query !== undefined && typeof args.query !== 'string')
          return {error: 'Provide a text query.'};
        const query = args.query?.trim() ?? '';
        const matches = searchTools(processingTools, query).map(tool => ({
          id: tool.id,
          name: tool.name,
          question: tool.question,
          engine: tool.engine,
          issue: getToolIssue(tool, source)
        }));
        const compatible = matches.filter(tool => !tool.issue);
        return {
          input: selection,
          canPrepare: Boolean(onPrepare) && !runner.busy,
          canRun: !runner.busy,
          total: compatible.length,
          tools: compatible.slice(offset, offset + 12),
          unavailable: query
            ? matches.filter(tool => tool.issue).slice(offset, offset + 5)
            : undefined
        };
      }
      if (name === 'describe_analysis_tool') {
        const description = describeTool(source, args.toolId, args.values);
        const tool = processingTools.find(item => item.id === description.id)!;
        const alternative = findCompatibleInput(tool, source, active);
        return {...description, input: selection, suggestedLayerId: alternative?.layer.id};
      }
      if (runner.busy) return {error: 'Wait for the current run to finish.'};
      const declined = {error: 'The user declined this action.'};
      if (name === 'show_analysis_layer') {
        if (!args.layerId) throw new Error('Choose a layerId.');
        if (!approveAction(chat, 'bring the layer to the front', source)) return declined;
        signal.throwIfAborted();
        runner.show(layer);
        return {layerId: layer.id};
      }
      if (name === 'run_analysis_tool' || name === 'run_analysis_pipeline') {
        const pipeline = name === 'run_analysis_pipeline';
        const steps = pipeline
          ? (args.steps ?? [])
          : [{toolId: args.toolId, values: args.values, engine: args.engine} as AnalysisStep];
        if (
          Array.isArray(steps) &&
          steps.some(step => step?.engine !== undefined && !isToolEngine(step.engine))
        )
          return {error: 'Choose WebGPU or CPU for engine, or omit it.'};
        const model = preparePipeline(source, steps, args.name);
        // Both the output count and a no-match error disclose whether the predicate matched.
        if (!allowRows && model.steps.some(step => step.toolId === 'filter'))
          return {error: 'Filter by attribute requires Allow row reads in chat.'};
        const bindings = getWorkflowLayerBindings(model);
        const stepsToApprove = model.steps.map(step => {
          const {id, toolId, keep, name, values, engine} = step;
          // Later steps can use defaults that are only available after their predecessors run.
          const secondaryInputs = getStepTool(step, processingTools)
            .fields.filter(field => field.type === 'layer')
            .map(field => values[field.key])
            .filter((value): value is string => typeof value === 'string');
          const layerIds = Object.fromEntries(
            [step.source, ...secondaryInputs].flatMap(reference => {
              const layerId =
                reference === 'active'
                  ? source.layer.id
                  : (bindings?.get(reference) ??
                    source.layers.find(layer => layerKey(layer.name) === reference)?.id);
              return layerId === undefined ? [] : [[reference, layerId] as const];
            })
          );
          return {
            step: id,
            toolId,
            source: step.source,
            publish: keep,
            outputName: name || undefined,
            values,
            engine,
            layerIds
          };
        });
        if (
          !approveAction(
            chat,
            'run and publish analysis',
            source,
            '\n' + stepsToApprove.map(step => JSON.stringify(step)).join('\n')
          )
        )
          return declined;
        signal.throwIfAborted();
        const result = await runner.run(source, model, signal);
        if (!pipeline || args.save !== true) return result;
        // Save separately so undo restores the workflow independently of the published results.
        return {...result, workflowSaved: saveWorkflow(model, projectGeneration, signal)};
      }
      if (!onPrepare)
        return {
          error:
            'Finish the run or choose Edit parameters on the preview, then return to Toolbox or Assistant.'
        };
      const draft = prepareTool(source, args.toolId, args.values);
      const values = activeSettings(draft.tool, draft.values);
      if (!approveAction(chat, 'prepare ' + draft.tool.name, source, '\n' + JSON.stringify(values)))
        return declined;
      signal.throwIfAborted();
      onPrepare(draft, source);
      return {
        toolId: draft.tool.id,
        input: selection,
        values,
        status: 'Ready for review in Toolbox.'
      };
    }
  );

  React.useLayoutEffect(() => {
    const lifetime = new AbortController();
    async function register() {
      const context = getContext();
      if (!context?.registerTool) {
        setStatus('WebMCP is unavailable in this browser.');
        return;
      }
      if (!enabled) {
        setStatus('WebMCP is off.');
        return;
      }
      for (const {name, description, properties} of definitions) {
        const registration = context.registerTool(
          {
            name,
            description,
            inputSchema: toolSchema(name, properties),
            annotations: {
              readOnlyHint: isReadOnly(name),
              untrustedContentHint: true
            },
            async execute(args, options) {
              const signal = options?.signal
                ? AbortSignal.any([options.signal, lifetime.signal])
                : lifetime.signal;
              try {
                const result = await invoke(name, args, signal, false);
                if (isReadOnly(name)) signal.throwIfAborted();
                return result;
              } catch (error) {
                if (signal.aborted) return {error: 'Canceled.'};
                return {
                  error: error instanceof Error ? error.message : 'Invalid analysis settings.'
                };
              }
            }
          },
          {signal: lifetime.signal}
        );
        // Early navigator.modelContext implementations only support named removal.
        if (context.unregisterTool) {
          lifetime.signal.addEventListener('abort', () => context.unregisterTool?.(name), {
            once: true
          });
        }
        await registration;
        if (lifetime.signal.aborted) return;
      }
      setStatus('WebMCP is active while Analysis or map chat is open.');
    }
    void register().catch(() => {
      if (!lifetime.signal.aborted) {
        lifetime.abort();
        setStatus('WebMCP registration failed. The in-app assistant is still available.');
      }
    });
    return () => lifetime.abort();
  }, [enabled, projectGeneration]);
  const workflow = workspace?.processing.workflow;
  const revision = workflow && savedWorkflows.get(workflow);
  return {
    projectGeneration,
    status,
    undoWorkflowSave:
      workspace && revision
        ? () =>
            workspace.setProcessing(state =>
              state.workflow === workflow ? {...state, workflow: revision.previous} : state
            )
        : undefined,
    execute: (name: string, args: ToolArguments, signal: AbortSignal) =>
      invoke(name, args, signal, true)
  };
}
