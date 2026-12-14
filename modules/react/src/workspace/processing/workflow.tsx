// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import {MapIcon} from '../../map/toolbar';
import type {MapWorkspace} from '../controller';
import {getInputKind, type MapDataset, type MapLayer} from '../session';
import {workflowHistory} from './pipeline';
import {recordRuns} from './history';
import {processingTools, runTool} from './registry';
import {ResultPreview} from './result-preview';
import type {ProcessingTool, ToolInput, ToolValues} from './types';
import {WorkflowGraph} from './workflow-graph';
import {WorkflowInspector} from './workflow-inspector';
import {
  emptyWorkflow,
  getStepInput,
  getStepInputs,
  getStepTool,
  getWorkflowLayerBindings,
  getWorkflowLayerReference,
  layerKey,
  MAXIMUM_WORKFLOW_LENGTH,
  MAXIMUM_WORKFLOW_STEPS,
  nextStepId,
  newStepValues,
  normalizeLinks,
  portableValues,
  prepareWorkflowInput,
  readWorkflow,
  retainWorkflowResults,
  runWorkflow,
  setWorkflowLayerBindings,
  workflowOutputs,
  type WorkflowDocument,
  type WorkflowResults,
  type WorkflowStep
} from './workflow-model';
import {workflowPresets} from './workflow-presets';
import './workflow.css';

export type {WorkflowDocument} from './workflow-model';

export function parseWorkflow(text: string) {
  return readWorkflow(text, processingTools);
}

type WorkflowBuilderProps = {
  workspace: MapWorkspace;
  initial?: {
    engine?: WorkflowStep['engine'];
    toolId: string;
    values: ToolValues;
    layerName?: string;
    layerId?: string;
  };
  saved?: WorkflowDocument;
  onSave?: (document: WorkflowDocument) => void;
  onPublish: (datasets: MapDataset[]) => MapLayer[] | void;
};
type EditorProps = WorkflowBuilderProps & {
  project: ToolInput;
  appliedInitial: React.RefObject<WorkflowBuilderProps['initial']>;
};
type WorkflowPane = 'Tools' | 'Canvas' | 'Settings';

function message(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}

function downloadWorkflow(model: WorkflowDocument) {
  const text = JSON.stringify(model, null, 2);
  parseWorkflow(text);
  const link = document.createElement('a');
  link.download = (model.name.trim() || 'Analysis') + '.workflow.json';
  link.href = URL.createObjectURL(new Blob([text], {type: 'application/json'}));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function ToolPalette({
  name,
  add,
  full
}: {
  name: string;
  add: (tool: ProcessingTool) => void;
  full: boolean;
}) {
  const [search, setSearch] = React.useState('');
  const groups = new Map<string, ProcessingTool[]>();
  for (const tool of processingTools) {
    if (
      ![tool.name, tool.group, tool.question, tool.id]
        .join(' ')
        .toLowerCase()
        .includes(search.trim().toLowerCase())
    )
      continue;
    if (!groups.has(tool.group)) groups.set(tool.group, []);
    groups.get(tool.group)!.push(tool);
  }
  return (
    <div className="flow-palette">
      <b>{full ? '32 step limit' : 'Add from ' + name}</b>
      <input
        aria-label="Search workflow tools"
        type="search"
        placeholder="Find a tool…"
        value={search}
        onChange={event => setSearch(event.target.value)}
      />
      <div className="flow-list">
        {[...groups].map(([group, tools]) => (
          <div key={group}>
            <strong>{group}</strong>
            {tools.map(tool => (
              <button
                type="button"
                disabled={full}
                key={tool.id}
                title={tool.description}
                onClick={() => add(tool)}
              >
                <MapIcon name="plus" size={13} />
                {tool.name}
              </button>
            ))}
          </div>
        ))}
        {!groups.size && <p>No matching tools.</p>}
      </div>
    </div>
  );
}

export function WorkflowBuilder(props: WorkflowBuilderProps) {
  const {current, rows, layers, projectGeneration} = props.workspace;
  const appliedInitial = React.useRef<WorkflowBuilderProps['initial']>(undefined);
  const project = React.useMemo(
    () =>
      current &&
      prepareWorkflowInput({layer: current, rows, layers, kind: getInputKind(current, rows)}),
    [current, rows, layers]
  );
  return project ? (
    <WorkflowEditor
      key={projectGeneration}
      {...props}
      project={project}
      appliedInitial={appliedInitial}
    />
  ) : (
    <p>Add a layer to start a workflow.</p>
  );
}

function WorkflowEditor({
  workspace,
  initial,
  saved,
  onSave,
  onPublish,
  project,
  appliedInitial
}: EditorProps) {
  const [model, setModel] = React.useState(() => saved ?? emptyWorkflow());
  const [past, setPast] = React.useState<WorkflowDocument[]>([]);
  const [future, setFuture] = React.useState<WorkflowDocument[]>([]);
  const [selected, setSelected] = React.useState(saved?.steps.at(-1)?.id ?? 'active');
  const [pane, setPane] = React.useState<WorkflowPane>('Canvas');
  const [results, setResults] = React.useState<WorkflowResults>(new Map());
  const [error, setError] = React.useState('');
  const [inspect, setInspect] = React.useState(false);
  const [busy, setBusy] = React.useState(false);
  const [progress, setProgress] = React.useState({id: '', label: '', fraction: 0});
  const task = React.useRef<AbortController | null>(null);
  const previous = React.useRef(project);
  const file = React.useRef<HTMLInputElement>(null);
  const navigation = React.useRef<HTMLDivElement>(null);
  const body = React.useRef<HTMLDivElement>(null);
  const inspector = React.useRef<HTMLFieldSetElement>(null);
  const focusPane = React.useRef<WorkflowPane | undefined>(undefined);
  const presets = React.useMemo(() => workflowPresets(project), [project]);
  const layerBindings = getWorkflowLayerBindings(model);
  const boundProject = React.useMemo(
    () => prepareWorkflowInput(project, layerBindings),
    [project, layerBindings]
  );
  const {steps} = model;
  const position = steps.findIndex(step => step.id === selected);
  const current = steps[position];
  const sourceName =
    current?.name ||
    boundProject.layers.find(layer => layer.id === selected)?.name ||
    boundProject.layer.name;
  const kept = steps.filter(step => step.keep).length;
  const ready = steps.length > 0 && steps.every(step => results.has(step.id));
  const output = results.get(selected);

  function navigate(next: WorkflowPane) {
    if (body.current?.dataset['pane'] === next) return;
    if (navigation.current?.getClientRects().length) focusPane.current = next;
    setPane(next);
  }

  React.useLayoutEffect(() => {
    if (focusPane.current !== pane) return;
    focusPane.current = undefined;
    if (pane === 'Settings') inspector.current?.focus();
    if (pane === 'Tools')
      body.current?.querySelector<HTMLInputElement>('.flow-palette input')?.focus();
    if (pane === 'Canvas') {
      const node =
        body.current?.querySelector<HTMLButtonElement>('.flow-node[aria-pressed="true"]') ??
        body.current?.querySelector<HTMLButtonElement>('.flow-node[data-input="true"]');
      node?.focus();
    }
  }, [pane, selected]);

  function cancel() {
    task.current?.abort();
    task.current = null;
    setBusy(false);
    setProgress({id: '', label: '', fraction: 0});
  }
  function edit(
    next: WorkflowDocument,
    selection = selected,
    action: 'edit' | 'undo' | 'redo' | 'replace' = 'edit',
    bindings = action === 'edit' ? layerBindings : getWorkflowLayerBindings(next)
  ) {
    try {
      parseWorkflow(JSON.stringify(next));
      setWorkflowLayerBindings(next, bindings);
      cancel();
      setError('');
      setInspect(false);
      setPast(action === 'undo' ? past.slice(0, -1) : [...past.slice(-39), model]);
      setFuture(action === 'undo' ? [model, ...future] : action === 'redo' ? future.slice(1) : []);
      setSelected(selection);
      setModel(next);
      setResults(
        action === 'replace'
          ? new Map()
          : retainWorkflowResults(model, next, results, processingTools)
      );
      onSave?.(next);
    } catch (problem) {
      setError(message(problem));
    }
  }
  function updateStep(updated: WorkflowStep) {
    const values = normalizeLinks(
      getStepTool(updated, processingTools),
      updated.values,
      updated.source === 'active' ? boundProject.layer.id : updated.source
    );
    const next = {...updated, values};
    if (next.engine === undefined) delete next.engine;
    edit({...model, steps: steps.map(step => (step === current ? next : step))});
  }
  function add(
    tool: ProcessingTool,
    settings?: ToolValues,
    layerName?: string,
    engine?: WorkflowStep['engine'],
    layerId?: string
  ) {
    try {
      if (steps.length >= MAXIMUM_WORKFLOW_STEPS) throw new Error('Choose up to 32 steps.');
      const bindings = new Map(layerBindings);
      // Reopening restores the references without assigning them to session layers.
      const reservedReferences = new Set(
        steps.flatMap(step => getStepInputs(step, getStepTool(step, processingTools)))
      );
      const explicitSource = layerId
        ? workspace.layers.find(layer => layer.id === layerId)
        : undefined;
      if (layerId && !explicitSource) throw new Error('Choose an available primary input.');
      const source = explicitSource
        ? getWorkflowLayerReference(explicitSource, workspace.layers, bindings, reservedReferences)
        : layerName
          ? layerKey(layerName)
          : settings
            ? 'active'
            : selected;
      const sourceLayer =
        explicitSource ??
        (layerName
          ? boundProject.layers.some(layer => layer.id === source) &&
            workspace.layers.find(layer => layer.name === layerName)
          : workspace.current);
      const input = getStepInput(source, boundProject, steps, results);
      const id = nextStepId(steps);
      const values = settings
        ? portableValues(
            tool,
            normalizeLinks(tool, settings, sourceLayer ? sourceLayer.id : undefined),
            workspace.layers,
            bindings,
            reservedReferences
          )
        : newStepValues(tool, input);
      const next = {
        id,
        source,
        name: tool.name,
        toolId: tool.id,
        ...(engine && {engine}),
        keep: true,
        values: normalizeLinks(tool, values, input?.layer.id)
      };
      edit(
        {...model, steps: [...steps, next]},
        id,
        'edit',
        bindings.size === layerBindings?.size ? layerBindings : bindings
      );
      navigate('Settings');
    } catch (problem) {
      setError(message(problem));
    }
  }
  React.useLayoutEffect(() => {
    if (previous.current !== project) {
      previous.current = project;
      setResults(new Map());
      setInspect(false);
      setSelected(current?.id ?? 'active');
      setError('');
    }
    cancel();
    return () => task.current?.abort();
  }, [project]);
  React.useLayoutEffect(() => {
    if (initial && initial !== appliedInitial.current) {
      appliedInitial.current = initial;
      const tool = processingTools.find(item => item.id === initial.toolId);
      if (tool) add(tool, initial.values, initial.layerName, initial.engine, initial.layerId);
    }
  }, [initial]);

  function replace(next: WorkflowDocument) {
    edit(next, next.steps.at(-1)?.id ?? 'active', 'replace');
    navigate('Canvas');
  }
  async function open(chosen: File) {
    cancel();
    const controller = new AbortController();
    task.current = controller;
    setBusy(true);
    try {
      if (chosen.size > MAXIMUM_WORKFLOW_LENGTH * 4) throw new Error('Workflow file is too large.');
      const loaded = parseWorkflow(await chosen.text());
      if (!controller.signal.aborted) replace(loaded);
    } catch (problem) {
      if (!controller.signal.aborted) setError(message(problem));
    } finally {
      if (!controller.signal.aborted) cancel();
    }
  }
  async function run(target?: string) {
    cancel();
    const controller = new AbortController();
    task.current = controller;
    setError('');
    setBusy(true);
    let stage: WorkflowStep | undefined;
    let position = 0;
    const cached = new Map(results);
    if (target) cached.delete(target);
    const reusable =
      ready && !target ? new Map() : retainWorkflowResults(model, model, cached, processingTools);
    setResults(reusable);
    try {
      const completed = await runWorkflow(
        model,
        project,
        {processingTools, runTool},
        {
          signal: controller.signal,
          results: reusable,
          target,
          onStep: (step, index, fraction, label) => {
            stage = step;
            position = index;
            setProgress({id: step.id, label: index + 1 + ' · ' + label, fraction});
          },
          onResult: setResults
        }
      );
      if (!controller.signal.aborted) setResults(completed);
      if (!controller.signal.aborted && !target) {
        const added = onPublish(workflowOutputs(model, completed));
        if (added && workspace.current) {
          const records = workflowHistory(
            model,
            completed,
            workspace.layers,
            {...project, layer: workspace.current},
            added
          );
          workspace.setProcessing(state => ({
            ...state,
            history: recordRuns(state.history, records.reverse())
          }));
        }
      }
    } catch (problem) {
      if (!controller.signal.aborted) {
        if (stage) {
          setSelected(stage.id);
          navigate('Settings');
        }
        setError((stage ? 'Step ' + (position + 1) + ' · ' : '') + message(problem));
      }
    } finally {
      if (!controller.signal.aborted) cancel();
    }
  }

  function removeStep(step: WorkflowStep) {
    const remaining = steps.filter(item => item !== step);
    const sourceRemains =
      step.source === 'active' ||
      remaining.some(
        item =>
          item.id === step.source ||
          getStepInputs(item, getStepTool(item, processingTools)).includes(step.source)
      );
    if (navigation.current?.getClientRects().length && pane === 'Settings')
      focusPane.current = 'Settings';
    edit({...model, steps: remaining}, sourceRemains ? step.source : 'active');
  }

  if (inspect && output)
    return (
      <>
        <div className="flow-back">
          <button type="button" onClick={() => setInspect(false)}>
            <MapIcon name="back" />
            Back to workflow
          </button>
        </div>
        <ResultPreview
          key={output.layer.id}
          dataset={output.layer}
          onPublish={dataset => onPublish([dataset])}
        />
      </>
    );

  return (
    <section className="flow-editor" aria-label="Workflow builder">
      <div className="flow-bar">
        <input
          aria-label="Workflow name"
          placeholder="Name this workflow"
          maxLength={256}
          value={model.name}
          disabled={busy}
          onChange={event => edit({...model, name: event.target.value})}
        />
        <select
          aria-label="Workflow preset"
          value=""
          disabled={busy}
          onChange={event => replace(presets[Number(event.target.value)])}
        >
          <option value="" disabled>
            Start from preset…
          </option>
          {presets.map((preset, index) => (
            <option key={preset.name} value={index}>
              {preset.name}
            </option>
          ))}
        </select>
        <div className="flow-tools">
          <button
            type="button"
            aria-label="Undo workflow edit"
            title="Undo"
            disabled={busy || !past.length}
            onClick={() => edit(past.at(-1)!, past.at(-1)!.steps.at(-1)?.id ?? 'active', 'undo')}
          >
            <MapIcon name="undo" />
          </button>
          <button
            type="button"
            aria-label="Redo workflow edit"
            title="Redo"
            disabled={busy || !future.length}
            onClick={() => edit(future[0], future[0].steps.at(-1)?.id ?? 'active', 'redo')}
          >
            <MapIcon name="redo" />
          </button>
          <button type="button" disabled={busy} onClick={() => replace(emptyWorkflow())}>
            New
          </button>
          <button
            type="button"
            disabled={busy}
            aria-label="Open workflow"
            onClick={() => file.current?.click()}
          >
            Open
          </button>
          <input
            hidden
            type="file"
            accept=".json"
            aria-label="Open workflow file"
            ref={file}
            onChange={event => {
              const chosen = event.target.files?.[0];
              if (chosen) void open(chosen);
              event.target.value = '';
            }}
          />
          <button
            type="button"
            disabled={busy || !steps.length}
            aria-label="Save workflow"
            onClick={() => {
              try {
                downloadWorkflow(model);
              } catch (problem) {
                setError(message(problem));
              }
            }}
          >
            <MapIcon name="export" size={15} />
            Save
          </button>
        </div>
      </div>
      <div className="flow-mobile" ref={navigation}>
        {(['Tools', 'Canvas', 'Settings'] as const).map(item => (
          <button
            key={item}
            type="button"
            aria-pressed={pane === item}
            onClick={() => navigate(item)}
          >
            {item}
          </button>
        ))}
      </div>
      <div className="flow-body" data-pane={pane} ref={body}>
        <ToolPalette
          name={sourceName}
          add={tool => add(tool)}
          full={steps.length === MAXIMUM_WORKFLOW_STEPS || busy}
        />
        <WorkflowGraph
          model={model}
          project={boundProject}
          selected={selected}
          running={progress.id}
          tools={processingTools}
          results={results}
          choose={id => {
            setSelected(id);
            navigate('Settings');
          }}
        />
        <fieldset
          className="flow-inspector"
          aria-label={current ? 'Step settings' : 'Input settings'}
          tabIndex={-1}
          ref={inspector}
          disabled={busy}
          key={selected}
        >
          <WorkflowInspector
            model={model}
            project={boundProject}
            selected={selected}
            results={results}
            edit={updateStep}
            move={offset => {
              const moved = steps.slice();
              moved.splice(position + offset, 0, ...moved.splice(position, 1));
              edit({...model, steps: moved});
            }}
            duplicate={() => {
              const id = nextStepId(steps);
              const duplicated = steps.slice();
              duplicated.splice(position + 1, 0, {
                ...current,
                id,
                name: (current.name + ' copy').slice(0, 256)
              });
              edit({...model, steps: duplicated}, id);
            }}
            remove={() => removeStep(current)}
            preview={target => void run(target)}
            inspect={() => setInspect(true)}
          />
          {boundProject.layers.length < workspace.layers.length && (
            <p className="flow-issue">
              Rename duplicate layers on the map to make them available as named inputs.
            </p>
          )}
        </fieldset>
      </div>
      <div className="flow-footer">
        {error && <span role="alert">{error}</span>}
        <small role="status">
          {busy ? (
            <>
              {progress.label || 'Opening workflow…'}
              <progress value={progress.fraction} />
            </>
          ) : steps.length ? (
            results.size +
            ' / ' +
            steps.length +
            ' computed · ' +
            (kept ? kept + ' kept' : 'Choose outputs to keep')
          ) : (
            'Choose a preset or add a tool'
          )}
        </small>
        {busy ? (
          <button type="button" onClick={cancel}>
            Cancel run
          </button>
        ) : (
          <button
            type="button"
            className="flow-primary"
            disabled={!steps.length || !kept}
            onClick={() => void run()}
          >
            Run workflow
          </button>
        )}
      </div>
    </section>
  );
}
