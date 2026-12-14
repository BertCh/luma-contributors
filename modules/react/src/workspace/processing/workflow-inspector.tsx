// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {MapIcon} from '../../map/toolbar';
import {fitBounds} from '../../map/projection';
import {renderMap} from '../../map/render';
import type {MapLayer} from '../session';
import {ToolFields, ToolEngineField} from './fields';
import {isFieldActive} from './parameters';
import {getToolIssue, processingTools} from './registry';
import type {ToolInput} from './types';
import {
  bindStepValues,
  newStepValues,
  getStepInput,
  getStepTool,
  getStepInputs,
  getWorkflowLayerName,
  MAXIMUM_WORKFLOW_STEPS,
  type WorkflowDocument,
  type WorkflowResults,
  type WorkflowStep
} from './workflow-model';

function Preview({layer, rows}: {layer: MapLayer; rows?: readonly number[]}) {
  const canvas = React.useRef<HTMLCanvasElement>(null);
  React.useLayoutEffect(() => {
    const size = {width: 320, height: 170};
    renderMap(canvas.current!, {
      layers: [{...layer, fills: layer.encoding.fills, included: rows ? new Set(rows) : undefined}],
      size,
      camera: fitBounds(layer.bounds, size, 10),
      basemap: 'Paper',
      showLabels: false,
      showGrid: false
    });
  }, [layer, rows]);
  return (
    <canvas
      ref={canvas}
      width={640}
      height={340}
      aria-label={'Map preview of ' + layer.name}
      role="img"
    />
  );
}

type InspectorProps = {
  model: WorkflowDocument;
  project: ToolInput;
  selected: string;
  results: WorkflowResults;
  edit: (step: WorkflowStep) => void;
  move: (offset: number) => void;
  duplicate: () => void;
  remove: () => void;
  preview: (target: string) => void;
  inspect: () => void;
};

export function WorkflowInspector({
  model,
  project,
  selected,
  results,
  edit,
  move,
  duplicate,
  remove,
  preview,
  inspect
}: InspectorProps) {
  const index = model.steps.findIndex(item => item.id === selected);
  const earlier = model.steps.slice(0, index);
  const step = model.steps[index];
  if (!step) {
    const input = getStepInput(selected, project, [], results);
    return (
      <>
        <strong>{input?.layer.name ?? 'Missing layer'}</strong>
        {input && (
          <>
            <Preview layer={input.layer} rows={input.rows} />
            <small>
              {input.rows.length.toLocaleString()} {input.kind} rows · {input.layer.keys.length}{' '}
              fields
            </small>
          </>
        )}
        <p>
          Choose a tool to start a branch from this layer. Select a step on the canvas to connect
          another tool to its output.
        </p>
        <p>
          The active selection follows the current map filters. Named inputs use all their rows,
          including hidden layers.
        </p>
        <p>
          Workflows save step settings and layer names. Reopen one with a new active selection and
          reassign any missing layers.
        </p>
      </>
    );
  }
  const tool = getStepTool(step, processingTools);
  const result = results.get(selected);
  const input = getStepInput(step.source, project, earlier, results);
  const values = input ? bindStepValues(step, tool, input) : step.values;
  const links = getStepInputs(step, tool);
  const waiting = links.find(link => link.startsWith('step-') && !results.has(link));
  const consumers = model.steps
    .slice(index + 1)
    .filter(item => getStepInputs(item, getStepTool(item, processingTools)).includes(step.id));
  const issue = input && !waiting ? getToolIssue(tool, input, values) : undefined;
  const sources = [
    {id: 'active', name: 'Active selection · ' + project.layer.name},
    ...earlier.map((item, position) => ({id: item.id, name: position + 1 + ' · ' + item.name})),
    ...project.layers.map(layer => ({id: layer.id, name: layer.name + ' · all rows'}))
  ];
  function sourcePicker(
    label: string,
    value: string,
    change: (id: string) => void,
    secondary = false,
    optional = false,
    allowSelf = false,
    kinds?: readonly MapLayer['kind'][]
  ) {
    const source = input?.layer.id ?? step.source;
    const choices = secondary
      ? sources.filter(choice => {
          const kind =
            input && choice.id === source
              ? input.kind
              : (project.layers.find(layer => layer.id === choice.id)?.kind ??
                results.get(choice.id)?.layer.kind);
          return (
            choice.id !== 'active' &&
            choice.id !== source &&
            (!kind || !kinds || kinds.includes(kind))
          );
        })
      : sources;
    if (secondary && allowSelf && (!input || !kinds || kinds.includes(input.kind))) {
      choices.unshift({id: 'self', name: 'This input · matching rows'});
      if (value === source) value = 'self';
    }
    return (
      <label className="flow-field">
        {label}
        <select value={value} onChange={event => change(event.target.value)}>
          {(!value || optional) && (
            <option value="">{optional ? 'None' : 'Choose a layer…'}</option>
          )}
          {value && !choices.some(choice => choice.id === value) && (
            <option value={value} disabled>
              {getWorkflowLayerName(value)} · unavailable
            </option>
          )}
          {choices.map(choice => (
            <option key={choice.id} value={choice.id}>
              {choice.name}
            </option>
          ))}
        </select>
      </label>
    );
  }
  return (
    <>
      <div className="flow-tools">
        <b>Step {index + 1}</b>
        <button
          type="button"
          title="Move earlier"
          aria-label="Move step earlier"
          disabled={!index || links.includes(earlier.at(-1)?.id ?? '')}
          onClick={() => move(-1)}
        >
          ↑
        </button>
        <button
          type="button"
          title="Move later"
          aria-label="Move step later"
          disabled={index === model.steps.length - 1 || consumers.includes(model.steps[index + 1])}
          onClick={() => move(1)}
        >
          ↓
        </button>
        <button
          type="button"
          disabled={model.steps.length >= MAXIMUM_WORKFLOW_STEPS}
          onClick={duplicate}
        >
          Duplicate
        </button>
        <button
          type="button"
          disabled={Boolean(consumers.length)}
          title={consumers.length ? 'Reconnect dependent steps first' : 'Remove step'}
          aria-label="Remove step"
          onClick={remove}
        >
          <MapIcon name="close" />
        </button>
      </div>
      <label className="flow-field">
        Operation
        <select
          aria-label="Step operation"
          value={tool.id}
          onChange={event => {
            const replacement = processingTools.find(item => item.id === event.target.value)!;
            if (replacement === tool) return;
            const values = newStepValues(replacement, input);
            edit({
              ...step,
              toolId: replacement.id,
              engine: undefined,
              values,
              name: step.name === tool.name ? replacement.name : step.name
            });
          }}
        >
          {[...new Set(processingTools.map(item => item.group))].map(group => (
            <optgroup key={group} label={group}>
              {processingTools
                .filter(item => item.group === group)
                .map(item => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
            </optgroup>
          ))}
        </select>
      </label>
      {result && (
        <>
          <button type="button" className="flow-preview" onClick={inspect}>
            <Preview layer={result.layer} />
            <span>
              <MapIcon name="expand" size={14} />
              Inspect result
            </span>
          </button>
          <small>
            {result.inputCount.toLocaleString()} → {result.layer.count.toLocaleString()} rows ·{' '}
            {result.milliseconds.toFixed(1)} ms
          </small>
        </>
      )}
      <p>{tool.description}</p>
      {sourcePicker('Primary input', step.source, source => edit({...step, source}))}
      {tool.fields
        .filter(field => field.type === 'layer' && isFieldActive(field, values))
        .map(field => (
          <React.Fragment key={field.key}>
            {sourcePicker(
              field.label,
              String(values[field.key] ?? ''),
              value => edit({...step, values: {...values, [field.key]: value}}),
              true,
              field.optional,
              field.allowSelf,
              field.kinds
            )}
            {field.hint && <small>{field.hint}</small>}
          </React.Fragment>
        ))}
      <ToolEngineField
        tool={tool}
        engine={step.engine}
        onChange={engine => edit({...step, engine})}
      />
      {waiting ? (
        <>
          <p>
            Compute the input to choose from its actual fields. A full run uses saved settings or
            tool defaults.
          </p>
          <button type="button" onClick={() => preview(waiting)}>
            Preview input
          </button>
        </>
      ) : input ? (
        <>
          {tool.fields.some(field => field.type !== 'layer') && (
            <ToolFields
              tool={{...tool, fields: tool.fields.filter(field => field.type !== 'layer')}}
              input={input}
              values={values}
              onChange={next => edit({...step, values: next})}
            />
          )}
          {issue && <p className="flow-issue">{issue}</p>}
          <button type="button" disabled={Boolean(issue)} onClick={() => preview(step.id)}>
            {result ? 'Recompute step' : 'Preview step'}
          </button>
        </>
      ) : (
        <p className="flow-issue">Choose a replacement layer.</p>
      )}
      <div className="flow-output">
        <label className="flow-field">
          Output name
          <input
            value={step.name}
            maxLength={256}
            placeholder={tool.name}
            onChange={event => edit({...step, name: event.target.value})}
          />
        </label>
        <label className="flow-check">
          <input
            type="checkbox"
            checked={step.keep}
            onChange={event => edit({...step, keep: event.target.checked})}
          />
          Keep for publication
        </label>
        <small>{tool.output}</small>
        {consumers.length > 0 && (
          <small>
            Used by {consumers.map(item => 'step ' + (model.steps.indexOf(item) + 1)).join(', ')}.
            Reconnect those inputs before removal.
          </small>
        )}
      </div>
    </>
  );
}
