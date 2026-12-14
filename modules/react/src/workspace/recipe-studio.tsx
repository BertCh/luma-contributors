// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />
'use client';

import * as React from 'react';
import {fitBounds} from '../map/projection';
import {renderMap} from '../map/render';
import {MapIcon} from '../map/toolbar';
import {FIELD_OPERATIONS} from './attributes';
import {
  getRecipeInput,
  getRecipePresets,
  loadMapRecipe,
  MAXIMUM_RECIPE_STEPS,
  type MapRecipe,
  type MapRecipeStep,
  planRecipe,
  type RecipeTrace,
  replaceStep,
  runMapRecipe,
  STEP_NAMES,
  saveMapRecipe
} from './recipe';
import type {MapDataset, MapLayer} from './session';
import './recipe-studio.css';

export type RecipeStudioProps = {
  layer: MapLayer;
  rows: readonly number[];
  onPublish: (dataset: MapDataset) => void;
  mapOnRun?: boolean;
  onClose: () => void;
};

function newStep(type: MapRecipeStep['type'], fields: string[] = []): MapRecipeStep {
  const field = fields[0] ?? '';
  switch (type) {
    case 'grid':
    case 'buffer':
      return {type, meters: 10000};
    case 'calculate':
      return fields.length === 1
        ? {type, left: field, right: field, operator: 'multiply', field: 'Squared value'}
        : {type, left: field, right: fields[1] ?? field, operator: 'divide', field: 'Ratio'};
    case 'filter':
      return {type, field, operator: 'atLeast', value: 0};
    case 'rank':
    case 'standardize':
      return {type, field};
    case 'lag':
      return {type, field, meters: 100000};
    default:
      return {type};
  }
}

function StepParameters({
  step,
  fields,
  change,
  draft,
  editDraft,
  commitDraft,
  cancelDraft
}: {
  step: MapRecipeStep;
  fields: string[];
  change: (step: MapRecipeStep) => void;
  draft?: MapRecipeStep;
  editDraft: (step: MapRecipeStep) => void;
  commitDraft: () => void;
  cancelDraft: () => void;
}) {
  function handleDraftKey(event: React.KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === 'Enter') event.currentTarget.blur();
    if (event.key === 'Escape') cancelDraft();
  }

  function fieldPicker(label: string, value: string, update: (field: string) => void) {
    const missing = !fields.includes(value);
    return (
      <label>
        {label}
        <select aria-invalid={missing} value={value} onChange={event => update(event.target.value)}>
          {missing && (
            <option value={value} disabled>
              {value ? 'Unavailable · ' + value : 'Choose a numeric field'}
            </option>
          )}
          {fields.map(field => (
            <option key={field}>{field}</option>
          ))}
        </select>
      </label>
    );
  }
  const meters = draft?.type === 'lag' ? draft.meters : 'meters' in step ? step.meters : NaN;
  return (
    <>
      <div className="recipe-options">
        {'field' in step &&
          step.type !== 'calculate' &&
          fieldPicker('Field', step.field, field => change({...step, field}))}
        {'meters' in step && (
          <label>
            {step.type === 'grid' ? 'Cell size' : step.type === 'lag' ? 'Radius' : 'Distance'} (m)
            <input
              type="number"
              min="0"
              step="any"
              value={Number.isFinite(meters) ? meters : ''}
              onChange={event => {
                const updated = {...step, meters: event.target.valueAsNumber};
                if (step.type === 'lag') editDraft(updated);
                else change(updated);
              }}
              onBlur={step.type === 'lag' ? commitDraft : undefined}
              onKeyDown={step.type === 'lag' ? handleDraftKey : undefined}
            />
          </label>
        )}
        {step.type === 'calculate' && (
          <>
            {fieldPicker('First field', step.left, left => change({...step, left}))}
            {fieldPicker('Second field', step.right, right => change({...step, right}))}
            <label>
              Calculation
              <select
                value={step.operator}
                onChange={event =>
                  change({...step, operator: event.target.value as typeof step.operator})
                }
              >
                {Object.entries(FIELD_OPERATIONS).map(([key, label]) => (
                  <option key={key} value={key}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              New field
              <input
                value={draft?.type === 'calculate' ? draft.field : step.field}
                onChange={event => editDraft({...step, field: event.target.value})}
                onBlur={commitDraft}
                onKeyDown={handleDraftKey}
              />
            </label>
          </>
        )}
        {step.type === 'filter' && (
          <>
            <label>
              Keep values
              <select
                value={step.operator}
                onChange={event =>
                  change({...step, operator: event.target.value as typeof step.operator})
                }
              >
                <option value="atLeast">At least</option>
                <option value="atMost">At most</option>
              </select>
            </label>
            <label>
              Threshold
              <input
                type="number"
                step="any"
                value={Number.isFinite(step.value) ? step.value : ''}
                onChange={event => change({...step, value: event.target.valueAsNumber})}
              />
            </label>
          </>
        )}
      </div>
      {step.type === 'lag' && (
        <small>Uses other features’ bounding box centers within the radius.</small>
      )}
      {step.type === 'grid' && (
        <small>Counts point positions in occupied cells. Replaces existing fields.</small>
      )}
      {step.type === 'measure' && (
        <small>Approximate length or perimeter in meters and polygon area in m².</small>
      )}
      {step.type === 'centers' && (
        <small>One point per feature. Centers can lie outside polygons.</small>
      )}
      {step.type === 'extract' && <small>Passes the current features through unchanged.</small>}
      {step.type === 'calculate' && (
        <small>Missing inputs and division by zero produce no data.</small>
      )}
    </>
  );
}

function LayerPreview({layer, rows}: {layer: MapLayer; rows?: readonly number[]}) {
  const canvas = React.useRef<HTMLCanvasElement>(null);
  React.useLayoutEffect(() => {
    const size = {width: 300, height: 195};
    renderMap(canvas.current!, {
      layers: [{...layer, fills: layer.encoding.fills, included: rows ? new Set(rows) : undefined}],
      size,
      camera: fitBounds(layer.bounds, size, 14),
      basemap: 'Paper',
      showGrid: false,
      showLabels: false
    });
  }, [layer, rows]);
  return (
    <canvas
      ref={canvas}
      width={600}
      height={390}
      role="img"
      aria-label={'Map preview of ' + layer.name}
    />
  );
}

function downloadRecipe(recipe: MapRecipe) {
  const anchor = document.createElement('a');
  anchor.href = URL.createObjectURL(new Blob([saveMapRecipe(recipe)], {type: 'application/json'}));
  anchor.download = recipe.name.trim() + '.recipe.json';
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
}

function message(problem: unknown) {
  return problem instanceof Error ? problem.message : String(problem);
}

export function RecipeStudio({layer, rows, onPublish, onClose, mapOnRun}: RecipeStudioProps) {
  const source = React.useMemo(() => getRecipeInput(layer, rows), [layer, rows]);
  const presets = React.useMemo(() => getRecipePresets(layer, source), [layer, source]);
  const [recipe, setRecipe] = React.useState(presets[0]);
  const [draft, setDraft] = React.useState<{index: number; step: MapRecipeStep}>();
  const [error, setError] = React.useState('');
  const [trace, setTrace] = React.useState<RecipeTrace[]>([]);
  const [busy, setBusy] = React.useState(false);
  const [result, setResult] = React.useState<Awaited<ReturnType<typeof runMapRecipe>>>();
  const task = React.useRef<AbortController | null>(null);
  const input = React.useRef<HTMLInputElement>(null);
  const previewTitle = React.useRef<HTMLHeadingElement>(null);
  const {steps} = recipe;
  const {stages, next} = React.useMemo(() => planRecipe(source, steps), [source, steps]);
  const firstIssue = stages.findIndex(stage => stage.issue);
  const blocked = !rows.length
    ? 'No matching features. Change the map filters.'
    : !recipe.name.trim()
      ? 'Name the recipe.'
      : firstIssue >= 0
        ? `Check step ${firstIssue + 1}.`
        : '';

  function clearRun() {
    task.current?.abort();
    task.current = null;
    setBusy(false);
    setTrace([]);
    setResult(undefined);
    setError('');
  }
  React.useLayoutEffect(() => {
    clearRun();
    return () => task.current?.abort();
  }, [layer, rows]);
  React.useLayoutEffect(() => {
    if (result) previewTitle.current?.scrollIntoView({block: 'start'});
  }, [result]);

  function edit(next: MapRecipe) {
    clearRun();
    setDraft(undefined);
    setRecipe(next);
  }

  function getEditedRecipe() {
    if (!draft) return recipe;
    return {...recipe, steps: replaceStep(steps, draft.index, draft.step, source)};
  }

  function commitDraft() {
    if (!draft) return;
    try {
      edit(getEditedRecipe());
    } catch (problem) {
      setError(message(problem));
    }
  }

  function move(index: number, direction: number) {
    const reordered = steps.slice();
    reordered.splice(index + direction, 0, ...reordered.splice(index, 1));
    edit({...recipe, steps: reordered});
  }

  async function start(file?: File) {
    clearRun();
    const controller = new AbortController();
    task.current = controller;
    const {signal} = controller;
    setBusy(true);
    try {
      if (file) {
        const loaded = loadMapRecipe(await file.text());
        if (!signal.aborted) {
          setRecipe(loaded);
          setDraft(undefined);
        }
      } else {
        const currentRecipe = getEditedRecipe();
        setRecipe(currentRecipe);
        setDraft(undefined);
        const output = await runMapRecipe(layer, currentRecipe, rows, {
          signal,
          onStep: entry => {
            if (!signal.aborted) setTrace(previous => [...previous, entry]);
          }
        });
        if (signal.aborted) return;
        if (mapOnRun) onPublish(output.dataset);
        else setResult(output);
      }
    } catch (problem) {
      if (!signal.aborted) setError(message(problem));
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }
  const preview = result?.preview;

  return (
    <div className="recipe-studio">
      <header>
        <div className="gis-line">
          <h2>Map recipes</h2>
          <button type="button" className="gis-action" onClick={() => input.current?.click()}>
            Open recipe
          </button>
          <input
            type="file"
            ref={input}
            hidden
            accept=".json"
            aria-label="Open recipe file"
            onChange={event => {
              const file = event.target.files?.[0];
              if (file) void start(file);
              event.target.value = '';
            }}
          />
          <button
            type="button"
            className="gis-action"
            onClick={() => {
              try {
                const currentRecipe = getEditedRecipe();
                downloadRecipe(currentRecipe);
                if (draft) edit(currentRecipe);
              } catch (problem) {
                setError(message(problem));
              }
            }}
          >
            Save recipe
          </button>
          <button type="button" className="gis-action" aria-label="Close recipes" onClick={onClose}>
            <MapIcon name="close" />
          </button>
        </div>
        <small>
          {layer.name} · {rows.length.toLocaleString()} of {layer.count.toLocaleString()} features
        </small>
      </header>
      <div className="recipe-body">
        <div className="recipe-editor gis-form">
          <div className="recipe-options">
            <label>
              Start from a preset
              <select value="" onChange={event => edit(presets[Number(event.target.value)])}>
                <option disabled value="">
                  Choose preset…
                </option>
                {presets.map((preset, index) => (
                  <option key={index} value={index}>
                    {preset.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Recipe and layer name
              <input
                value={recipe.name}
                onChange={event => edit({...recipe, name: event.target.value})}
              />
            </label>
          </div>
          {steps.map((step, index) => {
            const {fields, operations, options, issue} = stages[index];
            const unavailable = !operations.includes(step.type);
            const change = (next: MapRecipeStep) => {
              try {
                edit({...recipe, steps: replaceStep(steps, index, next, source)});
              } catch (problem) {
                setError(message(problem));
              }
            };
            const number = index + 1;
            const entry = trace[index];
            return (
              <section key={index} aria-label={'Step ' + number}>
                <div className="gis-line">
                  <b>{number}</b>
                  <select
                    aria-label={'Operation ' + number}
                    aria-invalid={unavailable}
                    value={step.type}
                    onChange={event => {
                      const type = event.target.value as MapRecipeStep['type'];
                      change(newStep(type, options[type]));
                    }}
                  >
                    {unavailable && (
                      <option value={step.type} disabled>
                        {STEP_NAMES[step.type]}
                      </option>
                    )}
                    {operations.map(value => (
                      <option key={value} value={value}>
                        {STEP_NAMES[value]}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="gis-action"
                    disabled={!index}
                    aria-label={`Move step ${number} up`}
                    onClick={() => move(index, -1)}
                  >
                    ↑
                  </button>
                  <button
                    type="button"
                    className="gis-action"
                    disabled={number === steps.length}
                    aria-label={`Move step ${number} down`}
                    onClick={() => move(index, 1)}
                  >
                    ↓
                  </button>
                  <button
                    type="button"
                    className="gis-action"
                    disabled={steps.length === 1}
                    aria-label={'Remove step ' + number}
                    onClick={() =>
                      edit({...recipe, steps: steps.filter((_, position) => index !== position)})
                    }
                  >
                    <MapIcon name="close" size={15} />
                  </button>
                </div>
                <StepParameters
                  fields={fields}
                  step={step}
                  change={change}
                  draft={draft?.index === index ? draft.step : undefined}
                  editDraft={step => {
                    clearRun();
                    setDraft({index, step});
                  }}
                  commitDraft={commitDraft}
                  cancelDraft={() => {
                    setDraft(undefined);
                    setError('');
                  }}
                />
                {issue && <small className="recipe-error">{issue}</small>}
                {entry && (
                  <small className="recipe-trace" data-failed={'error' in entry}>
                    {entry.input.toLocaleString()} →{' '}
                    {'error' in entry ? 'Failed' : entry.output.toLocaleString() + ' features'}
                    {' · '}
                    {entry.milliseconds.toFixed(1)} ms
                    {entry.engine && ' · ' + entry.engine}
                    {'field' in entry && entry.field && ' · ' + entry.field}
                  </small>
                )}
              </section>
            );
          })}
          <label>
            Next input · {stages[stages.length - 1].output} geometry
            <select
              aria-label="Add step"
              value=""
              disabled={steps.length === MAXIMUM_RECIPE_STEPS || !rows.length}
              onChange={event => {
                const type = event.target.value as MapRecipeStep['type'];
                edit({...recipe, steps: [...steps, newStep(type, next.options[type])]});
              }}
            >
              <option disabled value="">
                {steps.length === MAXIMUM_RECIPE_STEPS ? 'Step limit reached' : '＋ Add step…'}
              </option>
              {next.operations.map(type => (
                <option key={type} value={type}>
                  {STEP_NAMES[type]}
                </option>
              ))}
            </select>
          </label>
        </div>
        <aside>
          <h3 ref={previewTitle}>{preview ? 'Result preview' : 'Input preview'}</h3>
          <LayerPreview layer={preview ?? layer} rows={preview ? undefined : rows} />
          {preview ? (
            <>
              <strong>
                {preview.count.toLocaleString()} features · {preview.kind}
              </strong>
              <small>{preview.style.field || 'Single color'}</small>
              {preview.encoding.classes.map(({label, color, count}, index) => (
                <div className="recipe-class" key={index}>
                  <span style={{background: color}} />
                  {label}
                  <strong>{count.toLocaleString()}</strong>
                </div>
              ))}
            </>
          ) : (
            <>
              <strong>Run on filtered features</strong>
              <small>
                Each step uses the previous result. Preview the final layer before adding it to the
                map.
              </small>
              <small>
                Save the steps as JSON to reuse on other layers with matching fields. Data and
                filters stay out of the file.
              </small>
            </>
          )}
        </aside>
      </div>
      <footer>
        {error && <div role="alert">{error}</div>}
        <div className="gis-line">
          <small role="status">
            {busy
              ? 'Working…'
              : result
                ? 'Preview ready'
                : blocked || steps.length + (steps.length === 1 ? ' step' : ' steps')}
          </small>
          {busy ? (
            <button type="button" className="gis-action" onClick={clearRun}>
              Cancel
            </button>
          ) : (
            <button
              type="button"
              className={result ? 'gis-action' : 'gis-primary'}
              disabled={Boolean(blocked)}
              onClick={() => void start()}
            >
              Run recipe
            </button>
          )}
          {!mapOnRun && (
            <button
              type="button"
              className="gis-primary"
              disabled={!result}
              onClick={() => result && onPublish(result.dataset)}
            >
              Publish layer
            </button>
          )}
        </div>
      </footer>
    </div>
  );
}
