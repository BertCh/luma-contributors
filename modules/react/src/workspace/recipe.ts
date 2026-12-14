// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getAnalysisInput, getFieldChoices, type AnalysisField} from './analysis-options';
import {FIELD_OPERATIONS, getFieldNameProblem} from './attributes';
import {getResultField} from './operations';
import {runMapOperation, type MapExecutionOptions, type MapThreshold} from './map-execution';
import type {ToolEngine} from './processing/types';
import {createLayer, type MapDataset, type MapLayer} from './session';

/** Portable, single-source operations. Never serialize a layer, row index or host binding. */
export type MapRecipeStep =
  | {type: 'extract' | 'centers' | 'measure'}
  | {type: 'buffer' | 'grid'; meters: number}
  | {type: 'rank' | 'standardize'; field: string}
  | {type: 'lag'; field: string; meters: number}
  | MapThreshold
  | {
      type: 'calculate';
      field: string;
      operator: keyof typeof FIELD_OPERATIONS;
      left: string;
      right: string;
    };
export type MapRecipe = {name: string; steps: readonly MapRecipeStep[]};
export type RecipeTrace = {
  /** One-based position, matching the editor. */
  step: number;
  input: number;
  milliseconds: number;
  engine?: ToolEngine;
} & ({output: number; field: string} | {error: string});

export const MAXIMUM_RECIPE_STEPS = 16;
export const STEP_NAMES = {
  extract: 'Extract features',
  centers: 'Bounding box centers',
  measure: 'Measure geometry',
  grid: 'Count points in cells',
  buffer: 'Buffer geometry',
  calculate: 'Calculate a field',
  lag: 'Neighbor mean',
  standardize: 'Standardize values',
  rank: 'Rank values',
  filter: 'Keep matching values'
} satisfies Record<MapRecipeStep['type'], string>;

function isText(value: unknown) {
  return typeof value === 'string' && value.trim().length > 0;
}

function validateStep(step: MapRecipeStep, index: number) {
  const fail = (message: string): never => {
    throw new Error(`Step ${index + 1} · ${message}`);
  };
  if (!step || typeof step.type !== 'string' || !Object.hasOwn(STEP_NAMES, step.type))
    return fail('Unknown recipe operation.');
  const keys = ['type'];
  switch (step.type) {
    case 'buffer':
    case 'grid':
      keys.push('meters');
      break;
    case 'rank':
    case 'standardize':
      keys.push('field');
      break;
    case 'lag':
      keys.push('field', 'meters');
      break;
    case 'filter':
      keys.push('field', 'operator', 'value');
      if (!['atLeast', 'atMost'].includes(step.operator) || !Number.isFinite(step.value))
        fail('Choose a comparison and a finite threshold.');
      break;
    case 'calculate':
      keys.push('field', 'operator', 'left', 'right');
      if (
        !isText(step.left) ||
        !isText(step.right) ||
        typeof step.operator !== 'string' ||
        !Object.hasOwn(FIELD_OPERATIONS, step.operator)
      )
        fail('Choose two fields and a calculation.');
      break;
  }
  if (keys.includes('field') && (!('field' in step) || !isText(step.field)))
    fail('Choose a field.');
  if (
    keys.includes('meters') &&
    (!('meters' in step) || !Number.isFinite(step.meters) || step.meters <= 0)
  )
    fail('Enter a positive distance in meters.');
  if (Object.keys(step).some(key => !keys.includes(key))) fail('Unexpected step property.');
}

function validateRecipe(recipe: MapRecipe) {
  if (!isText(recipe?.name)) throw new Error('Name the recipe.');
  if (
    !Array.isArray(recipe.steps) ||
    !recipe.steps.length ||
    recipe.steps.length > MAXIMUM_RECIPE_STEPS
  )
    throw new Error(`Choose 1 to ${MAXIMUM_RECIPE_STEPS} recipe steps.`);
  recipe.steps.forEach(validateStep);
}

export function loadMapRecipe(text: string): MapRecipe {
  const document = JSON.parse(text);
  if (
    document?.type !== 'luma-map-recipe' ||
    document.version !== 1 ||
    Object.keys(document).some(key => !['type', 'version', 'name', 'steps'].includes(key))
  )
    throw new Error('Open a version 1 map recipe.');
  const recipe: MapRecipe = {name: document.name, steps: document.steps};
  validateRecipe(recipe);
  return recipe;
}

export function saveMapRecipe(recipe: MapRecipe): string {
  validateRecipe(recipe);
  return JSON.stringify(
    {type: 'luma-map-recipe', version: 1, name: recipe.name, steps: recipe.steps},
    null,
    2
  );
}

function runStep(
  layer: MapLayer,
  step: MapRecipeStep,
  rows: readonly number[] | undefined,
  options: MapExecutionOptions
) {
  if (step.type === 'calculate') {
    const {field, operator, left, right} = step;
    return runMapOperation(
      layer,
      {
        type: 'calculate',
        field,
        expression: {operator, left: {field: left}, right: {field: right}}
      },
      rows,
      options
    );
  }
  return runMapOperation(layer, step, rows, options);
}

/** Filter once on entry. Every subsequent step consumes all rows of its predecessor. */
export async function runMapRecipe(
  layer: MapLayer,
  recipe: MapRecipe,
  rows?: readonly number[],
  options: MapExecutionOptions & {onStep?: (entry: RecipeTrace) => void} = {}
): Promise<{dataset: MapDataset; preview: MapLayer; trace: RecipeTrace[]}> {
  // Snapshot the small portable document before awaiting lazy modules or callbacks.
  const {name, steps} = loadMapRecipe(saveMapRecipe(recipe));
  if (rows?.some(row => !Number.isInteger(row) || row < 0 || row >= layer.count))
    throw new Error('The input contains unknown rows.');
  const trace: RecipeTrace[] = [];
  let current = layer;
  const {onStep, ...execution} = options;
  const {signal} = execution;
  let linked: MapExecutionOptions | undefined;
  for (const [index, step] of steps.entries()) {
    signal?.throwIfAborted();
    const subset = index === 0 ? rows : undefined;
    const input = subset?.length ?? current.count;
    const start = performance.now();
    const report = () => ({step: index + 1, input, milliseconds: performance.now() - start});
    try {
      let settings = linked ?? execution;
      linked = undefined;
      const following = steps[index + 1];
      if (
        step.type === 'rank' &&
        following?.type === 'standardize' &&
        following.field === getResultField(step) &&
        execution.engine !== 'CPU' &&
        (execution.device || globalThis.navigator?.gpu)
      ) {
        const {columnLink} = await import('./processing/gpu/column-link');
        const pair = {...execution, [columnLink]: {field: following.field}};
        settings = pair;
        linked = pair;
      }
      const next = await runStep(current, step, subset, settings);
      signal?.throwIfAborted();
      current = createLayer(next, 'preview');
    } catch (problem) {
      signal?.throwIfAborted();
      const error = problem instanceof Error ? problem.message : String(problem);
      onStep?.({...report(), error});
      throw new Error(`Step ${index + 1} · ${STEP_NAMES[step.type]} · ${error}`, {cause: problem});
    }
    const engine = current.summary?.find(item => item.label === 'Engine')?.value;
    const entry: RecipeTrace = {
      ...report(),
      output: current.count,
      field: current.style.field,
      engine: engine === 'WebGPU' ? 'WebGPU' : 'CPU'
    };
    trace.push(entry);
    onStep?.(entry);
    if (signal && index + 1 < steps.length) await new Promise(resolve => setTimeout(resolve, 0));
  }
  signal?.throwIfAborted();
  const {features, style, spatialWeights, summary} = current;
  const source = [
    layer.name,
    `${(rows?.length ?? layer.count).toLocaleString()} features`,
    steps.map(step => STEP_NAMES[step.type]).join(' → ')
  ].join(' · ');
  const dataset = {
    name: name.trim(),
    features,
    style,
    spatialWeights,
    source,
    ...(summary && {summary})
  };
  return {dataset, preview: {...current, ...dataset}, trace};
}

// Predict the numeric field choices without running operations during editing.
export function getStepFields(step: MapRecipeStep): string[] {
  switch (step.type) {
    case 'measure':
      return ['lengthMeters', 'areaSquareMeters'];
    case 'grid':
      return ['count'];
    case 'rank':
    case 'standardize':
    case 'lag':
      return [getResultField(step)];
    case 'calculate':
      return [step.field.trim()];
    default:
      return [];
  }
}

/** Preserve dependencies as parameters such as a neighborhood radius change. */
export function replaceStep(
  steps: readonly MapRecipeStep[],
  index: number,
  next: MapRecipeStep,
  input: RecipeInput
) {
  const replacing = steps[index];
  const [previousOutput] = replacing ? getStepFields(replacing) : [];
  const [nextOutput] = getStepFields(next);
  if (replacing?.type !== next.type || previousOutput === nextOutput)
    return steps.map((step, position) => (position === index ? next : step));

  const originalStages = planRecipe(input, steps).stages;
  const {keys} = originalStages[index];
  const problem = next.type === 'calculate' ? getFieldNameProblem({keys}, next.field) : undefined;
  if (problem) throw new Error(problem);
  if (keys.includes(nextOutput)) throw new Error(`“${nextOutput}” already exists.`);
  if (next.type === 'lag' && !(next.meters > 0 && Number.isFinite(next.meters)))
    throw new Error('Enter a positive distance in meters.');

  const renamed = new Map<string, string | null>();
  if (previousOutput && !keys.includes(previousOutput)) renamed.set(previousOutput, nextOutput);
  const resolve = (field: string) => {
    const output = renamed.get(field);
    if (output === null)
      throw new Error(
        `A later measurement would replace the renamed field used in place of “${field}”.`
      );
    return output ?? field;
  };
  const edited = steps.map((step, position): MapRecipeStep => {
    if (position < index) return step;
    if (position === index) return next;
    let changed = step;
    if (step.type === 'calculate')
      changed = {...step, left: resolve(step.left), right: resolve(step.right)};
    else if ('field' in step) changed = {...step, field: resolve(step.field)};
    if (step.type === 'grid') renamed.clear();
    if (step.type === 'measure') {
      const overwritten = getStepFields(step);
      for (const field of overwritten) renamed.delete(field);
      for (const [field, output] of renamed) {
        if (output !== null && overwritten.includes(output)) renamed.set(field, null);
      }
    }
    if (!originalStages[position].issue) {
      const previous = getStepFields(step);
      const output = getStepFields(changed);
      if (previous.length === 1) {
        renamed.delete(previous[0]);
        if (previous[0] !== output[0]) renamed.set(previous[0], output[0]);
      }
    }
    return changed;
  });
  // Reject new collisions before any rewritten operands reach the editor.
  const editedStages = planRecipe(input, edited).stages;
  for (let position = index + 1; position < steps.length; position++) {
    const step = edited[position];
    if (step.type === 'measure' || step.type === 'grid') continue;
    const [before] = getStepFields(steps[position]);
    const [after] = getStepFields(step);
    if (
      after &&
      editedStages[position].keys.includes(after) &&
      (after !== before || !originalStages[position].keys.includes(before))
    )
      throw new Error(`“${after}” already exists at step ${position + 1}.`);
  }
  return edited;
}

type RecipeInput = {
  kind: MapLayer['kind'];
  hasPolygons: boolean;
  keys: string[];
  fields: AnalysisField[];
  count?: number;
};

export function getRecipeInput(
  layer: MapLayer,
  rows: readonly number[] = layer.features.map((_, index) => index)
): RecipeInput {
  const {kind, fields, count} = getAnalysisInput(layer, rows);
  const preferred = fields.find(field => field.key === layer.style.field);
  return {
    kind,
    count,
    keys: layer.keys,
    fields: preferred ? [preferred, ...fields.filter(field => field !== preferred)] : fields,
    hasPolygons:
      kind === 'polygon' ||
      (kind === 'mixed' && rows.some(row => layer.features[row].geometry.type.endsWith('Polygon')))
  };
}

function getStepChoices(input: RecipeInput) {
  const fields = input.fields.map(field => field.key);
  const {rank, lag, standardize} = getFieldChoices(input.fields, new Set(input.keys), input.count);
  const options = {
    extract: fields,
    centers: fields,
    measure: input.kind === 'point' ? undefined : fields,
    grid: input.kind === 'point' ? fields : undefined,
    buffer: fields,
    calculate: fields.length ? fields : undefined,
    lag: lag.length ? lag.map(field => field.key) : undefined,
    standardize: standardize.length ? standardize.map(field => field.key) : undefined,
    rank: rank.length ? rank.map(field => field.key) : undefined,
    filter: fields.length ? fields : undefined
  };
  const operations = (Object.keys(options) as MapRecipeStep['type'][]).filter(
    type => options[type]
  );
  return {options, operations, keys: input.keys};
}

function getStepIssue(input: RecipeInput, step: MapRecipeStep, fields: string[]) {
  if (step.type === 'grid' && input.kind !== 'point')
    return 'Counting cells needs points. Move Bounding box centers before this step.';
  if (step.type === 'measure' && input.kind === 'point')
    return 'Measure lines or polygons. Move this step before the conversion to points or after a buffer.';
  if ('meters' in step && !(step.meters > 0 && Number.isFinite(step.meters)))
    return 'Enter a positive distance in meters.';
  if (step.type === 'filter' && !Number.isFinite(step.value)) return 'Enter a numeric threshold.';
  if ('field' in step) {
    const [output] = getStepFields(step);
    if (output && input.keys.includes(output))
      return `“${output}” already exists. Change the field or remove this step.`;
    const required = step.type === 'calculate' ? [step.left, step.right] : [step.field];
    const missing = required.find(field => !fields.includes(field));
    if (missing !== undefined) {
      if (input.fields.some(field => field.key === missing)) {
        return step.type === 'lag'
          ? 'Choose a field with at least two finite values.'
          : 'Choose a field with varying values.';
      }
      return 'Choose a numeric field from this input or move its calculation before this step.';
    }
    if (
      step.type === 'calculate' &&
      (!step.field.trim() || /^(fips|geoid)$/i.test(step.field.trim()))
    )
      return 'Choose a new numeric field name.';
  }
  return '';
}

// Propagate the output schema without running expensive operations during edits.
// Derived values and the exact rows retained by filters are checked at run time.
function getStepOutput(input: RecipeInput, step: MapRecipeStep): RecipeInput {
  if (step.type === 'grid')
    return {kind: 'polygon', hasPolygons: true, keys: ['count'], fields: [{key: 'count'}]};
  if (step.type === 'centers') return {...input, kind: 'point', hasPolygons: false};
  if (step.type === 'buffer') return {...input, kind: 'polygon', hasPolygons: true};
  const outputs = getStepFields(step).filter(Boolean);
  if (!outputs.length) return input;
  // Lines receive a null area property, even when an older column shared its name.
  const numeric = step.type === 'measure' && !input.hasPolygons ? ['lengthMeters'] : outputs;
  const ranked =
    step.type === 'rank' ? input.fields.find(field => field.key === step.field) : undefined;
  return {
    ...input,
    keys: [...new Set([...input.keys, ...outputs])],
    fields: [
      ...numeric.map(key => ({...ranked, key})),
      ...input.fields.filter(field => !outputs.includes(field.key))
    ]
  };
}

export function planRecipe(input: RecipeInput, steps: readonly MapRecipeStep[]) {
  let current = input;
  const stages = steps.map(step => {
    const choices = getStepChoices(current);
    const fields = choices.options[step.type] ?? [];
    const issue = getStepIssue(current, step, fields);
    if (!issue) current = getStepOutput(current, step);
    return {...choices, fields, issue, output: current.kind};
  });
  return {stages, next: getStepChoices(current)};
}

export function getRecipePresets(layer: MapLayer, input = getRecipeInput(layer)): MapRecipe[] {
  const {kind} = input;
  const {options} = getStepChoices(input);
  const presets: MapRecipe[] = [];
  if (kind === 'line' || kind === 'polygon') {
    const area = kind === 'polygon';
    presets.push({
      name: area ? 'Rank by area' : 'Rank by length',
      steps: [{type: 'measure'}, {type: 'rank', field: area ? 'areaSquareMeters' : 'lengthMeters'}]
    });
  }
  presets.push({
    name: 'Rank occupied cells',
    steps: [
      ...(kind === 'point' ? [] : [{type: 'centers'} as const]),
      {type: 'grid', meters: 50000},
      {type: 'rank', field: 'count'}
    ]
  });
  if (options.lag) {
    const field = options.lag[0];
    const mean = {type: 'lag', field, meters: 100000} as const;
    presets.push({
      name: 'Difference from neighbors',
      steps: [
        mean,
        {
          type: 'calculate',
          field: 'Local difference',
          operator: 'subtract',
          left: field,
          right: getResultField(mean)
        }
      ]
    });
  }
  if (options.standardize) {
    const score = {type: 'standardize', field: options.standardize[0]} as const;
    presets.push({
      name: 'One standard deviation above average',
      steps: [score, {type: 'filter', field: getResultField(score), operator: 'atLeast', value: 1}]
    });
  }
  presets.push({name: 'Custom recipe', steps: [{type: 'extract'}]});
  return presets.filter(
    preset =>
      (input.count || preset.steps[0].type === 'extract') &&
      planRecipe(input, preset.steps).stages.every(stage => !stage.issue)
  );
}
