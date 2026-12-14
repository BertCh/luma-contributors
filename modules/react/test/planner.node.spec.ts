// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {
  getGPUAnalysisNextOperators,
  getGPUAnalysisPortSuccessors,
  queryGPUAnalysisOperators
} from '@luma-contributors/analysis/catalog';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test} from 'vitest';
import inventory from '../../../website/src/catalog/generated/inventory.json?raw';
import {
  getPipelineConnections,
  inspectPipelinePlan,
  parsePipelinePlan,
  PipelinePlanner,
  type PipelinePlan
} from '../src/planner';
import {
  catalog,
  exportPlan,
  filterChoices,
  importPlan,
  MAX_PLAN_BYTES,
  moveStage,
  removeStage,
  suggestions
} from '../src/planner/plan';
import {StageInputs} from '../src/planner/stage-inputs';
import {
  makeContributorDraft,
  type ContributorContract,
  type ContributorDraft
} from '../src/workbench';

const depth = {
  package: '@luma-contributors/analysis/splat-analysis',
  exportName: 'GPUSplatDepth'
} as const;
const fusion = {...depth, exportName: 'GPUSplatTSDFFusion'};
const via = {output: 'port.expected', input: 'depthRaster'};
const plan: PipelinePlan = {
  version: 1,
  stages: [
    {
      operator: depth,
      draft: {
        operator: depth,
        overload: 0,
        values: {minimumAlpha: 0},
        bindings: {frame: 'survey'},
        missing: []
      }
    },
    {operator: fusion, via}
  ]
};

test('public plan APIs detach snapshots and restore named port requirements from the catalog', () => {
  expect(getPipelineConnections(depth, fusion)).toContainEqual(via);
  const copy = parsePipelinePlan(JSON.stringify(plan));
  expect(copy).toEqual(plan);
  const detached = parsePipelinePlan(copy);
  detached.stages[0].draft!.bindings['frame'] = 'other';
  expect(copy).toEqual(plan);
  const review = inspectPipelinePlan(copy);
  expect(review.stages.map(stage => stage.operator.exportName)).toEqual([
    depth.exportName,
    fusion.exportName
  ]);
  expect(review.stages[1].connection).toMatchObject({
    port: {
      producerPort: {name: via.output},
      consumerPort: {name: via.input},
      requiredCompanions: expect.arrayContaining([expect.objectContaining({name: 'truncation'})]),
      unresolvedConditions: expect.arrayContaining([expect.stringContaining('depthKind')])
    }
  });
  expect(review.issues).toContainEqual(
    expect.objectContaining({stageIndex: 1, code: 'conditions'})
  );
  expect(review.bindings).toEqual([{stageIndex: 0, field: 'frame', name: 'survey'}]);
  expect(JSON.stringify(copy)).not.toContain('requiredCompanions');
});

test('inspection rechecks signatures, stale missing lists, binding names and scalar types', () => {
  const options = {
    bindingNames: ['city'],
    getContracts: () => [
      {
        props: [
          {name: 'minimumAlpha', type: 'number', optional: false},
          {name: 'frame', type: 'GPUSplatFramePort', optional: false},
          {name: 'output', type: 'DepthOutput', optional: false}
        ],
        outputs: []
      }
    ]
  };
  const review = inspectPipelinePlan(plan, options);
  expect(review.stages[0].missing).toEqual(['output']);
  expect(review.stages[0].draft?.missing).toEqual(['output']);
  expect(review.stages[0].issues.map(issue => issue.code)).toEqual([
    'missing-input',
    'unknown-binding'
  ]);
  expect(review.stages[1].missing).toEqual(['minimumAlpha', 'frame', 'output']);
  expect(plan.stages[0].draft?.missing).toEqual([]);
  for (const patch of [
    {overload: 12},
    {values: {minimumAlpha: '0'}},
    {values: {obsolete: false}},
    {bindings: {output: 'result', minimumAlpha: 'city'}, values: {}}
  ]) {
    const draft = {...plan.stages[0].draft, ...patch};
    const inspected = inspectPipelinePlan(
      {version: 1, stages: [{operator: depth, draft}]},
      options
    );
    expect(inspected.issues).toContainEqual(expect.objectContaining({code: 'invalid-draft'}));
  }
});

test('rejects malformed in-memory stages before losing draft data or trusting imported metadata', () => {
  const draft = plan.stages[0].draft!;
  for (const stage of [
    {operator: depth, draft: {...draft, operator: fusion}},
    {operator: depth, draft: {...draft, values: {minimumAlpha: Infinity}}},
    {operator: depth, draft: {...draft, values: {frame: false}}},
    {operator: depth, draft: {...draft, bindings: {frame: '  '}}},
    {operator: depth, draft: {...draft, overload: -1}},
    {operator: depth, draft: {...draft, missing: ['frame', 'frame']}},
    {operator: fusion, via: {...via, unresolvedConditions: []}},
    {operator: fusion, viia: via}
  ]) {
    expect(() => parsePipelinePlan({version: 1, stages: [{operator: depth}, stage]})).toThrow(
      /Stage 2/
    );
  }
});

test('moving a repeated producer clears changed handoffs and retains intact pairs', () => {
  const rows = importPlan({version: 1, stages: [...plan.stages, ...plan.stages]});
  const reordered = moveStage(rows, 0, 1);
  expect(reordered[0].connection).toBeUndefined();
  expect(reordered[1].draft).toEqual(plan.stages[0].draft);
  expect(reordered[3].connection).toBe(rows[3].connection);
  expect(rows[1].connection).toBeDefined();
  const swapped = moveStage(rows, 2, 1);
  expect(swapped[2].connection).toBeUndefined();
  expect(swapped[3].connection).toBeUndefined();
});

test('embedded plans summarize a collapsed review without rendering its entries or download', () => {
  const markup = renderToStaticMarkup(
    createElement(PipelinePlanner, {initialPlan: plan, bindingNames: []})
  );
  for (const text of ['Review plan', 'Coordinates', 'needs binding', 'Move down', 'Duplicate']) {
    expect(markup).toContain(text);
  }
  expect(markup).toContain('1 binding');
  expect(markup).not.toContain('frame ← survey');
  expect(markup).not.toContain('data:application/json');
  expect(markup).not.toContain('Inspect ↗');
});

test('an initially invalid controlled plan leaves a usable empty editor', () => {
  const invalid = {...plan, stages: [{operator: fusion, via}]};
  const markup = renderToStaticMarkup(createElement(PipelinePlanner, {plan: invalid}));
  expect(markup).toContain('Stage 1 has an invalid connection. Showing an empty plan.');
  expect(markup).toContain('Export JSON');
  expect(markup).toContain('Search contributors');
});

test('a controlled plan without a change handler renders inspection and export without stage mutations', () => {
  const markup = renderToStaticMarkup(createElement(PipelinePlanner, {plan, onInspect() {}}));
  expect(markup).toContain('<button type="button" disabled="">Import JSON</button>');
  expect(markup).toContain('<button type="button" class="pp-primary">Export JSON</button>');
  expect(markup).toContain('<button type="button" aria-label="Remove stage 1" disabled="">');
  expect(markup).toContain('<button type="button">Inspect ↗</button>');
});

function getGeneratedSignature(exportName: string) {
  const {
    symbols
  }: {
    symbols: (ContributorContract & {
      symbol: string;
      importPath: string;
      overloads?: ContributorContract[];
    })[];
  } = JSON.parse(inventory);
  const entry = symbols.find(symbol => symbol.symbol === exportName);
  if (!entry) throw new Error(`Missing inventory fixture ${exportName}.`);
  const operator = {package: entry.importPath, exportName} as ContributorDraft['operator'];
  return {operator, contracts: entry.overloads ?? [entry]};
}

function renderStageDraft(draft: ContributorDraft, contracts: readonly ContributorContract[]) {
  const [row] = importPlan({version: 1, stages: [{operator: draft.operator, draft}]});
  return renderToStaticMarkup(
    createElement(StageInputs, {
      row,
      source: {getContracts: () => contracts, failed: false, loading: false, retry() {}},
      update() {}
    })
  );
}

test('merged inventory signatures check the concrete route without changing the saved overload', () => {
  const {operator, contracts} = getGeneratedSignature('addBuildingTessellationRecipe');
  const workbenchDraft = makeContributorDraft(operator, contracts, 3, {
    mode: 'local',
    buildingCount: '2',
    sampleSpacing: '1',
    sampleCapacity: '10',
    vertexTolerance: '0.1',
    segments: 'segments',
    segmentBuildingIds: 'ids',
    enclosure: 'outline'
  });
  expect(workbenchDraft.missing).toEqual(['candidateRadius']);
  const draft = {...workbenchDraft, missing: []};
  function inspect(values: ContributorDraft['values']) {
    return inspectPipelinePlan(
      {version: 1, stages: [{operator, draft: {...draft, values}}]},
      {getContracts: () => contracts}
    );
  }
  const incomplete = inspect(draft.values);
  expect(incomplete.stages[0].missing).toEqual(['candidateRadius']);
  expect(incomplete.stages[0].draft?.overload).toBe(3);
  const markup = renderStageDraft(draft, contracts);
  expect(markup).toMatch(/candidateRadius<span> \*<\/span><\/label>/);
  expect(markup).toContain('7 of 8 required inputs set');
  expect(inspect({...draft.values, candidateRadius: 5}).issues).toEqual([]);
  expect(inspect({...draft.values, mode: 'reference'}).stages[0].missing).toContain('capacity');
  const {mode, ...withoutMode} = draft.values;
  expect(mode).toBe('local');
  expect(inspect(withoutMode).issues).toContainEqual(
    expect.objectContaining({code: 'unchecked-draft'})
  );
  expect(renderStageDraft({...draft, values: withoutMode}, contracts)).not.toContain(
    'required inputs set'
  );
});

test('the merged building signature displays retained route-only inputs for removal', () => {
  const {operator, contracts} = getGeneratedSignature('addBuildingTessellationRecipe');
  const overload = contracts.findIndex(contract => contract.mode?.values.length === 2);
  const local = renderStageDraft(
    {
      operator,
      overload,
      values: {mode: 'local'},
      bindings: {capacity: 'previous-capacity'},
      missing: []
    },
    contracts
  );
  expect(local).toContain('Inputs from another signature');
  expect(local).toContain('Remove capacity');
  expect(local).toContain('previous-capacity');
  const reference = renderStageDraft(
    {
      operator,
      overload,
      values: {mode: 'reference', candidateRadius: 5, maximumGridVisits: 16},
      bindings: {parameters: 'previous-parameters'},
      missing: []
    },
    contracts
  );
  expect(reference).toContain('Remove maximumGridVisits');
  expect(reference).toContain('Remove parameters');
  expect(reference).not.toContain('Remove candidateRadius');
});

test('an inventory contract that lost its tensor alternatives stays unchecked', () => {
  const {operator, contracts} = getGeneratedSignature('GPUTensorFieldEigen');
  const draft: ContributorDraft = {
    operator,
    overload: 0,
    values: {dimension: 2},
    bindings: {parameters: 'settings', output: 'result'},
    missing: []
  };
  const review = inspectPipelinePlan(
    {version: 1, stages: [{operator, draft}]},
    {getContracts: () => contracts}
  );
  expect(review.issues).toEqual([
    expect.objectContaining({
      code: 'unchecked-draft',
      message: expect.stringContaining('packed-tensor')
    })
  ]);
});

test.each([
  {
    exportName: 'GPUNetworkTraversalAdapter',
    values: {kind: 'csr'},
    bindings: {},
    route: 'CSR or dense'
  },
  {
    exportName: 'GPUNetworkTraversalAdapter',
    values: {kind: 'dense'},
    bindings: {},
    route: 'CSR or dense'
  },
  {
    exportName: 'GPUSensitivityIndices',
    values: {method: 'sobol', parameterCount: 2, columnCount: 1},
    bindings: {modelOutputs: 'samples', parameters: 'parameters', output: 'result'},
    route: 'Sobol or Morris'
  },
  {
    exportName: 'GPUFlorence2',
    values: {stage: 'encode'},
    bindings: {device: 'device', weights: 'weights', output: 'output'},
    route: 'encoder or decoder'
  }
] satisfies {
  exportName: string;
  values: ContributorDraft['values'];
  bindings: ContributorDraft['bindings'];
  route: string;
}[])('flattened $exportName inputs are unchecked for $values', ({
  exportName,
  values,
  bindings,
  route
}) => {
  const {operator, contracts} = getGeneratedSignature(exportName);
  const draft = {operator, overload: 0, values, bindings, missing: []};
  expect(
    inspectPipelinePlan({version: 1, stages: [{operator, draft}]}, {getContracts: () => contracts})
      .issues
  ).toEqual([
    expect.objectContaining({code: 'unchecked-draft', message: expect.stringContaining(route)})
  ]);
});

test('generated numeric literals and boolean literals check the exact scalar and reject bindings', () => {
  const {operator, contracts} = getGeneratedSignature('GPURasterOccupancyFrontiers');
  const draft = makeContributorDraft(operator, contracts[0], 0, {
    connectivity: '4',
    grid: 'grid',
    input: 'map',
    output: 'result'
  });
  expect(draft.values).toEqual({connectivity: 4});
  expect(draft.bindings).toEqual({grid: 'grid', input: 'map', output: 'result'});
  function inspect(value: ContributorDraft, signatures = contracts) {
    return inspectPipelinePlan(
      {version: 1, stages: [{operator, draft: value}]},
      {getContracts: () => signatures}
    );
  }
  expect(inspect(draft).issues).toEqual([]);
  const invalidDrafts: ContributorDraft[] = [
    {...draft, values: {}, bindings: {...draft.bindings, connectivity: '8'}},
    {...draft, values: {connectivity: '4'}},
    {...draft, values: {connectivity: 7}}
  ];
  for (const value of invalidDrafts) {
    expect(inspect(value).issues).toContainEqual(expect.objectContaining({code: 'invalid-draft'}));
    expect(inspect(value).stages[0].missing).toEqual(['connectivity']);
  }
  const invalidMarkup = renderStageDraft({...draft, values: {connectivity: 7}}, contracts);
  expect(invalidMarkup).toContain('3 of 4 required inputs set');
  expect(invalidMarkup).toContain('Saved value 7 needs a new selection.');
  expect(invalidMarkup).not.toContain('4 of 4 required inputs set');
  const signatures = [
    {
      ...contracts[0],
      props: [...contracts[0].props, {name: 'enabled', type: 'true | undefined', optional: false}]
    }
  ];
  expect(inspect({...draft, values: {...draft.values, enabled: true}}, signatures).issues).toEqual(
    []
  );
  expect(
    inspect({...draft, values: {...draft.values, enabled: false}}, signatures).issues
  ).toContainEqual(
    expect.objectContaining({code: 'invalid-draft', message: 'enabled requires true | undefined.'})
  );
  const truncated = [
    {
      ...contracts[0],
      props: [
        ...contracts[0].props,
        {name: 'resource', type: 'Resource<"one" | …', optional: false}
      ]
    }
  ];
  expect(
    inspect({...draft, bindings: {...draft.bindings, resource: 'input'}}, truncated).issues
  ).toEqual([
    expect.objectContaining({
      code: 'unchecked-draft',
      message: 'resource has an incomplete input type.'
    })
  ]);
});

const mixedAlternativeCases: {
  exportName: string;
  field: string;
  value: number | boolean;
  otherValues: ContributorDraft['values'];
  bindings: ContributorDraft['bindings'];
}[] = [
  {
    exportName: 'GPUGeographicallyWeightedRegression',
    field: 'indexGridSize',
    value: false,
    otherValues: {predictorCount: 2},
    bindings: {
      positions: 'positions',
      predictors: 'predictors',
      response: 'response',
      parameters: 'parameters',
      output: 'output'
    }
  },
  {
    exportName: 'GPULocalSpatialHeteroscedasticity',
    field: 'residualPower',
    value: 1,
    otherValues: {},
    bindings: {weights: 'weights', values: 'values', output: 'output'}
  }
];

test.each(
  mixedAlternativeCases
)('$exportName accepts scalar and binding alternatives for $field', ({
  exportName,
  field,
  value,
  otherValues,
  bindings
}) => {
  const {operator, contracts} = getGeneratedSignature(exportName);
  function inspect(values: ContributorDraft['values'], bindings: ContributorDraft['bindings']) {
    const draft = {operator, overload: 0, values, bindings, missing: []};
    return inspectPipelinePlan(
      {version: 1, stages: [{operator, draft}]},
      {getContracts: () => contracts}
    ).issues;
  }
  for (const issues of [
    inspect({...otherValues, [field]: value}, bindings),
    inspect(otherValues, {...bindings, [field]: 'resource'})
  ]) {
    expect(issues.every(issue => issue.code === 'unchecked-draft')).toBe(true);
    expect(issues.some(issue => issue.message.startsWith(field))).toBe(false);
  }
  expect(inspect({...otherValues, [field]: 'unsupported'}, bindings)).toContainEqual(
    expect.objectContaining({
      code: 'invalid-draft',
      message: expect.stringMatching(new RegExp(`^${field} requires`))
    })
  );
});

test.each([
  'MeshArrowIngress',
  'GPUQueryScope'
])('empty input metadata is unchecked for %s', exportName => {
  const {operator, contracts} = getGeneratedSignature(exportName);
  expect(contracts[0].props).toEqual([]);
  const draft = {operator, overload: 0, values: {}, bindings: {}, missing: []};
  for (const stage of [{operator}, {operator, draft}]) {
    expect(
      inspectPipelinePlan({version: 1, stages: [stage]}, {getContracts: () => contracts}).issues
    ).toEqual([expect.objectContaining({code: 'unchecked-draft'})]);
  }
});

test('imports cap UTF-8 bytes and stage counts for wire and in-memory plans', () => {
  const json = JSON.stringify(plan);
  expect(parsePipelinePlan(json.padEnd(MAX_PLAN_BYTES))).toEqual(plan);
  expect(() => parsePipelinePlan(json.padEnd(MAX_PLAN_BYTES + 1))).toThrow(/2 MiB/);
  const unicode = JSON.stringify({...plan, comment: 'é'.repeat(MAX_PLAN_BYTES / 2)});
  expect(unicode.length).toBeLessThan(MAX_PLAN_BYTES);
  expect(() => parsePipelinePlan(unicode)).toThrow(/2 MiB/);

  const largest = {version: 1, stages: Array.from({length: 128}, () => ({operator: depth}))};
  expect(parsePipelinePlan(largest)).toEqual(largest);
  largest.stages.push({operator: depth});
  for (const input of [largest, JSON.stringify(largest)]) {
    expect(() => parsePipelinePlan(input)).toThrow(/128 stages/);
  }
});

test('imports and exports enforce per-field, per-draft and aggregate plan budgets', () => {
  function stage(values: ContributorDraft['values'], bindings = {}, missing: string[] = []) {
    return {operator: depth, draft: {operator: depth, overload: 0, values, bindings, missing}};
  }
  const allowedText = 'a'.repeat(4095);
  const text = {version: 1, stages: Array.from({length: 64}, () => stage({a: allowedText}))};
  expect(parsePipelinePlan(text)).toEqual(text);
  const rows = importPlan(text);
  expect(() => exportPlan([...rows, rows[0]])).toThrow(/262144 draft text/);
  expect(() => parsePipelinePlan({...text, stages: [...text.stages, stage({a: '1'})]})).toThrow(
    /262144 draft text/
  );
  for (const oversized of [
    stage({a: allowedText + 'aa'}),
    stage({}, {a: allowedText + 'aa'}),
    stage({}, {}, [allowedText + 'aa']),
    stage({[allowedText + 'aa']: false})
  ]) {
    expect(() => parsePipelinePlan({version: 1, stages: [oversized]})).toThrow(/4096 characters/);
  }

  const values = Object.fromEntries(Array.from({length: 126}, (_, index) => ['value' + index, 0]));
  const fullDraft = stage(values, {input: 'source'}, ['output']);
  const entries = {version: 1, stages: Array.from({length: 32}, () => fullDraft)};
  expect(parsePipelinePlan(entries)).toEqual(entries);
  expect(() =>
    parsePipelinePlan({...entries, stages: [...entries.stages, stage({}, {}, ['output'])]})
  ).toThrow(/4096 draft entries/);
  expect(() =>
    parsePipelinePlan({version: 1, stages: [stage(values, {input: 'source'}, ['output', 'more'])]})
  ).toThrow(/128 entries/);
});

test('planner sources and specs declare their license and attribution', () => {
  for (const file of [
    '../src/planner/index.tsx',
    '../src/planner/plan.ts',
    '../src/planner/stage-inputs.tsx',
    './planner.node.spec.ts',
    './planner.spec.ts'
  ]) {
    expect(readFileSync(new URL(file, import.meta.url), 'utf8').split('\n', 2), file).toEqual([
      '// SPDX-License-Identifier: MIT',
      '// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors'
    ]);
  }
});

test('catalog preserves qualified identities, helpers and resolved kind filters', () => {
  const operators = queryGPUAnalysisOperators({includeHelpers: true});
  expect(new Set(catalog.map(entry => entry.key)).size).toBe(operators.length);
  expect(catalog.some(entry => entry.operator.role === 'helper')).toBe(true);
  const choices = catalog.map(entry => ({entry}));
  const duplicate = filterChoices(choices, 'addVisibilityGraphRecipe', '', '');
  expect(new Set(duplicate.map(choice => choice.entry.family)).size).toBeGreaterThan(1);
  const entry = catalog.find(item => item.inputs.length && item.outputs.length)!;
  const filtered = filterChoices(
    choices,
    entry.identity.exportName.toUpperCase(),
    entry.inputs[0],
    entry.outputs[0]
  );
  expect(filtered).toContainEqual({entry});
  expect(filterChoices(choices, '', 'invalid', '')).toEqual([]);
});

test('typed edges come from the next-operator index and survive a JSON round trip', () => {
  const producer = catalog.find(entry =>
    entry.outputs.some(kind => getGPUAnalysisNextOperators(kind).length)
  )!;
  const next = suggestions(producer).find(
    choice => choice.connection && 'kind' in choice.connection
  )!;
  if (!next.connection || !('kind' in next.connection)) throw new Error('Missing type match');
  expect(getGPUAnalysisNextOperators(next.connection.kind)).toContainEqual(next.entry.identity);
  const stages = [{entry: producer}, next];
  expect(importPlan(exportPlan(stages))).toEqual(stages);
  expect(inspectPipelinePlan(exportPlan(stages)).issues).toContainEqual(
    expect.objectContaining({stageIndex: 1, code: 'kind-only'})
  );
});

test('audited alternatives preserve separate named ports, conditions, companions and drafts', () => {
  const entry = catalog.find(item => item.identity.exportName === 'GPUSplatDepth')!;
  const audit = getGPUAnalysisPortSuccessors(entry.identity);
  if (audit.status !== 'audited') throw new Error('Expected audited producer');
  const choices = suggestions(entry).filter(
    choice => choice.connection && 'port' in choice.connection
  );
  expect(choices.map(choice => choice.connection)).toEqual(audit.candidates.map(port => ({port})));
  expect(choices.length).toBeGreaterThan(1);
  const draft = {
    operator: entry.identity,
    overload: 0,
    values: {amount: 0, enabled: false},
    bindings: {scene: 'source'},
    missing: ['frame']
  };
  for (const next of choices) {
    const stages = [{entry, draft}, next];
    const json = exportPlan(stages);
    expect(json).not.toContain('unresolvedConditions');
    expect(importPlan(json)).toEqual(stages);
    const invalid = JSON.parse(json);
    invalid.stages[1].via.input = 'unknown';
    expect(() => importPlan(JSON.stringify(invalid))).toThrow(/connection/);
  }
  expect(removeStage([{entry}, choices[0], choices[1]], 1)[1].connection).toBeUndefined();
});

test('invalid plans fail before replacing the current pipeline', () => {
  const operator = catalog[0].identity;
  for (const stage of [
    {operator: {...operator, package: 'unknown'}},
    {operator, draft: {}},
    {operator, via: {kind: 'attributes'}},
    null
  ]) {
    expect(() => importPlan(JSON.stringify({version: 1, stages: [stage]}))).toThrow(/Stage 1/);
  }
  expect(() => importPlan('{"version":2,"stages":[]}')).toThrow(/version/);
  expect(importPlan(exportPlan([]))).toEqual([]);
});

test('planner renders catalog, accessible controls and design-only scope without a host loader', () => {
  const markup = renderToStaticMarkup(createElement(PipelinePlanner, {onInspect: () => {}}));
  for (const text of [
    'Search contributors',
    'Input data kind',
    'Output data kind',
    'Import JSON',
    'Export JSON',
    'No GPU execution',
    catalog[0].identity.exportName
  ]) {
    expect(markup).toContain(text);
  }
});
