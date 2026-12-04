// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {expect, test} from 'vitest';
import {isPlainRecordPrototype} from '@luma-contributors/analysis/analysis-core';
import {parseKeplerGroupBySettings} from '../../src/aggregation/kepler-group-by';
import type {
  CatalogOperationBinding,
  CatalogParameterValue
} from '../../src/analysis/catalog-binding-types';
import {captureKeplerOperationOverrides} from '../../src/descriptors/default-parameters';
import {parseKeplerAnalysisRecipe} from '../../src/recipes/analysis-recipe';
import {isKeplerPlainRecord} from '../../src/recipes/kepler-plain-record';
import {
  parseKeplerSandboxState,
  serializeKeplerSandboxState
} from '../../src/recipes/sandbox-state';
import {
  parseWorkflowAnalysisTemplate,
  serializeWorkflowAnalysisTemplate
} from '../../src/workflows/workflow-analysis-template-parser';
import {parseWorkflowDraft} from '../../src/workflows/workflow-assistant';
import {
  parseWorkflowDocument,
  serializeWorkflowDocument
} from '../../src/workflows/workflow-document';
import {parseWorkflowClipboard} from '../../src/workflows/workflow-edit';
import type {WorkflowDocument} from '../../src/workflows/workflow-types';
import {makeFixtureDocument, makeFixtureRegistry} from './workflow-fixtures';

function copyIntoRealm(value: unknown, nullPrototype = false): unknown {
  return runInNewContext(
    `JSON.parse(payload, (key, item) => useNullPrototype && item &&
      typeof item === 'object' && !Array.isArray(item) ? Object.setPrototypeOf(item, null) : item)`,
    {payload: JSON.stringify(value), useNullPrototype: nullPrototype}
  );
}

test('Kepler plain-record recognition agrees with analysis for both realms', () => {
  class RecordInstance {}
  const cases: [object, boolean][] = [
    [{}, true],
    [Object.create(null), true],
    [runInNewContext('({field: 1})'), true],
    [runInNewContext('Object.create(null)'), true],
    [[], false],
    [runInNewContext('[]'), false],
    [new RecordInstance(), false],
    [runInNewContext('new (class RecordInstance {})()'), false],
    [Object.create({field: 1}), false]
  ];
  for (const [value, expected] of cases) {
    expect(isPlainRecordPrototype(Object.getPrototypeOf(value))).toBe(expected);
    expect(isKeplerPlainRecord(value)).toBe(expected);
  }
  // An array with its prototype removed is still an array, despite the record prototype test.
  expect(isKeplerPlainRecord(Object.setPrototypeOf([], null))).toBe(false);
  const fakeRoot = Object.create(null);
  const getter = () => {
    throw new Error('Constructor getter was read');
  };
  Object.defineProperty(fakeRoot, 'constructor', {get: getter});
  expect(isKeplerPlainRecord(Object.create(fakeRoot))).toBe(false);
});

test.each([
  false,
  true
])('workflow readers keep their JSON bytes for foreign records (null prototypes: %s)', nullPrototype => {
  const document = makeFixtureDocument();
  const clipboard = {
    schemaVersion: 1,
    sourceWorkflowId: document.id,
    steps: document.steps,
    inputs: document.inputs
  };
  const template = {
    schemaVersion: 1,
    id: 'realm-template',
    title: 'Realm template',
    question: 'prepare-data',
    method: 'Scaling',
    document,
    slots: [],
    exposed: [],
    reads: {summary: 'Scaled fixture output.', cautions: []}
  };
  const draft = {
    title: 'Realm draft',
    steps: [{id: 'source', operationId: 'fixture-source', parameters: {}}]
  };
  const readDraft = (value: unknown) =>
    serializeWorkflowDocument(
      parseWorkflowDraft(value, {registry: makeFixtureRegistry()}).document
    );
  const readTemplate = (value: unknown) =>
    serializeWorkflowAnalysisTemplate(parseWorkflowAnalysisTemplate(value));
  for (const [read, value] of [
    [(input: unknown) => serializeWorkflowDocument(parseWorkflowDocument(input)), document],
    [parseWorkflowClipboard, clipboard],
    [readTemplate, template],
    [readDraft, draft]
  ] as const) {
    expect(JSON.stringify(read(copyIntoRealm(value, nullPrototype)))).toBe(
      JSON.stringify(read(value))
    );
  }
});

test('cross-realm workflow acceptance retains own data and plain array checks', () => {
  const document = makeFixtureDocument();
  const foreign = copyIntoRealm(document) as typeof document;
  const getter = () => {
    throw new Error('Title getter was read');
  };
  Object.defineProperty(foreign, 'title', {enumerable: true, get: getter});
  expect(() => parseWorkflowDocument(foreign)).toThrow(
    /document\.title: must be an enumerable own data field/
  );
  const subclass = runInNewContext('new (class Steps extends Array {})()');
  expect(() => parseWorkflowDocument({...document, steps: subclass})).toThrow(
    /document\.steps: inherited fields/
  );
  expect(() =>
    parseWorkflowDraft({title: 'Draft', steps: subclass}, {registry: makeFixtureRegistry()})
  ).toThrow(/arguments\.steps: must contain only own data items/);
  const inherited = runInNewContext('Object.assign(Object.create({title: "Inherited"}), fields)', {
    fields: {schemaVersion: 1, steps: [], inputs: []}
  });
  expect(() => parseWorkflowDocument(inherited)).toThrow(/document\.title: inherited fields/);
  expect(() => parseWorkflowClipboard(inherited)).toThrow(/Clipboard: Expected an object/);
});

test('workflow serialization retains the pre-change field order and optional fields', () => {
  const fixture: WorkflowDocument = {
    id: 'archive',
    title: 'Archived workflow',
    description: 'Nested settings',
    schemaVersion: 1,
    settings: {autoRun: false, engine: 'cpu'},
    inputs: [],
    steps: [
      {
        id: 'scale',
        operationId: 'fixture-scale',
        position: {y: -2, x: 7},
        label: 'Scale observations',
        parameters: {factor: {value: 3, from: 'static'}},
        inputs: {},
        disabled: false,
        display: ['data'],
        onFallback: 'stop',
        note: 'Keep these exact bytes'
      }
    ]
  };
  const bytes =
    '{"schemaVersion":1,"id":"archive","title":"Archived workflow","description":"Nested settings",' +
    '"inputs":[],"steps":[{"id":"scale","operationId":"fixture-scale","label":"Scale observations",' +
    '"inputs":{},"parameters":{"factor":{"from":"static","value":3}},"display":["data"],' +
    '"onFallback":"stop","position":{"x":7,"y":-2},"note":"Keep these exact bytes"}],' +
    '"settings":{"engine":"cpu","autoRun":false}}';
  expect(JSON.stringify(serializeWorkflowDocument(fixture))).toBe(bytes);
  expect(
    JSON.stringify(serializeWorkflowDocument(parseWorkflowDocument(copyIntoRealm(fixture))))
  ).toBe(bytes);
});

test('a foreign root prototype cannot provide a required Group By, recipe or sandbox field', () => {
  const foreign = runInNewContext(`
    Object.prototype.population = 'all';
    Object.prototype.schemaVersion = 1;
    ({
      groupBy: {keyColumn: 'group', aggregations: [], numericalPolicy: 'float32'},
      recipe: {schemaVersion: 1, algorithmVersion: 1, id: 'scores',
        source: {datasetId: 'fixture', revision: 1}, backendPolicy: 'require-gpu',
        operation: {kind: 'standardize', column: 'value', method: 'z-score', variance: 'sample'}},
      sandbox: {sources: [], selections: [], analyses: [], nativeConfig: {config: 2}}
    })
  `) as {groupBy: unknown; recipe: unknown; sandbox: unknown};
  expect(() => parseKeplerGroupBySettings(foreign.groupBy)).toThrow(
    'Group By requires all source rows'
  );
  expect(() => parseKeplerAnalysisRecipe(foreign.recipe)).toThrow('Unsupported recipe option');
  expect(() => parseKeplerSandboxState(foreign.sandbox)).toThrow('Unsupported sandbox version');
});

test('Kepler own-field readers keep the original receiver of same-realm getters', () => {
  const populations = new WeakMap<object, string>();
  const settings = {
    keyColumn: 'category',
    aggregations: [],
    numericalPolicy: 'float32',
    get population() {
      return this.hasOwnProperty('keyColumn') ? populations.get(this) : undefined;
    }
  };
  populations.set(settings, 'all');
  expect(parseKeplerGroupBySettings(settings).population).toBe('all');

  const labels = new WeakMap<object, string>();
  const recipe = {
    schemaVersion: 1,
    algorithmVersion: 1,
    get id() {
      return labels.get(this);
    },
    source: {datasetId: 'fixture', revision: 1},
    population: 'all',
    backendPolicy: 'require-gpu',
    operation: {kind: 'standardize', column: 'value', method: 'z-score', variance: 'sample'}
  };
  labels.set(recipe, 'scores');
  expect(parseKeplerAnalysisRecipe(recipe).id).toBe('scores');

  const config = {
    get value() {
      return labels.get(this);
    }
  };
  labels.set(config, 'saved');
  const state = {schemaVersion: 1, sources: [], selections: [], analyses: [], nativeConfig: config};
  expect(parseKeplerSandboxState(state).nativeConfig).toEqual({value: 'saved'});
});

test('Group By, recipes, sandbox JSON and parameter overrides accept the new realms', () => {
  const groupBy = {
    keyColumn: 'group',
    aggregations: [{column: 'value', operation: 'sum', name: 'total'}],
    population: 'all',
    numericalPolicy: 'float32'
  };
  const source = {datasetId: 'values', revision: 2};
  const recipe = {
    schemaVersion: 1,
    algorithmVersion: 1,
    id: 'z-scores',
    source,
    population: 'all',
    backendPolicy: 'require-gpu',
    operation: {kind: 'standardize', column: 'value', method: 'z-score', variance: 'sample'}
  };
  const sandbox = {
    schemaVersion: 1,
    sources: [],
    analyses: [],
    selections: [],
    nativeConfig: {view: {bounds: [-2, 9]}},
    settings: {extensions: {example: true}}
  };
  const binding: Pick<CatalogOperationBinding, 'id' | 'parameters'> = {
    id: 'realm-test',
    parameters: [{name: 'factor', label: 'Factor', kind: 'number'}]
  };
  for (const nullPrototype of [false, true]) {
    expect(parseKeplerGroupBySettings(copyIntoRealm(groupBy, nullPrototype))).toEqual(groupBy);
    expect(parseKeplerAnalysisRecipe(copyIntoRealm(recipe, nullPrototype))).toEqual(
      parseKeplerAnalysisRecipe(recipe)
    );
    expect(
      serializeKeplerSandboxState(parseKeplerSandboxState(copyIntoRealm(sandbox, nullPrototype)))
    ).toBe(serializeKeplerSandboxState(parseKeplerSandboxState(sandbox)));
    expect(
      captureKeplerOperationOverrides(
        binding,
        copyIntoRealm({factor: 3.5}, nullPrototype) as Record<string, CatalogParameterValue>
      )
    ).toEqual({factor: 3.5});
  }
  const foreignOverrides = runInNewContext('Object.create({extra: 3})');
  expect(() => captureKeplerOperationOverrides(binding, foreignOverrides)).toThrow(
    /realm-test: extra is an unknown parameter/
  );
  expect(() => parseKeplerGroupBySettings(runInNewContext('new (class Settings {})()'))).toThrow(
    'Expected a plain Group By settings object'
  );
  expect(() => parseKeplerAnalysisRecipe([])).toThrow('Expected a plain recipe object');
  expect(() => parseKeplerSandboxState(copyIntoRealm({...sandbox, extra: 1}))).toThrow(
    'Unknown sandbox property'
  );
});
