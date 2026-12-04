// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {fromRecordedLensFile, getLensScenario} from '../../src/computation-lenses/index';
import {captureLensScenarioRecord} from '../../src/computation-lenses/run-lens-scenario';
import {
  CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID,
  registerCubeLayoutTransposeScenario
} from '../../src/computation-lenses/scenarios/gpu-dataframe/cube-layout-transpose/cube-layout-transpose-scenario';
import {CUBE_LAYOUT_TRANSPOSE_VIEW_PACK} from '../../src/computation-lenses/scenarios/gpu-dataframe/cube-layout-transpose/cube-layout-transpose-views';
import {createDefaultViewRegistry} from '../../src/computation-views/registry/default-registry';
import {createViewContext} from '../../src/computation-views/registry/view-registry';
import {buildDecodedLensTwin} from '../../src/computation-views/twin/static-twin';
import {viewNodeToHtml} from '../../src/computation-views/view-node';
import {
  getRecordedCaptureNames,
  getStructureSignature
} from '../computation-lenses/scenario-declaration.test-utils';
import {referencePeriodMajorCube} from './cube-layout-transpose-reference';

test('captures every cube word and renders both orders and their mapped datum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenarioId = CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID;
  const unregister = getLensScenario(scenarioId)
    ? undefined
    : registerCubeLayoutTransposeScenario();
  const scenario = getLensScenario(scenarioId);
  unregister?.();
  if (!scenario) throw new Error(`Missing registered scenario ${scenarioId}`);
  const encoded = await captureLensScenarioRecord(scenario, device);
  const decoded = fromRecordedLensFile(JSON.parse(JSON.stringify(encoded)));
  const {record, presentation} = decoded;
  const {describeStructure} = await scenario.load();
  if (!describeStructure) throw new Error(`${scenario.id} must provide a structure declaration`);
  const declaration = await describeStructure(device);
  const names = getRecordedCaptureNames(record);
  expect(names).toEqual(['cellMajorValues', 'periodMajorValues', 'sourceIds', 'sourceRows']);
  expect(getStructureSignature(record, []).graphs).toEqual(
    getStructureSignature(declaration, []).graphs
  );
  expect(record.axes).toEqual(declaration.axes);
  expect(record.choices).toEqual(declaration.choices);
  expect(record.parameters).toEqual({missingCountWord: 0xffffffff});
  expect(record.parameters).toEqual(declaration.parameters);
  expect(record.refs.formulas).toEqual(declaration.refs.formulas);
  expect(record.captures?.runId).toBe(record.runId);
  expect(record.captures?.executionId).toBe(record.executionId);

  const capture = (name: string) => {
    const snapshot = record.captures?.snapshots.find(candidate => candidate.name === name);
    if (!snapshot) throw new Error(`Missing capture ${name}`);
    expect(snapshot).toMatchObject({provenance: 'gpu-readback', elementType: 'u32'});
    expect(snapshot.values).toBeInstanceOf(Uint32Array);
    return snapshot;
  };
  const cellMajor = capture('cellMajorValues');
  const periodMajor = capture('periodMajorValues');
  const sourceIds = capture('sourceIds');
  const sourceRows = capture('sourceRows');
  expect(cellMajor).toMatchObject({role: 'input', keySpace: 'cell-major'});
  expect(periodMajor).toMatchObject({role: 'output', keySpace: 'period-major'});
  expect(sourceIds).toMatchObject({role: 'input', keySpace: 'cell-major', components: 2});
  expect(sourceRows).toMatchObject({role: 'intermediate', keySpace: 'period-major'});
  expect(presentation?.primaryOutputCaptureId).toBe(periodMajor.id);

  const inputWords = [11, 0, 13, 21, 0xffffffff, 23];
  expect(Array.from(cellMajor.values)).toEqual(inputWords);
  expect(Array.from(periodMajor.values)).toEqual(referencePeriodMajorCube(inputWords, 2, 3));
  expect(Array.from(sourceIds.values)).toEqual([
    701, 90, 701, 40, 701, 70, 205, 90, 205, 40, 205, 70
  ]);
  expect(Array.from(sourceRows.values)).toEqual(referencePeriodMajorCube([0, 1, 2, 3, 4, 5], 2, 3));
  expect(cellMajor.values[4]).toBe(0xffffffff);
  expect(periodMajor.values[3]).toBe(0xffffffff);
  // The runner seeds every output word with a nonzero value before submission.
  expect(periodMajor.values[2]).toBe(0);

  const registry = createDefaultViewRegistry();
  if (!registry.getPack(CUBE_LAYOUT_TRANSPOSE_VIEW_PACK.id))
    registry.registerPack(CUBE_LAYOUT_TRANSPOSE_VIEW_PACK);
  const result = buildDecodedLensTwin(decoded, {scenario: scenarioId, rung: 'result'}, {registry});
  expect(result.viewId).toBe('cube-layout-transpose-result');
  const resultDocument = new DOMParser().parseFromString(result.figure.html, 'text/html');
  const tableCount = (keySpace: string, slot: number) =>
    resultDocument.querySelector(`[data-key-space="${keySpace}"] [data-cube-slot="${slot}"] td`)
      ?.textContent;
  expect(tableCount('cell-major', 4)).toBe('missing');
  expect(tableCount('period-major', 3)).toBe('missing');
  expect(tableCount('period-major', 2)).toBe('0');

  const datum = buildDecodedLensTwin(
    decoded,
    {scenario: scenarioId, rung: 'datum', datum: '3'},
    {registry}
  );
  expect(datum.viewId).toBe('cube-layout-transpose-datum');
  expect(datum.receipt?.rows.map(([, name, value]) => [name, value])).toEqual([
    ['Source slot', '4'],
    ['Cell', 'South Quay (205)'],
    ['Period', 'Midday (40)'],
    ['Cell-major count', 'missing'],
    ['Period-major count', 'missing']
  ]);

  const formula = buildDecodedLensTwin(
    decoded,
    {scenario: scenarioId, rung: 'formula', datum: '1'},
    {registry}
  );
  expect(formula.viewId).toBe('cube-layout-transpose-formula');
  expect(formula.figure.html).toContain('Y[1]=X[3]=21');
  expect(
    formula.receipt?.rows.map(([symbol, , binding, value, provenance]) => [
      symbol,
      binding,
      value,
      provenance
    ])
  ).toEqual([
    ['input', 'cube', '21', 'readback'],
    ['output', 'transposed', '21', 'readback']
  ]);

  const placeholder = String.raw`\htmlClass{lens-formula-placeholder}{?}`;
  for (const {fadeStep, fadedSymbolIds, workedTex} of [
    {
      fadeStep: 1,
      fadedSymbolIds: ['output'],
      workedTex: `Y[1]=${placeholder},\\quad X[3]=21`
    },
    {
      fadeStep: 2,
      fadedSymbolIds: ['output', 'input'],
      workedTex: `Y[1]=${placeholder},\\quad X[3]=${placeholder}`
    }
  ]) {
    const context = createViewContext(record, {bindings: {entity: 1}, options: {fadeStep}});
    const resolution = registry.resolveRung(context, 'formula');
    if (resolution.status !== 'enabled') throw new Error(resolution.reason);
    const {view} = resolution;
    expect(view.id).toBe('cube-layout-transpose-formula');
    const model = view.build(context);
    expect(model).toMatchObject({fadeStep, fadedSymbolIds, workedTex});
    expect(viewNodeToHtml(view.render(model, context))).toContain(workedTex);
    expect(view.describe(model, context).keyNumber.label).toBe('bound symbols');
  }
});
