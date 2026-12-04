// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {findViewNodes, getViewNodeText} from '../../../src/computation-views/view-node';
import {createCaptureValueInterpreter} from '../../../src/computation-views/views/capture-missing-values';
import {
  COMPARE_VIEW,
  buildCompareViewModel
} from '../../../src/computation-views/views/compare-view';
import {
  buildResultViewModel,
  renderResultView
} from '../../../src/computation-views/views/result-view';
import {makeCapture, makeContext, makeRecord} from '../../computation-views/fixtures/v4-record';

it('requires a same-provenance validity capture before comparing readback and replay', () => {
  const context = makeContext({bindings: {buffer: 'height'}});
  const readback = makeCapture({
    id: 'readback-height',
    name: 'height',
    values: [10, 20, 30],
    geometry: {kind: 'raster', shape: [3, 1], validityCapture: 'validity'}
  });
  const replay = makeCapture({
    ...readback,
    id: 'replay-height',
    provenance: 'gpu-replay',
    values: [1, 2, 3]
  });
  const readbackMask = makeCapture({
    id: 'readback-validity',
    name: 'validity',
    elementType: 'u32',
    values: Uint32Array.of(0, 1, 1)
  });
  const replayMask = makeCapture({
    ...readbackMask,
    id: 'replay-validity',
    provenance: 'gpu-replay',
    values: Uint32Array.of(1, 0, 1)
  });
  context.record.captures!.snapshots = [readback];
  context.record.captures!.replays = [replay, replayMask];
  expect(createCaptureValueInterpreter(context.record, readback).interpret(10, 0)).toBeNaN();
  expect(buildCompareViewModel(context).delta).toEqual([NaN, NaN, NaN]);

  context.record.captures!.snapshots = [readback, readbackMask];
  expect(createCaptureValueInterpreter(context.record, readback).interpret(20, 1)).toBe(20);
  expect(createCaptureValueInterpreter(context.record, replay).interpret(1, 0)).toBe(1);
  expect(buildCompareViewModel(context)).toMatchObject({
    delta: [NaN, NaN, 27],
    unknownCount: 2
  });
});

it('refuses a raster delta or shared scale across incompatible measurement units', () => {
  const context = makeContext({bindings: {buffer: 'height'}, options: {mode: 'juxtapose'}});
  const other = makeRecord();
  context.compare = {record: other, label: 'A', referenceLabel: 'B'};
  const shape = [3, 3] as const;
  const first = makeCapture({
    name: 'height',
    values: new Float32Array(9).fill(1),
    geometry: {kind: 'raster', shape, unit: 'm', valueUnit: 'm'}
  });
  const second = makeCapture({
    name: 'height',
    values: new Float32Array(9).fill(100),
    geometry: {kind: 'raster', shape, unit: 'm', valueUnit: 'cm'}
  });
  context.record.captures!.snapshots = [first];
  other.captures!.snapshots = [second];
  expect(COMPARE_VIEW.satisfies(context)).toEqual({
    ok: false,
    reason: 'incompatible measurement units (m vs cm)'
  });
  expect(() => buildCompareViewModel(context)).toThrow();

  second.geometry = {kind: 'raster', shape, unit: 'm', valueUnit: 'm'};
  expect(COMPARE_VIEW.satisfies(context)).toEqual({ok: true});
  second.geometry = {kind: 'raster', shape, unit: 'm'};
  expect(COMPARE_VIEW.satisfies(context)).toMatchObject({ok: false});
  first.geometry = {kind: 'raster', shape, unit: 'm'};
  expect(COMPARE_VIEW.satisfies(context)).toEqual({ok: true});
  expect(buildCompareViewModel(context).delta).toEqual(new Array<number>(9).fill(99));
});

it('uses five valid raster classes even when the masked fill value is most frequent', () => {
  const context = makeContext({
    bindings: {},
    packs: [{id: 'test', variableKinds: {classes: {level: 'nominal'}}}]
  });
  context.record.axes.keySpaces = [{id: 'cells', label: 'Cells', size: 16}];
  context.record.captures!.snapshots = [
    makeCapture({
      name: 'classes',
      role: 'output',
      elementType: 'u32',
      meaning: 'first:2',
      geometry: {kind: 'raster', shape: [4, 4], validityCapture: 'validity'},
      values: Uint32Array.of(0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5)
    }),
    makeCapture({
      id: 'classes-validity',
      name: 'validity',
      elementType: 'u32',
      meaning: 'first:1',
      values: Uint32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1)
    })
  ];
  const model = buildResultViewModel(context);
  expect(model.output.categories).toEqual([1, 2, 3, 4, 5]);
  const rendered = renderResultView(model, context);
  const [legend] = findViewNodes(rendered, node => node.attributes['class'] === 'cv-legend');
  const labels = findViewNodes(legend, node => node.tag === 'span')
    .map(node => getViewNodeText(node).trim())
    .filter(label => label !== 'No data');
  expect(labels).toEqual(['1', '2', '3', '4', '5']);
});
