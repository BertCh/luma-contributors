// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {expect, test, vi} from 'vitest';
import * as gpuSessions from '../../src/analysis/catalog-gpu-session';
import * as surfacePreparation from '../../src/curated/bindings/curated-surface-preparation-binding';
import {createWorkflowOperationRegistry} from '../../src/workflows/workflow-operations';
import {getWorkflowTopologicalOrder} from '../../src/workflows/workflow-plan';
import {estimateWorkflowPreflight} from '../../src/workflows/workflow-preflight';
import {
  planWorkflowResidentSurfaces,
  WorkflowResidentSurface
} from '../../src/workflows/workflow-resident-surface';
import type {WorkflowDocument} from '../../src/workflows/workflow-types';
import {
  fillNearestCardinalOnCPU,
  makeResidentSurfaceFixture
} from './workflow-resident-surface-fixture';

test('two distance-one passes resolve the remaining centers using the first pass as donors', () => {
  const {surface} = makeResidentSurfaceFixture();
  const {width} = surface.grid;
  const {values, validity, noDataValue} = surface.band;
  const first = fillNearestCardinalOnCPU(width, values, validity, noDataValue);
  expect(Array.from(first.values)).toEqual([10, 10, NaN, 30, 30, 20, 20, NaN, 40, 40]);
  expect(Array.from(first.validity)).toEqual([1, 1, 0, 1, 1, 1, 1, 0, 1, 1]);
  expect(first.unresolvedCount).toBe(2);

  const second = fillNearestCardinalOnCPU(width, first.values, first.validity, null);
  expect(Array.from(second.values)).toEqual([10, 10, 10, 30, 30, 20, 20, 20, 40, 40]);
  expect(second.filled).toEqual([
    false,
    false,
    true,
    false,
    false,
    false,
    false,
    true,
    false,
    false
  ]);
  expect(second.unresolvedCount).toBe(0);
});

test('cold estimate identifies the candidate and leaves unmodelled GPU costs unknown', () => {
  const {document, registry} = makeResidentSurfaceFixture();
  const estimate = estimateWorkflowPreflight(document, registry);
  expect(estimate.boundaries).toEqual([
    expect.objectContaining({producer: 'source', consumer: 'first'}),
    expect.objectContaining({
      producer: 'first',
      consumer: 'second',
      input: 'surface',
      output: 'prepared-surface',
      materialization: 'cpu-raster',
      residentCandidate: {bytesPerCell: 8}
    })
  ]);
  expect(estimate.boundaries[0].residentCandidate).toBeUndefined();
  expect(estimate.commandNodeCount).toBeNull();
  expect(estimate.peakScratchBytes).toBeNull();
  expect(
    estimateWorkflowPreflight(document, registry, {residentHandoff: false}).boundaries[1]
      .residentCandidate
  ).toBeUndefined();
});

test('cold estimate suppresses resident candidates when the producer cannot run', () => {
  const {document, registry} = makeResidentSurfaceFixture();
  const disconnected = structuredClone(document);
  disconnected.steps[1].inputs = {};
  const invalidParameter = structuredClone(document);
  invalidParameter.steps[1].parameters['maximumDistance'] = {from: 'static', value: 17};
  for (const candidate of [disconnected, invalidParameter]) {
    const boundary = estimateWorkflowPreflight(candidate, registry).boundaries.find(
      edge => edge.producer === 'first' && edge.consumer === 'second'
    );
    expect(boundary?.materialization).toBe('cpu-raster');
    expect(boundary?.residentCandidate).toBeUndefined();
  }
});

test('planner excludes non-adjacent, disabled, CPU, cached and forked edges and binding substitutes', () => {
  const {document, registry, operation} = makeResidentSurfaceFixture();
  const plan = (candidate: WorkflowDocument, canRun: (stepId: string) => boolean = () => true) =>
    planWorkflowResidentSurfaces(
      candidate,
      getWorkflowTopologicalOrder(candidate).order,
      registry,
      canRun
    );
  expect([...plan(document)]).toEqual([['first', 'second']]);
  expect(plan(document, stepId => stepId !== 'first').size).toBe(0);
  expect(plan(document, stepId => stepId !== 'second').size).toBe(0);

  const cpu = structuredClone(document);
  cpu.steps[2].engine = 'cpu';
  expect(plan(cpu).size).toBe(0);

  const disabled = structuredClone(document);
  disabled.steps[1].disabled = true;
  expect(plan(disabled).size).toBe(0);

  const forked = structuredClone(document);
  forked.steps.push({...forked.steps[2], id: 'other-consumer'});
  expect(plan(forked).size).toBe(0);

  const nonAdjacent = structuredClone(document);
  const between = (document.steps[1].position.x + document.steps[2].position.x) / 2;
  nonAdjacent.steps.push({
    ...nonAdjacent.steps[0],
    id: 'other-source',
    position: {x: between, y: 0}
  });
  expect(getWorkflowTopologicalOrder(nonAdjacent).order).toEqual([
    'source',
    'first',
    'other-source',
    'second'
  ]);
  expect(plan(nonAdjacent).size).toBe(0);

  const substitute = createWorkflowOperationRegistry([{...operation}]);
  expect(
    planWorkflowResidentSurfaces(document, ['first', 'second'], substitute, () => true).size
  ).toBe(0);
});

test('the middle step of a longer chain belongs to at most one pair', () => {
  const {document, registry} = makeResidentSurfaceFixture();
  const template = document.steps[2];
  document.steps.push({
    ...template,
    id: 'third',
    inputs: {surface: {stepId: 'second', output: 'prepared-surface'}}
  });
  const pairs = planWorkflowResidentSurfaces(
    document,
    getWorkflowTopologicalOrder(document).order,
    registry,
    () => true
  );
  expect([...pairs]).toEqual([['first', 'second']]);
});

test('the resident executor refuses oversized settings and malformed bands before allocating', async () => {
  const {surface} = makeResidentSurfaceFixture();
  const createBuffer = vi.fn();
  const context = {device: {createBuffer} as unknown as Device};
  const resident = new WorkflowResidentSurface('second');
  await expect(resident.runProducer(context, {surface}, {maximumDistance: 17})).rejects.toThrow(
    /curated-surface-preparation.*maximumDistance.*16/
  );
  const wrongLength = {...surface, band: {...surface.band, validity: new Uint8Array(9)}};
  await expect(resident.runProducer(context, {surface: wrongLength}, {})).rejects.toThrow(
    /curated-surface-preparation.*band\.validity length must equal grid cell count/
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

test('the resident producer uses the ordinary surface-preparation upload helper', async () => {
  const {surface} = makeResidentSurfaceFixture();
  const session = {} as gpuSessions.CatalogGpuSession;
  const useSession = vi
    .spyOn(gpuSessions, 'withCatalogGpuSession')
    .mockImplementation(async (_device, _id, action) => action(session));
  const stopAtUpload = new Error('stop at the shared source upload');
  const upload = vi
    .spyOn(surfacePreparation, 'uploadSurfacePreparationBand')
    .mockImplementation(() => {
      throw stopAtUpload;
    });
  try {
    const resident = new WorkflowResidentSurface('second');
    await expect(resident.runProducer({device: {} as Device}, {surface}, {})).rejects.toBe(
      stopAtUpload
    );
    expect(upload).toHaveBeenCalledExactlyOnceWith(session, surface);
  } finally {
    upload.mockRestore();
    useSession.mockRestore();
  }
});
