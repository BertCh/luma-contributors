// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUObjectLineageChange,
  GPU_OBJECT_LINEAGE_OBSERVATION as OBSERVATION,
  type GPUObjectLineageChangeProps
} from '../../../src/gpu-spatial-analysis/object-lineage/object-history/index';
import {GPU_OBJECT_LINEAGE_NO_ROW as NO_ROW} from '../../../src/gpu-spatial-analysis/object-lineage/object-lineage-types';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  createDetectionFixture,
  createHistoryLineageProps,
  createObjectHistoryEvidence,
  createObjectHistoryOutput,
  createObjectHistoryProps,
  HISTORY_LINKS,
  HISTORY_METRICS
} from './object-history-fixture';
import {referenceObjectHistory} from './object-history-reference';
import type {LineageTestView} from './object-lineage-fixture';
import {referenceLineage} from './object-lineage-reference';

function withFixture(
  check: (graph: GPUCommandGraph, props: GPUObjectLineageChangeProps, view: LineageTestView) => void
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view: LineageTestView = (name, format, length) =>
      createTransientView(graph, name, format, length);
    const lineage = createHistoryLineageProps(view, (name, format, length) =>
      view(`lineage-${name}`, format, length)
    );
    const props = createObjectHistoryProps(
      lineage.output,
      createObjectHistoryEvidence(),
      view,
      (name, format, length) => view(`joined-${name}`, format, length)
    );
    check(graph, props, view);
  } finally {
    device.destroy();
  }
}

it('checks independent log prefixes against hand-derived odds through a split, merge and gap', () => {
  const lineage = referenceLineage(HISTORY_METRICS, HISTORY_LINKS);
  const data = createObjectHistoryEvidence();
  const result = referenceObjectHistory(lineage.history, data);
  const start = (series: number, epoch: number) => series * data.epochCount + epoch;
  const posterior = (series: number, epoch: number) =>
    result.posterior.slice(4 * start(series, epoch), 4 * start(series, epoch) + 4);
  const state = (series: number, epoch: number) => result.observationStates[start(series, epoch)];
  const expectPosterior = (series: number, epoch: number, values: readonly number[]) => {
    posterior(series, epoch).forEach((value, category) =>
      expect(value).toBeCloseTo(values[category], 13));
  };

  // The split gets two distinct histories. The new branch starts with its own prior.
  expect(result.observationRows[start(2, 1)]).toBe(5);
  expect(result.observationRows[start(1, 1)]).toBe(6);
  expectPosterior(2, 0, [1 / 4, 1 / 4, 1 / 2, 3 / 4]);
  expectPosterior(2, 1, [4 / 7, 1 / 7, 2 / 7, 3 / 7]);
  expectPosterior(1, 1, [2 / 5, 1 / 5, 2 / 5, 3 / 5]);
  expect(result.semanticLabels[start(1, 2)]).toBe(NO_ROW);
  expectPosterior(1, 2, [4 / 9, 1 / 9, 4 / 9, 5 / 9]);

  // The merge keeps ID 0. An occlusion of that ID is neutral, while a surveyed miss for
  // the losing ID 1 changes its own weights from [1/2,1/4,1/4] to [1/8,1/4,1/8].
  expect(state(2, 2)).toBe(OBSERVATION.occluded);
  expect(posterior(2, 2)).toEqual(posterior(2, 1));
  expect(state(3, 2)).toBe(OBSERVATION.missed);
  expectPosterior(3, 2, [1 / 4, 1 / 2, 1 / 4, 3 / 4]);
  expect(state(2, 3)).toBe(OBSERVATION.observed);
  expectPosterior(2, 3, [4 / 9, 1 / 9, 4 / 9, 5 / 9]);

  // The empty epoch preserves ID 0's odds when occluded. The identical returned geometry
  // starts ID 15 and contributes no observation to ID 0.
  expect(state(0, 4)).toBe(OBSERVATION.beforeBirth);
  expect(state(2, 4)).toBe(OBSERVATION.occluded);
  expect(posterior(2, 4)).toEqual(posterior(2, 3));
  expect(state(2, 5)).toBe(OBSERVATION.missed);
  expect(result.observationRows[start(0, 5)]).toBe(15);
  expectPosterior(0, 5, [4 / 5, 1 / 10, 1 / 10, 1 / 5]);
  expectPosterior(2, 5, [1 / 4, 1 / 4, 1 / 2, 3 / 4]);

  data.mask[start(2, 2)] = 1;
  const malformed = referenceObjectHistory(lineage.history, data);
  expect(malformed.validity[start(2, 2)]).toBe(0);
  expect(malformed.posterior[4 * start(2, 2)]).toBeNaN();
  expect(malformed.posterior.slice(4 * start(2, 3))).toEqual(
    result.posterior.slice(4 * start(2, 3))
  );
});

it('uses the detection probability with neutral features and the complement for a miss', () => {
  const {history, data} = createDetectionFixture();
  const result = referenceObjectHistory(history, data);
  expect(Array.from(result.observationStates)).toEqual([
    OBSERVATION.occluded, OBSERVATION.observed, OBSERVATION.missed
  ]);
  expect(Array.from(result.posterior.slice(0, 4))).toEqual([0.5, 0.5, 0, 0.5]);
  // Starting from equal odds, the detection multiplies by 0.9/0.1. The miss then
  // multiplies by 0.1/0.9, leaving equal odds again.
  expect(result.posterior[4] / result.posterior[5]).toBeCloseTo(9, 5);
  expect(result.posterior[4]).toBeCloseTo(0.9, 6);
  expect(result.posterior[5]).toBeCloseTo(0.1, 6);
  expect(result.posterior[6]).toBe(0);
  expect(result.posterior[8]).toBeCloseTo(0.5, 6);
  expect(result.posterior[9]).toBeCloseTo(0.5, 6);
});

it('names structural, format, size, usage and binding refusals', () => {
  withFixture((graph, props, view) => {
    const {lineage, output} = props;
    const construct = (changes: Partial<GPUObjectLineageChangeProps>) =>
      new GPUObjectLineageChange({...props, ...changes});
    const invalidRecords: [string, () => unknown][] = [
      ['props', () => new GPUObjectLineageChange(null as unknown as GPUObjectLineageChangeProps)],
      ['lineage', () => construct({lineage: null!})],
      ['lineage.history', () => construct({lineage: {...lineage, history: null!}})],
      ['lineage.status', () => construct({lineage: {...lineage, status: null!}})],
      ['output', () => construct({output: null!})],
      ['output.status', () => construct({output: {...output, status: null!}})]
    ];
    for (const [path, action] of invalidRecords) {
      expect(action).toThrow(`GPUObjectLineageChange ${path} must be a record`);
    }
    expect(() => construct({id: 'objects', epochCount: 0})).toThrow(
      /^objects epochCount.*\[1, 64\]/
    );
    expect(() => construct({epochCount: 65})).toThrow(
      /^GPUObjectLineageChange epochCount.*\[1, 64\]/
    );
    expect(() => construct({objectIds: view('too-many-query-ids', 'uint32', 16385), epochCount: 64}))
      .toThrow(/^GPUObjectLineageChange objectIds\.length × epochCount must be at most 1048576/);
    const objectIds = view('too-many-observations', 'uint32', 262145);
    expect(() => construct({lineage: {...lineage, history: {...lineage.history, objectIds}}}))
      .toThrow(/^GPUObjectLineageChange lineage\.history\.objectIds\.length must be at most 262144/);
    const appearanceEvidence = view('wrong-format', 'float32x4', 16) as unknown as
      GraphDataView<'float32x3'>;
    expect(() => construct({appearanceEvidence})).toThrow(
      /^GPUObjectLineageChange appearanceEvidence must be packed, uint32-aligned float32x3/
    );

    for (const key of ['observationRows', 'epochs'] as const) {
      const history = {...lineage.history, [key]: view(`short-history-${key}`, 'uint32', 1)};
      expect(() => construct({lineage: {...lineage, history}})).toThrow(
        `GPUObjectLineageChange lineage.history.${key} must have 16 rows`
      );
    }
    const complete = view('wide-lineage-complete', 'uint32', 2);
    expect(() => construct({lineage: {...lineage, status: {complete}}})).toThrow(
      'GPUObjectLineageChange lineage.status.complete must have 1 rows'
    );
    const inputColumns = [
      ['priors', 'float32x3', 5],
      ['missedLikelihoods', 'float32x3', 5],
      ['mask', 'uint32', 30],
      ['semanticLabels', 'uint32', 16],
      ['semanticLikelihoods', 'float32x3', 16],
      ['appearanceEvidence', 'float32x3', 16]
    ] as const;
    for (const [key, format, expected] of inputColumns) {
      expect(() => construct({...props, [key]: view(`short-input-${key}`, format, 1)})).toThrow(
        `GPUObjectLineageChange ${key} must have ${expected} rows`
      );
    }
    const outputColumns = [
      ['observationRows', 'uint32'],
      ['observationStates', 'uint32'],
      ['semanticLabels', 'uint32'],
      ['appearanceEvidence', 'float32x3'],
      ['posterior', 'float32x4'],
      ['validity', 'uint32']
    ] as const;
    for (const [key, format] of outputColumns) {
      const shortOutput = {...output, [key]: view(`short-output-${key}`, format, 1)};
      expect(() => construct({output: shortOutput})).toThrow(
        `GPUObjectLineageChange output.${key} must have 30 rows`
      );
    }
    for (const key of ['complete', 'inputIncomplete', 'invalidCount', 'approximation'] as const) {
      const status = {...output.status, [key]: view(`long-status-${key}`, 'uint32', 2)};
      expect(() => construct({output: {...output, status}}))
        .toThrow(`GPUObjectLineageChange output.status.${key} must have 1 rows`);
    }
    const status = {...output.status, overflow: view('unsupported-status', 'uint32', 1)};
    expect(() => construct({output: {...output, status}})).toThrow(
      'GPUObjectLineageChange output.status.overflow has no writer'
    );
    const copyOnly = graph.createTransientBuffer({
      id: 'no-storage',
      byteLength: 120,
      usage: Buffer.COPY_DST
    });
    const mask = graph.createDataView(copyOnly, {format: 'uint32', length: 30});
    expect(() => construct({mask})).toThrow(
      'GPUObjectLineageChange mask buffer usage must include Buffer.STORAGE'
    );
    expect(() => construct({output: {...output, observationStates: props.mask}})).toThrow(
      'GPUObjectLineageChange outputs must not share buffers with inputs: output.observationStates conflicts with mask'
    );
    expect(() => construct({output: {...output, validity: output.observationStates}})).toThrow(
      /^GPUObjectLineageChange .*output\.observationStates.*output\.validity/
    );
  });
});

it('snapshots the selected port maps and declares bounded lookup, gathers and Bayesian scans', () => {
  withFixture((graph, props, view) => {
    const originalEpochs = props.lineage.history.epochs;
    const originalComplete = props.output.status.complete;
    const contributor = new GPUObjectLineageChange(props);
    props.epochCount = 1;
    props.lineage.history.epochs = view('replacement-epochs', 'uint32', 1);
    props.output.status.complete = view('replacement-complete', 'uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const packKeys = nodes.find(node => node.id === `${contributor.id}-pack-keys`);
    const publishStatus = nodes.find(node => node.id === `${contributor.id}-publish-status`);
    const epochRead = packKeys?.resources?.some(
      resource => 'buffer' in resource && resource.usage === 'storage-read' &&
        resource.buffer === originalEpochs
    );
    const completeWrite = publishStatus?.resources?.some(
      resource => 'buffer' in resource && resource.usage === 'storage-read-write' &&
        resource.buffer === originalComplete
    );
    expect(epochRead).toBe(true);
    expect(completeWrite).toBe(true);
    const sources = getParsedKernelSources(nodes);
    for (const {id, source} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
    expect(sources.get('GPUObjectLineageChange-pack-keys')).toContain('objectId * EPOCH_STRIDE + epoch');
    expect(sources.get('GPUObjectLineageChange-lookup-history')).toContain('lowerBoundHistoryKeys(0u, 16u, key)');
    expect(sources.get('GPUObjectLineageChange-lookup-history')).toContain('index % 6u');
    expect(sources.has('GPUObjectLineageChange-gather-semantics')).toBe(true);
    expect(sources.has('GPUObjectLineageChange-gather-appearance')).toBe(true);
    expect(sources.has('GPUObjectLineageChange-bayesian-publish-posterior')).toBe(true);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(graph.device))).toThrow(
      'GPUObjectLineageChange views must belong to the target graph'
    );
  });
});

it('allows shared backing across dispatches and for unused outputs on the empty route', () => {
  withFixture((graph, props, view) => {
    const storage = graph.createTransientBuffer({
      id: 'shared-history-outputs',
      byteLength: 20,
      usage: Buffer.STORAGE
    });
    const posterior = graph.createDataView(storage, {format: 'float32x4', length: 1});
    const complete = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset: 16});
    const destinations = createObjectHistoryOutput(1, view);
    const output = {...destinations, posterior, status: {...destinations.status, complete}};
    const oneSlot = {
      ...props,
      epochCount: 1,
      objectIds: view('one-id', 'uint32', 1),
      priors: view('one-prior', 'float32x3', 1),
      missedLikelihoods: view('one-miss', 'float32x3', 1),
      mask: view('one-slot', 'uint32', 1),
      output
    };
    expect(() => graph.add(new GPUObjectLineageChange(oneSlot))).not.toThrow();
    const overlapping = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset: 12});
    expect(() => new GPUObjectLineageChange({
      ...oneSlot,
      output: {...output, status: {...output.status, complete: overlapping}}
    })).toThrow(
      'output.posterior chunk 0 and output.status.complete chunk 0 logical byte ranges must not overlap'
    );
    expect(() => new GPUObjectLineageChange({
      ...oneSlot,
      output: {...output, validity: complete, status: destinations.status}
    })).toThrow(
      'output.posterior chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap'
    );
    expect(() => new GPUObjectLineageChange({
      ...oneSlot,
      // Move the posterior off this backing so only the simultaneous status bindings overlap.
      output: {...destinations, status: {...output.status, inputIncomplete: overlapping}}
    })).toThrow(
      'output.status.complete chunk 0 and output.status.inputIncomplete chunk 0 aligned binding byte ranges must not overlap'
    );
    const observationRows = graph.createDataView(storage, {format: 'uint32', length: 1});
    const semanticLabels = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset: 4});
    expect(() => new GPUObjectLineageChange({
      ...oneSlot, output: {...destinations, observationRows, semanticLabels}
    })).toThrow(
      'GPUObjectLineageChange outputs must not share buffers with inputs: output.semanticLabels conflicts with output.observationRows'
    );

    const emptyRows = graph.createDataView(storage, {format: 'uint32', length: 0});
    const emptyTriples = graph.createDataView(storage, {format: 'float32x3', length: 0});
    const emptyPosterior = graph.createDataView(storage, {format: 'float32x4', length: 0});
    const empty = new GPUObjectLineageChange({
      ...oneSlot,
      id: 'empty-layout',
      objectIds: emptyRows,
      priors: emptyTriples,
      missedLikelihoods: emptyTriples,
      mask: emptyRows,
      output: {
        observationRows: emptyRows,
        observationStates: emptyRows,
        semanticLabels: emptyRows,
        appearanceEvidence: emptyTriples,
        posterior: emptyPosterior,
        validity: emptyRows,
        status: output.status
      }
    });
    expect(empty.getCommandNodes(graph).map(node => node.id)).toEqual(['empty-layout-empty-status']);
  });
});

it('budgets the full three-level Bayesian scan hierarchy and both carries', () => {
  withFixture((graph, props, view) => {
    const objectCount = 16_384;
    const epochCount = 64;
    const rowCount = objectCount * epochCount;
    const contributor = new GPUObjectLineageChange({
      ...props,
      id: 'maximum-history',
      epochCount,
      objectIds: view('maximum-ids', 'uint32', objectCount),
      priors: view('maximum-priors', 'float32x3', objectCount),
      missedLikelihoods: view('maximum-misses', 'float32x3', objectCount),
      mask: view('maximum-mask', 'uint32', rowCount),
      output: createObjectHistoryOutput(rowCount, view)
    });
    // Only declare commands. No GPU resources need to be allocated or submitted.
    const nodes = contributor.getCommandNodes(graph);
    const ids = nodes.map(node => node.id);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    for (const field of ['unchanged', 'disappearance', 'modification', 'zeroCounts']) {
      const scan = `maximum-history-bayesian-scan-${field}`;
      expect(ids).toContain(`${scan}-level-2-scan`);
      expect(ids).toContain(`${scan}-level-1-add-offsets`);
      expect(ids).toContain(`${scan}-level-0-add-offsets`);
    }
  });
});
