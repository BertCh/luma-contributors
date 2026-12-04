// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core';
import {resolveBufferBindingSource} from '@luma.gl/core/dynamic';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUVector} from '@luma.gl/graph/gpu-data';
import {expect, test, vi} from 'vitest';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import {GPUKeplerScalarSelection} from '../src/selection/gpu-scalar-selection';
import {GPUKeplerTableInspector} from '../src/exploration/gpu-table-inspector';
import {KeplerComputeSession} from '../src/session/compute-session';
import {selectRangeOnCPU} from './submitmask-reference';

function makeArrowTable(values: (number | null)[]): arrow.Table {
  const schema = new arrow.Schema([new arrow.Field('value', new arrow.Float32(), true)]);
  return new arrow.Table(schema, {value: arrow.vectorFromArray(values, new arrow.Float32())});
}

function openSelections(
  session: KeplerComputeSession,
  submissionAware: boolean,
  external?: {mask: GPUVector<'uint32'>; encode: (encoder: CommandEncoder) => void}
) {
  const explorer = session.openExplorer('observations', {
    dimensions: [
      {id: 'value', kind: 'range', column: 'value'},
      ...(external ? [{id: 'external', kind: 'external' as const, ...external}] : [])
    ],
    workingMemoryBudgetBytes: 1024 * 1024,
    maximumReadbackBytes: 4096,
    maximumPageSize: 8,
    submissionAware
  });
  const scalar = new GPUKeplerScalarSelection({
    device: session.device,
    columns: explorer.dataset.value.columns,
    validity: explorer.dataset.value.analytics.validity,
    filters: [{filterId: 'value', kind: 'range', column: 'value'}],
    registry: session.registry,
    datasetId: explorer.dataset.id,
    datasetRevision: explorer.dataset.revision,
    workingMemoryBudgetBytes: 1024 * 1024,
    submissionAware
  });
  return {explorer, scalar};
}

type Selections = ReturnType<typeof openSelections>;

function setRange(selections: Selections, minimum: number, maximum: number): void {
  selections.explorer.setRange('value', minimum, maximum);
  selections.scalar.setRange('value', minimum, maximum);
}

function recordPredicates(selections: Selections, encoder: CommandEncoder): void {
  const scalarPredicate = selections.scalar['states'].get('value')!.query;
  const explorerPredicate = selections.explorer['explorer']['predicates'].get('value')!.query;
  const scalarEncode = vi.spyOn(scalarPredicate, 'encode');
  const explorerEncode = vi.spyOn(explorerPredicate, 'encode');
  try {
    selections.scalar.encode(encoder);
    selections.explorer.encode(encoder);
    expect(scalarEncode).toHaveBeenCalledOnce();
    expect(explorerEncode).toHaveBeenCalledOnce();
  } finally {
    scalarEncode.mockRestore();
    explorerEncode.mockRestore();
  }
}

function acknowledge(selections: Selections, encoder: CommandEncoder, accepted = true): void {
  expect(selections.scalar.acknowledgeSubmission(encoder)).toBe(accepted);
  expect(selections.explorer.acknowledgeSubmission(encoder)).toBe(accepted);
}

async function readMaskWords(mask: GPUVector<'uint32'>): Promise<number[]> {
  const words: number[] = [];
  for (const chunk of mask.data) {
    if (!chunk.length) continue;
    const buffer = resolveBufferBindingSource(chunk.buffer);
    const bytes = await buffer.readAsync(chunk.byteOffset, chunk.length * 4);
    words.push(...new Uint32Array(bytes.buffer, bytes.byteOffset, chunk.length));
  }
  return words;
}

function createGate() {
  let open!: () => void;
  const pending = new Promise<void>(resolve => {
    open = resolve;
  });
  return {open, pending};
}

async function compareWithUnconditional(
  device: Device,
  tracked: Selections,
  unconditional: Selections,
  expected: number[]
): Promise<void> {
  const encoder = device.createCommandEncoder();
  try {
    recordPredicates(unconditional, encoder);
    device.submit(encoder.finish());
  } finally {
    encoder.destroy();
  }
  expect(tracked.scalar.isCurrent(tracked.scalar.acquireRevision())).toBe(true);
  const expectedRows = expected.flatMap((selected, row) => (selected ? [row] : []));
  for (const selections of [tracked, unconditional]) {
    expect(await readMaskWords(selections.scalar.getMask('value'))).toEqual(expected);
    expect(await readMaskWords(selections.explorer.selectionMask)).toEqual(expected);
    const page = await selections.explorer.readPage(0, expected.length, ['value']);
    expect(page?.sourceRowIndices).toEqual(Uint32Array.from(expectedRows));
    expect(page?.datasetRevision).toBe(selections.explorer.dataset.revision);
  }
}

test('submission-aware scalar masks and explorer rows match unconditional encodes across two callers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 16 * 1024 * 1024});
  const adapters: Selections[] = [];
  const encoders: CommandEncoder[] = [];
  const record = (selections: Selections) => {
    const encoder = device.createCommandEncoder();
    encoders.push(encoder);
    recordPredicates(selections, encoder);
    return encoder;
  };
  const submit = (
    selections: Selections,
    encoder: ReturnType<typeof device.createCommandEncoder>
  ) => {
    device.submit(encoder.finish());
    acknowledge(selections, encoder);
  };
  const values = [5, 0, 2, 7, 2];
  const validity = [1, 0, 1, 1, 1];
  try {
    const dataset = session.importArrowDataset({
      id: 'observations',
      table: makeArrowTable([5, null, 2]).concat(makeArrowTable([7, 2]))
    });
    const externalEncode = vi.fn<(encoder: CommandEncoder) => void>();
    const tracked = openSelections(session, true, {
      mask: dataset.value.analytics.validity['value']!,
      encode: externalEncode
    });
    adapters.push(tracked);
    const unconditional = openSelections(session, false);
    adapters.push(unconditional);
    for (const selections of adapters) setRange(selections, 2, 5);

    const abandoned = record(tracked);
    expect(tracked.scalar.isCurrent(tracked.scalar.acquireRevision())).toBe(false);
    expect(await tracked.explorer.readSummary()).toBeNull();
    const retry = record(tracked);
    expect(() => tracked.scalar.discardEncoding()).toThrow('requires the command encoder');
    expect(() => tracked.explorer.discardEncoding()).toThrow('requires the command encoder');
    abandoned.destroy();
    tracked.scalar.discardEncoding(abandoned);
    tracked.explorer.discardEncoding(abandoned);
    acknowledge(tracked, abandoned, false);
    device.submit(retry.finish());
    const readBeforeAcknowledgement = tracked.explorer.readReadyRevision();
    acknowledge(tracked, retry);
    expect(await readBeforeAcknowledgement).toBeNull();
    const resident = tracked.explorer['explorer'];
    const scalarPredicate = vi.spyOn(tracked.scalar['states'].get('value')!.query, 'encode');
    const explorerPredicate = vi.spyOn(resident['predicates'].get('value')!.query, 'encode');
    const composition = vi.spyOn(resident['compiled'], 'encode');
    externalEncode.mockClear();
    const snapshot = await tracked.explorer.readSelectionSnapshot();
    try {
      tracked.scalar.submitFrame();
      tracked.explorer.submitFrame();
      expect(scalarPredicate).not.toHaveBeenCalled();
      expect(explorerPredicate).not.toHaveBeenCalled();
      expect(composition).toHaveBeenCalledOnce();
      expect(externalEncode).toHaveBeenCalledExactlyOnceWith(composition.mock.calls[0][0]);
      expect(tracked.explorer.isSelectionCurrent(snapshot!)).toBe(true);
    } finally {
      scalarPredicate.mockRestore();
      explorerPredicate.mockRestore();
      composition.mockRestore();
    }
    await compareWithUnconditional(
      device,
      tracked,
      unconditional,
      selectRangeOnCPU(values, validity, 2, 5)
    );

    setRange(tracked, 0, 2);
    const olderCaller = record(tracked);
    setRange(tracked, 7, 8);
    setRange(unconditional, 7, 8);
    submit(tracked, record(tracked));
    const newerCaller = record(tracked);
    submit(tracked, olderCaller);
    expect(tracked.scalar.isCurrent(tracked.scalar.acquireRevision())).toBe(false);
    expect(await tracked.explorer.readSummary()).toBeNull();
    submit(tracked, newerCaller);
    await compareWithUnconditional(
      device,
      tracked,
      unconditional,
      selectRangeOnCPU(values, validity, 7, 8)
    );

    const firstChunk = tracked.explorer.dataset.value.columns['value'].data[0];
    resolveBufferBindingSource(firstChunk.buffer).write(Float32Array.of(8), firstChunk.byteOffset);
    values[0] = 8;
    for (const selections of adapters) {
      selections.scalar.invalidate();
      selections.explorer.invalidate();
    }
    submit(tracked, record(tracked));
    await compareWithUnconditional(
      device,
      tracked,
      unconditional,
      selectRangeOnCPU(values, validity, 7, 8)
    );

    const retiredEncoder = record(tracked);
    const retiredRevision = tracked.scalar.acquireRevision();
    session.importArrowDataset({id: 'observations', table: makeArrowTable([1, 7, null])});
    expect(tracked.scalar.isCurrent(retiredRevision)).toBe(false);
    expect(await tracked.explorer.readSummary()).toBeNull();
    acknowledge(tracked, retiredEncoder, false);
    retiredEncoder.destroy();

    const replacement = openSelections(session, true);
    adapters.push(replacement);
    const reference = openSelections(session, false);
    adapters.push(reference);
    for (const selections of [replacement, reference]) setRange(selections, 7, 8);
    submit(replacement, record(replacement));
    await compareWithUnconditional(device, replacement, reference, [0, 1, 0]);
  } finally {
    for (const encoder of encoders) encoder.destroy();
    const fence = device.createFence();
    try {
      await Promise.all([
        ...adapters.map(selections => selections.scalar.close(fence.signaled)),
        session.destroy(fence.signaled)
      ]);
    } finally {
      fence.destroy();
    }
  }
});

test('a delayed consumer keeps its mask while sorted pages and statistics reject stale submissions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 16 * 1024 * 1024});
  session.importArrowDataset({id: 'observations', table: makeArrowTable([10, 20])});
  const tracked = openSelections(session, true);
  const {explorer, scalar} = tracked;
  const inspector = new GPUKeplerTableInspector({
    session,
    explorer,
    sortMemoryBudgetBytes: 1024 * 1024
  });
  const delayedConsumer = device.createBuffer({
    byteLength: 8,
    usage: Buffer.COPY_SRC | Buffer.COPY_DST
  });
  const oldSort = device.createCommandEncoder();
  const oldStatistics = device.createCommandEncoder();
  const sortStarted = createGate();
  const finishSort = createGate();
  const statisticsStarted = createGate();
  const finishStatistics = createGate();
  const submit = vi.spyOn(device, 'submit');
  const compileAsync = GPUCommandGraph.prototype.compileAsync;
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync');
  const getSortProgram = inspector['getSortProgram'].bind(inspector);
  inspector['getSortProgram'] = async (request, derived) => {
    const program = await getSortProgram(request, derived);
    sortStarted.open();
    await finishSort.pending;
    return program;
  };
  const recordConsumer = (encoder: CommandEncoder) => {
    const mask = scalar.getMask('value').data[0];
    encoder.copyBufferToBuffer({
      sourceBuffer: resolveBufferBindingSource(mask.buffer),
      sourceOffset: mask.byteOffset,
      destinationBuffer: delayedConsumer,
      size: 8
    });
  };
  const render = () => {
    const encoder = device.createCommandEncoder();
    try {
      recordPredicates(tracked, encoder);
      device.submit(encoder.finish());
      acknowledge(tracked, encoder);
    } finally {
      encoder.destroy();
    }
  };
  const request = {
    offset: 0,
    limit: 1,
    columns: ['value'],
    population: 'selected',
    sort: {column: 'value', direction: 'ascending'}
  } as const;
  const statisticsRequest = {
    column: 'value',
    population: 'selected',
    histogramBinCount: 2
  } as const;
  try {
    setRange(tracked, 10, 10);
    render();
    // The mask is already resident when caller A records dependent work for row 0.
    scalar.encode(oldSort);
    explorer.encode(oldSort);
    recordConsumer(oldSort);
    scalar.encode(oldStatistics);
    explorer.encode(oldStatistics);
    setRange(tracked, 20, 20);
    render();
    const initial = await explorer.readSelectionSnapshot();
    expect(initial?.selectedCount).toBe(1);

    const sorting = inspector.readPage(request);
    await Promise.race([
      sortStarted.pending,
      sorting.then(() => {
        throw new Error('Expected sort to pause before submission');
      })
    ]);
    device.submit(oldSort.finish());
    acknowledge(tracked, oldSort);
    submit.mockClear();
    finishSort.open();
    expect(await sorting).toBeNull();
    expect(submit).not.toHaveBeenCalled();
    const copied = await delayedConsumer.readAsync();
    expect(new Uint32Array(copied.buffer, copied.byteOffset, 2)).toEqual(Uint32Array.of(1, 0));

    render();
    const recovered = await explorer.readSelectionSnapshot();
    expect(recovered?.revision).toBe(initial?.revision);
    expect(recovered?.selectedCount).toBe(1);
    expect(recovered?.submission).not.toBe(initial?.submission);
    expect(await inspector.readPage(request)).toMatchObject({
      totalCount: 1,
      sourceRowIndices: Uint32Array.of(1),
      columns: {value: Float32Array.of(20)}
    });

    compile.mockImplementationOnce(async function (this: GPUCommandGraph, options) {
      statisticsStarted.open();
      await finishStatistics.pending;
      return compileAsync.call(this, options);
    });
    const profiling = inspector.readColumnStatistics(statisticsRequest);
    await Promise.race([
      statisticsStarted.pending,
      profiling.then(() => {
        throw new Error('Expected statistics to pause during compilation');
      })
    ]);
    device.submit(oldStatistics.finish());
    acknowledge(tracked, oldStatistics);
    render();
    // The revision and count agree again, but the pre-compilation submission token is stale.
    submit.mockClear();
    finishStatistics.open();
    expect(await profiling).toBeNull();
    expect(submit).not.toHaveBeenCalled();
    expect(await inspector.readColumnStatistics(statisticsRequest)).toMatchObject({
      populationRows: 1,
      count: 1,
      minimum: 20,
      maximum: 20
    });
    submit.mockClear();
    expect(await inspector.readPage(request)).toMatchObject({sourceRowIndices: Uint32Array.of(1)});
    expect(submit).toHaveBeenCalledTimes(3); // Count, refreshed permutation, page gather.

    submit.mockClear();
    expect(() =>
      scalar.submitFrame(encoder => {
        recordConsumer(encoder);
        scalar.setRange('value', 10, 10);
      })
    ).toThrow('frame became stale before submission');
    expect(submit).not.toHaveBeenCalled();
  } finally {
    finishSort.open();
    finishStatistics.open();
    compile.mockRestore();
    submit.mockRestore();
    oldSort.destroy();
    oldStatistics.destroy();
    await inspector.destroy();
    const fence = device.createFence();
    try {
      await Promise.all([scalar.close(fence.signaled), session.destroy(fence.signaled)]);
    } finally {
      fence.destroy();
      delayedConsumer.destroy();
    }
  }
});
