// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {addSurfacePreparationRecipe} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test, vi} from 'vitest';
import {CatalogGpuSession} from '../../src/analysis/catalog-gpu-session';
import {makeWorkflowComputationRecord} from '../../src/workflows/workflow-computation-record';
import {makeWorkflowRunReport} from '../../src/workflows/workflow-report';
import {WorkflowRunner} from '../../src/workflows/workflow-runner';
import type {WorkflowRunRecord, WorkflowRunRecordStep} from '../../src/workflows/workflow-types';
import {
  fillNearestCardinalOnCPU,
  makeRankedInverseDistanceFixture,
  makeResidentSurfaceFixture
} from './workflow-resident-surface-fixture';

vi.mock('@luma-contributors/analysis/gpu-spatial-analysis', async importOriginal => {
  const recipes =
    await importOriginal<typeof import('@luma-contributors/analysis/gpu-spatial-analysis')>();
  return {...recipes, addSurfacePreparationRecipe: vi.fn(recipes.addSurfacePreparationRecipe)};
});

const PRODUCER_SESSION = 'workflow-resident-surface-producer';
const CONSUMER_SESSION = 'workflow-resident-surface-consumer';
const PRODUCER_VALUES = 'workflow-resident-surface-producer-values';
const PRODUCER_VALIDITY = 'workflow-resident-surface-producer-validity';
const CONSUMER_VALUES = 'workflow-resident-surface-consumer-values';

function trackHandoffBuffers(device: Device) {
  const allocate = device.createBuffer.bind(device);
  const retained = new Map<string, {buffer: Buffer; destroyCount: () => number}>();
  const spy = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = allocate(props);
    const id = 'id' in props ? props.id : undefined;
    if (id === PRODUCER_VALUES || id === PRODUCER_VALIDITY) {
      const destroy = vi.spyOn(buffer, 'destroy');
      retained.set(id, {buffer, destroyCount: () => destroy.mock.calls.length});
    }
    return buffer;
  });
  return {
    retained,
    destroyCounts: () => [...retained.values()].map(entry => entry.destroyCount()),
    restore: () => spy.mockRestore()
  };
}

function makeGate() {
  let open!: () => void;
  const promise = new Promise<void>(resolve => {
    open = resolve;
  });
  return {promise, open};
}

function reachCheckpoint(
  gate: ReturnType<typeof makeGate>,
  execution: Promise<WorkflowRunRecord>
): Promise<void> {
  return Promise.race([
    gate.promise,
    execution.then(record => {
      throw new Error(
        `Expected the checkpoint before run completion: ${JSON.stringify(record.steps)}`
      );
    })
  ]);
}

/** Gate the consumer's real submission fence until the test has inspected retained storage. */
function holdConsumerFence(device: Device) {
  const submitted = makeGate();
  const disposing = makeGate();
  const completion = makeGate();
  const run = CatalogGpuSession.prototype.run;
  const dispose = CatalogGpuSession.prototype.dispose;
  let submittingConsumer = false;
  const runSpy = vi
    .spyOn(CatalogGpuSession.prototype, 'run')
    .mockImplementation(function (this: CatalogGpuSession, signal) {
      submittingConsumer = this.graph.id === CONSUMER_SESSION;
      try {
        return run.call(this, signal);
      } finally {
        submittingConsumer = false;
      }
    });
  const createFence = device.createFence.bind(device);
  const fenceSpy = vi.spyOn(device, 'createFence').mockImplementation(() => {
    const fence = createFence();
    if (!submittingConsumer) return fence;
    submitted.open();
    return {
      signaled: Promise.all([fence.signaled, completion.promise]).then(() => undefined),
      destroy: () => fence.destroy()
    } as ReturnType<Device['createFence']>;
  });
  const disposeSpy = vi
    .spyOn(CatalogGpuSession.prototype, 'dispose')
    .mockImplementation(function (this: CatalogGpuSession) {
      if (this.graph.id === CONSUMER_SESSION) disposing.open();
      return dispose.call(this);
    });
  return {
    completion,
    disposing,
    submitted,
    restore: () => {
      disposeSpy.mockRestore();
      fenceSpy.mockRestore();
      runSpy.mockRestore();
    }
  };
}

function comparableStepRecord(step: WorkflowRunRecordStep): WorkflowRunRecordStep {
  return {
    ...step,
    inputs: step.inputs.map(({residentRaster: _residentRaster, ...lineage}) => lineage)
  };
}

test('adjacent GPU passes borrow both packed buffers and preserve independent results and records', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {document, host, registry, surface} = makeResidentSurfaceFixture(device);
  const independent = new WorkflowRunner({host, registry, now: () => 0});
  const resident = new WorkflowRunner({host, registry, now: () => 0});
  const allocations = trackHandoffBuffers(device);
  const importBuffer = vi.spyOn(GPUCommandGraph.prototype, 'importBuffer');
  const upload = vi.spyOn(CatalogGpuSession.prototype, 'input');
  const recipe = vi.mocked(addSurfacePreparationRecipe);
  recipe.mockClear();
  try {
    independent.setDocument(document);
    resident.setDocument(document);
    const separateRun = await independent.run({residentHandoff: false});
    expect(separateRun.status, JSON.stringify(separateRun.steps)).toBe('done');
    const residentRun = await resident.run();
    expect(residentRun.status, JSON.stringify(residentRun.steps)).toBe('done');
    expect(residentRun.steps.map(comparableStepRecord)).toEqual(separateRun.steps);
    expect(residentRun.steps[2].inputs[0]).toEqual({
      port: 'surface',
      stepId: 'first',
      output: 'prepared-surface',
      key: residentRun.steps[1].key,
      rowCount: 10,
      residentRaster: {width: 5, height: 2, byteLength: 80}
    });
    const computation = makeWorkflowComputationRecord(residentRun, registry);
    expect(computation.graphs[0].edges).toContainEqual({
      from: 'first',
      to: 'second',
      kind: 'dataflow'
    });
    expect(
      computation.graphs[0].nodes.find(node => node.id === 'second')?.attrs?.materialization
    ).toContain('GPU-resident raster input, 5 × 2 cells and 80 bytes');
    expect(allocations.retained.size).toBe(2);
    const residentRecipe = recipe.mock.calls.find(([graph]) => graph.id === CONSUMER_SESSION);
    expect(residentRecipe).toBeDefined();
    const [consumerGraph, {input}] = residentRecipe!;
    const backingBuffer = (view: GraphDataView) => {
      const importIndex = importBuffer.mock.results.findIndex(
        result => result.type === 'return' && result.value === view.buffer
      );
      expect(importBuffer.mock.contexts[importIndex]).toBe(consumerGraph);
      expect(view).toMatchObject({byteOffset: 0, byteStride: 4, length: 10});
      return importBuffer.mock.calls[importIndex]?.[1];
    };
    expect(input.storage.kind).toBe('buffer');
    if (input.storage.kind !== 'buffer') throw new Error('Expected a packed consumer input band.');
    expect(backingBuffer(input.storage.values)).toBe(
      allocations.retained.get(PRODUCER_VALUES)?.buffer
    );
    expect(backingBuffer(input.validity!)).toBe(allocations.retained.get(PRODUCER_VALIDITY)?.buffer);
    const producerGraph = recipe.mock.calls.find(([graph]) => graph.id === PRODUCER_SESSION)?.[0];
    expect(producerGraph).toBeDefined();
    const uploadsTo = (graph: object) =>
      upload.mock.contexts.filter(
        session => session instanceof CatalogGpuSession && session.graph === graph
      ).length;
    expect(uploadsTo(producerGraph!)).toBe(2);
    expect(uploadsTo(consumerGraph)).toBe(0);
    expect(allocations.destroyCounts()).toEqual([1, 1]);

    const first = fillNearestCardinalOnCPU(
      surface.grid.width,
      surface.band.values,
      surface.band.validity,
      surface.band.noDataValue
    );
    const second = fillNearestCardinalOnCPU(surface.grid.width, first.values, first.validity, null);
    for (const [stepId, oracle, sourceId] of [
      ['first', first, surface.id],
      ['second', second, 'prepared-surface']
    ] as const) {
      const result = resident.getState().steps[stepId].result!;
      const separate = independent.getState().steps[stepId].result!;
      expect(result).toEqual(separate);
      const output = result.outputs['prepared-surface'];
      const raster = output.raster!;
      expect(raster.grid).toEqual(surface.grid);
      expect(raster.band.index).toBe(7);
      expect(raster.band.noDataValue).toBeNull();
      expect(raster.band.values).toEqual(oracle.values);
      expect(raster.band.validity).toEqual(oracle.validity);
      const separateValues = separate.outputs['prepared-surface'].raster!.band.values;
      expect(new Uint32Array(raster.band.values.buffer, raster.band.values.byteOffset, 10)).toEqual(
        new Uint32Array(separateValues.buffer, separateValues.byteOffset, 10)
      );
      expect(output.table.columns['source_id']).toEqual(Array(10).fill(sourceId));
      expect(output.table.columns['cell_index']).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
      expect(output.table.columns['original_valid']).toEqual(oracle.originalValidity);
      expect(output.table.columns['filled']).toEqual(oracle.filled);
      expect(result.summary['unresolvedCount']).toBe(oracle.unresolvedCount);
    }
    expect(Array.from(surface.band.values)).toEqual([
      10, -999, 555, -999, 30, 20, -999, 555, -999, 40
    ]);

    const replayDocument = structuredClone(document);
    replayDocument.steps[2].inputs['surface'] = residentRun.steps[2].inputs[0];
    resident.setDocument(replayDocument);
    const replay = await resident.run({force: true, residentHandoff: false});
    expect(replay.status, JSON.stringify(replay.steps)).toBe('done');
    expect(replay.steps).toEqual(separateRun.steps);
    const replayComputation = makeWorkflowComputationRecord(replay, registry);
    expect(
      replayComputation.graphs[0].nodes.find(node => node.id === 'second')?.attrs?.materialization
    ).toContain('CPU tables between steps');
    expect(makeWorkflowRunReport(replayDocument, registry, resident.getState(), replay)).not.toContain(
      'resident raster 5 × 2'
    );
  } finally {
    upload.mockRestore();
    importBuffer.mockRestore();
    allocations.restore();
    await resident.destroy();
    await independent.destroy();
  }
}, 60000);

test('inverse-distance passes share the producer’s terminal rank-filter output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {document, host, registry} = makeRankedInverseDistanceFixture(device);
  const independent = new WorkflowRunner({host, registry});
  const resident = new WorkflowRunner({host, registry});
  try {
    independent.setDocument(document);
    resident.setDocument(document);
    const independentRun = await independent.run({residentHandoff: false});
    const residentRun = await resident.run();
    expect(independentRun.status, JSON.stringify(independentRun.steps)).toBe('done');
    expect(residentRun.status, JSON.stringify(residentRun.steps)).toBe('done');
    expect(residentRun.steps[2].inputs[0].residentRaster).toEqual({
      width: 7,
      height: 1,
      byteLength: 56
    });
    // The first pass yields [2, 6, 10, 10, NaN, 26, 26] before filtering. The
    // clamped rank-zero windows lower cells 1 and 2. Cell 4 stays invalid until
    // the next pass uses the two equidistant donors, 10 and 26.
    const producerValues = Float32Array.of(2, 2, 6, 10, NaN, 26, 26);
    const consumerValues = Float32Array.of(2, 2, 6, 10, (10 + 26) / 2, 26, 26);
    for (const [stepId, expectedValues, expectedValidity] of [
      ['first', producerValues, Uint32Array.of(1, 1, 1, 1, 0, 1, 1)],
      ['second', consumerValues, Uint32Array.of(1, 1, 1, 1, 1, 1, 1)]
    ] as const) {
      const output = resident.getState().steps[stepId].result!.outputs['prepared-surface'];
      const independentOutput =
        independent.getState().steps[stepId].result!.outputs['prepared-surface'];
      expect(output.raster?.band.values).toEqual(expectedValues);
      expect(output.raster?.band.validity).toEqual(expectedValidity);
      expect(output).toEqual(independentOutput);
    }
    const producer = resident.getState().steps['first'].result!.outputs['prepared-surface'];
    expect(producer.table.columns['filled']).toEqual([false, true, false, true, false, true, false]);
    expect(producer.table.columns['filtered']).toEqual([false, true, true, false, false, false, false]);
  } finally {
    await resident.destroy();
    await independent.destroy();
  }
}, 60000);

test('cancellation releases an idle handoff while display retirement is still pending', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {document, host, registry} = makeResidentSurfaceFixture(device);
  document.steps[1].display = ['prepared-surface'];
  const committed = makeGate();
  const retirement = makeGate();
  host.publishOutput = async request => ({
    datasetId: 'first-publication',
    label: request.label,
    commit: () => {
      committed.open();
      return retirement.promise;
    }
  });
  const runner = new WorkflowRunner({host, registry});
  const allocations = trackHandoffBuffers(device);
  try {
    runner.setDocument(document);
    const execution = runner.run();
    await reachCheckpoint(committed, execution);
    expect(allocations.destroyCounts()).toEqual([0, 0]);
    runner.cancel();
    expect(allocations.destroyCounts()).toEqual([1, 1]);
    retirement.open();
    const run = await execution;
    expect(run.status).toBe('cancelled');
    expect(run.steps[2].status).toBe('skipped');
    expect(run.steps[2].inputs[0]?.residentRaster).toBeUndefined();
    expect(allocations.destroyCounts()).toEqual([1, 1]);
  } finally {
    retirement.open();
    await runner.destroy();
    allocations.restore();
  }
}, 60000);

test('cancellation at the consumer boundary prevents submission and releases the idle handoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {document, host, registry} = makeResidentSurfaceFixture(device);
  const runner = new WorkflowRunner({host, registry});
  const allocations = trackHandoffBuffers(device);
  let cancelled = false;
  const unsubscribe = runner.subscribe(() => {
    if (!cancelled && runner.getState().runningStepId === 'second') {
      cancelled = true;
      runner.cancel();
    }
  });
  try {
    runner.setDocument(document);
    const run = await runner.run();
    expect(run.status, JSON.stringify(run.steps)).toBe('cancelled');
    expect(run.steps[1].status).toBe('done');
    expect(run.steps[2].status).toBe('cancelled');
    expect(run.steps[2].inputs[0].residentRaster).toBeUndefined();
    expect(allocations.destroyCounts()).toEqual([1, 1]);
  } finally {
    unsubscribe();
    await runner.destroy();
    allocations.restore();
  }
}, 60000);

test.each(['cancel', 'concurrent destroy', 'readback failure'] as const)(
  'holds the borrowed buffers behind the consumer fence on %s',
  async interruption => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {document, host, registry} = makeResidentSurfaceFixture(device);
    const runner = new WorkflowRunner({host, registry});
    const allocations = trackHandoffBuffers(device);
    const fence = holdConsumerFence(device);
    const read = CatalogGpuSession.prototype.readFloat32;
    const readSpy = vi
      .spyOn(CatalogGpuSession.prototype, 'readFloat32')
      .mockImplementation(function (this: CatalogGpuSession, output, rows) {
        if (output.buffer.id === CONSUMER_VALUES && interruption === 'readback failure')
          return Promise.reject(new Error('readback fixture'));
        return read.call(this, output, rows);
      });
    try {
      runner.setDocument(document);
      const execution = runner.run();
      await reachCheckpoint(fence.submitted, execution);
      let settledDisposals = 0;
      const disposals: Promise<void>[] = [];
      if (interruption === 'concurrent destroy') {
        const first = runner.destroy();
        const second = runner.destroy();
        expect(second).toBe(first);
        disposals.push(
          first.then(() => {
            settledDisposals++;
          }),
          second.then(() => {
            settledDisposals++;
          })
        );
      } else if (interruption === 'cancel') {
        runner.cancel();
      }
      await reachCheckpoint(fence.disposing, execution);
      expect(settledDisposals).toBe(0);
      expect(allocations.destroyCounts()).toEqual([0, 0]);

      fence.completion.open();
      const run = await execution;
      await Promise.all(disposals);
      expect(settledDisposals).toBe(disposals.length);
      expect(run.status, JSON.stringify(run.steps)).toBe(
        interruption === 'readback failure' ? 'error' : 'cancelled'
      );
      expect(run.steps[1].status).toBe('done');
      expect(run.steps[2].status).toBe(interruption === 'readback failure' ? 'error' : 'cancelled');
      if (interruption === 'readback failure')
        expect(run.steps[2].error?.message).toContain('readback fixture');
      expect(run.steps[2].inputs[0].residentRaster).toEqual({width: 5, height: 2, byteLength: 80});
      expect(allocations.destroyCounts()).toEqual([1, 1]);
      if (interruption !== 'concurrent destroy') {
        expect(runner.getState().steps['second'].result).toBeUndefined();
        const retry = await runner.run({target: 'second'});
        expect(retry.status, JSON.stringify(retry.steps)).toBe('done');
        expect(retry.steps.map(step => step.stepId)).toEqual(['second']);
        expect(retry.steps[0].inputs[0].residentRaster).toBeUndefined();
        expect(allocations.destroyCounts()).toEqual([1, 1]);
      }
    } finally {
      fence.completion.open();
      await runner.destroy();
      readSpy.mockRestore();
      fence.restore();
      allocations.restore();
    }
  },
  60000
);
