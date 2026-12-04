// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, GPUGallopingSearch} from '@luma.gl/graph/gpu-core';
import {GPUNetworkReachability, GPURiverReaches} from '@luma-contributors/analysis/gpu-network';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test, vi} from 'vitest';
import {CatalogGpuSession} from '../../src/analysis/catalog-gpu-session';
import {CURATED_DRAINAGE_REACHABILITY_BINDING} from '../../src/curated/bindings/drainage-reachability/index';
import {profileKeplerWorkbenchData} from '../../src/descriptors/workbench-adapters';
import {makeWorkflowRasterData} from '../../src/workflows/workflow-data';
import {createWorkflowDocument} from '../../src/workflows/workflow-document';
import {addWorkflowStep} from '../../src/workflows/workflow-edit';
import {getWorkflowOperationRegistry} from '../../src/workflows/workflow-operations';
import {WorkflowRunner} from '../../src/workflows/workflow-runner';
import {
  makeReorderedTributaryTable,
  makeTributaryElevation,
  makeTributaryTable,
  REORDERED_REACHES,
  traceTributaryOnCPU,
  TRIBUTARY_REACHES
} from './workflow-drainage-reachability-reference';
import {makeFixtureHost} from './workflow-fixtures';

const REACHABILITY = CURATED_DRAINAGE_REACHABILITY_BINDING;
const LEGACY_DRAINAGE_ID = 'curated-drainage-network';
const TOPOLOGY_ID = 'curated-drainage-topology';
const TOPOLOGY_TABLE_ID = 'reach-topology';

function makeTributaryWorkflow(
  device: Device,
  {edgeCapacity = 0, streamThreshold = 1, legacy = false} = {}
) {
  const elevation = makeTributaryElevation();
  const data = makeWorkflowRasterData(elevation, 20);
  const host = makeFixtureHost(
    [
      {
        id: elevation.id,
        label: 'Tributary elevation',
        rowCount: 0,
        resident: false,
        fields: [],
        geometryFields: []
      }
    ],
    {[elevation.id]: data}
  );
  host.getDevice = () => device;
  host.getAnalysisProfile = () => profileKeplerWorkbenchData(data);
  const registry = getWorkflowOperationRegistry();
  const source = addWorkflowStep(createWorkflowDocument({title: 'Trace a tributary'}), registry, {
    id: 'source',
    operationId: 'source-dataset',
    parameters: {dataset: elevation.id, geometryMode: 'none'}
  });
  const drainage = addWorkflowStep(source.document, registry, {
    id: 'drainage',
    operationId: legacy ? LEGACY_DRAINAGE_ID : TOPOLOGY_ID,
    parameters: {streamThreshold, fillDepressions: false, resolveFlats: false},
    connectFrom: {stepId: source.stepId, output: 'data'}
  });
  const document = legacy
    ? drainage.document
    : addWorkflowStep(drainage.document, registry, {
        id: 'reachability',
        operationId: REACHABILITY.id,
        parameters: {startCell: 1, edgeCapacity, maximumIterations: 8},
        connectFrom: {stepId: drainage.stepId, output: TOPOLOGY_TABLE_ID}
      }).document;
  const runner = new WorkflowRunner({host, registry});
  runner.setDocument(document);
  return {runner, document};
}

const TRACKED_BUFFER_IDS = [
  `${LEGACY_DRAINAGE_ID}-sources`,
  `${TOPOLOGY_ID}-sources`,
  `${REACHABILITY.id}-reach-ids`,
  `${REACHABILITY.id}-costs`
];

function trackWorkflowBufferDisposal(device: Device) {
  const createBuffer = device.createBuffer.bind(device);
  const tracked = new Map<string, ReturnType<typeof trackBuffer>>();
  function trackBuffer(buffer: ReturnType<Device['createBuffer']>) {
    return vi.spyOn(buffer, 'destroy');
  }
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if (TRACKED_BUFFER_IDS.includes(buffer.id)) tracked.set(buffer.id, trackBuffer(buffer));
    return buffer;
  });
  return {
    count: (id: string) => tracked.get(id)?.mock.calls.length,
    restore() {
      allocation.mockRestore();
      for (const destroy of tracked.values()) destroy.mockRestore();
    }
  };
}

test('an existing drainage-only document runs with its original three outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {runner, document} = makeTributaryWorkflow(device, {legacy: true});
  try {
    expect(document.steps.find(step => step.id === 'drainage')?.parameters).not.toHaveProperty(
      'publishReachTopology'
    );
    const record = await runner.run();
    expect(record.status, JSON.stringify(record.steps)).toBe('done');
    expect(record.steps[1].engine).toBe('gpu');
    expect(Object.keys(runner.getState().steps['drainage'].result!.outputs)).toEqual([
      'streams',
      'catchment-cells',
      'catchments'
    ]);
  } finally {
    await runner.destroy();
  }
}, 60000);

test.each([
  0, 2
])('runs adjacent default-registry GPU steps with edgeCapacity=%s', async edgeCapacity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {runner} = makeTributaryWorkflow(device, {edgeCapacity});
  const disposal = trackWorkflowBufferDisposal(device);
  const additions = vi.spyOn(GPUCommandGraph.prototype, 'add');
  try {
    const record = await runner.run();
    expect(record.status, JSON.stringify(record.steps)).toBe('done');
    expect(record.steps.map(step => step.stepId)).toEqual(['source', 'drainage', 'reachability']);
    expect(record.steps[1].engine).toBe('gpu');
    expect(record.steps[2].engine).toBe('gpu');
    expect(record.steps[2].inputs).toEqual([
      {
        port: 'reaches',
        stepId: 'drainage',
        output: TOPOLOGY_TABLE_ID,
        key: record.steps[1].key,
        rowCount: TRIBUTARY_REACHES.length + 1
      }
    ]);
    const actualContributors = additions.mock.calls
      .filter(
        (_, call) =>
          (additions.mock.contexts[call] as GPUCommandGraph | undefined)?.id === REACHABILITY.id
      )
      .map(([node]) => node);
    expect(actualContributors.some(node => node instanceof GPURiverReaches)).toBe(true);
    expect(actualContributors.some(node => node instanceof GPUGallopingSearch)).toBe(true);
    expect(actualContributors.some(node => node instanceof GPUNetworkReachability)).toBe(true);

    const steps = runner.getState().steps;
    const topology = steps['drainage'].result!.outputs[TOPOLOGY_TABLE_ID];
    expect(topology.kind).toBe('table');
    expect(topology.table.columns['source_id'][0]).toBe('test-elevation');
    expect(topology.table.columns['band_index'][0]).toBe(1);
    expect(topology.table.columns['cell_count'][0]).toBe(20);
    expect(topology.table.columns['extraction_complete'][0]).toBe(true);
    expect(topology.table.columns['original_reach_count'][0]).toBe(3);
    expect(topology.table.columns['source_reach_id']).toEqual([null, 0, 1, 2]);
    expect(topology.table.columns['source_cell'].slice(1)).toEqual(
      TRIBUTARY_REACHES.map(reach => reach.source)
    );
    expect(topology.table.columns['target_cell'].slice(1)).toEqual(
      TRIBUTARY_REACHES.map(reach => reach.destination)
    );
    TRIBUTARY_REACHES.forEach((reach, row) => {
      const length = topology.table.columns['length'][row + 1];
      expect(typeof length === 'number' && Number.isFinite(length)).toBe(true);
      expect(length).toBeCloseTo(reach.length, 5);
    });

    const result = steps['reachability'].result!;
    const reaches = result.outputs['reachable-reaches'].table;
    const status = result.outputs['reachability-status'].table;
    expect(status.columns['node_count']).toEqual([4]);
    expect(status.columns['converged']).toEqual([true]);
    expect(status.columns['start_found']).toEqual([true]);
    if (edgeCapacity === 0) {
      expect(reaches.columns['source_reach_id']).toEqual(traceTributaryOnCPU(TRIBUTARY_REACHES, 1));
      expect(reaches.columns['source_cell']).toEqual([1, 7]);
      expect(reaches.columns['target_cell']).toEqual([7, 17]);
      expect(status.columns['complete']).toEqual([true]);
      expect(status.columns['reachable_count']).toEqual([2]);

      // Keep the producer header and remove the last reach, 7→17.
      const filtered = {
        ...topology.table,
        rowCount: 3,
        columns: Object.fromEntries(
          Object.entries(topology.table.columns).map(([name, values]) => [name, values.slice(0, 3)])
        )
      };
      const incomplete = await REACHABILITY.runDataGpu!(
        {device},
        {reaches: {type: 'table', table: filtered}},
        {startCell: 1}
      );
      expect(incomplete.dispatchedContributors).toEqual([]);
      expect(incomplete.tables[0].rowCount).toBe(0);
      expect(incomplete.tables[1].columns['source_reach_count']).toEqual([2]);
      expect(incomplete.tables[1].columns['original_reach_count']).toEqual([3]);
      expect(incomplete.tables[1].columns['source_complete']).toEqual([false]);
      expect(incomplete.summary['complete']).toBe(0);
    } else {
      expect(reaches.rowCount).toBe(0);
      expect(status.columns['reachable_count']).toEqual([null]);
      expect(status.columns['edge_count']).toEqual([2]);
      expect(status.columns['edge_required_count']).toEqual([3]);
      expect(status.columns['overflow']).toEqual([true]);
      expect(status.columns['candidate_overflow']).toEqual([false]);
      expect(status.columns['input_incomplete']).toEqual([true]);
      expect(status.columns['complete']).toEqual([false]);
      expect(status.columns['status']).toEqual(['incomplete-topology']);
      expect(status.columns['message'][0]).toContain('2 of 3 required edges');
    }

    const firstDestroy = runner.destroy();
    expect(runner.destroy()).toBe(firstDestroy);
    await firstDestroy;
    expect(disposal.count(`${TOPOLOGY_ID}-sources`)).toBe(1);
    expect(disposal.count(`${REACHABILITY.id}-reach-ids`)).toBe(1);
    expect(disposal.count(`${REACHABILITY.id}-costs`)).toBe(1);
    expect(topology.table.columns['source_reach_id']).toEqual([null, 0, 1, 2]);
    expect(status.columns['edge_count']).toEqual([edgeCapacity || 3]);
  } finally {
    await runner.destroy();
    additions.mockRestore();
    disposal.restore();
  }
}, 60000);

test('a complete zero-reach extraction reaches the consumer as a present topology', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {runner} = makeTributaryWorkflow(device, {streamThreshold: 21});
  try {
    const record = await runner.run();
    expect(record.status, JSON.stringify(record.steps)).toBe('done');
    expect(record.steps[2].inputs[0].rowCount).toBe(1);
    const steps = runner.getState().steps;
    const topology = steps['drainage'].result!.outputs[TOPOLOGY_TABLE_ID].table;
    expect(topology.columns['cell_count']).toEqual([20]);
    expect(topology.columns['original_reach_count']).toEqual([0]);
    expect(topology.columns['extraction_complete']).toEqual([true]);
    const reachability = steps['reachability'].result!;
    expect(reachability.dispatchedContributors).toEqual([]);
    expect(reachability.outputs['reachable-reaches'].table.rowCount).toBe(0);
    const status = reachability.outputs['reachability-status'].table;
    expect(status.columns['source_complete']).toEqual([true]);
    expect(status.columns['search_performed']).toEqual([false]);
    expect(status.columns['start_found']).toEqual([false]);
    expect(status.columns['status']).toEqual(['start-not-found']);
  } finally {
    await runner.destroy();
  }
}, 60000);

test('GPU reach IDs survive CSR sorting and the lookup excludes the padded cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const reordered = {reaches: makeReorderedTributaryTable()};
  const left = await REACHABILITY.runDataGpu!({device}, reordered, {
    startCell: 1,
    maximumIterations: 8
  });
  expect(left.tables[0].columns['source_reach_id']).toEqual(
    traceTributaryOnCPU(REORDERED_REACHES, 1)
  );
  const clipped = await REACHABILITY.runDataGpu!({device}, reordered, {
    startCell: 1,
    nodeCapacity: 2,
    maximumIterations: 8
  });
  expect(clipped.tables[0].rowCount).toBe(0);
  expect(clipped.tables[1].columns['node_count']).toEqual([2]);
  expect(clipped.tables[1].columns['node_required_count']).toEqual([4]);
  expect(clipped.tables[1].columns['node_overflow']).toEqual([true]);
  expect(clipped.tables[1].columns['edge_required_count']).toEqual([0]);
  expect(clipped.summary).toMatchObject({
    status: 'incomplete-topology',
    candidateOverflow: 1,
    overflow: 0,
    inputIncomplete: 1
  });

  // The six allocated cell IDs have a five-row live prefix [1, 3, 7, 12, 17].
  // Lower-bounding 17 over six rows skips the real outlet when it probes the last padding zero.
  const padded = {
    reaches: makeTributaryTable([
      {id: 0, source: 1, destination: 3, length: 1},
      {id: 1, source: 3, destination: 7, length: 1},
      {id: 2, source: 12, destination: 17, length: 1}
    ])
  };
  const outlet = await REACHABILITY.runDataGpu!({device}, padded, {
    startCell: 17,
    maximumIterations: 8
  });
  expect(outlet.tables[1].columns['node_count']).toEqual([5]);
  expect(outlet.tables[1].columns['start_found']).toEqual([true]);
  expect(outlet.tables[1].columns['reachable_count']).toEqual([0]);
  expect(outlet.summary['complete']).toBe(1);
  const between = await REACHABILITY.runDataGpu!({device}, padded, {
    startCell: 5,
    maximumIterations: 8
  });
  expect(between.tables[1].columns['start_found']).toEqual([false]);
  expect(between.summary['status']).toBe('start-not-found');
}, 60000);

test('the GPU search obeys the caller budget on a fixed 65-edge chain', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const chain = Array.from({length: 65}, (_, source) => ({
    id: source,
    source,
    destination: source + 1,
    length: 1
  }));
  const inputs = {reaches: makeTributaryTable(chain, 66)};
  const limited = await REACHABILITY.runDataGpu!({device}, inputs, {
    startCell: 0,
    maximumIterations: 1
  });
  expect(limited.tables[0].rowCount).toBe(0);
  expect(limited.tables[1].columns['iteration_count']).toEqual([1]);
  expect(limited.tables[1].columns['iteration_limit_reached']).toEqual([true]);
  expect(limited.summary['status']).toBe('iteration-limit-reached');

  const complete = await REACHABILITY.runDataGpu!({device}, inputs, {
    startCell: 0,
    maximumIterations: 72
  });
  expect(complete.tables[0].columns['source_reach_id']).toEqual(traceTributaryOnCPU(chain, 0));
  expect(complete.tables[1].columns['iteration_limit_reached']).toEqual([false]);
  expect(complete.summary['complete']).toBe(1);
}, 60000);

function makeGate() {
  let open!: () => void;
  const promise = new Promise<void>(resolve => {
    open = resolve;
  });
  return {promise, open};
}

test.each([
  {
    step: 'reachability',
    failure: false,
    legacy: false,
    buffer: `${REACHABILITY.id}-reach-ids`,
    rejected: ''
  },
  {
    step: 'reachability',
    failure: true,
    legacy: false,
    buffer: `${REACHABILITY.id}-reach-ids`,
    rejected: `${REACHABILITY.id}-offsets`
  },
  {
    step: 'drainage',
    failure: true,
    legacy: false,
    buffer: `${TOPOLOGY_ID}-sources`,
    rejected: `${TOPOLOGY_ID}-targets`
  },
  {
    step: 'drainage',
    failure: true,
    legacy: true,
    buffer: `${LEGACY_DRAINAGE_ID}-sources`,
    rejected: `${LEGACY_DRAINAGE_ID}-targets`
  }
])('retains $buffer until its actual read on interruption (failure=$failure)', async ({
  step,
  failure,
  legacy,
  buffer,
  rejected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {runner} = makeTributaryWorkflow(device, {legacy});
  const disposal = trackWorkflowBufferDisposal(device);
  const reachedReadback = makeGate();
  const releaseReadback = makeGate();
  const rejectedReadback = makeGate();
  let destroyedBeforeRead: number | undefined;
  let destroyedAfterRead: number | undefined;
  const readUint32 = CatalogGpuSession.prototype.readUint32;
  const reads = vi
    .spyOn(CatalogGpuSession.prototype, 'readUint32')
    .mockImplementation(async function (this: CatalogGpuSession, output, rows) {
      if (output.buffer.id === buffer) {
        reachedReadback.open();
        await releaseReadback.promise;
        destroyedBeforeRead = disposal.count(buffer);
        const words = await readUint32.call(this, output, rows);
        destroyedAfterRead = disposal.count(buffer);
        return words;
      }
      const words = await readUint32.call(this, output, rows);
      if (output.buffer.id === rejected) {
        // A completed fence cannot mask a missing wait for the other readbacks.
        await this.waitForCompletion();
        rejectedReadback.open();
        throw new Error('Injected drainage readback failure');
      }
      return words;
    });
  const execution = runner.run();
  try {
    await Promise.race([
      failure
        ? Promise.all([reachedReadback.promise, rejectedReadback.promise])
        : reachedReadback.promise,
      execution.then(record => {
        throw new Error(`Workflow retired before the held read: ${JSON.stringify(record.steps)}`);
      })
    ]);
    if (!failure) runner.cancel();
    // Let a rejected read reach the cleanup path while the real held read is still gated.
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    expect(disposal.count(buffer)).toBe(0);
    releaseReadback.open();
    const record = await execution;
    expect(record.status, JSON.stringify(record.steps)).toBe(failure ? 'error' : 'cancelled');
    if (failure)
      expect(record.steps.find(entry => entry.stepId === step)?.error?.message).toContain(
        'Injected drainage readback failure'
      );
    expect(runner.getState().steps[step].result).toBeUndefined();
    expect(destroyedBeforeRead).toBe(0);
    expect(destroyedAfterRead).toBe(0);
    expect(disposal.count(buffer)).toBe(1);
  } finally {
    releaseReadback.open();
    await Promise.allSettled([execution]);
    await runner.destroy();
    reads.mockRestore();
    disposal.restore();
  }
}, 60000);
