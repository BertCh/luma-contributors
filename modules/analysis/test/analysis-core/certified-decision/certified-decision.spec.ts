// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUCertifiedDecisionParameterValues,
  type GPUCertifiedDecisionKind
} from '../../../src/analysis-core/certified-decision/certified-decision-parameters';
import {recheckCertifiedDecisionsOnCPU} from '../../../src/analysis-core/certified-decision/cpu-certified-decision';
import {GPUCertifiedDecision} from '../../../src/analysis-core/certified-decision/gpu-certified-decision';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  DECISION_CASES,
  getReferenceDecision,
  THRESHOLD_ROUNDING_BOUNDARY
} from './certified-decision-oracle';
import {recheckFixtureOnCPU} from './certified-decision-test-utils';

const SENTINEL = 0x55;
const PADDING_BYTE_LENGTH = Uint32Array.BYTES_PER_ELEMENT;

function createDecisionRun(
  device: Device,
  onTestFinished: (cleanup: () => void) => void,
  kind: GPUCertifiedDecisionKind,
  sourceValues: Float32Array | Float64Array,
  rowCount: number,
  uncertainCapacity: number
) {
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.reverse()) resource.destroy();
  });
  function track<Resource extends {destroy(): void}>(resource: Resource): Resource {
    resources.push(resource);
    return resource;
  }
  const graph = new GPUCommandGraph(device);
  const parameterBufferLength = sourceValues.length === 0 ? 1 : sourceValues.length + 2;
  const parametersBuffer = track(
    createInputBuffer(device, new Uint32Array(parameterBufferLength).fill(SENTINEL))
  );
  const decisionsBuffer = makeOutput(rowCount + 3);
  // For zero capacity the logical view begins at the actual end of its backing buffer.
  const uncertainBuffer = makeOutput(uncertainCapacity === 0 ? 1 : uncertainCapacity + 2);
  const buffers = {
    count: makeOutput(1),
    requiredCount: makeOutput(1),
    overflow: makeOutput(1),
    unresolvedCount: makeOutput(1),
    complete: makeOutput(1)
  };
  function makeOutput(length: number): Buffer {
    const buffer = track(createOutputBuffer(device, length));
    buffer.write(new Uint32Array(length).fill(SENTINEL));
    return buffer;
  }
  function scalar(name: keyof typeof buffers) {
    return importGraphBuffer(graph, name, buffers[name], 'uint32');
  }
  const importedParameters = importGraphBuffer(graph, 'parameters', parametersBuffer, 'uint32');
  const importedDecisions = importGraphBuffer(graph, 'decisions', decisionsBuffer, 'sint32');
  const importedUncertain = importGraphBuffer(graph, 'uncertain', uncertainBuffer, 'uint32');
  graph.add(
    new GPUCertifiedDecision({
      kind,
      parameters: graph.createDataView(importedParameters.buffer, {
        format: 'uint32',
        byteOffset: PADDING_BYTE_LENGTH,
        length: sourceValues.length
      }),
      output: {
        decisions: graph.createDataView(importedDecisions.buffer, {
          format: 'sint32',
          byteOffset: PADDING_BYTE_LENGTH,
          length: rowCount + 1
        }),
        uncertain: {
          ids: graph.createDataView(importedUncertain.buffer, {
            format: 'uint32',
            byteOffset: PADDING_BYTE_LENGTH,
            length: uncertainCapacity
          }),
          status: {
            count: scalar('count'),
            requiredCount: scalar('requiredCount'),
            overflow: scalar('overflow')
          }
        },
        status: {unresolvedCount: scalar('unresolvedCount'), complete: scalar('complete')}
      }
    })
  );
  const compiled = track(graph.compile());
  return async (values = sourceValues) => {
    if (values.length > 0) {
      parametersBuffer.write(
        getGPUCertifiedDecisionParameterValues(kind, values),
        PADDING_BYTE_LENGTH
      );
    }
    submitGraph(device, compiled, undefined);
    const [decisions, uncertain, count, requiredCount, overflow, unresolvedCount, complete] =
      await Promise.all([
        readUint32(decisionsBuffer),
        readUint32(uncertainBuffer),
        readUint32(buffers.count),
        readUint32(buffers.requiredCount),
        readUint32(buffers.overflow),
        readUint32(buffers.unresolvedCount),
        readUint32(buffers.complete)
      ]);
    expect(decisions[0]).toBe(SENTINEL);
    expect(decisions.slice(rowCount + 1)).toEqual([SENTINEL, SENTINEL]);
    expect(uncertain[0]).toBe(SENTINEL);
    if (uncertainCapacity > 0) expect(uncertain[uncertainCapacity + 1]).toBe(SENTINEL);
    expect(count[0]).toBeLessThanOrEqual(uncertainCapacity);
    return {
      decisions: decisions.slice(1, rowCount + 1).map(word => word | 0),
      retainedRows: Uint32Array.from(uncertain.slice(1, 1 + count[0])),
      status: {
        count: count[0],
        requiredCount: requiredCount[0],
        overflow: overflow[0],
        unresolvedCount: unresolvedCount[0],
        complete: complete[0]
      }
    };
  };
}

for (const kind of ['orientation', 'incircle', 'threshold'] as const) {
  it(`certifies ${kind} signs, keeps uncertain source order, and rewrites status on replay`, async ({
    onTestFinished
  }) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixtures = DECISION_CASES[kind];
    const values = fixtures.flatMap(record => record.words);
    const source = kind === 'threshold' ? Float32Array.from(values) : Float64Array.from(values);
    const run = createDecisionRun(
      device,
      onTestFinished,
      kind,
      source,
      fixtures.length,
      fixtures.length
    );
    const actual = await run();
    const expectedDecisions = fixtures.map(record => record.gpu);
    const reference = fixtures.map(record => getReferenceDecision(kind, record));
    const uncertainRows = expectedDecisions.flatMap((decision, row) =>
      decision === 2 ? [row] : []
    );
    expect(actual.decisions).toEqual(expectedDecisions);
    expect(Array.from(actual.retainedRows)).toEqual(uncertainRows);
    expect(actual.status).toEqual({
      count: uncertainRows.length,
      requiredCount: uncertainRows.length,
      overflow: 0,
      unresolvedCount: uncertainRows.length,
      complete: 0
    });
    const rechecked = recheckCertifiedDecisionsOnCPU(
      actual.retainedRows,
      actual.status.requiredCount,
      fixtures.length,
      row => recheckFixtureOnCPU(kind, fixtures[row])
    );
    for (const [index, row] of actual.retainedRows.entries()) {
      actual.decisions[row] = rechecked.decisions[index];
    }
    expect(actual.decisions).toEqual(reference);
    const invalidCount = reference.filter(decision => decision === 2).length;
    expect(rechecked.status).toEqual({
      uncertainCount: uncertainRows.length - invalidCount,
      unresolvedCount: invalidCount,
      complete: invalidCount === 0 ? 1 : 0
    });

    const decisiveRows = fixtures.flatMap(() => fixtures[0].words);
    const decisiveValues =
      kind === 'threshold' ? Float32Array.from(decisiveRows) : Float64Array.from(decisiveRows);
    const replay = await run(decisiveValues);
    expect(replay.decisions).toEqual(fixtures.map(() => fixtures[0].cpu));
    expect(replay.retainedRows).toHaveLength(0);
    expect(replay.status).toEqual({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      unresolvedCount: 0,
      complete: 1
    });
  });
}

it('allows either WGSL rounding decision at the threshold boundary and resolves the same sign', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = THRESHOLD_ROUNDING_BOUNDARY;
  const values = Float32Array.from(fixture.words);
  const run = createDecisionRun(device, onTestFinished, 'threshold', values, 1, 1);
  const actual = await run();
  const [decision] = actual.decisions;
  expect([1, 2]).toContain(decision);
  const deferredCount = decision === 2 ? 1 : 0;
  expect(Array.from(actual.retainedRows)).toEqual(deferredCount ? [0] : []);
  expect(actual.status).toEqual({
    count: deferredCount,
    requiredCount: deferredCount,
    overflow: 0,
    unresolvedCount: deferredCount,
    complete: 1 - deferredCount
  });
  const rechecked = recheckCertifiedDecisionsOnCPU(
    actual.retainedRows,
    actual.status.requiredCount,
    1,
    () => recheckFixtureOnCPU('threshold', fixture)
  );
  expect(rechecked.status.complete).toBe(1);
  expect(deferredCount ? rechecked.decisions[0] : decision).toBe(
    getReferenceDecision('threshold', fixture)
  );
});

it('writes adjacent decisions and completeness through separate dispatches', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.reverse()) resource.destroy();
  });
  const graph = new GPUCommandGraph(device);
  const sourceBuffer = createInputBuffer(
    device,
    getGPUCertifiedDecisionParameterValues('threshold', Float32Array.of(2, 1, 0, 0))
  );
  resources.push(sourceBuffer);
  const sharedBuffer = createOutputBuffer(device, 2);
  resources.push(sharedBuffer);
  const shared = importGraphBuffer(graph, 'shared', sharedBuffer, 'sint32');
  const scalar = (name: string) => {
    const buffer = createOutputBuffer(device, 1);
    resources.push(buffer);
    return importGraphBuffer(graph, name, buffer, 'uint32');
  };
  graph.add(
    new GPUCertifiedDecision({
      kind: 'threshold',
      parameters: importGraphBuffer(graph, 'source', sourceBuffer, 'uint32'),
      output: {
        decisions: graph.createDataView(shared.buffer, {format: 'sint32', length: 1}),
        uncertain: {
          ids: scalar('ids'),
          status: {
            count: scalar('count'),
            requiredCount: scalar('required'),
            overflow: scalar('overflow')
          }
        },
        status: {
          unresolvedCount: scalar('unresolved'),
          complete: graph.createDataView(shared.buffer, {
            format: 'uint32',
            length: 1,
            byteOffset: 4
          })
        }
      }
    })
  );
  const compiled = graph.compile();
  resources.push(compiled);
  submitGraph(device, compiled, undefined);
  expect(await readUint32(sharedBuffer)).toEqual([1, 1]);
});

it('clamps the uncertain prefix and publishes exact counts at zero capacity and on empty input', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = Float32Array.of(1, 1, 0, 0, 2, 1, 0, 0, 3, 3, 0, 0);
  for (const capacity of [0, 1]) {
    const run = createDecisionRun(device, onTestFinished, 'threshold', values, 3, capacity);
    const actual = await run();
    expect(actual.decisions).toEqual([2, 1, 2]);
    expect(Array.from(actual.retainedRows)).toEqual(capacity === 1 ? [0] : []);
    expect(actual.status).toEqual({
      count: capacity,
      requiredCount: 2,
      overflow: 1,
      unresolvedCount: 2,
      complete: 0
    });
  }
  const runEmpty = createDecisionRun(
    device,
    onTestFinished,
    'threshold',
    new Float32Array(0),
    0,
    0
  );
  const empty = await runEmpty();
  expect(empty.decisions).toHaveLength(0);
  expect(empty.retainedRows).toHaveLength(0);
  expect(empty.status).toEqual({
    count: 0,
    requiredCount: 0,
    overflow: 0,
    unresolvedCount: 0,
    complete: 1
  });
});
