// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, test} from 'vitest';
import {
  GPUComputationByteLedger,
  type GPUComputationTransferRange
} from '../../src/computation-record/byte-ledger/index';
import {createGPUComputationMetrics} from '../../src/computation-record/computation-metrics';
import {createGPUComputationRecord} from '../../src/computation-record/create-computation-record';
import {describeGPUCommandGraph} from '../../src/computation-record/describe-command-graph';
import {toChromeTraceEvents} from '../../src/computation-record/export-chrome-trace';
import {GPUTransferMask} from '../../src/computation-record/gpu-transfer-mask';
import {submitGPUCommandGraphWithTimings} from '../../src/computation-record/submit-timed-command-graph';
import {validateGPUComputationSidecars} from '../../src/computation-record/validate-computation-record';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {countMaskByDestination, transferMaskLedgerOracle} from './byte-ledger.test-utils';

test('published preflight and WebGPU transfers produce separate byte totals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'byte-ledger-test'});
  const input = device.createBuffer({byteLength: 32, usage: Buffer.STORAGE | Buffer.COPY_DST});
  let result: Buffer | undefined;
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    result = device.createBuffer({byteLength: 32, usage: Buffer.COPY_DST | Buffer.COPY_SRC});
    const shared = graph.importBuffer(
      {id: 'shared', byteLength: input.byteLength, usage: input.usage},
      input
    );
    const output = graph.importBuffer(
      {id: 'output', byteLength: result.byteLength, usage: result.usage},
      result
    );
    const scratch = graph.createTransientBuffer({
      id: 'scratch',
      byteLength: 24,
      usage: Buffer.STORAGE | Buffer.COPY_SRC
    });
    const laterScratch = graph.createTransientBuffer({
      id: 'later-scratch',
      byteLength: 16,
      usage: Buffer.COPY_DST
    });
    const source = graph.createDataView(shared, {format: 'uint32', length: 4, byteOffset: 4});
    const targets = graph.createDataView(shared, {format: 'uint32', length: 4, byteOffset: 12});
    const target = graph.createDataView(scratch, {format: 'uint32', length: 3, byteOffset: 4});
    const outputView = graph.createDataView(output, {format: 'uint32', length: 3, byteOffset: 8});
    const laterView = graph.createDataView(laterScratch, {format: 'uint32', length: 3});
    graph.add(
      new GPUTransferMask({
        id: 'transfer',
        source,
        target,
        relation: {layout: 'index', targets},
        mode: 'count'
      })
    );
    graph.addCopyPass({
      id: 'copy-result',
      resources: [
        {buffer: target, usage: 'copy-source'},
        {buffer: outputView, usage: 'copy-destination'}
      ],
      compile: () => ({
        encode: ({commandEncoder, getBuffer}) =>
          commandEncoder.copyBufferToBuffer({
            sourceBuffer: getBuffer(target),
            sourceOffset: target.byteOffset,
            destinationBuffer: getBuffer(outputView),
            destinationOffset: outputView.byteOffset,
            size: 12
          })
      })
    });
    graph.addCopyPass({
      id: 'reuse-scratch',
      resources: [
        {buffer: outputView, usage: 'copy-source'},
        {buffer: laterView, usage: 'copy-destination'}
      ],
      compile: () => ({
        encode: ({commandEncoder, getBuffer}) =>
          commandEncoder.copyBufferToBuffer({
            sourceBuffer: getBuffer(outputView),
            sourceOffset: outputView.byteOffset,
            destinationBuffer: getBuffer(laterView),
            size: 12
          })
      })
    });
    compiled = graph.compile();
    expect(compiled.stats.logicalTransientBufferCount).toBe(2);
    expect(compiled.stats.physicalTransientBufferCount).toBe(1);
    const upload = {direction: 'upload', buffer: shared.id, byteOffset: 4, byteLength: 24} as const;
    const readback = {
      direction: 'readback',
      buffer: output.id,
      byteOffset: 8,
      byteLength: 12
    } as const;
    const ledger = new GPUComputationByteLedger({
      nodes: compiled.preflight.nodes,
      allocations: [
        {id: shared.id, kind: 'resident', byteLength: shared.byteLength},
        {id: output.id, kind: 'resident', byteLength: output.byteLength},
        {
          id: 'scratch-backing',
          kind: 'transient',
          byteLength: compiled.stats.physicalTransientBytes,
          buffers: [
            {id: scratch.id, byteLength: scratch.byteLength},
            {id: laterScratch.id, byteLength: laterScratch.byteLength}
          ]
        }
      ],
      declaredTransfers: [upload, readback]
    });
    expect(ledger.getAccounting().declaredStorage).toEqual(
      transferMaskLedgerOracle.declaredStorage
    );
    expect(ledger.getAccounting()).not.toHaveProperty('observedTransfers');

    const observedTransfers: GPUComputationTransferRange[] = [];
    let coalesced = false;
    for (const {payload, mask} of [
      {payload: [1, 0, 2, 1, 0, 2], mask: [1, 0, 2]},
      {payload: [0, 1, 1, 0, 1, 2], mask: [1, 1, 0]}
    ]) {
      const data = Uint32Array.from(payload);
      input.write(data, upload.byteOffset);
      observedTransfers.push({...upload, byteLength: data.byteLength});
      const submission = submitGPUCommandGraphWithTimings(
        device,
        compiled,
        {parameters: undefined},
        {timestamps: false}
      );
      try {
        coalesced ||= submission.encoding.stats.coalescedComputeNodeCount > 0;
        const expected = countMaskByDestination(payload.slice(0, 4), payload.slice(2), 3);
        expect(expected).toEqual(mask);
        const bytes = await result.readAsync(readback.byteOffset, readback.byteLength);
        observedTransfers.push({...readback, byteLength: bytes.byteLength});
        const words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
        expect(Array.from(words)).toEqual(expected);
      } finally {
        submission.destroy();
      }
    }

    const description = describeGPUCommandGraph(compiled);
    const record = createGPUComputationRecord({
      id: 'record',
      executionId: 'byte-ledger-execution',
      adapter: {backend: 'webgpu'},
      domains: ['gpu-core'],
      graphs: [description]
    });
    const metrics = createGPUComputationMetrics({
      runId: record.runId,
      executionId: record.executionId,
      graph: description.graph.id,
      // This measurement aggregates the two submissions' transfers without reporting timings.
      timing: {nodes: []},
      encoding: {coalesced, timestamped: false, taps: 0, lensTwin: false},
      byteAccounting: {ledger, observedTransfers}
    });
    expect(metrics.byteAccounting).toEqual(transferMaskLedgerOracle);
    expect(validateGPUComputationSidecars(record, {metrics: [metrics]}).valid).toBe(true);
    const trace = toChromeTraceEvents(record, [metrics]);
    expect(trace.metadata['byteAccounting']).toEqual({
      ...transferMaskLedgerOracle,
      graph: metrics.graph
    });
    expect(trace.traceEvents.some(event => event.ph === 'X')).toBe(false);
  } finally {
    compiled?.destroy();
    result?.destroy();
    input.destroy();
  }
});
