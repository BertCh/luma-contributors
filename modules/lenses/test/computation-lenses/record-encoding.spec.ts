// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import terrainArchive from '../../../../docs/lens-records/gpu-terrain.terrain-stream-order.json?raw';
import {expandLensRecordEnvelope} from '../../src/computation-lenses/record-encoding';
import {
  fromRecordedLensFile,
  toRecordedLensFile
} from '../../src/computation-lenses/registry-implementation';
import {makeY2Capture, makeY2Record} from '../computation-views/fixtures/y2-card-records';

test.each(['as captured', 'without timestamps'])(
  'the browser lens codec round-trips terrain stream order %s',
  timing => {
    const stored = JSON.parse(terrainArchive);
    if (timing === 'without timestamps') {
      // Match the sidecar produced when readLensRunMetrics gets no timing report.
      for (const measurement of stored.record.metrics) {
        measurement.timebase = 'ns';
        measurement.encoding.timestamped = false;
        measurement.nodes = {};
      }
    }
    const original = fromRecordedLensFile(stored);
    const {record, ...metadata} = original;
    expect(metadata.scenarioId).toBe('gpu-terrain.terrain-stream-order');
    expect(record.metrics?.length).toBeGreaterThan(0);
    expect(record.captures?.snapshots.length).toBeGreaterThan(0);
    const rewritten = JSON.parse(JSON.stringify(toRecordedLensFile(record, metadata)));
    if (timing === 'without timestamps') expect(rewritten.record.metrics[0].nodes).toEqual({});
    const restored = fromRecordedLensFile(rewritten);
    expect(restored).toEqual(original);
    expect(restored.record.metrics?.map(metrics => Object.keys(metrics.nodes))).toEqual(
      record.metrics?.map(metrics => Object.keys(metrics.nodes))
    );
    expect(expandLensRecordEnvelope(rewritten)).toEqual(expandLensRecordEnvelope(stored));
  }
);

test('the browser lens codec preserves exact float words from WebGPU readback', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // A NaN payload, infinities, and a negative-zero run exercise both literal and RLE segments.
  const expected = Uint32Array.of(0x7fc12345, 0x7f800000, 0xff800000, ...Array(16).fill(0x80000000));
  const buffer = device.createBuffer({data: expected, usage: Buffer.COPY_SRC | Buffer.COPY_DST});
  try {
    const bytes = await buffer.readAsync();
    const values = new Float32Array(bytes.buffer, bytes.byteOffset, expected.length);
    const record = makeY2Record([makeY2Capture('readback', [], {values})]);
    const stored = toRecordedLensFile(record, {
      scenarioId: 'gpu-core.cards',
      recordedAt: '2026-12-03T00:00:00Z',
      adapterLabel: 'WebGPU test'
    });
    const {record: restored} = fromRecordedLensFile(JSON.parse(JSON.stringify(stored)));
    const readback = restored.captures!.snapshots[0].values as Float32Array;
    expect(readback).toBeInstanceOf(Float32Array);
    expect(new Uint32Array(readback.buffer, readback.byteOffset, readback.length)).toEqual(expected);
  } finally {
    buffer.destroy();
  }
});
