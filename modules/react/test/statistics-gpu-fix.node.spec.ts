// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {expect, it, vi} from 'vitest';
import {PipelineRuntime} from '../src/core/pipeline';
import {columnPipeline} from '../src/statistics/columns';
import {classifyHotSpot, classifySignificance, isSignificant} from '../src/statistics/colors';
import {type PolygonDataset, validatePolygonDataset} from '../src/statistics/types';

it('refreshes a pinned upload on the first manual run after replacing its producer', async () => {
  const device = {
    isLost: false,
    createBuffer({byteLength, usage}: Pick<Buffer, 'byteLength' | 'usage'>): Buffer {
      const storage = new Float32Array(byteLength / Float32Array.BYTES_PER_ELEMENT);
      const buffer = {
        device,
        byteLength,
        usage,
        destroyed: false,
        write(values: Float32Array) {
          storage.set(values);
        },
        readAsync: async () => new Uint8Array(storage.buffer.slice(0)),
        destroy() {
          buffer.destroyed = true;
        }
      };
      return buffer as unknown as Buffer;
    }
  } as unknown as Device;
  const runtime = new PipelineRuntime(device);
  const values = Float32Array.of(1);
  const retired = vi.fn();
  const pipeline = {
    ...columnPipeline,
    async create(device: Device, count: number) {
      const session = await columnPipeline.create(device, count);
      return {
        run: session.run,
        destroy() {
          session.destroy();
          retired();
        }
      };
    }
  };
  const first = runtime.observe(pipeline, 1, values, 'manual');
  const unsubscribeFirst = first.subscribe(vi.fn());
  let unsubscribeReplacement: (() => void) | undefined;
  let release: (() => void) | undefined;
  try {
    first.run();
    await vi.waitFor(() => expect(first.getSnapshot().status).toBe('ready'));
    const initial = first.getSnapshot().result;
    if (!initial) throw new Error('Expected the initial resident column');
    release = initial.retain();
    unsubscribeFirst();
    await vi.waitFor(() => expect(retired).toHaveBeenCalledOnce());

    values[0] = 9;
    const replacement = runtime.observe(pipeline, 1, values, 'manual');
    unsubscribeReplacement = replacement.subscribe(vi.fn());
    replacement.run();
    await vi.waitFor(() => expect(replacement.getSnapshot().status).toBe('ready'));
    const buffer = replacement.getSnapshot().result?.buffer;
    expect(buffer).toBe(initial.buffer);
    const bytes = await initial.buffer.readAsync();
    expect(new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0]).toBe(9);
  } finally {
    unsubscribeFirst();
    unsubscribeReplacement?.();
    release?.();
  }
});

it.each([0.01, 0.05, 0.1])('classifies the float32 boundary at alpha %s', alpha => {
  const probability = Math.fround(alpha);
  expect(classifySignificance(probability, alpha)).toBe('Significant');
  expect(isSignificant(probability, alpha)).toBe(true);
  expect(classifySignificance(Math.fround(alpha + 1e-7), alpha)).toBe('Not significant');
  expect(classifySignificance(Number.NaN, alpha)).toBe('Untested');
  expect(isSignificant(Number.NaN, alpha)).toBe(false);
});

it('keeps a zero Gi* score neutral even with a significant p-value', () => {
  const probability = Math.fround(0.05);
  expect(classifyHotSpot(0, probability, 0.05)).toBe('Not significant');
  expect(classifyHotSpot(-0, probability, 0.05)).toBe('Not significant');
  expect(classifyHotSpot(1, probability, 0.05)).toBe('Hot spot');
  expect(classifyHotSpot(-1, probability, 0.05)).toBe('Cold spot');
  expect(classifyHotSpot(-1, Number.NaN, 0.05)).toBe('Untested');
});

const dataset: PolygonDataset = {
  count: 3,
  vertices: new Float32Array(16),
  featureOffsets: Uint32Array.of(0, 1, 1, 2),
  polygonOffsets: Uint32Array.of(0, 2, 3),
  ringOffsets: Uint32Array.of(0, 4, 4, 8),
  columns: {}
};

it.each([
  ['featureOffsets', [0, 0xffffffff, 1, 2]],
  ['featureOffsets', [0, 2, 1, 2]],
  ['polygonOffsets', [0, 4, 3]],
  ['ringOffsets', [0, 7, 4, 8]]
] as const)('rejects invalid internal %s with valid endpoint sentinels', (field, offsets) => {
  expect(() => validatePolygonDataset({...dataset, [field]: Uint32Array.from(offsets)})).toThrow(
    field
  );
});

it('accepts empty ranges and validates immutable geometry once per identity', () => {
  let validations = 0;
  const polygons = {
    ...dataset,
    get featureOffsets() {
      validations++;
      return dataset.featureOffsets;
    }
  };
  validatePolygonDataset(polygons);
  validatePolygonDataset(polygons);
  expect(validations).toBe(1);
});
