// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {expect, test, vi} from 'vitest';
import {readNativeJenksThresholds} from '../../../examples/deck/kepler-compute/src/native-jenks-reader';
import {computeJenksBreaksInWorker} from '../../../examples/deck/kepler-compute/src/native-jenks-worker-client';
import {createNativeStylePlan} from '../../../examples/deck/kepler-compute/src/native-style-plan';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import {enumerateJenksThresholds, JENKS_PRECISION_OFFSET} from './jenks-worker-oracle';

function createVector<Format extends 'float32' | 'uint32'>(
  device: Device,
  format: Format,
  chunks: number[][]
): GPUVector<Format> {
  const ArrayType = format === 'float32' ? Float32Array : Uint32Array;
  return new GPUVector({
    type: 'data',
    name: format,
    format,
    ownsData: true,
    data: chunks.map(
      values =>
        new GPUData({
          buffer: device.createBuffer({
            ...(values.length ? {data: ArrayType.from(values)} : {byteLength: 4}),
            usage: Buffer.STORAGE | Buffer.COPY_SRC
          }),
          format,
          length: values.length,
          ownsBuffer: true
        })
    )
  });
}

test('passes selected finite rows through the tiled module worker into a Kepler threshold plan', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = {datasetId: 'worker-fixture', revision: 8};
  const selected = Float32Array.of(2, 0, 2, 1);
  const values = createVector(device, 'float32', [
    [2, 0, NaN, Infinity, -50_000],
    [],
    [2, 1, 50_000]
  ]);
  const validity = createVector(device, 'uint32', [
    [1, 1, 1],
    [1, 0, 1, 1, 1]
  ]);
  const mask = createVector(device, 'uint32', [
    [1, 1],
    [1, 1, 1, 1],
    [1, 0]
  ]);
  const release = vi.fn();
  try {
    expect(enumerateJenksThresholds(selected, 2)).toEqual([2]);
    const controls = await readNativeJenksThresholds({
      source,
      values,
      validity,
      mask,
      column: 'values',
      selectionRevision: 13,
      classCount: 2,
      reserveMemory: byteLength => ({
        byteLength,
        memoryKind: 'cpu',
        isActive: true,
        resize() {},
        release
      }),
      computeBreaks: (packed, classCount) => {
        expect(packed).toEqual(selected);
        const request = computeJenksBreaksInWorker(
          {method: 'tiled-exact', values: packed, classCount},
          undefined,
          {transferValues: true}
        );
        expect(packed.byteLength).toBe(0);
        return request;
      }
    });
    expect(release).toHaveBeenCalledOnce();
    expect(controls).toEqual({
      source,
      column: 'values',
      classCount: 2,
      selectionRevision: 13,
      values: enumerateJenksThresholds(selected, 2)
    });
    const result = createNativeStylePlan(
      {
        id: 'selected',
        type: 'point',
        config: {
          dataId: source.datasetId,
          color: [0, 0, 0],
          colorField: {name: 'values'},
          colorScale: 'jenks',
          visConfig: {colorRange: {colors: ['#000000', '#ffffff']}}
        }
      },
      {
        source,
        columns: {values: {format: 'float32'}},
        domains: {fillColor: {kind: 'selection', revision: 13}},
        jenksThresholds: {fillColor: controls},
        zoom: 0
      }
    );
    expect(result.supported).toBe(true);
    if (!result.supported) throw new Error(result.reasons.join(' '));
    expect(result.plan.channels.fillColor).toMatchObject({
      kind: 'resident',
      plan: {scale: 'threshold', domain: {kind: 'fixed', selectionRevision: 13, values: [2]}}
    });
  } finally {
    values.destroy();
    validity.destroy();
    mask.destroy();
  }
}, 120_000);

test('returns both interior thresholds for three clusters through the real worker', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = Float32Array.of(20, 0, 10, 21, 1, 11);
  // Each adjacent pair contributes 1/2 to the unique optimum.
  const expected = enumerateJenksThresholds(values, 3);
  expect(expected).toEqual([10, 20]);
  await expect(
    computeJenksBreaksInWorker({method: 'tiled-exact', values, classCount: 3})
  ).resolves.toEqual(expected);
}, 120_000);

test('keeps the terminal observation as an interior threshold across a split-tile boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // There are 258 distinct values. The optimal split at rank 257 must come from the second tile.
  const values = Float32Array.from({length: 258}, (_, row) => (row < 257 ? row : 1_000_000));
  const expected = enumerateJenksThresholds(values, 2);
  expect(expected).toEqual([1_000_000]);
  await expect(
    computeJenksBreaksInWorker({method: 'tiled-exact', values, classCount: 2})
  ).resolves.toEqual(expected);
  expect(values).toHaveLength(258);
}, 120_000);

test('distinguishes the tiled objective from a float64 fallback and coalesces equal values', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = Float32Array.of(1, -1, JENKS_PRECISION_OFFSET);
  expect(enumerateJenksThresholds(values, 2)).toEqual([JENKS_PRECISION_OFFSET]);
  // The costs are (1 ± 2^-65)^2 / 2. The low limb preserves the smaller cost of grouping
  // the two negative observations, where the float64 oracle rounds to a tie.
  await expect(
    computeJenksBreaksInWorker({method: 'tiled-exact', values, classCount: 2})
  ).resolves.toEqual([1]);

  // The native worker pads the same fixture to [2, 2, 2]. The tiled fit produces two classes.
  const repeated = Float32Array.of(1, 2, 2);
  await expect(
    computeJenksBreaksInWorker({method: 'tiled-exact', values: repeated, classCount: 4})
  ).resolves.toEqual(enumerateJenksThresholds(repeated, 4));
}, 120_000);
