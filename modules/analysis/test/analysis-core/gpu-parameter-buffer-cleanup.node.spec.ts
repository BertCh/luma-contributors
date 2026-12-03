// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {expect, it, vi} from 'vitest';
import {
  destroyPendingGPUParameterBuffers,
  GPUParameterBuffer
} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {createNullWebGPUDevice} from '../../src/testing/gpu-contributor-test-utils';
import {getGPUResourceCounts} from '../../src/testing/gpu-resource-counts';

it('reports only the buffers still pending on the requested device after a cleanup sweep', () => {
  const device = createNullWebGPUDevice();
  const otherDevice = createNullWebGPUDevice();
  const baseline = getGPUResourceCounts();
  const uploadFailure = new Error('initial parameter write refused');
  const cleanupFailure = new Error('persistent cleanup refusal');
  const createBuffer = device.createBuffer.bind(device);
  const buffers: Buffer[] = [];
  let allowCleanup = false;
  const allocations = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    buffers.push(buffer);
    vi.spyOn(buffer, 'write').mockImplementation(() => {
      throw uploadFailure;
    });
    const destroy = buffer.destroy.bind(buffer);
    const destruction = vi.spyOn(buffer, 'destroy');
    if (buffer.id === 'persistent-refusal') {
      destruction.mockImplementation(() => {
        if (!allowCleanup) throw cleanupFailure;
        destroy();
      });
    } else {
      destruction.mockImplementationOnce(() => {
        throw new Error('one-time cleanup refusal');
      });
    }
    return buffer;
  });

  try {
    for (const id of ['persistent-refusal', 'one-time-refusal']) {
      expect(
        () =>
          new GPUParameterBuffer(device, {
            id,
            format: 'uint32',
            length: 1,
            values: Uint32Array.of(7)
          })
      ).toThrow(uploadFailure);
    }
    // The second construction already retried the first buffer; both are still live.
    const [persistent, recoverable] = buffers;
    expect(persistent.destroy).toHaveBeenCalledTimes(2);
    expect(recoverable.destroy).toHaveBeenCalledTimes(1);
    expect(getGPUResourceCounts()).toEqual({...baseline, buffers: baseline.buffers + 2});
    expect(destroyPendingGPUParameterBuffers(otherDevice)).toEqual([]);
    expect(persistent.destroy).toHaveBeenCalledTimes(2);

    expect(destroyPendingGPUParameterBuffers(device)).toEqual([cleanupFailure]);
    expect(persistent.destroyed).toBe(false);
    expect(recoverable.destroyed).toBe(true);
    expect(getGPUResourceCounts()).toEqual({...baseline, buffers: baseline.buffers + 1});

    allowCleanup = true;
    expect(destroyPendingGPUParameterBuffers(device)).toEqual([]);
    expect(destroyPendingGPUParameterBuffers(device)).toEqual([]);
    expect(persistent.destroy).toHaveBeenCalledTimes(4);
    expect(recoverable.destroy).toHaveBeenCalledTimes(2);
    expect(getGPUResourceCounts()).toEqual(baseline);
  } finally {
    allowCleanup = true;
    destroyPendingGPUParameterBuffers(device);
    for (const buffer of buffers) if (!buffer.destroyed) buffer.destroy();
    allocations.mockRestore();
    otherDevice.destroy();
    device.destroy();
  }
});
