// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {createClosestApproachHarness} from './closest-approach-harness';
import type {ClosestApproachTrack} from './closest-approach-oracle';

it.each([
  'allocation',
  'output write',
  'input write',
  'graph add',
  'compile'
] as const)('releases every created buffer when harness setup fails at %s', stage => {
  const device = createNullWebGPUDevice();
  const failure = new Error(`injected ${stage} failure`);
  const created: Buffer[] = [];
  const destroyed: Buffer[] = [];
  const createBuffer = device.createBuffer.bind(device);
  vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    if (stage === 'allocation' && created.length === 2) {
      throw failure;
    }
    const buffer = createBuffer(props);
    created.push(buffer);
    const destroy = buffer.destroy.bind(buffer);
    vi.spyOn(buffer, 'destroy').mockImplementation(() => {
      destroyed.push(buffer);
      destroy();
    });
    const isOutput = Boolean(buffer.usage & Buffer.COPY_SRC);
    if ((stage === 'output write' && isOutput) || (stage === 'input write' && !isOutput)) {
      vi.spyOn(buffer, 'write').mockImplementation(() => {
        throw failure;
      });
    }
    return buffer;
  });
  if (stage === 'graph add') {
    vi.spyOn(GPUCommandGraph.prototype, 'add').mockImplementationOnce(() => {
      throw failure;
    });
  }
  if (stage === 'compile') {
    vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementationOnce(() => {
      throw failure;
    });
  }
  const track: ClosestApproachTrack = {
    positions: [
      [0, 0],
      [0, 0]
    ],
    times: [0, 1]
  };
  try {
    expect(() =>
      createClosestApproachHarness(device, [track, track], {
        distance: 1,
        cellSize: 1,
        timeCellSize: 1,
        entryCapacity: 16,
        hitCapacity: 16,
        pairCapacity: 1
      })
    ).toThrow(failure.message);
    expect(created.length).toBeGreaterThan(0);
    expect(destroyed).toHaveLength(created.length);
    expect(new Set(destroyed)).toEqual(new Set(created));
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});
