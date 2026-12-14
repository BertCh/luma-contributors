// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {CompiledGPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {createNetworkReachabilitySession} from '../src/network/gpu';
import {createSplatRasterSession} from '../src/splat';

it.each([
  {
    name: 'network reachability',
    bufferId: 'network-reachability-origin',
    create: (device: Device) =>
      createNetworkReachabilitySession(device, {
        network: {
          offsets: Uint32Array.of(0, 1, 1),
          neighbors: Uint32Array.of(1),
          weights: Float32Array.of(1)
        }
      })
  },
  {
    name: 'splat raster',
    bufferId: 'splat-raster-camera',
    create: (device: Device) =>
      createSplatRasterSession(device, {
        width: 1,
        height: 1,
        rowCount: 1,
        cameraKind: 'slice'
      })
  }
])('preserves graph and buffer teardown errors from $name', async ({bufferId, create}) => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Session cleanup tests require WebGPU');
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const session = await create(device);
    try {
      const buffer = allocate.mock.results.find(({value}) => value?.id === bufferId)?.value;
      if (!buffer) throw new Error(`Expected a buffer named ${bufferId}`);
      const graphFailure = new Error('Graph cleanup failed');
      const bufferFailure = new Error('Buffer cleanup failed');
      const disposeGraph = CompiledGPUCommandGraph.prototype.destroy;
      const disposeBuffer = buffer.destroy.bind(buffer);
      const graphDestroy = vi
        .spyOn(CompiledGPUCommandGraph.prototype, 'destroy')
        .mockImplementationOnce(function (this: CompiledGPUCommandGraph) {
          disposeGraph.call(this);
          throw graphFailure;
        });
      try {
        vi.spyOn(buffer, 'destroy').mockImplementationOnce(() => {
          disposeBuffer();
          throw bufferFailure;
        });
        expect(session.destroy).toThrow(
          expect.objectContaining({
            errors: [graphFailure, expect.objectContaining({errors: [bufferFailure]})]
          })
        );
        expect(buffer.destroyed).toBe(true);
        expect(session.destroy).not.toThrow();
      } finally {
        graphDestroy.mockRestore();
      }
    } finally {
      session.destroy();
    }
  } finally {
    allocate.mockRestore();
  }
}, 60000);
