// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUNetworkKernelDensity} from '../../src/gpu-network/network-point-process/gpu-network-kernel-density';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {createOracleContext} from './adjacency-matrix/network-output-oracle-test-utils';

it('counts out-of-domain KDE exclusion words as invalid queries and accepts the sentinel on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read, write} = context;
  try {
    const excludedEventIds = input('excluded-event-ids', 'uint32', [0xffffffff, 2, 1]);
    const intensity = output('intensity', 'float32', 3);
    const kernelMass = output('mass', 'float32', 2);
    const validity = output('validity', 'uint32', 3);
    const invalidCount = output('invalid-count', 'uint32');
    const complete = output('complete', 'uint32');
    graph.add(
      new GPUNetworkKernelDensity({
        distances: input('distances', 'float32', [0, 0, 0, 0, 0, 0]),
        costsComplete: input('costs-complete', 'uint32', [1]),
        eventCount: 2,
        quadratureLengths: input('lengths', 'float32', [1, 1, 0]),
        bandwidth: 2,
        excludedEventIds,
        output: {intensity, kernelMass, validity, status: {invalidCount, complete}}
      })
    );

    context.run();
    expect(await read(intensity)).toEqual([1, NaN, 0.5]);
    expect(await read(validity)).toEqual([1, 0, 1]);
    expect(await read(invalidCount)).toEqual([1]);
    expect(await read(kernelMass)).toEqual([1, 1]);
    expect(await read(complete)).toEqual([1]);

    write(excludedEventIds, [2, 0xffffffff, 0xfffffffe]);
    context.run();
    expect(await read(intensity)).toEqual([NaN, 1, NaN]);
    expect(await read(validity)).toEqual([0, 1, 0]);
    expect(await read(invalidCount)).toEqual([2]);
    expect(await read(kernelMass)).toEqual([1, 1]);
    expect(await read(complete)).toEqual([1]);
  } finally {
    context.destroy();
  }
});
