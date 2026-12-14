// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {validateSpatialOutputViews} from '../../../src/gpu-spatial-analysis/spatial-clustering/spatial-output-validation';
import {validateRegressionOutputDispatches} from '../../../src/gpu-spatial-analysis/spatial-regression/regression-output-dispatches';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('rejects active native aliases at encoding and accepts a physically separate override', () => {
  const device = createNullWebGPUDevice();
  const descriptor = {byteLength: 512, usage: Buffer.STORAGE | Buffer.COPY_DST};
  const firstBuffer = device.createBuffer(descriptor);
  const secondBuffer = device.createBuffer(descriptor);
  const replacement = device.createBuffer(descriptor);
  const encoder = device.createCommandEncoder();
  try {
    const graph = new GPUCommandGraph(device);
    expect(firstBuffer).not.toBe(secondBuffer);
    const nativeBuffer = {};
    Object.defineProperty(firstBuffer, 'handle', {
      value: nativeBuffer,
      writable: true
    });
    Object.defineProperty(secondBuffer, 'handle', {
      value: nativeBuffer,
      writable: true
    });

    const firstHandle = graph.importBuffer({id: 'first', ...descriptor}, firstBuffer);
    const secondHandle = graph.importBuffer({id: 'second', ...descriptor}, secondBuffer);
    const first = graph.createDataView(firstHandle, {
      format: 'uint32',
      length: 1
    });
    expect(firstHandle).not.toBe(secondHandle);
    const overlapping = graph.createDataView(secondHandle, {
      format: 'uint32',
      length: 1
    });
    const unaligned = graph.createDataView(secondHandle, {
      format: 'uint32',
      byteOffset: 4,
      length: 0
    });
    const aligned = graph.createDataView(secondHandle, {
      format: 'uint32',
      byteOffset: 256,
      length: 1
    });

    expect.soft(() => validateSpatialOutputViews('test', {first, overlapping}, [])).not.toThrow();
    expect
      .soft(() => validateRegressionOutputDispatches('test', {first, overlapping}, []))
      .not.toThrow();
    // One dispatch compares native allocations, including a dormant view encoding never binds.
    const alignedOverlap = /aligned binding byte ranges must not overlap/;
    expect
      .soft(() => validateSpatialOutputViews('test', {}, [[first, unaligned]]))
      .toThrow(alignedOverlap);
    expect
      .soft(() =>
        validateRegressionOutputDispatches('test', {first, unaligned}, [['first', 'unaligned']])
      )
      .toThrow(alignedOverlap);
    expect
      .soft(() => validateSpatialOutputViews('test', {}, [{read: [first], write: [aligned]}]))
      .not.toThrow();
    expect
      .soft(() =>
        validateRegressionOutputDispatches('test', {first, aligned}, [
          {read: ['first'], write: ['aligned']}
        ])
      )
      .not.toThrow();

    // The copy callbacks observe the resolved destinations without needing a compute pipeline.
    const destinations: Buffer[] = [];
    for (const output of [first, overlapping]) {
      graph.addCopyPass({
        id: `write-${output.buffer.id}`,
        resources: [{buffer: output, usage: 'copy-destination'}],
        compile: () => ({
          encode: context => {
            destinations.push(context.getBuffer(output));
          }
        })
      });
    }
    const compiled = graph.compile();
    try {
      expect(() => compiled.encode(encoder, {parameters: undefined})).toThrow(
        'GPUCommandGraph imported buffers "first" and "second" resolve to the same physical buffer'
      );
      expect(destinations).toEqual([]);
      compiled.encode(encoder, {parameters: undefined, buffers: {second: replacement}});
      expect(destinations).toEqual([firstBuffer, replacement]);
    } finally {
      compiled.destroy();
    }
  } finally {
    encoder.destroy();
    replacement.destroy();
    secondBuffer.destroy();
    firstBuffer.destroy();
    device.destroy();
  }
});
