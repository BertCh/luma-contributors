// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  addGraphCopy,
  submitGraph
} from '../../../../examples/deck/spatial-analysis-shared/graph-buffers';
import {
  addRackPickPasses,
  createRackPickBuffers,
  PICK_TARGET_SIZE
} from '../../../../examples/deck/spatial-analysis-shared/rack-pick';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-shared/resources';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';

it('publishes exactly the shorter packed byte prefix from GPU buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new SpatialAnalysisResources(device, 'copy-test');
  try {
    const graph = new GPUCommandGraph<void>(device);
    const payload = Uint32Array.of(0x7fc00123, 0x80000000, 0x7f800000, 0x3f800000);
    const sourceBuffer = resources.createBuffer('source', Uint32Array.of(3, ...payload));
    const sinkBuffer = resources.createBuffer('sink', new Uint32Array(9).fill(7));
    const source = graph.createDataView(graph.importBuffer(sourceBuffer, sourceBuffer), {
      format: 'float32x4',
      length: 1,
      byteOffset: 4
    });
    const sink = graph.createDataView(graph.importBuffer(sinkBuffer, sinkBuffer), {
      format: 'float32x4',
      length: 2,
      byteOffset: 4
    });
    addGraphCopy(graph, source, sink, {id: 'publish'});

    const compiled = resources.track(graph.compile());
    expect(compiled.stats.nodeOrder).toEqual(['publish']);
    submitGraph(device, compiled);
    const bytes = await sinkBuffer.readAsync();
    expect(new Uint32Array(bytes.buffer, bytes.byteOffset, 9)).toEqual(
      Uint32Array.of(7, ...payload, 7, 7, 7, 7)
    );
  } finally {
    resources.destroy();
  }
});

it.each([
  {layout: 'aligned', trailingBytes: 0, data: [-0.25, 0, 0.25, 0], pointIndex: 1},
  {layout: 'padded', trailingBytes: 1, data: [0.25, 0], pointIndex: 0}
])('returns the picking words for a single pixel with $layout positions', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new SpatialAnalysisResources(device, 'pick-test');
  try {
    const graph = new GPUCommandGraph<void>(device);
    const data = Float32Array.from(fixture.data);
    const count = data.length / 2;
    const positions = resources.track(
      device.createBuffer({
        id: 'positions',
        usage: Buffer.STORAGE,
        data,
        byteLength: data.byteLength + fixture.trailingBytes
      })
    );
    const buffers = createRackPickBuffers(resources, count);
    const matrix = new Float32Array(20);
    for (const index of [0, 5, 10, 15]) matrix[index] = 1;
    buffers.matrix.write(matrix);
    buffers.region.write(Uint32Array.of((PICK_TARGET_SIZE * 5) / 8, PICK_TARGET_SIZE / 2, 1, 1));
    addRackPickPasses(graph, device, {id: 'pick', positions, count, buffers});

    const compiled = resources.track(graph.compile());
    expect(compiled.stats.nodeOrder).toEqual([
      'pick-render',
      'pick-target-region-clear',
      'pick-target-region'
    ]);
    submitGraph(device, compiled);
    const bytes = await buffers.result.readAsync(0, 16);
    // One pixel gives one pair, so the atomic append order cannot vary.
    expect(new Uint32Array(bytes.buffer, bytes.byteOffset, 4)).toEqual(
      Uint32Array.of(1, 0, fixture.pointIndex, 0)
    );
  } finally {
    resources.destroy();
  }
});
