// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  getGPUVectorFormatInfo,
  type GPUGraphDataView,
  type GPUVectorFormat
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {getCoreDefaultBuffer} from '../../../src/analysis-core/graph-support/buffer-identity';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUVolumeVoxelization,
  GPUVolumeOccupancyFusion,
  getGPUVolumeOccupancyFusionParameterValues,
  type GPUOccupiedVolumeRegionsOutput
} from '../../../src/raster-analysis/voxelization/index';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

function read(view: GPUGraphDataView) {
  return readUint32(getCoreDefaultBuffer(view.buffer.defaultBuffer!));
}

function createFixture(device: Device, capacity: number) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function view<Format extends GPUVectorFormat>(
    id: string,
    format: Format,
    length: number,
    data?: Float32Array | Uint32Array | Int32Array
  ) {
    const buffer = createOutputBuffer(
      device,
      (length * getGPUVectorFormatInfo(format).byteLength) / 4
    );
    buffers.push(buffer);
    if (data) buffer.write(data);
    return importGraphBuffer(graph, id, buffer, format, length);
  }
  const words = (id: string, length = 1) => view(id, 'uint32', length);
  const regions: GPUOccupiedVolumeRegionsOutput = {
    labels: words('labels', 8),
    validity: words('validity', 8),
    voxelCounts: words('counts', capacity),
    minimumCoordinates: view('minimum', 'uint32x3', capacity),
    maximumCoordinates: view('maximum', 'uint32x3', capacity),
    status: {converged: words('converged'), overflow: words('overflow')}
  };
  const grid = {
    dimensions: [2, 2, 2] as const,
    parameters: view('placement', 'float32', 4, new Float32Array([0, 0, 0, 1]))
  };
  const status = {
    invalidCount: words('invalid'),
    complete: words('complete')
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  return {
    graph,
    regions,
    grid,
    status,
    view,
    words,
    run() {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it.each([
  1, 6
])('measures sparse roots after point voxelization with a %i round budget', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 2);
  const {graph, grid, regions, status, view, words} = fixture;
  try {
    const positions = view(
      'positions',
      'float32x3',
      4,
      new Float32Array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5])
    );
    graph.add(
      new GPUVolumeVoxelization({
        grid,
        input: {kind: 'points', positions},
        output: {
          occupancy: words('occupancy'),
          density: words('density', 8),
          status: {
            ...status,
            candidateOverflow: words('candidate-overflow')
          },
          regions: {...regions, maximumIterations}
        }
      })
    );
    fixture.run();
    const converged = maximumIterations > 1;
    expect(await read(status.complete)).toEqual([1]);
    expect(await read(regions.status.converged)).toEqual([Number(converged)]);
    // Two components, but the isolated corner's sparse label is 8 and exceeds capacity 2.
    expect(await read(regions.status.overflow)).toEqual([Number(converged)]);
    expect(await read(regions.labels)).toEqual(
      converged ? [1, 0, 0, 0, 1, 0, 0, 8] : Array(8).fill(0)
    );
    expect(await read(regions.validity)).toEqual(Array(8).fill(Number(converged)));
    expect(await read(regions.voxelCounts)).toEqual([converged ? 2 : 0, 0]);
    expect(await read(regions.maximumCoordinates)).toEqual(
      converged ? [1, 1, 2, 0, 0, 0] : Array(6).fill(0)
    );

    getCoreDefaultBuffer(positions.buffer.defaultBuffer!).write(new Float32Array(12).fill(0.5));
    fixture.run();
    expect(await read(regions.status.converged)).toEqual([1]);
    expect(await read(regions.status.overflow)).toEqual([0]);
    expect(await read(regions.voxelCounts)).toEqual([1, 0]);
    expect(await read(regions.maximumCoordinates)).toEqual([1, 1, 1, 0, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('distinguishes unknown and observed zero odds and preserves source failure on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 8);
  const {graph, grid, regions, status, view, words} = fixture;
  try {
    const parameters = view('settings', 'uint32', 3, getGPUVolumeOccupancyFusionParameterValues());
    const contributor = new GPUVolumeOccupancyFusion({
      grid,
      parameters,
      origins: view('origins', 'float32x3', 0),
      endpoints: view('endpoints', 'float32x3', 0),
      output: {
        logOdds: view('odds', 'sint32', 8, new Int32Array([-1, 0, 0, 0, 0, 0, 2, 0])),
        validity: view('observed', 'uint32', 8, new Uint32Array([1, 1, 0, 0, 0, 0, 1, 0])),
        status: {...status, invalidParameters: words('invalid-parameters')},
        regions: {...regions, connectivity: 26}
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    graph.add(nodes);
    fixture.run();
    expect(await read(status.complete)).toEqual([1]);
    expect(await read(regions.status.converged)).toEqual([1]);
    expect(await read(regions.status.overflow)).toEqual([0]);
    expect(await read(regions.validity)).toEqual([1, 1, 0, 0, 0, 0, 1, 0]);
    expect(await read(regions.labels)).toEqual([0, 2, 0, 0, 0, 0, 2, 0]);
    expect(await read(regions.voxelCounts)).toEqual([0, 2, 0, 0, 0, 0, 0, 0]);
    expect((await read(regions.minimumCoordinates)).slice(3, 6)).toEqual([0, 0, 0]);
    expect((await read(regions.maximumCoordinates)).slice(3, 6)).toEqual([2, 2, 2]);
    getCoreDefaultBuffer(parameters.buffer.defaultBuffer!).write(new Uint32Array(3));
    fixture.run();
    expect(await read(status.complete)).toEqual([0]);
    expect(await read(regions.status.converged)).toEqual([1]);
    expect(await read(regions.labels)).toEqual([0, 2, 0, 0, 0, 0, 2, 0]);
  } finally {
    fixture.destroy();
  }
});
