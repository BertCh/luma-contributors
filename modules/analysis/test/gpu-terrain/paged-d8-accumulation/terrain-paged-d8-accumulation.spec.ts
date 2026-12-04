// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import {expect, it, vi} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_TERRAIN_FLOW_CELL_CLASS,
  GPU_TERRAIN_FLOW_PARAMETER_LENGTH,
  GPUTerrainFlow,
  getGPUTerrainFlowParameterValues
} from '../../../src/gpu-terrain/hydrology/gpu-terrain-flow';
import {canUseTerrainFlowTourAccumulation} from '../../../src/gpu-terrain/hydrology/terrain-flow-passes';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  makeD8PitFixture,
  makeD8ReentryFixture,
  runTerrainD8FixturePaged,
  traceTerrainD8Sources
} from './terrain-paged-d8-accumulation-fixture';

async function readResidentD8Tour(
  device: Device,
  grid: GPURasterMetadata,
  elevation: Float32Array
) {
  const resources: {destroy(): void}[] = [];
  function own<Resource extends {destroy(): void}>(resource: Resource): Resource {
    resources.push(resource);
    return resource;
  }
  const cellCount = elevation.length;
  try {
    const elevationBuffer = own(createInputBuffer(device, elevation));
    const outputs = {
      directions: own(createOutputBuffer(device, cellCount)),
      classes: own(createOutputBuffer(device, cellCount)),
      accumulation: own(createOutputBuffer(device, cellCount)),
      converged: own(createOutputBuffer(device, 1))
    };
    const parameters = own(
      new GPUParameterBuffer(device, {
        id: 'paged-d8-parity-parameters',
        format: 'float32',
        length: GPU_TERRAIN_FLOW_PARAMETER_LENGTH,
        values: getGPUTerrainFlowParameterValues({}, grid)
      })
    );
    const graph = new GPUCommandGraph(device, {id: 'paged-d8-parity'});
    expect(
      canUseTerrainFlowTourAccumulation(graph, {
        width: grid.width,
        height: grid.height,
        area: false
      })
    ).toBe(true);
    graph.add(
      new GPUTerrainFlow({
        grid,
        elevation: makeGPURasterBand(
          importGraphBuffer(graph, 'elevation', elevationBuffer, 'float32', cellCount),
          grid,
          {id: 'elevation'}
        ),
        parameters: parameters.importToGraph(graph),
        flowRouting: 'd8',
        accumulationUnits: 'cells',
        output: {
          flowDirections: importGraphBuffer(
            graph,
            'directions',
            outputs.directions,
            'uint32',
            cellCount
          ),
          cellClasses: importGraphBuffer(graph, 'classes', outputs.classes, 'uint32', cellCount),
          accumulation: importGraphBuffer(
            graph,
            'accumulation',
            outputs.accumulation,
            'float32',
            cellCount
          ),
          status: {
            accumulationConverged: importGraphBuffer(
              graph,
              'converged',
              outputs.converged,
              'uint32',
              1
            )
          }
        }
      })
    );
    const compiled = own(graph.compile());
    submitGraph(device, compiled);
    return {
      converged: await readUint32(outputs.converged),
      directions: Uint32Array.from(await readUint32(outputs.directions)),
      classes: await readUint32(outputs.classes),
      words: Uint32Array.from(await readUint32(outputs.accumulation))
    };
  } finally {
    for (const resource of resources.reverse()) resource.destroy();
  }
}

it.each([
  {name: 'tile re-entry and seam merging', fixture: makeD8ReentryFixture(), tileSizes: [3, 4]},
  {name: 'an interior pit', fixture: makeD8PitFixture(), tileSizes: [1, 2]}
])('matches resident Euler-tour words and classifications for $name', async ({
  fixture,
  tileSizes
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid, elevation, flowDirections, outlets, pits} = fixture;
  const resident = await readResidentD8Tour(device, grid, elevation);
  const expected = traceTerrainD8Sources(grid, flowDirections);
  expect(resident.converged).toEqual([1]);
  expect(resident.directions).toEqual(flowDirections);
  expect(resident.words).toEqual(expected.accumulationWords);
  const residentTerminals = Array.from(resident.directions.keys()).filter(
    cell => resident.directions[cell] === 0
  );
  const residentOutlets = Array.from(resident.classes.keys()).filter(
    cell => resident.classes[cell] === GPU_TERRAIN_FLOW_CELL_CLASS.outlet
  );
  const residentPits = Array.from(resident.classes.keys()).filter(
    cell => resident.classes[cell] === GPU_TERRAIN_FLOW_CELL_CLASS.pit
  );
  expect(residentTerminals).toEqual(expected.terminals);
  expect(residentOutlets).toEqual(outlets);
  expect(residentPits).toEqual(pits);
  const residentAccumulation = new Float32Array(resident.words.buffer);
  const invalidCount = expected.validity.filter(validity => validity === 0).length;
  for (const tileSize of tileSizes) {
    const paged = await runTerrainD8FixturePaged(grid, resident.directions, tileSize);
    expect(paged.status).toEqual({complete: 1, invalidCount});
    expect(paged.cellCount).toEqual(expected.cellCount);
    expect(paged.validity).toEqual(expected.validity);
    expect(paged.accumulationWords).toEqual(resident.words);
    expect(outlets.map(cell => paged.cellCount[cell])).toEqual(
      outlets.map(cell => residentAccumulation[cell])
    );
  }
});

it('destroys previously allocated buffers when the parity test parameter allocation fails', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid, elevation} = makeD8ReentryFixture();
  const allocate = device.createBuffer.bind(device);
  const buffers: Buffer[] = [];
  const failure = new Error('injected parity parameter allocation failure');
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
    if ('id' in properties && properties.id === 'paged-d8-parity-parameters') throw failure;
    const buffer = allocate(properties);
    buffers.push(buffer);
    return buffer;
  });
  try {
    await expect(readResidentD8Tour(device, grid, elevation)).rejects.toBe(failure);
    expect(buffers.map(buffer => buffer.destroyed)).toEqual([true, true, true, true, true]);
  } finally {
    allocation.mockRestore();
    for (const buffer of buffers) {
      if (!buffer.destroyed) buffer.destroy();
    }
  }
});
