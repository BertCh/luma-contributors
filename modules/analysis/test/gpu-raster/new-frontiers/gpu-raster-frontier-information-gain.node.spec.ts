// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPURasterOccupancyFrontiers} from '../../../src/raster-analysis/connected-components/frontiers/index';
import {
  MAXIMUM_FRONTIER_GAIN_CAPACITY,
  type GPURasterFrontierInformationGainOptions,
  type GPURasterFrontierInformationGainOutput
} from '../../../src/raster-analysis/connected-components/frontiers/occupancy-frontier-information-gain-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {scoreFrontiersOnCPU, type Sensor} from './occupancy-frontier-information-gain-oracle';
import {createFrontierTestOutput, frontierGrid, frontierScene} from './occupancy-frontiers-oracle';

function createFixture(width = 3, height = 2, capacity = 3) {
  const device = createNullWebGPUDevice();
  const cellCount = width * height;
  Object.assign(device.limits, {
    maxBufferSize: Math.max(device.limits.maxBufferSize, cellCount * 4)
  });
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'sint32x2'>(length: number, format: Format) =>
    createTransientView(graph, `frontier-gain-view-${serial++}`, format, length);
  const baseOutput = createFrontierTestOutput(
    length => view(length, 'uint32'),
    cellCount,
    capacity
  );
  const informationGain: GPURasterFrontierInformationGainOptions = {
    rayOffsets: view(4, 'sint32x2'),
    maximumRayOffset: 8,
    sensorRule: 'through-unknown'
  };
  const gainOutput: GPURasterFrontierInformationGainOutput = {
    visibleUnknownCellCount: view(capacity, 'uint32'),
    bestRepresentative: view(1, 'uint32'),
    status: {complete: view(1, 'uint32'), invalidCount: view(1, 'uint32')}
  };
  const props = {
    id: 'frontier-gain-validation',
    grid: frontierGrid(width, height),
    input: {
      id: 'occupancy',
      format: 'uint32' as const,
      storage: {kind: 'buffer' as const, values: view(cellCount, 'uint32')}
    },
    connectivity: 4 as const,
    informationGain,
    output: {...baseOutput, informationGain: gainOutput}
  };
  return {device, graph, props, baseOutput, informationGain, gainOutput, view};
}

it('validates paired scoring ports, packed offset rows, range and rule at construction', () => {
  const {device, props, baseOutput, informationGain, view} = createFixture();
  const reject = (options: GPURasterFrontierInformationGainOptions, message: RegExp) => {
    expect(() => new GPURasterOccupancyFrontiers({...props, informationGain: options})).toThrow(
      message
    );
  };
  try {
    for (const missing of [{output: baseOutput}, {informationGain: undefined}]) {
      expect(() => new GPURasterOccupancyFrontiers({...props, ...missing})).toThrow(
        /^frontier-gain-validation informationGain and output.informationGain must both be supplied/
      );
    }
    reject(
      true as unknown as GPURasterFrontierInformationGainOptions,
      /^frontier-gain-validation informationGain must be an object with rayOffsets/
    );
    reject(
      {...informationGain, rayOffsets: undefined!},
      /^frontier-gain-validation informationGain.rayOffsets must be one packed view/
    );
    reject(
      {
        ...informationGain,
        rayOffsets: view(4, 'uint32') as unknown as typeof informationGain.rayOffsets
      },
      /^frontier-gain-validation informationGain.rayOffsets must be packed, uint32-aligned sint32x2/
    );
    for (const length of [0, 257]) {
      reject(
        {...informationGain, rayOffsets: view(length, 'sint32x2')},
        /^frontier-gain-validation informationGain.rayOffsets.length must be an integer in \[1, 256\]/
      );
    }
    for (const maximumRayOffset of [0, 1.5, 65]) {
      reject(
        {...informationGain, maximumRayOffset},
        /^frontier-gain-validation informationGain.maximumRayOffset must be an integer in \[1, 64\]/
      );
    }
    reject(
      {...informationGain, sensorRule: 'nearest' as typeof informationGain.sensorRule},
      /^frontier-gain-validation informationGain.sensorRule must be 'through-unknown' or 'first-unknown'/
    );
  } finally {
    device.destroy();
  }
});

it('rejects a scored table that cannot fit one uint32-indexed ray workgroup per row', () => {
  // Null-device buffers here are handles only. No backing allocations or dispatches are requested.
  const capacity = MAXIMUM_FRONTIER_GAIN_CAPACITY + 1;
  const {device, props} = createFixture(capacity, 1, capacity);
  try {
    expect(() => new GPURasterOccupancyFrontiers(props)).toThrow(
      /^frontier-gain-validation output.frontiers capacity with informationGain .*67108863/
    );
  } finally {
    device.destroy();
  }
});

it('validates score and status destinations, including aligned binding conflicts', () => {
  const {device, graph, props, gainOutput, view} = createFixture();
  const reject = (informationGain: GPURasterFrontierInformationGainOutput, message: RegExp) => {
    expect(
      () => new GPURasterOccupancyFrontiers({...props, output: {...props.output, informationGain}})
    ).toThrow(message);
  };
  const {status} = gainOutput;
  try {
    reject(
      1 as unknown as GPURasterFrontierInformationGainOutput,
      /^frontier-gain-validation output\.informationGain must be an object with score destinations/
    );
    for (const invalidStatus of [undefined, 'status']) {
      reject(
        {...gainOutput, status: invalidStatus as unknown as typeof status},
        /^frontier-gain-validation output\.informationGain\.status must be an object containing one-row uint32 views/
      );
    }
    reject(
      {...gainOutput, visibleUnknownCellCount: view(2, 'uint32')},
      /^frontier-gain-validation output.informationGain.visibleUnknownCellCount must have 3 rows/
    );
    reject(
      {...gainOutput, bestRepresentative: view(2, 'uint32')},
      /^frontier-gain-validation output.informationGain.bestRepresentative must have 1 rows/
    );
    reject(
      {...gainOutput, status: {...status, complete: view(2, 'uint32')}},
      /^frontier-gain-validation output.informationGain.status.complete must have 1 rows/
    );
    reject(
      {...gainOutput, status: {...status, invalidCount: view(2, 'uint32')}},
      /^frontier-gain-validation output.informationGain.status.invalidCount must have 1 rows/
    );
    const unsupported = {...status, approximation: view(1, 'uint32')};
    reject(
      {...gainOutput, status: unsupported},
      /^frontier-gain-validation output.informationGain.status.approximation has no writer/
    );
    const backing = view(2, 'uint32');
    reject(
      {
        ...gainOutput,
        status: {
          complete: graph.createDataView(backing.buffer, {format: 'uint32', length: 1}),
          invalidCount: graph.createDataView(backing.buffer, {
            format: 'uint32',
            length: 1,
            byteOffset: 4
          })
        }
      },
      /^frontier-gain-validation output.informationGain.status.complete.*output.informationGain.status.invalidCount.*aligned binding byte ranges must not overlap/
    );
    reject(
      {...gainOutput, status: {...status, complete: props.output.frontiers.status.complete}},
      /^frontier-gain-validation output.informationGain.status.complete must not share a buffer with read-only output.frontiers.status.complete/
    );
    reject(
      {...gainOutput, visibleUnknownCellCount: props.output.frontiers.ids},
      /^frontier-gain-validation output.informationGain.visibleUnknownCellCount must not share a buffer with read-only output.frontiers.ids/
    );
    reject(
      {
        ...gainOutput,
        bestRepresentative: graph.createDataView(props.input.storage.values.buffer, {
          format: 'uint32',
          length: 1
        })
      },
      /^frontier-gain-validation outputs must not share buffers with inputs: output.informationGain.bestRepresentative conflicts with input.storage.values/
    );
    reject(
      {...gainOutput, bestRepresentative: status.complete},
      /^frontier-gain-validation output.informationGain.bestRepresentative.*output.informationGain.status.complete.*logical byte ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

it('captures sensor and output shape, preflights storage, and schedules bounded ray workgroups', () => {
  const {device, graph, props, informationGain, gainOutput, view} = createFixture();
  const {maxComputeWorkgroupStorageSize} = device.limits;
  try {
    const {bestRepresentative} = gainOutput;
    const contributor = new GPURasterOccupancyFrontiers(props);
    informationGain.rayOffsets = view(7, 'sint32x2');
    informationGain.maximumRayOffset = 1;
    informationGain.sensorRule = 'first-unknown';
    gainOutput.status.complete = view(2, 'uint32');
    gainOutput.bestRepresentative = view(1, 'uint32');
    Object.assign(device.limits, {maxComputeWorkgroupStorageSize: 1024});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^frontier-gain-validation informationGain workgroup storage bytes must be at most 1024/
    );
    Object.assign(device.limits, {maxComputeWorkgroupStorageSize});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    const trace = sources.get('frontier-gain-validation-information-gain-rays');
    expect(trace).toContain('const RAY_COUNT = 4u;');
    expect(trace).toContain('const MAXIMUM_RAY_OFFSET = 8i;');
    expect(trace).toContain('let word = rayOffsetsOffset + rayIndex * 2u');
    expect(trace).toContain('array<atomic<u32>, 10>');
    expect(trace).toContain('atomicOr(&seenUnknown[bitIndex / 32u], bit)');
    expect(trace).toContain('workgroupBarrier()');
    expect(sources.get('frontier-gain-validation-classify')).toContain('cellUnknown');
    const finalResources = nodes[nodes.length - 1].resources;
    expect(
      finalResources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === bestRepresentative &&
          resource.usage === 'storage-write'
      )
    ).toBe(true);
  } finally {
    device.destroy();
  }
});

it('enumerates occlusion, overlap, corners, signed directions, empty and provisional scores', () => {
  const sensor: Sensor = {
    maximumRayOffset: 8,
    sensorRule: 'through-unknown',
    rayOffsets: [
      [8, 0],
      [2, 0],
      [-8, 0],
      [0, 1]
    ]
  };
  const line = frontierScene(['.??#?.??']);
  expect(scoreFrontiersOnCPU(line, [0, 5], sensor)).toEqual({
    scores: [2, 3],
    bestRepresentative: 5,
    status: {complete: 1, invalidCount: 0}
  });
  expect(
    scoreFrontiersOnCPU(line, [0, 5], {...sensor, sensorRule: 'first-unknown'}).scores
  ).toEqual([1, 2]);
  expect(
    scoreFrontiersOnCPU(frontierScene(['.??', '???', '???']), [0], {
      ...sensor,
      rayOffsets: [[2, 2]]
    }).scores
  ).toEqual([2]);
  expect(
    scoreFrontiersOnCPU(frontierScene(['.?#', '#??']), [0], {...sensor, rayOffsets: [[2, 1]]})
      .scores
  ).toEqual([3]);
  expect(scoreFrontiersOnCPU(frontierScene(['.?#?.']), [4, 0], sensor).bestRepresentative).toBe(0);
  expect(scoreFrontiersOnCPU(line, [0], sensor, false)).toEqual({
    scores: [2],
    bestRepresentative: 0,
    status: {complete: 0, invalidCount: 0}
  });
  expect(scoreFrontiersOnCPU(line, [], {...sensor, rayOffsets: [[-2147483648, 0]]})).toEqual({
    scores: [],
    bestRepresentative: 0xffffffff,
    status: {complete: 0, invalidCount: 1}
  });
});

it('walks through observed free cells and excludes out-of-range rays from the score', () => {
  const sensor: Sensor = {
    maximumRayOffset: 2,
    sensorRule: 'through-unknown',
    rayOffsets: [[2, 0]]
  };
  expect(scoreFrontiersOnCPU(frontierScene(['..?', '?##']), [0], sensor)).toEqual({
    scores: [1],
    bestRepresentative: 0,
    status: {complete: 1, invalidCount: 0}
  });
  expect(
    scoreFrontiersOnCPU(frontierScene(['.??']), [0], {...sensor, maximumRayOffset: 1})
  ).toEqual({
    scores: [0],
    bestRepresentative: 0,
    status: {complete: 0, invalidCount: 1}
  });
});
