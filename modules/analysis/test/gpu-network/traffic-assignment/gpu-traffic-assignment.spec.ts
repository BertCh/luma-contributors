// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  CPUTrafficAssignmentOperation,
  type CPUTrafficAssignmentInput,
  type CPUTrafficAssignmentResult
} from '../../../src/gpu-network/traffic-assignment/cpu-traffic-assignment-operation';
import {GPUTrafficAssignment} from '../../../src/gpu-network/traffic-assignment/gpu-traffic-assignment';
import {
  GPUTrafficAssignmentOperation,
  type TrafficAssignmentOperationProps
} from '../../../src/gpu-network/traffic-assignment/gpu-traffic-assignment-operation';
import type {GPUTrafficAssignmentProps} from '../../../src/gpu-network/traffic-assignment/traffic-assignment-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  DIAMOND,
  DIAMOND_VOLUMES,
  enumerateTrafficAssignment,
  NO_EDGES,
  SEARCH_DEADLINE,
  SINGLE_ARC
} from './traffic-assignment-oracle';

const STATUS = {
  complete: 'complete',
  converged: 'converged',
  iterationLimitReached: 'iterationLimitReached',
  invalidCount: 'invalidCount',
  unresolvedCount: 'unresolvedCount',
  numericalOverflow: 'numericalOverflow'
} as const;

async function runAssignment(
  device: Device,
  scene: CPUTrafficAssignmentInput,
  options: Pick<
    TrafficAssignmentOperationProps,
    'maximumPathLength' | 'maximumIterations' | 'localIterations'
  > = {},
  backend: 'gpu' | 'cpu' = 'gpu'
) {
  const props: TrafficAssignmentOperationProps = {
    nodeCount: scene.topology.offsets.length - 1,
    edgeCount: scene.topology.neighbors.length,
    topology: {offsets: 'offsets', neighbors: 'neighbors', weights: 'weights'},
    originNodes: 'originNodes',
    origins: 'origins',
    destinations: 'destinations',
    flows: 'flows',
    output: {
      edgeVolumes: 'edgeVolumes',
      totalLoadedDemand: 'totalLoadedDemand',
      unreachableDemand: 'unreachableDemand',
      unresolvedDemand: 'unresolvedDemand',
      status: STATUS
    },
    ...options
  };
  return runOperationGraph(device, {
    inputs: {
      offsets: {format: 'uint32', values: scene.topology.offsets},
      neighbors: {format: 'uint32', values: scene.topology.neighbors},
      weights: {format: 'float32', values: scene.topology.weights},
      originNodes: {format: 'uint32', values: scene.originNodes},
      origins: {format: 'uint32', values: scene.origins},
      destinations: {format: 'uint32', values: scene.destinations},
      flows: {format: 'float32', values: scene.flows}
    },
    operations: [
      backend === 'gpu'
        ? new GPUTrafficAssignmentOperation(props)
        : new CPUTrafficAssignmentOperation(props)
    ],
    outputs: [
      'edgeVolumes',
      'totalLoadedDemand',
      'unreachableDemand',
      'unresolvedDemand',
      ...Object.values(STATUS)
    ]
  });
}

function flattenResult({status, ...volumes}: CPUTrafficAssignmentResult) {
  return {...volumes, ...status};
}

it.each([
  {name: 'the diamond with parallel arcs and a plateau', scene: DIAMOND, maximumPathLength: 3},
  {name: 'the diamond with a one-edge walk budget', scene: DIAMOND, maximumPathLength: 1}
])('matches independent path enumeration for $name', async ({scene, maximumPathLength}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {maximumPathLength, maximumIterations: 8};
  const expected = flattenResult(enumerateTrafficAssignment(scene, maximumPathLength));
  const gpu = await runAssignment(device, scene, options);
  const cpu = await runAssignment(device, scene, options, 'cpu');
  // All fixture loads are binary fractions exactly representable in float32.
  expect(gpu).toEqual(expected);
  expect(cpu).toEqual(expected);
  if (maximumPathLength === 3) expect(Array.from(gpu['edgeVolumes'])).toEqual(DIAMOND_VOLUMES);
});

it('keeps the completed non-self route while withholding every edge of the unfinished route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {maximumIterations: 2, localIterations: 1};
  const expected = {
    edgeVolumes: Float32Array.of(2, 0, 0, 0),
    totalLoadedDemand: Float32Array.of(2),
    unreachableDemand: Float32Array.of(0),
    unresolvedDemand: Float32Array.of(5),
    complete: Uint32Array.of(0),
    converged: Uint32Array.of(0),
    iterationLimitReached: Uint32Array.of(1),
    invalidCount: Uint32Array.of(0),
    unresolvedCount: Uint32Array.of(1),
    numericalOverflow: Uint32Array.of(0)
  };
  expect(await runAssignment(device, SEARCH_DEADLINE, options)).toEqual(expected);
  expect(await runAssignment(device, SEARCH_DEADLINE, options, 'cpu')).toEqual(expected);
});

it('classifies a trip across an infinite-cost arc as unreachable', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    ...SINGLE_ARC,
    topology: {...SINGLE_ARC.topology, weights: Float32Array.of(Infinity)}
  };
  const expected = flattenResult(enumerateTrafficAssignment(scene));
  expect(expected.edgeVolumes).toEqual(Float32Array.of(0));
  expect(expected.unreachableDemand).toEqual(Float32Array.of(5));
  expect(expected.unresolvedDemand).toEqual(Float32Array.of(0));
  expect(await runAssignment(device, scene, {maximumIterations: 4})).toEqual(expected);
});

it('runs the CPU operation with a loose round budget on a two-node network', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  expect(await runAssignment(device, SINGLE_ARC, {maximumIterations: 134217728}, 'cpu')).toEqual(
    flattenResult(enumerateTrafficAssignment(SINGLE_ARC))
  );
});

it('accounts for self and unreachable demand with zero edge views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const invalidScene = {
    ...NO_EDGES,
    originNodes: Uint32Array.of(0, 9),
    origins: Uint32Array.of(0, 0, 0, 0, 1, 3, 0),
    destinations: Uint32Array.of(0, 1, 0, 0, 1, 1, 2),
    flows: Float32Array.of(2, 3, -1, Infinity, 4, 5, 6)
  };
  const expected = flattenResult(enumerateTrafficAssignment(invalidScene));
  expect(await runAssignment(device, invalidScene)).toEqual(expected);
  expect(await runAssignment(device, invalidScene, {}, 'cpu')).toEqual(expected);
  // Empty arcs have zero rows at byte offset 4 of one-word physical buffers.
  await checkResidentSubmissions(device, [invalidScene]);
});

it('overwrites edge volumes and certifies an empty demand table', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    ...DIAMOND,
    originNodes: Uint32Array.of(),
    origins: Uint32Array.of(),
    destinations: Uint32Array.of(),
    flows: Float32Array.of()
  };
  // All writable rows start with nonzero sentinels and flows is a zero-row end slice.
  await checkResidentSubmissions(device, [scene]);
});

it('selects fixed-point units per edge and reports float32 sum overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    topology: {
      offsets: Uint32Array.of(0, 1, 1, 2, 2),
      neighbors: Uint32Array.of(1, 3),
      weights: Float32Array.of(1, 1)
    },
    originNodes: Uint32Array.of(0, 2),
    origins: Uint32Array.of(0, 0, 1),
    destinations: Uint32Array.of(1, 1, 3),
    flows: Float32Array.of(2 ** 100, 2 ** 100, 1)
  };
  expect(await runAssignment(device, scene, {maximumIterations: 4})).toEqual(
    flattenResult(enumerateTrafficAssignment(scene))
  );
  const largest = (2 - 2 ** -23) * 2 ** 127;
  const overflowing = {...scene, flows: Float32Array.of(largest, largest, 1)};
  const expected = {
    edgeVolumes: Float32Array.of(Infinity, 1),
    totalLoadedDemand: Float32Array.of(Infinity),
    unreachableDemand: Float32Array.of(0),
    unresolvedDemand: Float32Array.of(0),
    complete: Uint32Array.of(0),
    converged: Uint32Array.of(1),
    iterationLimitReached: Uint32Array.of(0),
    invalidCount: Uint32Array.of(0),
    unresolvedCount: Uint32Array.of(0),
    numericalOverflow: Uint32Array.of(1)
  };
  expect(flattenResult(enumerateTrafficAssignment(overflowing))).toEqual(expected);
  expect(await runAssignment(device, overflowing, {maximumIterations: 4})).toEqual(expected);
  expect(await runAssignment(device, overflowing, {maximumIterations: 4}, 'cpu')).toEqual(expected);
});

/** Runs fixed-shape submissions using sentinels and nonzero byte offsets on every view. */
async function checkResidentSubmissions(
  device: Device,
  scenes: readonly [CPUTrafficAssignmentInput, ...CPUTrafficAssignmentInput[]]
) {
  const initial = scenes[0];
  const graph = new GPUCommandGraph(device, {id: 'assignment-replay'});
  const buffers: Buffer[] = [];
  const guard = 713;
  const importView = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    buffer: Buffer,
    length: number
  ) => {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, byteOffset: 4, length});
  };
  const input = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    values: Uint32Array | Float32Array
  ) => {
    const data =
      format === 'uint32'
        ? new Uint32Array(values.length + 1)
        : new Float32Array(values.length + 1);
    data[0] = guard;
    data.set(values, 1);
    const buffer = createInputBuffer(device, data);
    return {buffer, view: importView(name, format, buffer, values.length)};
  };
  const output = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const physicalLength = length === 0 ? 1 : length + 2;
    const buffer = createOutputBuffer(device, physicalLength);
    const data =
      format === 'uint32' ? new Uint32Array(physicalLength) : new Float32Array(physicalLength);
    buffer.write(data.fill(guard));
    const view = importView(name, format, buffer, length);
    return {
      view,
      async read() {
        const values = await (format === 'uint32' ? readUint32(buffer) : readFloat32(buffer));
        expect(values[0]).toBe(guard);
        expect(values.at(-1)).toBe(guard);
        return values.slice(1, -1);
      }
    };
  };

  try {
    const weights = input('weights', 'float32', initial.topology.weights);
    const flows = input('flows', 'float32', initial.flows);
    const originNodes = input('originNodes', 'uint32', initial.originNodes);
    const destinations = {
      edgeVolumes: output('edgeVolumes', 'float32', initial.topology.neighbors.length),
      totalLoadedDemand: output('totalLoadedDemand', 'float32', 1),
      unreachableDemand: output('unreachableDemand', 'float32', 1),
      unresolvedDemand: output('unresolvedDemand', 'float32', 1),
      complete: output('complete', 'uint32', 1),
      converged: output('converged', 'uint32', 1),
      iterationLimitReached: output('iterationLimitReached', 'uint32', 1),
      invalidCount: output('invalidCount', 'uint32', 1),
      unresolvedCount: output('unresolvedCount', 'uint32', 1),
      numericalOverflow: output('numericalOverflow', 'uint32', 1)
    };
    const props: GPUTrafficAssignmentProps = {
      topology: {
        offsets: input('offsets', 'uint32', initial.topology.offsets).view,
        neighbors: input('neighbors', 'uint32', initial.topology.neighbors).view,
        weights: weights.view
      },
      originNodes: originNodes.view,
      origins: input('origins', 'uint32', initial.origins).view,
      destinations: input('destinations', 'uint32', initial.destinations).view,
      flows: flows.view,
      maximumIterations: 8,
      output: {
        edgeVolumes: destinations.edgeVolumes.view,
        totalLoadedDemand: destinations.totalLoadedDemand.view,
        unreachableDemand: destinations.unreachableDemand.view,
        unresolvedDemand: destinations.unresolvedDemand.view,
        status: {
          complete: destinations.complete.view,
          converged: destinations.converged.view,
          iterationLimitReached: destinations.iterationLimitReached.view,
          invalidCount: destinations.invalidCount.view,
          unresolvedCount: destinations.unresolvedCount.view,
          numericalOverflow: destinations.numericalOverflow.view
        }
      }
    };
    graph.add(new GPUTrafficAssignment(props));
    const compiled = graph.compile();
    try {
      for (const [submission, scene] of scenes.entries()) {
        if (submission > 0) {
          weights.buffer.write(scene.topology.weights, 4);
          flows.buffer.write(scene.flows, 4);
          originNodes.buffer.write(scene.originNodes, 4);
        }
        submitGraph(device, compiled);
        const expected = flattenResult(enumerateTrafficAssignment(scene));
        for (const name of Object.keys(destinations) as (keyof typeof destinations)[]) {
          expect(await destinations[name].read()).toEqual(Array.from(expected[name]));
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

it('replays changed costs and demand through offset views and overwrites all outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const changed = {
    ...DIAMOND,
    topology: {
      ...DIAMOND.topology,
      weights: Float32Array.of(NaN, Infinity, -1, 1, 4, 1, 0, 1, 0, 3)
    },
    originNodes: Uint32Array.of(0, 2, 99),
    flows: Float32Array.of(2.5, 2, 6, NaN, 3, 4, 0.5, 0)
  };
  await checkResidentSubmissions(device, [DIAMOND, changed, DIAMOND]);
});
