// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUNetworkStopTour,
  type GPUNetworkStopTourProps
} from '../../../src/gpu-network/stop-tour/index';
import {
  getGPUSyntheticRoadSceneParameterValues,
  getGPUSyntheticRoadSceneShape,
  GPUSyntheticRoadScene,
  type GPUSyntheticRoadSceneProps
} from '../../../src/gpu-network/synthetic-scenes/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {getRoadSceneFixture} from './synthetic-road-scene-fixture';
import {getRoadSceneAssignmentFixture, getRoadSceneOracle} from './synthetic-road-scene-oracle';

function createNativeAliasFixture(graph: GPUCommandGraph, byteLength: number) {
  const descriptor = {byteLength, usage: Buffer.STORAGE};
  const first = graph.device.createBuffer(descriptor);
  const second = graph.device.createBuffer(descriptor);
  const nativeHandle = {};
  return {
    first,
    second,
    shareNativeHandle() {
      Object.defineProperty(first, 'handle', {value: nativeHandle});
      Object.defineProperty(second, 'handle', {value: nativeHandle});
    },
    restoreSeparateHandles() {
      Object.defineProperty(second, 'handle', {value: {}});
    },
    destroy() {
      first.destroy();
      second.destroy();
    }
  };
}

it('pins a rising-diagonal graph and a route that uses the same directed edge twice', () => {
  // With all turn ranks zero, the walk is 0 → 1 → 3 → 0 → 1 → 3.
  const result = getRoadSceneOracle(
    {
      columns: 2,
      rows: 2,
      stepsPerTrack: 5,
      trackIds: new Uint32Array([700]),
      seed: 0,
      roadSpacing: 4,
      timeStepSeconds: 0.5
    },
    (_identity, _step, purpose) => (purpose === 0 ? 1 : 0)
  );
  expect([...result.offsets]).toEqual([0, 3, 5, 7, 10]);
  expect([...result.neighbors]).toEqual([1, 2, 3, 0, 3, 0, 3, 0, 1, 2]);
  expect([...result.edges]).toEqual([0, 4, 7, 0, 4]);
  expect([...result.edgeVolumes]).toEqual([2, 0, 0, 0, 2, 0, 0, 1, 0, 0]);
  expect([...result.odPairs]).toEqual([0, 3]);
  expect([...result.trackOffsets]).toEqual([0, 10]);
  expect([...result.counts]).toEqual([5]);
  expect([...result.cleanPositions]).toEqual([
    1, 0, 3, 0, 4, 1, 4, 3, 3, 3, 1, 1, 1, 0, 3, 0, 4, 1, 4, 3
  ]);
  expect(result.positions).toEqual(result.cleanPositions);
  expect([...result.timestamps]).toEqual([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5]);
});

it('pins a falling diagonal and independent signed per-axis noise', () => {
  const result = getRoadSceneOracle(
    {
      columns: 2,
      rows: 2,
      stepsPerTrack: 1,
      trackIds: new Uint32Array([19]),
      seed: 0,
      roadSpacing: 4,
      observationNoiseFraction: 0.25
    },
    (_identity, _step, purpose) => [0, 1, 1, 0xc0000000, 0x40000000][purpose]
  );
  expect([...result.offsets]).toEqual([0, 2, 5, 8, 10]);
  expect([...result.odPairs]).toEqual([1, 2]);
  expect([...result.edges]).toEqual([3]);
  expect(result.weights[3]).toBeCloseTo(Math.sqrt(32), 6);
  expect([...result.cleanPositions]).toEqual([3, 1, 1, 3]);
  expect([...result.positions]).toEqual([3.5, 0.5, 1.5, 2.5]);
});

it('distinguishes walked volumes from shortest-path volumes for the assignment fixture', () => {
  const {settings, assignmentVolumes} = getRoadSceneAssignmentFixture();
  const walked = getRoadSceneOracle(settings);
  const [closedOrigin, closedDestination, detourOrigin, detourDestination] = walked.odPairs;
  expect(closedOrigin).toBe(closedDestination);
  expect(detourOrigin).not.toBe(detourDestination);
  expect(walked.counts).toEqual(Uint32Array.of(3, 3));
  expect(walked.edgeVolumes.reduce((total, volume) => total + volume, 0)).toBe(6);
  const directEdge = assignmentVolumes.findIndex(volume => volume === 1);
  expect(directEdge).toBeGreaterThanOrEqual(walked.offsets[detourOrigin]);
  expect(directEdge).toBeLessThan(walked.offsets[detourOrigin + 1]);
  expect(walked.neighbors[directEdge]).toBe(detourDestination);
  expect(walked.weights[directEdge]).toBeLessThan(2 * settings.roadSpacing);
  expect(assignmentVolumes.reduce((total, volume) => total + volume, 0)).toBe(1);
});

it('rejects out-of-range dimensions, steps and combined sizes by name', () => {
  expect(() => getGPUSyntheticRoadSceneShape(1, 2, 1, 1)).toThrow(
    'synthetic-road-scene columns must be an integer in [2, 256]'
  );
  expect(() => getGPUSyntheticRoadSceneShape(2, 257, 1, 1)).toThrow(
    'synthetic-road-scene rows must be an integer in [2, 256]'
  );
  expect(() => getGPUSyntheticRoadSceneShape(2, 2, 0, 1)).toThrow(
    'synthetic-road-scene trackIds.length must be an integer in [1, 1048576]'
  );
  expect(() => getGPUSyntheticRoadSceneShape(2, 2, 1, 129)).toThrow(
    'synthetic-road-scene stepsPerTrack must be an integer in [1, 128]'
  );
  expect(() => getGPUSyntheticRoadSceneShape(2, 2, 8193, 128)).toThrow(
    'synthetic-road-scene trackIds.length * stepsPerTrack must be an integer in [1, 1048576]'
  );
  expect(getGPUSyntheticRoadSceneShape(2, 2, 8192, 128)).toEqual({
    nodeCount: 4,
    edgeCount: 10,
    trackCount: 8192,
    traversedEdgeCount: 1048576,
    pointCount: 2097152
  });
});

it('packs uint32 addresses and rejects settings outside the published float32 ranges', () => {
  const words = getGPUSyntheticRoadSceneParameterValues({seed: 0xffffffff, scenario: 0x80000001});
  expect([...words]).toEqual([0xffffffff, 0x80000001, 0x42c80000, 0x3f800000, 0]);
  const refusals = [
    [{seed: -1}, 'seed must be an integer in [0, 4294967295]'],
    [{seed: 1, scenario: 2 ** 32}, 'scenario must be an integer in [0, 4294967295]'],
    [{seed: 1, roadSpacing: Infinity}, 'roadSpacing must be a finite number in'],
    [{seed: 1, timeStepSeconds: 0}, 'timeStepSeconds must be a finite number in'],
    [
      {seed: 1, observationNoiseFraction: 0.25001},
      'observationNoiseFraction must be a finite number in [0, 0.25]'
    ]
  ] as const;
  for (const [settings, message] of refusals) {
    expect(() => getGPUSyntheticRoadSceneParameterValues(settings)).toThrow(
      `synthetic-road-scene ${message}`
    );
  }
});

it('checks packed formats, exact row counts, storage separation and supported status fields', ({
  onTestFinished
}) => {
  const device = createNullWebGPUDevice();
  onTestFinished(() => device.destroy());
  const graph = new GPUCommandGraph(device);
  const props = getRoadSceneFixture((name, format, length) =>
    createTransientView(graph, name, format, length)
  );
  const wrongIds = createTransientView(graph, 'wrong-ids', 'float32', 3);
  expect(
    () =>
      new GPUSyntheticRoadScene({
        ...props,
        trackIds: wrongIds as unknown as GPUSyntheticRoadSceneProps['trackIds']
      })
  ).toThrow('synthetic-road-scene trackIds must be packed, uint32-aligned uint32 GPU data');
  const shortParameters = createTransientView(graph, 'short-parameters', 'uint32', 4);
  expect(() => new GPUSyntheticRoadScene({...props, parameters: shortParameters})).toThrow(
    'synthetic-road-scene parameters must have 5 rows'
  );
  expect(
    () =>
      new GPUSyntheticRoadScene({
        ...props,
        output: {...props.output, positions: props.output.cleanPositions}
      })
  ).toThrow(
    'synthetic-road-scene output.cleanPositions must use storage distinct from output.positions'
  );
  const shortOffsets = createTransientView(graph, 'short-offsets', 'uint32', 6);
  expect(
    () =>
      new GPUSyntheticRoadScene({
        ...props,
        output: {...props.output, topology: {...props.output.topology, offsets: shortOffsets}}
      })
  ).toThrow('synthetic-road-scene output.topology.offsets must have 7 rows');
  const longStatus = createTransientView(graph, 'long-status', 'uint32', 2);
  expect(
    () =>
      new GPUSyntheticRoadScene({
        ...props,
        output: {...props.output, status: {complete: longStatus}}
      })
  ).toThrow('synthetic-road-scene output.status.complete must have 1 rows');
  const unknownStatus = {complete: props.output.status.complete, overflow: longStatus};
  expect(
    () => new GPUSyntheticRoadScene({...props, output: {...props.output, status: unknownStatus}})
  ).toThrow(
    'synthetic-road-scene output.status.overflow has no writer; supported fields: complete'
  );
  expect(
    () =>
      new GPUSyntheticRoadScene({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow('synthetic-road-scene does not support longitude-latitude coordinates');
});

it('refuses distinct luma wrappers that refer to the same native output buffer', ({
  onTestFinished
}) => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = getRoadSceneFixture((name, format, length) =>
    createTransientView(graph, name, format, length)
  );
  const {length, rowByteLength} = props.output.positions;
  const wrappers = createNativeAliasFixture(graph, length * rowByteLength);
  onTestFinished(() => {
    wrappers.destroy();
    device.destroy();
  });
  const output = {
    ...props.output,
    positions: importGraphBuffer(graph, 'observed-import', wrappers.first, 'float32x2'),
    cleanPositions: importGraphBuffer(graph, 'clean-import', wrappers.second, 'float32x2')
  };
  const construct = () => new GPUSyntheticRoadScene({...props, output});
  // Null buffers share a primitive placeholder handle, so distinct wrappers must still work.
  expect(construct).not.toThrow();
  wrappers.shareNativeHandle();
  expect(construct).toThrow(
    'synthetic-road-scene output.cleanPositions must use storage distinct from output.positions'
  );
});

it('refuses a stop-tour matrix and destination on one native allocation before declaring scratch', ({
  onTestFinished
}) => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const wrappers = createNativeAliasFixture(graph, 4 * Float32Array.BYTES_PER_ELEMENT);
  onTestFinished(() => {
    wrappers.destroy();
    device.destroy();
  });
  const words = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
  const props: GPUNetworkStopTourProps = {
    id: 'scene-alias-tour',
    matrix: {
      values: importGraphBuffer(graph, 'matrix', wrappers.first, 'float32', 4),
      rowCount: 2,
      columnCount: 2,
      startsPerRow: 1,
      startNodes: words('starts', 2),
      targetNodes: words('destinations', 2),
      direction: 'start-to-target'
    },
    output: {
      cost: importGraphBuffer(graph, 'cost', wrappers.second, 'float32', 1),
      stopRows: words('stop-rows', 2),
      sourceStopIds: words('stop-ids', 2),
      stopNodes: words('stop-nodes', 2),
      validity: words('validity'),
      status: {
        complete: words('complete'),
        converged: words('converged'),
        approximation: words('approximation'),
        iterationCount: words('iterations'),
        iterationLimitReached: words('iteration-limit')
      }
    }
  };
  const construct = () => new GPUNetworkStopTour(props);
  wrappers.shareNativeHandle();
  expect(construct).toThrow(
    'scene-alias-tour outputs must not share buffers with inputs: output.cost conflicts with matrix.values'
  );
  wrappers.restoreSeparateHandles();
  expect(construct().getCommandNodes(graph).length).toBeGreaterThan(0);
});

it('refuses a complete getter that adds an unsupported status destination', ({onTestFinished}) => {
  const device = createNullWebGPUDevice();
  onTestFinished(() => device.destroy());
  const graph = new GPUCommandGraph(device);
  const props = getRoadSceneFixture((name, format, length) =>
    createTransientView(graph, name, format, length)
  );
  const overflow = createTransientView(graph, 'overflow', 'uint32', 1);
  const status = {
    get complete() {
      Object.defineProperty(this, 'overflow', {value: overflow});
      return props.output.status.complete;
    }
  };
  expect(() => new GPUSyntheticRoadScene({...props, output: {...props.output, status}})).toThrow(
    'synthetic-road-scene output.status.overflow was added or removed while output.status was being read'
  );
});

it('refuses insufficient storage bindings before registering scratch on repeated declarations', ({
  onTestFinished
}) => {
  const device = createNullWebGPUDevice();
  onTestFinished(() => device.destroy());
  const graph = new GPUCommandGraph(device);
  const props = getRoadSceneFixture((name, format, length) =>
    createTransientView(graph, name, format, length)
  );
  const scene = new GPUSyntheticRoadScene(props);
  const limits = device.limits;
  Object.defineProperty(device, 'limits', {
    value: {...limits, maxStorageBuffersPerShaderStage: 7}
  });
  const declare = () => scene.getCommandNodes(graph);
  const message =
    'synthetic-road-scene device.limits.maxStorageBuffersPerShaderStage must be at least 8; received 7';
  expect(declare).toThrow(message);
  expect(declare).toThrow(message);
  Object.defineProperty(device, 'limits', {value: limits});
  expect(declare().length).toBeGreaterThan(0);
});

it('rejects missing nested output maps with their public paths', ({onTestFinished}) => {
  const device = createNullWebGPUDevice();
  onTestFinished(() => device.destroy());
  const graph = new GPUCommandGraph(device);
  const props = getRoadSceneFixture((name, format, length) =>
    createTransientView(graph, name, format, length)
  );
  const missingMapCases = [
    [{...props, output: undefined}, 'output must provide all scene destinations'],
    [
      {...props, output: {...props.output, topology: undefined}},
      'output.topology must provide CSR views'
    ],
    [
      {...props, output: {...props.output, traversedEdges: undefined}},
      'output.traversedEdges must provide edges and counts'
    ],
    [
      {...props, output: {...props.output, status: undefined}},
      'output.status must provide the one-row complete view'
    ]
  ] as const;
  for (const [invalidProps, message] of missingMapCases) {
    expect(
      () => new GPUSyntheticRoadScene(invalidProps as unknown as GPUSyntheticRoadSceneProps)
    ).toThrow(`synthetic-road-scene ${message}`);
  }
});

it('snapshots construction and declares only bounded kernels at maximum grid dimensions', ({
  onTestFinished
}) => {
  const device = createNullWebGPUDevice();
  onTestFinished(() => device.destroy());
  const graph = new GPUCommandGraph(device);
  const props = getRoadSceneFixture(
    (name, format, length) => createTransientView(graph, name, format, length),
    256,
    256,
    128
  );
  const scene = new GPUSyntheticRoadScene(props);
  const originalOffsets = props.output.topology.offsets;
  props.columns = 2;
  props.stepsPerTrack = 1;
  props.output.topology.offsets = props.output.trackOffsets;
  expect(scene.output.topology.offsets).toBe(originalOffsets);
  const nodes = scene.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(scene.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  expect(sources.constantsById.get('synthetic-road-scene-walks')?.['STEPS_PER_TRACK']).toBe(128);
  expect(sources.constantsById.get('synthetic-road-scene-edges')?.['COLUMN_COUNT']).toBe(256);
  const walks = sources.get('synthetic-road-scene-walks')!;
  const observations = sources.get('synthetic-road-scene-observations')!;
  expect(walks).toContain('step < STEPS_PER_TRACK');
  expect(walks).toContain('slot < MAXIMUM_ROAD_DEGREE');
  expect(walks).toContain('getRoadRandomKey(trackId, step, TURN_DRAW)');
  expect(observations).toContain(
    'getRoadRandomKey(trackId, fixWithinTrack, SECOND_AXIS_NOISE_DRAW)'
  );
  expect(observations).toContain('let noiseWord = getObservationNoiseWord();');
  expect(observations).toContain(`const MAXIMUM_NOISE_FRACTION_WORD: u32 = ${0x3e800000}u;`);
  expect(observations).toContain(
    'noiseWord <= MAXIMUM_NOISE_FRACTION_WORD || noiseWord == 0x80000000u'
  );
  for (const id of ['synthetic-road-scene-walks', 'synthetic-road-scene-observations']) {
    for (const {source} of sources.getConfigurations(id)) {
      expect(getStorageBindingCount(source), id).toBe(8);
    }
  }
});
