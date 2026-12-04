// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer,
  readPackedBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUSyntheticRoadSceneParameterValues,
  GPUSyntheticRoadScene,
  GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH
} from '../../../src/gpu-network/synthetic-scenes/index';
import {SYNTHETIC_ROAD_SCENE_PARAMETER_WORDS} from '../../../src/gpu-network/synthetic-scenes/synthetic-road-scene-parameters';
import {GPUTrafficAssignment} from '../../../src/gpu-network/traffic-assignment/index';
import {createOutputBuffer, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getRoadSceneFixture,
  ROAD_SCENE_FLOAT_COLUMNS,
  ROAD_SCENE_INTEGER_COLUMNS
} from './synthetic-road-scene-fixture';
import {getRoadSceneAssignmentFixture, getRoadSceneOracle} from './synthetic-road-scene-oracle';

const SENTINEL = 0x4f123456;
type SceneResult = ReturnType<typeof getRoadSceneOracle>;
type Settings = Parameters<typeof getRoadSceneOracle>[0];

function createSceneRun(
  device: Device,
  settings: Settings,
  onTestFinished: (cleanup: () => void) => void,
  assignTraffic = false
) {
  const graph = new GPUCommandGraph(device);
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.reverse()) resource.destroy();
  });
  const parameters = new GPUParameterBuffer(device, {
    id: 'scene-parameters',
    format: 'uint32',
    length: GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH
  });
  resources.push(parameters);
  const columns = new Map<string, {buffer: Buffer; components: number; length: number}>();
  const props = getRoadSceneFixture(
    (name, format, length) => {
      const components = format.endsWith('x2') ? 2 : 1;
      const buffer = createOutputBuffer(device, components * (length + 2));
      resources.push(buffer);
      buffer.write(new Uint32Array(components * (length + 2)).fill(SENTINEL));
      columns.set(name, {buffer, components, length});
      const padded = importGraphBuffer(graph, name, buffer, format);
      return graph.createDataView(padded.buffer, {format, length, byteOffset: 4 * components});
    },
    settings.columns,
    settings.rows,
    settings.stepsPerTrack,
    settings.trackIds.length,
    parameters.importToGraph(graph)
  );
  const topology = props.output.topology;
  const allocate = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length = 1
  ) => {
    const buffer = createOutputBuffer(device, length);
    resources.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  const demand = assignTraffic
    ? {
        originNodes: allocate('origin-nodes', 'uint32', topology.offsets.length - 1).view,
        origins: allocate('demand-origins', 'uint32', settings.trackIds.length).view,
        destinations: allocate('demand-destinations', 'uint32', settings.trackIds.length).view,
        flows: allocate('demand-flows', 'float32', settings.trackIds.length).view
      }
    : undefined;
  graph.add(new GPUSyntheticRoadScene({...props, output: {...props.output, demand}}));
  const assignment = demand && {
    edgeVolumes: allocate('assignment-volumes', 'float32', topology.neighbors.length),
    totalLoadedDemand: allocate('assignment-loaded', 'float32'),
    unreachableDemand: allocate('assignment-unreachable', 'float32'),
    unresolvedDemand: allocate('assignment-unresolved', 'float32'),
    complete: allocate('assignment-complete', 'uint32'),
    converged: allocate('assignment-converged', 'uint32'),
    iterationLimitReached: allocate('assignment-limit', 'uint32'),
    invalidCount: allocate('assignment-invalid', 'uint32'),
    unresolvedCount: allocate('assignment-unresolved-count', 'uint32'),
    numericalOverflow: allocate('assignment-overflow', 'uint32')
  };
  if (demand && assignment) {
    graph.add(
      new GPUTrafficAssignment({
        topology,
        ...demand,
        maximumIterations: 8,
        output: {
          edgeVolumes: assignment.edgeVolumes.view,
          totalLoadedDemand: assignment.totalLoadedDemand.view,
          unreachableDemand: assignment.unreachableDemand.view,
          unresolvedDemand: assignment.unresolvedDemand.view,
          status: {
            complete: assignment.complete.view,
            converged: assignment.converged.view,
            iterationLimitReached: assignment.iterationLimitReached.view,
            invalidCount: assignment.invalidCount.view,
            unresolvedCount: assignment.unresolvedCount.view,
            numericalOverflow: assignment.numericalOverflow.view
          }
        }
      })
    );
  }
  const compiled = graph.compile();
  resources.push(compiled);

  async function readWords(name: keyof SceneResult) {
    const {buffer, components, length} = columns.get(name)!;
    const words = await readPackedBuffer(buffer, 0, 'uint32', components * (length + 2));
    const expectedPadding = new Uint32Array(components).fill(SENTINEL);
    expect(words.slice(0, components), `${name} leading padding`).toEqual(expectedPadding);
    expect(words.slice(-components), `${name} trailing padding`).toEqual(expectedPadding);
    return words.slice(components, -components);
  }

  return {
    async readAssignment() {
      return Object.fromEntries(
        await Promise.all(
          Object.entries(assignment ?? {}).map(async ([name, {view, buffer}]) => [
            name,
            await readPackedBuffer(buffer, 0, view.format, view.length)
          ])
        )
      );
    },
    poisonOutputs() {
      for (const name of [...ROAD_SCENE_INTEGER_COLUMNS, ...ROAD_SCENE_FLOAT_COLUMNS]) {
        const {buffer, components, length} = columns.get(name)!;
        buffer.write(new Uint32Array(components * length).fill(SENTINEL), 4 * components);
      }
    },
    async run(trackIds: Uint32Array, words: Uint32Array): Promise<SceneResult> {
      parameters.write(words);
      const trackColumn = columns.get('trackIds')!;
      trackColumn.buffer.write(trackIds, 4);
      submitGraph(device, compiled, undefined);
      const integerColumns = await Promise.all(
        ROAD_SCENE_INTEGER_COLUMNS.map(async name => [name, await readWords(name)] as const)
      );
      const floatColumns = await Promise.all(
        ROAD_SCENE_FLOAT_COLUMNS.map(async name => {
          const words = await readWords(name);
          return [name, new Float32Array(words.buffer)] as const;
        })
      );
      return Object.fromEntries([...integerColumns, ...floatColumns]) as SceneResult;
    }
  };
}

function expectScene(actual: SceneResult, expected: SceneResult) {
  for (const name of ROAD_SCENE_INTEGER_COLUMNS) {
    expect(actual[name], name).toEqual(expected[name]);
  }
  for (const name of ROAD_SCENE_FLOAT_COLUMNS) {
    expect(actual[name].length, name).toBe(expected[name].length);
    for (const [index, value] of actual[name].entries()) {
      const reference = expected[name][index];
      expect(Number.isFinite(value), `${name}[${index}]`).toBe(true);
      // Permit f32 interpolation and rounding differences against the double-precision oracle.
      expect(Math.abs(value - reference), `${name}[${index}]`).toBeLessThanOrEqual(
        2e-6 * Math.max(1, Math.abs(reference))
      );
    }
  }
}

function expectGraphAndRoutes(scene: SceneResult, settings: Settings) {
  const {columns, rows, stepsPerTrack, trackIds} = settings;
  const {offsets, neighbors, edgeVolumes, edges, odPairs, counts, trackOffsets} = scene;
  const nodeCount = columns * rows;
  const adjacentRows = (node: number) => neighbors.subarray(offsets[node], offsets[node + 1]);
  const reachable = new Set<number>([0]);
  const frontier = [0];
  const diagonals = new Uint32Array((columns - 1) * (rows - 1));
  for (let visit = 0; visit < frontier.length; visit++) {
    const node = frontier[visit];
    const adjacent = adjacentRows(node);
    expect(adjacent.length).toBeGreaterThanOrEqual(2);
    let previousNeighbor = -1;
    for (const neighbor of adjacent) {
      expect(neighbor).toBeGreaterThan(previousNeighbor);
      expect(neighbor).toBeLessThan(nodeCount);
      previousNeighbor = neighbor;
      const column = node % columns;
      const row = Math.floor(node / columns);
      const nextColumn = neighbor % columns;
      const nextRow = Math.floor(neighbor / columns);
      const columnDifference = Math.abs(column - nextColumn);
      const rowDifference = Math.abs(row - nextRow);
      expect(Math.max(columnDifference, rowDifference)).toBe(1);
      expect(adjacentRows(neighbor).includes(node)).toBe(true);
      if (node < neighbor && columnDifference + rowDifference === 2) {
        const block = Math.min(row, nextRow) * (columns - 1) + Math.min(column, nextColumn);
        diagonals[block]++;
      }
      if (!reachable.has(neighbor)) {
        reachable.add(neighbor);
        frontier.push(neighbor);
      }
    }
  }
  expect(reachable.size).toBe(nodeCount);
  expect(diagonals).toEqual(new Uint32Array(diagonals.length).fill(1));
  expect(offsets[0]).toBe(0);
  expect(offsets[nodeCount]).toBe(neighbors.length);
  const volumes = new Uint32Array(neighbors.length);
  for (let track = 0; track < trackIds.length; track++) {
    expect(counts[track]).toBe(stepsPerTrack);
    expect(trackOffsets[track + 1] - trackOffsets[track]).toBe(2 * stepsPerTrack);
    let current = odPairs[2 * track];
    let previous = -1;
    for (let step = 0; step < stepsPerTrack; step++) {
      const edge = edges[track * stepsPerTrack + step];
      expect(edge).toBeGreaterThanOrEqual(offsets[current]);
      expect(edge).toBeLessThan(offsets[current + 1]);
      const next = neighbors[edge];
      expect(next).not.toBe(previous);
      volumes[edge]++;
      previous = current;
      current = next;
    }
    expect(current).toBe(odPairs[2 * track + 1]);
  }
  expect(edgeVolumes).toEqual(volumes);
  expect(edgeVolumes.reduce((total, volume) => total + volume, 0)).toBe(
    trackIds.length * stepsPerTrack
  );
}

it('matches independent CSR, routes, times, noise and exact volumes across scan blocks', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = {
    columns: 17,
    rows: 16,
    stepsPerTrack: 23,
    trackIds: new Uint32Array([0xffffffff, 7, 7, 12345]),
    seed: 0xdeadbeef,
    scenario: 71,
    roadSpacing: 8.3,
    timeStepSeconds: 0.7,
    observationNoiseFraction: 0.2
  };
  const run = createSceneRun(device, settings, onTestFinished);
  const words = getGPUSyntheticRoadSceneParameterValues(settings);
  const original = await run.run(settings.trackIds, words);
  expectScene(original, getRoadSceneOracle(settings));
  expectGraphAndRoutes(original, settings);

  const permutation = [3, 2, 0, 1];
  const trackIds = new Uint32Array(permutation.map(index => settings.trackIds[index]));
  const reordered = await run.run(trackIds, words);
  expectScene(reordered, getRoadSceneOracle({...settings, trackIds}));
  expect(reordered.edgeVolumes).toEqual(original.edgeVolumes);
  expect(reordered.neighbors).toEqual(original.neighbors);
  for (const [track, originalTrack] of permutation.entries()) {
    for (const [name, stride] of [
      ['edges', settings.stepsPerTrack],
      ['odPairs', 2],
      ['positions', settings.stepsPerTrack * 4],
      ['cleanPositions', settings.stepsPerTrack * 4],
      ['timestamps', settings.stepsPerTrack * 2]
    ] as const) {
      expect(reordered[name].slice(track * stride, (track + 1) * stride)).toEqual(
        original[name].slice(originalTrack * stride, (originalTrack + 1) * stride)
      );
    }
  }
});

it('rewrites every output through valid, invalid and recovered replay', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = {
    columns: 2,
    rows: 2,
    stepsPerTrack: 1,
    trackIds: new Uint32Array([9, 9]),
    seed: 300
  };
  const run = createSceneRun(device, settings, onTestFinished);
  const originalWords = getGPUSyntheticRoadSceneParameterValues(settings);
  originalWords[SYNTHETIC_ROAD_SCENE_PARAMETER_WORDS.observationNoiseFraction] = 0x80000000;
  const original = await run.run(settings.trackIds, originalWords);
  expectScene(original, getRoadSceneOracle(settings));
  expectGraphAndRoutes(original, settings);
  expect(original.positions).toEqual(original.cleanPositions);
  expect(original.edgeVolumes[original.edges[0]]).toBe(2);

  const rerouted = {...settings, seed: 0xd0150001, trackIds: new Uint32Array([7, 0xffffffff])};
  const expectedRoutes = getRoadSceneOracle(rerouted);
  const invalidParameters = [
    ['NaN road spacing', SYNTHETIC_ROAD_SCENE_PARAMETER_WORDS.roadSpacing, 0x7fc00000],
    [
      'negative subnormal noise',
      SYNTHETIC_ROAD_SCENE_PARAMETER_WORDS.observationNoiseFraction,
      0x80000001
    ]
  ] as const;
  for (const [label, slot, word] of invalidParameters) {
    const invalidWords = getGPUSyntheticRoadSceneParameterValues(rerouted);
    invalidWords[slot] = word;
    run.poisonOutputs();
    const invalid = await run.run(rerouted.trackIds, invalidWords);
    for (const name of ROAD_SCENE_INTEGER_COLUMNS) {
      const expected = name === 'complete' ? new Uint32Array([0]) : expectedRoutes[name];
      expect(invalid[name], `${label} ${name}`).toEqual(expected);
    }
    for (const name of ROAD_SCENE_FLOAT_COLUMNS) {
      expect(
        invalid[name].every(value => Number.isNaN(value)),
        `${label} ${name}`
      ).toBe(true);
    }
  }

  const recovered = {
    ...rerouted,
    seed: 0x80000001,
    scenario: 17,
    roadSpacing: 12,
    timeStepSeconds: 2,
    observationNoiseFraction: 0.25
  };
  expectScene(
    await run.run(recovered.trackIds, getGPUSyntheticRoadSceneParameterValues(recovered)),
    getRoadSceneOracle(recovered)
  );
});

it('loads one shortest-path edge for a detour and zero for a closed walk in the same scene', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {settings, assignmentVolumes} = getRoadSceneAssignmentFixture();
  const run = createSceneRun(device, settings, onTestFinished, true);
  const scene = await run.run(settings.trackIds, getGPUSyntheticRoadSceneParameterValues(settings));
  expectScene(scene, getRoadSceneOracle(settings));
  expect(scene.edgeVolumes.reduce((total, volume) => total + volume, 0)).toBe(6);

  // Use the GPU-generated topology and OD rows as the assignment operation's inputs.
  const assignment = await run.readAssignment();
  expect(assignment).toEqual({
    edgeVolumes: assignmentVolumes,
    totalLoadedDemand: Float32Array.of(2),
    unreachableDemand: Float32Array.of(0),
    unresolvedDemand: Float32Array.of(0),
    complete: Uint32Array.of(1),
    converged: Uint32Array.of(1),
    iterationLimitReached: Uint32Array.of(0),
    invalidCount: Uint32Array.of(0),
    unresolvedCount: Uint32Array.of(0),
    numericalOverflow: Uint32Array.of(0)
  });
});
