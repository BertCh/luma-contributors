// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getRasterRegionWorldCentroid, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUPhysarumNetwork} from '../../../src/raster-analysis/physarum-network/gpu-physarum-network';
import {
  getGPUPhysarumNetworkParameterValues,
  getGPUPhysarumNetworkUint32ParameterValues,
  GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH,
  GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH,
  type GPUPhysarumNetworkSettings
} from '../../../src/raster-analysis/physarum-network/physarum-network-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  advancePhysarumOnCPU,
  createPhysarumNoDataScene,
  createPhysarumTestScene,
  createPhysarumTieScene,
  createPhysarumUniformAttractorScene,
  PHYSARUM_BLOCKED_HEADING,
  PHYSARUM_TEST_SETTINGS,
  type PhysarumCPUState,
  type PhysarumScene
} from './physarum-network-oracle';

async function withPhysarumGraph(
  device: Device,
  scene: PhysarumScene & Partial<Pick<GPURasterMetadata, 'affine' | 'pixelInterpretation'>>,
  initial: PhysarumCPUState,
  maximumSteps: number,
  run: (
    replay: (
      settings: GPUPhysarumNetworkSettings,
      stepCount: number,
      seed?: number
    ) => Promise<PhysarumReadback>
  ) => Promise<void>
): Promise<void> {
  const graph = new GPUCommandGraph(device, {id: 'physarum-test'});
  const buffers: Buffer[] = [];
  const {width, height, affine = [2, 0, 100, 0, -2, 200], pixelInterpretation = 'area'} = scene;
  const cellCount = width * height;
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH
  });
  const uint32ParameterBuffer = new GPUParameterBuffer(device, {
    id: 'words',
    format: 'uint32',
    length: GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH
  });
  const createInput = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, format, values.length);
  };
  const createState = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    length = values.length
  ) => {
    const buffer = createOutputBuffer(device, values.length);
    buffers.push(buffer);
    buffer.write(values);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };

  try {
    const positions = createState(
      'positions',
      'float32x2',
      initial.positions,
      initial.headings.length
    );
    const headings = createState('headings', 'float32', initial.headings);
    const trail = createState('trail', 'float32', initial.trail);
    const step = createState('step', 'uint32', Uint32Array.of(initial.step));
    const validity = createState('validity', 'uint32', new Uint32Array(cellCount).fill(17));
    const statusSentinel = Uint32Array.of(17);
    const iterationCount = createState('iteration-count', 'uint32', statusSentinel);
    const converged = createState('converged', 'uint32', statusSentinel);
    const iterationLimitReached = createState('iteration-limit', 'uint32', statusSentinel);
    const invalidCount = createState('invalid-count', 'uint32', statusSentinel);
    const mask = scene.mask && createInput('mask', 'uint32', scene.mask);
    const attractor = scene.attractor;
    graph.add(
      new GPUPhysarumNetwork({
        grid: {width, height, affine, pixelInterpretation},
        maximumSteps,
        parameters: parameterBuffer.importToGraph(graph),
        uint32Parameters: uint32ParameterBuffer.importToGraph(graph),
        state: {
          positions: positions.view,
          headings: headings.view,
          trail: {
            id: 'trail',
            format: 'float32',
            storage: {kind: 'buffer', values: trail.view},
            validity:
              scene.trailValidity && createInput('trail-validity', 'uint32', scene.trailValidity)
          },
          step: step.view
        },
        mask,
        attractor: attractor && {
          id: 'attractor',
          format: 'float32',
          scale: attractor.scale,
          offset: attractor.offset,
          noDataValue: attractor.noDataValue,
          storage: {kind: 'buffer', values: createInput('attractor', 'float32', attractor.values)},
          validity:
            attractor.validity && createInput('attractor-validity', 'uint32', attractor.validity)
        },
        output: {
          validity: validity.view,
          status: {
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view,
            invalidCount: invalidCount.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      await run(async (settings, stepCount, seed) => {
        parameterBuffer.write(getGPUPhysarumNetworkParameterValues(settings));
        uint32ParameterBuffer.write(getGPUPhysarumNetworkUint32ParameterValues({stepCount, seed}));
        submitGraph(device, compiled);
        return {
          positions: await readFloat32(positions.buffer),
          headings: await readFloat32(headings.buffer),
          trail: await readFloat32(trail.buffer),
          step: (await readUint32(step.buffer))[0],
          validity: await readUint32(validity.buffer),
          status: {
            iterationCount: (await readUint32(iterationCount.buffer))[0],
            converged: (await readUint32(converged.buffer))[0],
            iterationLimitReached: (await readUint32(iterationLimitReached.buffer))[0],
            invalidCount: (await readUint32(invalidCount.buffer))[0]
          }
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    parameterBuffer.destroy();
    uint32ParameterBuffer.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

type PhysarumReadback = {
  positions: number[];
  headings: number[];
  trail: number[];
  step: number;
  validity: number[];
  status: {
    iterationCount: number;
    converged: number;
    iterationLimitReached: number;
    invalidCount: number;
  };
};

// Absolute tolerances cover different GPU trigonometry and f32 gather order on these small scenes.
function expectClose(actual: number[], expected: Float32Array, tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index], `element ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `element ${index}`).toBe(true);
      expect(Math.abs(actual[index] - expected[index]), `element ${index}`).toBeLessThanOrEqual(
        tolerance
      );
    }
  }
}

function expectPositions(actual: number[], expected: Float32Array, movementDistance: number) {
  // WGSL permits absolute sin/cos error of 2^-11 on [-π, π]. Allow for f32 arithmetic too.
  expectClose(actual, expected, movementDistance * 2 ** -11 + 2e-5);
  expect(actual.map(Math.floor)).toEqual(Array.from(expected, Math.floor));
}

function expectState(
  actual: PhysarumReadback,
  expected: PhysarumCPUState,
  movementDistance: number
) {
  expectPositions(actual.positions, expected.positions, movementDistance);
  expectClose(actual.headings, expected.headings, 2e-5);
  expectClose(actual.trail, expected.trail, 1e-6);
  expect(actual.step).toBe(expected.step);
}

it('conserves colocated fixed-point deposits through the 3×3 mean before decay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {width: 3, height: 3};
  // A full 256-agent group and a partial group deposit into the same cell. 288 × 1/32 = 9.
  const initial = {
    positions: new Float32Array(576).fill(1.5),
    headings: new Float32Array(288),
    trail: new Float32Array(9),
    step: 0
  };
  const settings = {stepDistance: 0, rotationAngle: 0, depositAmount: 1 / 32, decay: 0.5};
  await withPhysarumGraph(device, scene, initial, 1, async replay => {
    const actual = await replay(settings, 1);
    const expected = advancePhysarumOnCPU(scene, initial, settings, 1);
    expectState(actual, expected.state, settings.stepDistance);
    expect(actual.validity).toEqual([...expected.validity]);
    expect(actual.trail).toEqual(Array<number>(9).fill(0.5));
    expect(actual.trail.reduce((sum, value) => sum + value)).toBe(4.5);
    expect(actual.status).toEqual({
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 0,
      invalidCount: 0
    });
  });
});

it('replays persistent state, mask and calibrated attractor with GPU-gated steps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {scene, initial} = createPhysarumTestScene();
  await withPhysarumGraph(device, scene, initial, 2, async replay => {
    const idle = await replay(PHYSARUM_TEST_SETTINGS, 0, 17);
    expectState(idle, initial, 0);
    expect(idle.validity).toEqual(Array<number>(scene.width * scene.height).fill(17));
    expect(idle.status).toEqual({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      invalidCount: 0
    });

    const expectedFirst = advancePhysarumOnCPU(scene, initial, PHYSARUM_TEST_SETTINGS, 1, 17);
    const first = await replay(PHYSARUM_TEST_SETTINGS, 1, 17);
    expectState(first, expectedFirst.state, PHYSARUM_TEST_SETTINGS.stepDistance);
    expect(first.validity).toEqual([...expectedFirst.validity]);
    expectPositions(
      first.positions.slice(0, 4),
      Float32Array.of(2.25, 3.25, 10.75, 8.75),
      PHYSARUM_TEST_SETTINGS.stepDistance
    );
    expect(first.headings[1]).toBe(PHYSARUM_BLOCKED_HEADING);
    expect(first.status).toEqual({
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 0,
      invalidCount: 2
    });

    // Reuse the compiled graph, alter shader parameters and ask for more than its budget.
    const settings = {...PHYSARUM_TEST_SETTINGS, stepDistance: 0, decay: 0.5};
    const expectedSecond = advancePhysarumOnCPU(scene, expectedFirst.state, settings, 2, 18);
    const second = await replay(settings, 7, 18);
    expectState(second, expectedSecond.state, PHYSARUM_TEST_SETTINGS.stepDistance);
    expect(second.validity).toEqual([...expectedSecond.validity]);
    expect(second.step).toBe(1);
    expect(second.status).toEqual({
      iterationCount: 2,
      converged: 0,
      iterationLimitReached: 1,
      invalidCount: 2
    });
    const idleAgain = await replay(settings, 0, 18);
    expect(idleAgain).toEqual({
      ...second,
      status: {iterationCount: 0, converged: 0, iterationLimitReached: 0, invalidCount: 0}
    });
  });
});

it('advances moving agents across split and uninterrupted submissions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {width: 40, height: 7};
  const initial = {
    positions: Float32Array.of(2.375, 2.5, 4.375, 4.5),
    headings: new Float32Array(2),
    trail: new Float32Array(scene.width * scene.height),
    step: 0
  };
  const settings = {stepDistance: 0.75, rotationAngle: 0, decay: 0.1};
  const stepCount = 32;
  const expected = advancePhysarumOnCPU(scene, initial, settings, stepCount).state;
  const getTrailStatistics = (trail: ArrayLike<number>) => {
    let mass = 0;
    let columnMoment = 0;
    for (let cell = 0; cell < trail.length; cell++) {
      mass += trail[cell];
      columnMoment += trail[cell] * ((cell % scene.width) + 0.5);
    }
    return {mass, meanColumn: columnMoment / mass};
  };
  const expectedStatistics = getTrailStatistics(expected.trail);
  expect(expectedStatistics.meanColumn).toBeGreaterThan(18);
  const expectLongRun = (actual: PhysarumReadback) => {
    expect(actual.step).toBe(stepCount);
    expectPositions(actual.positions, expected.positions, stepCount * settings.stepDistance);
    const statistics = getTrailStatistics(actual.trail);
    expect(statistics.mass).toBeCloseTo(expectedStatistics.mass, 4);
    expect(statistics.meanColumn).toBeCloseTo(expectedStatistics.meanColumn, 3);
  };
  await withPhysarumGraph(device, scene, initial, stepCount, async replayWhole => {
    const whole = await replayWhole(settings, stepCount);
    expectLongRun(whole);
    expect(whole.status.iterationCount).toBe(stepCount);
    await withPhysarumGraph(device, scene, initial, stepCount, async replaySplit => {
      const first = await replaySplit(settings, 2);
      const expectedFirst = advancePhysarumOnCPU(scene, initial, settings, 2).state;
      expectState(first, expectedFirst, 2 * settings.stepDistance);
      const split = await replaySplit(settings, stepCount - 2);
      expectLongRun(split);
      expect(split.status.iterationCount).toBe(stepCount - 2);
      expectPositions(
        split.positions,
        Float32Array.from(whole.positions),
        stepCount * settings.stepDistance
      );
      expectClose(split.headings, Float32Array.from(whole.headings), 2e-5);
    });
  });
});

it('deposits at the current cell after every blocked move', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {width: 1, height: 1};
  const initial = {
    positions: Float32Array.of(0.5, 0.5),
    headings: Float32Array.of(0),
    trail: Float32Array.of(0),
    step: 0
  };
  const settings = {sensorDistance: 0, stepDistance: 1, depositAmount: 1, decay: 0};
  await withPhysarumGraph(device, scene, initial, 3, async replay => {
    const actual = await replay(settings, 3, 23);
    expect(actual.positions).toEqual([...initial.positions]);
    expect(actual.trail[0]).toBeCloseTo(3, 6);
    expect(actual.status.invalidCount).toBe(0);
  });
});

it.each([
  {pixelInterpretation: 'area', expectedWorldPosition: [105, 195]},
  {pixelInterpretation: 'point', expectedWorldPosition: [100, 200]}
] as const)('maps the first cell center with a $pixelInterpretation affine', async ({
  pixelInterpretation,
  expectedWorldPosition
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 2,
    height: 1,
    affine: [10, 0, 100, 0, -10, 200],
    pixelInterpretation
  } as const;
  const initial = {
    positions: Float32Array.of(1.5, 0.5),
    headings: Float32Array.of(Math.PI),
    trail: new Float32Array(scene.width),
    step: 0
  };
  const settings = {sensorDistance: 0, rotationAngle: 0, stepDistance: 1};
  await withPhysarumGraph(device, scene, initial, 1, async replay => {
    const actual = await replay(settings, 1);
    expectPositions(actual.positions, Float32Array.of(0.5, 0.5), settings.stepDistance);
    const [column, row] = actual.positions;
    const offset = pixelInterpretation === 'point' ? 0.5 : 0;
    const [worldX, worldY] = getRasterRegionWorldCentroid(scene, column - offset, row - offset);
    expect(worldX).toBeCloseTo(expectedWorldPosition[0], 2);
    expect(worldY).toBeCloseTo(expectedWorldPosition[1], 2);
  });
});

it('preserves the steering trajectory under a large uniform attractor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {scene, initial, settings} = createPhysarumUniformAttractorScene();
  const withoutAttractor = {width: scene.width, height: scene.height};
  await withPhysarumGraph(device, withoutAttractor, initial, 2, async replayWithoutAttractor => {
    const first = await replayWithoutAttractor(settings, 1);
    expectPositions(first.positions, Float32Array.of(2.5, 3.25), settings.stepDistance);
    const second = await replayWithoutAttractor(settings, 1);
    await withPhysarumGraph(device, scene, initial, 2, async replayWithAttractor => {
      expect(await replayWithAttractor(settings, 1)).toEqual(first);
      expect(await replayWithAttractor(settings, 1)).toEqual(second);
    });
  });
});

it.each([
  {blockedSensorRow: 0, expectedRow: 3.25, heading: Math.PI / 2},
  {blockedSensorRow: 4, expectedRow: 1.75, heading: (3 * Math.PI) / 2}
])('turns toward the side tied with forward when sensor row $blockedSensorRow is blocked', async ({
  blockedSensorRow,
  expectedRow,
  heading
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {scene, initial} = createPhysarumTieScene(blockedSensorRow);
  await withPhysarumGraph(device, scene, initial, 1, async replay => {
    const actual = await replay(PHYSARUM_TEST_SETTINGS, 1);
    expectPositions(
      actual.positions,
      Float32Array.of(2.5, expectedRow),
      PHYSARUM_TEST_SETTINGS.stepDistance
    );
    expectClose(actual.headings, Float32Array.of(heading), 2e-5);
  });
});

it('keeps equivalent headings aligned through wide-angle sensing and movement', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const trail = new Float32Array(25);
  // Both headings must find the positive-side sensor due east, at angles 2π and 0.
  trail[4 + 2 * 5] = 4;
  const initial = {
    positions: Float32Array.of(2.65, 2.35, 2.65, 2.35),
    headings: Float32Array.of((3 * Math.PI) / 2, -Math.PI / 2),
    trail,
    step: 0
  };
  const settings = {...PHYSARUM_TEST_SETTINGS, rotationAngle: Math.PI / 4};
  const diagonalOffset = settings.stepDistance * Math.SQRT1_2;
  const expectedColumn = 2.65 + diagonalOffset;
  const expectedRow = 2.35 - diagonalOffset;
  await withPhysarumGraph(device, {width: 5, height: 5}, initial, 1, async replay => {
    const actual = await replay(settings, 1);
    expectPositions(
      actual.positions,
      Float32Array.of(expectedColumn, expectedRow, expectedColumn, expectedRow),
      settings.stepDistance
    );
    expectClose(actual.headings, Float32Array.of((7 * Math.PI) / 4, (7 * Math.PI) / 4), 2e-5);
  });
});

it('excludes the float32 attractor sentinel before calibrating the sensor value', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {scene, initial} = createPhysarumNoDataScene();
  await withPhysarumGraph(device, scene, initial, 1, async replay => {
    const actual = await replay(PHYSARUM_TEST_SETTINGS, 1);
    expectPositions(
      actual.positions,
      Float32Array.of(3.25, 2.5),
      PHYSARUM_TEST_SETTINGS.stepDistance
    );
    expectClose(actual.headings, Float32Array.of(0), 2e-5);
  });
});
