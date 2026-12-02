// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTerrainFlow,
  getGPUTerrainFlowParameterValues,
  GPU_TERRAIN_FLOW_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/hydrology/gpu-terrain-flow';
import {GPUTerrainStreamPowerErosion} from '../../../src/gpu-terrain/stream-power-erosion/gpu-terrain-stream-power-erosion';
import {
  getGPUTerrainStreamPowerErosionParameterValues,
  GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/stream-power-erosion/terrain-stream-power-erosion-parameters';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BRANCHING_TREE,
  CHAIN,
  computeStreamPowerReference,
  GEOGRAPHIC_THERMAL,
  LINEAR_UPLIFT_CANCELLATION,
  makeCone,
  makeSteadyTree,
  PARTIAL_BASINS,
  SIGNED_UPLIFT_CANCELLATION,
  STRONG_NONLINEAR_INCISION,
  THERMAL_CANCELLING_TRANSFERS,
  THERMAL_ONE_CUBIC_METER_LOSS,
  type StreamPowerFixture,
  WEAK_NONLINEAR_INCISION
} from './stream-power-oracle';

function createSimulation(device: Device, fixture: StreamPowerFixture, useTerrainFlow = false) {
  const {grid, cellSizeMode} = fixture;
  const graph = new GPUCommandGraph(device, {id: 'stream-power-test'});
  const buffers: Buffer[] = [];
  const cellCount = grid.width * grid.height;
  const createFloat = (name: string, length: number, initial?: readonly number[]) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    if (initial) buffer.write(Float32Array.from(initial));
    return {
      view: importGraphBuffer(graph, name, buffer, 'float32', length),
      read: () => readFloat32(buffer, length)
    };
  };
  const createWord = (name: string, length = 1, initial?: readonly number[]) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    const write = (values: readonly number[]) => buffer.write(Uint32Array.from(values));
    if (initial) write(initial);
    return {
      view: importGraphBuffer(graph, name, buffer, 'uint32', length),
      write,
      read: () => readUint32(buffer, length)
    };
  };
  const source = createFloat('source', cellCount, fixture.elevation);
  const mask = fixture.mask ? createWord('mask', cellCount, fixture.mask) : undefined;
  const elevation = makeGPURasterBand(source.view, grid, {validity: mask?.view});
  const directions = createWord(
    'directions',
    cellCount,
    useTerrainFlow ? fixture.directions.map(() => 0xfffffffe) : fixture.directions
  );
  const area = createFloat(
    'area',
    cellCount,
    useTerrainFlow ? fixture.drainageArea.map(() => NaN) : fixture.drainageArea
  );
  const result = createFloat('result', cellCount);
  const validity = createWord('validity', cellCount);
  const iterationCount = createWord('iteration-count');
  const converged = createWord('converged');
  const iterationLimitReached = createWord('iteration-limit');
  const statusValidity = createWord('status-validity');
  const massResidual = createFloat('mass-residual', 1);
  const pack = () =>
    getGPUTerrainStreamPowerErosionParameterValues(fixture.settings, grid, cellSizeMode);
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH,
    values: pack()
  });
  let flowParameters: GPUParameterBuffer<'float32'> | undefined;
  if (useTerrainFlow) {
    flowParameters = new GPUParameterBuffer(device, {
      id: 'flow-parameters',
      format: 'float32',
      length: GPU_TERRAIN_FLOW_PARAMETER_LENGTH,
      values: getGPUTerrainFlowParameterValues({}, grid)
    });
    graph.add(
      new GPUTerrainFlow({
        grid,
        cellSizeMode,
        elevation,
        parameters: flowParameters.importToGraph(graph),
        accumulationUnits: 'area',
        maximumAccumulationIterations: 8,
        output: {flowDirections: directions.view, accumulation: area.view}
      })
    );
  }
  graph.add(
    new GPUTerrainStreamPowerErosion({
      grid,
      cellSizeMode,
      elevation,
      flowDirections: directions.view,
      drainageArea: area.view,
      parameters: parameters.importToGraph(graph),
      maximumIterations: fixture.maximumIterations,
      output: {
        elevation: result.view,
        validity: validity.view,
        status: {
          iterationCount: iterationCount.view,
          converged: converged.view,
          iterationLimitReached: iterationLimitReached.view,
          validity: statusValidity.view,
          massResidual: massResidual.view
        }
      }
    })
  );
  const compiled = graph.compile();
  return {
    writeDirections: directions.write,
    readArea: area.read,
    readDirections: directions.read,
    pack,
    async run(values?: Float32Array) {
      if (values) parameters.write(values);
      submitGraph(device, compiled, undefined);
      return {
        elevation: await result.read(),
        validity: await validity.read(),
        iterationCount: (await iterationCount.read())[0],
        converged: (await converged.read())[0],
        iterationLimitReached: (await iterationLimitReached.read())[0],
        statusValidity: (await statusValidity.read())[0],
        massResidual: (await massResidual.read())[0]
      };
    },
    destroy() {
      compiled.destroy();
      flowParameters?.destroy();
      parameters.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

type GPUResult = Awaited<ReturnType<ReturnType<typeof createSimulation>['run']>>;

function expectNear(actual: number, expected: number, tolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

function expectMatchesOracle(actual: GPUResult, fixture: StreamPowerFixture, tolerance = 3e-5) {
  const expected = computeStreamPowerReference(fixture);
  expect(actual).toMatchObject({
    validity: [...expected.validity],
    iterationCount: expected.iterationCount,
    iterationLimitReached: expected.iterationLimitReached,
    converged: expected.converged,
    statusValidity: expected.statusValidity
  });
  expected.elevation.forEach((value, cell) => {
    if (expected.validity[cell]) expectNear(actual.elevation[cell], value, tolerance);
    else expect(actual.elevation[cell]).toBeNaN();
  });
  return expected;
}

async function runFixture(device: Device, fixture: StreamPowerFixture) {
  const simulation = createSimulation(device, fixture);
  try {
    return await simulation.run();
  } finally {
    simulation.destroy();
  }
}

it('matches analytical and CPU solutions on a branching, anisotropic, northward affine D8 tree', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const slopeExponent of [1, 2, 0.5, 4]) {
    const transient = {...BRANCHING_TREE, settings: {...BRANCHING_TREE.settings, slopeExponent}};
    const result = await runFixture(device, transient);
    expectMatchesOracle(result, transient);
    expect(result.massResidual).toBe(0);
  }
  for (const slopeExponent of [1, 2]) {
    const steady = makeSteadyTree(slopeExponent);
    const result = await runFixture(device, steady);
    expectMatchesOracle(result, steady);
    const {upliftRate, erodibility, areaExponent} = steady.settings;
    for (const [cell, receiver, distance] of [
      [0, 4, Math.sqrt(13)],
      [2, 4, Math.sqrt(13)],
      [4, 5, 2]
    ]) {
      const measuredSlope = (result.elevation[cell] - result.elevation[receiver]) / distance;
      const expectedSlope =
        (upliftRate / erodibility) ** (1 / slopeExponent) *
        steady.drainageArea[cell] ** (-areaExponent / slopeExponent);
      expectNear(measuredSlope, expectedSlope, 1e-5);
    }
  }
});

it('consumes D8 directions and area accumulation from GPUTerrainFlow in the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    ...CHAIN,
    grid: makeGPURasterMetadata({width: 3, height: 1, cellSize: [2, 3]}),
    drainageArea: [6, 12, 18],
    settings: {...CHAIN.settings, areaExponent: 1, erodibility: 0.5}
  };
  const simulation = createSimulation(device, fixture, true);
  try {
    const result = await simulation.run();
    expect(await simulation.readDirections()).toEqual(fixture.directions);
    expect(await simulation.readArea()).toEqual(fixture.drainageArea);
    expectMatchesOracle(result, fixture);
    expectNear(result.elevation[0], 4.9, 1e-6);
  } finally {
    simulation.destroy();
  }
});

it('publishes partial results at the budget and resets status after invalid input on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const fixture of [PARTIAL_BASINS, {...CHAIN, maximumIterations: 0}]) {
    const result = await runFixture(device, fixture);
    expectMatchesOracle(result, fixture);
    expect(result.iterationLimitReached).toBe(1);
  }
  const simulation = createSimulation(device, CHAIN);
  try {
    expectMatchesOracle(await simulation.run(), CHAIN, 1e-6);
    for (const directions of [
      [1, 1, 16],
      [1, 0xfffffffe, 0],
      [16, 1, 0]
    ]) {
      simulation.writeDirections(directions);
      const invalid = await simulation.run();
      expectMatchesOracle(invalid, {...CHAIN, directions});
      expect(invalid.massResidual).toBeNaN();
    }
    simulation.writeDirections(CHAIN.directions);
    const invalidParameters = simulation.pack();
    invalidParameters[8] = NaN;
    const invalid = await simulation.run(invalidParameters);
    expect(invalid.elevation).toEqual(CHAIN.elevation);
    expect(invalid).toMatchObject({
      statusValidity: 0,
      converged: 0,
      iterationLimitReached: 0,
      iterationCount: 0
    });
    expect(invalid.massResidual).toBeNaN();
    const restored = simulation.pack();
    restored[6] = 0.5;
    const result = await simulation.run(restored);
    expectMatchesOracle(result, {...CHAIN, settings: {...CHAIN.settings, erodibility: 0.5}});
    expect(result.statusValidity).toBe(1);
  } finally {
    simulation.destroy();
  }
});

it('preserves the repose cone and balances thermal transfers on uniform and geographic grids', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const fixture of [makeCone(1), makeCone(3), GEOGRAPHIC_THERMAL]) {
    const result = await runFixture(device, fixture);
    const expected = expectMatchesOracle(result, fixture, 5e-6);
    let measured = 0;
    let moved = 0;
    for (const [cell, height] of result.elevation.entries()) {
      if (!result.validity[cell]) continue;
      const volume = (height - fixture.elevation[cell]) * expected.cellArea(cell);
      measured += volume;
      moved += Math.abs(volume);
    }
    expectNear(result.massResidual, measured, 3e-6 * moved + 1e-6);
    expect(Math.abs(result.massResidual)).toBeLessThan(3e-6 * moved + 1e-5);
    if (fixture === GEOGRAPHIC_THERMAL) {
      expect(result.elevation[0]).toBeLessThan(fixture.elevation[0]);
      expect(result.elevation[2]).toBeGreaterThan(fixture.elevation[2]);
      expect(result.elevation[3]).toBeNaN();
    } else if (fixture.elevation[12] === 9) {
      expectNear(result.elevation[12], 9 - (8 + 8 * Math.sqrt(2)) / 16, 5e-6);
    } else {
      expectNear(result.elevation[12], 3, 5e-7);
    }
  }
});

it('gathers thermal transfers from the incised bed and excludes incision from its mass residual', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    ...CHAIN,
    settings: {...CHAIN.settings, talusAngle: 0, thermalRelaxation: 1}
  };
  const result = await runFixture(device, fixture);
  expectMatchesOracle(result, fixture);
  [6.28125, 3.03125, 0.1875].forEach((height, cell) => {
    expectNear(result.elevation[cell], height, 1e-6);
  });
  expectNear(result.massResidual, 0, 1e-6);
});

it('publishes a one cubic meter loss even when the opposite thermal transfers round alike', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runFixture(device, THERMAL_ONE_CUBIC_METER_LOSS);
  expectMatchesOracle(result, THERMAL_ONE_CUBIC_METER_LOSS);
  expect(result.elevation).toEqual([15, 1]);
  expect(result.massResidual).toBe(-1);
});

it('stores the exact small thermal deposit between large transfers of opposite signs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runFixture(device, THERMAL_CANCELLING_TRANSFERS);
  expectMatchesOracle(result, THERMAL_CANCELLING_TRANSFERS);
  expect(result.elevation[0]).toBe(2 ** -16);
});

it('incises a positive drop that survives cancellation by negative uplift', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const linear = await runFixture(device, SIGNED_UPLIFT_CANCELLATION);
  expectMatchesOracle(linear, SIGNED_UPLIFT_CANCELLATION);
  expect(linear.elevation).toEqual([-0.5, -1]);
  const nonlinearFixture = {
    ...SIGNED_UPLIFT_CANCELLATION,
    settings: {...SIGNED_UPLIFT_CANCELLATION.settings, slopeExponent: 2}
  };
  const nonlinear = await runFixture(device, nonlinearFixture);
  expectMatchesOracle(nonlinear, nonlinearFixture, 1e-6);
});

it('retains representable weak incision, weighted uplift, and small positive nonlinear roots', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weak = await runFixture(device, WEAK_NONLINEAR_INCISION);
  expectMatchesOracle(weak, WEAK_NONLINEAR_INCISION);
  const incision = -weak.elevation[0];
  expectNear(incision / 2 ** -14, 1, 1e-5);
  expectNear((incision - 2 ** -14 * (1 - incision / 4096) ** 2) / 2 ** -14, 0, 1e-5);

  const linear = await runFixture(device, LINEAR_UPLIFT_CANCELLATION);
  expectMatchesOracle(linear, LINEAR_UPLIFT_CANCELLATION);
  expectNear(linear.elevation[0], 2 ** -12, 2 ** -35);

  const strong = await runFixture(device, STRONG_NONLINEAR_INCISION);
  expectMatchesOracle(strong, STRONG_NONLINEAR_INCISION);
  const smallRoot = strong.elevation[0];
  expectNear(smallRoot / 2 ** -100, 1, 2e-5);
  expectNear(smallRoot + 2 ** 50 * Math.sqrt(smallRoot), 1, 1e-5);
});

it.each([
  ['uniform', {...CHAIN, mask: [0, 0, 0]}, 1e8],
  [
    'geographic',
    {
      ...CHAIN,
      grid: makeGPURasterMetadata({width: 1, height: 1, origin: [0, 0.5]}),
      cellSizeMode: 'geographic',
      elevation: [0],
      mask: [0],
      directions: [0],
      drainageArea: [1]
    },
    1000
  ],
  [
    'geographic spacing at the equator between row centers',
    {
      ...CHAIN,
      grid: makeGPURasterMetadata({
        width: 1,
        height: 2,
        cellSize: [1, 60],
        origin: [0, 60]
      }),
      cellSizeMode: 'geographic',
      elevation: [0, 0],
      mask: [0, 0],
      directions: [0, 0],
      drainageArea: [1, 1]
    },
    95
  ]
] satisfies [
  string,
  StreamPowerFixture,
  number
][])('validates packed %s when every elevation is masked', async (_label, fixture, columnSpacing) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, fixture);
  try {
    const validParameters = simulation.pack();
    const valid = await simulation.run();
    expectMatchesOracle(valid, fixture);
    expect(valid.massResidual).toBe(0);

    const invalidParameters = validParameters.slice();
    invalidParameters[0] = columnSpacing;
    const invalid = await simulation.run(invalidParameters);
    expect(invalid).toMatchObject({
      elevation: fixture.elevation.map(() => NaN),
      validity: fixture.mask,
      iterationCount: 0,
      iterationLimitReached: 0,
      converged: 0,
      statusValidity: 0
    });
    expect(invalid.massResidual).toBeNaN();

    const restored = await simulation.run(validParameters);
    expectMatchesOracle(restored, fixture);
    expect(restored.massResidual).toBe(0);
  } finally {
    simulation.destroy();
  }
});

it('disarms later level dispatches after a deeper basin was processed on the previous submission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    ...CHAIN,
    grid: makeGPURasterMetadata({width: 5, height: 1}),
    elevation: [10, 8, 6, 4, 0],
    directions: [1, 1, 1, 1, 0],
    drainageArea: [1, 2, 3, 4, 5],
    maximumIterations: 5
  };
  const simulation = createSimulation(device, fixture);
  try {
    expectMatchesOracle(await simulation.run(), fixture);
    const outlets = [0, 0, 0, 0, 0];
    simulation.writeDirections(outlets);
    expectMatchesOracle(await simulation.run(), {...fixture, directions: outlets});
    simulation.writeDirections(fixture.directions);
    expectMatchesOracle(await simulation.run(), fixture);
  } finally {
    simulation.destroy();
  }
});

it('gates an additional level when only the second reduction workgroup contains a ready cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    ...CHAIN,
    grid: makeGPURasterMetadata({width: 257, height: 1}),
    elevation: [...new Array<number>(255).fill(NaN), 10, 0],
    directions: [...new Array<number>(255).fill(0xffffffff), 1, 0],
    drainageArea: [...new Array<number>(255).fill(NaN), 1, 2],
    maximumIterations: 2
  };
  const result = await runFixture(device, fixture);
  expectMatchesOracle(result, fixture);
  expect(result.iterationCount).toBe(2);
  expect(result.iterationLimitReached).toBe(0);
  expect(result.converged).toBe(1);
  expectNear(result.elevation[255], 5, 1e-6);
  expect(result.elevation[256]).toBe(0);
});
