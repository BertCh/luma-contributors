// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  getRasterGridGeoreference,
  getRasterGroundCellSize,
  type GPURasterCellSizeMode
} from '../../../src/analysis-core/contracts/raster-grid';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUTerrainHydraulicErosion} from '../../../src/gpu-terrain/hydraulic-erosion/gpu-terrain-hydraulic-erosion';
import {
  getGPUTerrainHydraulicErosionParameterValues,
  GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH,
  type GPUTerrainHydraulicErosionSettings
} from '../../../src/gpu-terrain/hydraulic-erosion/terrain-hydraulic-erosion-parameters';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeHydraulicErosion,
  DIAGONAL_REMAP_INPUT,
  EROSION_TEST_SETTINGS,
  SMALL_CAPACITY_INPUT,
  SMALL_INFLOW_INPUT,
  SYMMETRIC_DRAIN_INPUT,
  type ErosionOracleInput
} from './hydraulic-erosion-oracle';

function createSimulation(
  device: Device,
  input: ErosionOracleInput,
  grid: GPURasterMetadata = makeGPURasterMetadata({
    width: input.width,
    height: input.height,
    cellSize: input.spacing(0.5)
  }),
  cellSizeMode: GPURasterCellSizeMode = 'uniform',
  massTolerance = 0.001
) {
  const graph = new GPUCommandGraph(device, {id: 'hydraulic-erosion-test'});
  const buffers: Buffer[] = [];
  const count = grid.width * grid.height;
  function createFloat(name: string, length: number, initial?: readonly number[]) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    if (initial) buffer.write(Float32Array.from(initial));
    return {
      view: importGraphBuffer(graph, name, buffer, 'float32', length),
      read: () => readFloat32(buffer, length)
    };
  }
  function createWord(name: string, length = 1, initial?: readonly number[]) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    if (initial) buffer.write(Uint32Array.from(initial));
    return {
      view: importGraphBuffer(graph, name, buffer, 'uint32', length),
      read: () => readUint32(buffer, length)
    };
  }
  const bed = createFloat('bed', count, input.elevation);
  const water = createFloat('water', count, input.waterDepth);
  const sediment = createFloat('sediment', count, input.sediment);
  const flux = createFloat('flux', 4 * count, input.outflowFlux);
  const velocity = createFloat('velocity', 2 * count, input.velocity);
  const mask = input.mask ? createWord('mask', count, input.mask) : undefined;
  const elevation = makeGPURasterBand(bed.view, grid, {validity: mask?.view});
  const complete = createWord('complete');
  const approximation = createWord('approximation');
  const iterations = createWord('iterations');
  const validity = createWord('validity');
  const massBalanceExceeded = createWord('mass-exceeded');
  const initialMaterial = createFloat('initial-material', 1);
  const storedMaterial = createFloat('stored-material', 1);
  const outflow = createFloat('outflow', 1);
  const residual = createFloat('residual', 1);
  const pack = (settings: GPUTerrainHydraulicErosionSettings) =>
    getGPUTerrainHydraulicErosionParameterValues(
      {...input, massTolerance, ...settings},
      grid,
      cellSizeMode
    );
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH,
    values: pack({})
  });
  graph.add(
    new GPUTerrainHydraulicErosion({
      grid,
      cellSizeMode,
      boundary: input.boundary,
      stepCount: input.stepCount,
      thermalErosion: input.thermalErosion,
      parameters: parameters.importToGraph(graph),
      output: {
        elevation,
        waterDepth: water.view,
        sediment: sediment.view,
        outflowFlux: flux.view,
        velocity: velocity.view,
        status: {
          complete: complete.view,
          approximation: approximation.view,
          iterationCount: iterations.view,
          validity: validity.view,
          massBalanceExceeded: massBalanceExceeded.view,
          massBalance: {
            initialMaterial: initialMaterial.view,
            storedMaterial: storedMaterial.view,
            outflow: outflow.view,
            residual: residual.view
          }
        }
      }
    })
  );
  const compiled = graph.compile();
  return {
    pack,
    async run(settings?: Float32Array) {
      if (settings) parameters.write(settings);
      submitGraph(device, compiled, undefined);
      return {
        elevation: await bed.read(),
        waterDepth: await water.read(),
        sediment: await sediment.read(),
        outflowFlux: await flux.read(),
        velocity: await velocity.read(),
        complete: (await complete.read())[0],
        validity: (await validity.read())[0],
        approximation: (await approximation.read())[0],
        iterationCount: (await iterations.read())[0],
        massBalanceExceeded: (await massBalanceExceeded.read())[0],
        massBalance: {
          initialMaterial: (await initialMaterial.read())[0],
          storedMaterial: (await storedMaterial.read())[0],
          outflow: (await outflow.read())[0],
          residual: (await residual.read())[0]
        }
      };
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

type ErosionResult = Awaited<ReturnType<ReturnType<typeof createSimulation>['run']>>;

function expectNear(
  actual: number,
  expected: number,
  absoluteTolerance: number,
  relativeTolerance = 0,
  field?: string
) {
  expect(Number.isFinite(actual), field).toBe(true);
  expect(Math.abs(actual - expected), field).toBeLessThanOrEqual(
    absoluteTolerance + Math.abs(expected) * relativeTolerance
  );
}

function compareToOracle(
  actual: ErosionResult,
  expected: ReturnType<typeof computeHydraulicErosion>,
  stepCount: number
) {
  for (const name of ['elevation', 'waterDepth', 'sediment', 'outflowFlux', 'velocity'] as const) {
    expect(actual[name]).toHaveLength(expected[name].length);
    for (const [index, value] of expected[name].entries()) {
      if (Number.isNaN(value)) {
        expect(actual[name][index], `${name}[${index}]`).toBeNaN();
      } else {
        expectNear(actual[name][index], value, 2e-6, 3e-5, `${name}[${index}]`);
      }
    }
  }
  for (const name of ['initialMaterial', 'storedMaterial', 'outflow', 'residual'] as const) {
    expectNear(
      actual.massBalance[name],
      expected.massBalance[name],
      5e-5,
      1e-5,
      `massBalance.${name}`
    );
  }
  expect(actual.iterationCount).toBe(stepCount);
  expect(actual.approximation).toBe(1);
  expect(actual.validity).toBe(1);
  expect(actual.complete).toBe(1);
  expect(actual.massBalanceExceeded).toBe(0);
}

it('preserves a dry flat and limits downhill water and sediment to the available donor material', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base: ErosionOracleInput = {
    ...EROSION_TEST_SETTINGS,
    width: 2,
    height: 1,
    spacing: () => [1, 1],
    elevation: [1, 1],
    waterDepth: [0, 0],
    sediment: [0, 0]
  };
  for (const input of [
    base,
    {...base, elevation: [1, 0], waterDepth: [0.1, 0], sediment: [0.3, 0]}
  ]) {
    const simulation = createSimulation(device, input);
    try {
      compareToOracle(await simulation.run(), computeHydraulicErosion(input), 1);
    } finally {
      simulation.destroy();
    }
  }
});

it('exports sediment through symmetric outer flow even with zero centered velocity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: ErosionOracleInput = {
    ...EROSION_TEST_SETTINGS,
    width: 1,
    height: 1,
    spacing: () => [1, 1],
    elevation: [2],
    waterDepth: [0.1],
    sediment: [0.3],
    boundary: 'open'
  };
  const simulation = createSimulation(device, input);
  try {
    const actual = await simulation.run();
    compareToOracle(actual, computeHydraulicErosion(input), 1);
    expectNear(actual.massBalance.outflow, 0.3, 2e-6);
    expectNear(actual.sediment[0], 0, 2e-6);
  } finally {
    simulation.destroy();
  }
});

it('matches coupled exchange, forward remapping and thermal relaxation on a geographic grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({
    width: 4,
    height: 3,
    cellSize: [0.00002, 0.000012],
    origin: [7, 58]
  });
  const input: ErosionOracleInput = {
    ...EROSION_TEST_SETTINGS,
    width: grid.width,
    height: grid.height,
    spacing: row =>
      getRasterGroundCellSize('geographic', getRasterGridGeoreference(grid), row, grid.height),
    elevation: [2.5, 1.0, 0.4, 0.2, 2.6, 0.9, -50, 0.1, 2.0, 0.6, 0.3, NaN],
    waterDepth: [0.22, 0.08, 0.03, 0.09, 0.12, 0.17, -3, 0.04, 0.01, 0.12, 0.04, -2],
    sediment: [0, 0.2, 0.03, 0.06, 0.25, 0.03, -2, 0, 0.02, 0, 0.1, -1],
    mask: [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1],
    stepCount: 3,
    timeStep: 0.08,
    pipeArea: 0.25,
    rainfallRate: 0.1,
    evaporationRate: 0.17,
    sedimentCapacity: 0.35,
    dissolutionRate: 0.7,
    depositionRate: 0.9,
    thermalErosion: true
  };
  const simulation = createSimulation(device, input, grid, 'geographic');
  try {
    const first = await simulation.run();
    compareToOracle(first, computeHydraulicErosion(input), input.stepCount);
    expectNear(first.massBalance.residual, 0, 5e-5);
    expect(first.elevation[6]).toBe(-50);
    expect(first.waterDepth[6]).toBe(-3);
    expect(first.elevation[11]).toBeNaN();

    const invalid = simulation.pack({});
    invalid[4] = 0;
    const stopped = await simulation.run(invalid);
    expect(stopped.complete).toBe(0);
    expect(stopped.validity).toBe(0);
    expect(stopped.iterationCount).toBe(0);
    expect(stopped.massBalanceExceeded).toBe(0);
    expect(stopped.elevation).toEqual(first.elevation);
    expect(stopped.waterDepth).toEqual(first.waterDepth);
    expect(stopped.sediment).toEqual(first.sediment);
    expect(stopped.outflowFlux).toEqual(first.outflowFlux);
    expect(stopped.velocity).toEqual(first.velocity);

    const replay = {
      ...input,
      rainfallRate: 0.2,
      elevation: [...first.elevation],
      waterDepth: [...first.waterDepth],
      sediment: [...first.sediment],
      outflowFlux: [...first.outflowFlux],
      velocity: [...first.velocity]
    };
    const resumed = await simulation.run(simulation.pack({rainfallRate: replay.rainfallRate}));
    compareToOracle(resumed, computeHydraulicErosion(replay), input.stepCount);
    expectNear(resumed.massBalance.initialMaterial, first.massBalance.storedMaterial, 5e-5);
  } finally {
    simulation.destroy();
  }
});

it('measures a float32 bed write that loses the exchanged sediment in rounding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: ErosionOracleInput = {
    ...EROSION_TEST_SETTINGS,
    width: 1,
    height: 1,
    spacing: () => [1, 1],
    elevation: [2 ** 24],
    waterDepth: [0],
    sediment: [0.25],
    depositionRate: 2
  };
  const simulation = createSimulation(device, input);
  try {
    const actual = await simulation.run();
    expect([...actual.elevation]).toEqual(input.elevation);
    expect([...actual.sediment]).toEqual([0]);
    expect(actual.iterationCount).toBe(1);
    expect(actual.validity).toBe(1);
    expect(actual.complete).toBe(0);
    expect(actual.massBalanceExceeded).toBe(1);
    expectNear(actual.massBalance.residual, -0.25, 1e-7);
  } finally {
    simulation.destroy();
  }
});

it('keeps the previous state for zero steps and refuses an overflowing trial before committing it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: ErosionOracleInput = {
    ...EROSION_TEST_SETTINGS,
    width: 1,
    height: 1,
    spacing: () => [1e9, 1e9],
    elevation: [1],
    waterDepth: [1e30],
    sediment: [0.25],
    outflowFlux: [0, 0, 0, 0],
    velocity: [3, 4]
  };
  const sample = (stepCount: number) => createSimulation(device, {...input, stepCount});
  for (const stepCount of [0, 2]) {
    const simulation = sample(stepCount);
    try {
      const actual = await simulation.run();
      expect(actual.complete).toBe(stepCount === 0 ? 1 : 0);
      expect(actual.validity).toBe(stepCount === 0 ? 1 : 0);
      expect(actual.approximation).toBe(1);
      expect(actual.iterationCount).toBe(0);
      expect(actual.massBalanceExceeded).toBe(0);
      expectNear(actual.massBalance.initialMaterial, 1.25e18, 0, 1e-6);
      expectNear(actual.massBalance.storedMaterial, 1.25e18, 0, 1e-6);
      expectNear(actual.massBalance.residual, 0, 0);
      expect([...actual.elevation]).toEqual(input.elevation);
      expect([...actual.waterDepth]).toEqual([Math.fround(input.waterDepth[0])]);
      expect([...actual.sediment]).toEqual(input.sediment);
      expect([...actual.outflowFlux]).toEqual(input.outflowFlux);
      expect([...actual.velocity]).toEqual(input.velocity);
    } finally {
      simulation.destroy();
    }
  }
});

it('remaps a fractional diagonal displacement and returns the share aimed at a masked cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const input of [DIAGONAL_REMAP_INPUT, {...DIAGONAL_REMAP_INPUT, mask: [1, 1, 1, 0]}]) {
    const simulation = createSimulation(device, input);
    try {
      compareToOracle(await simulation.run(), computeHydraulicErosion(input), 1);
    } finally {
      simulation.destroy();
    }
  }
});

it('detects material loss locally and through global signed cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const width of [1, 257]) {
    const lossCell = width - 1;
    const initial = Array<number>(width).fill(0);
    if (width > 1) {
      initial[0] = 2 ** 90;
      initial[1] = -(2 ** 90);
    }
    initial[lossCell] = 2 ** -26;
    const sediment = Array<number>(width).fill(0);
    sediment[lossCell] = 1;
    const simulation = createSimulation(device, {
      ...EROSION_TEST_SETTINGS,
      width,
      height: 1,
      spacing: () => [1024, 1024],
      elevation: initial,
      waterDepth: Array<number>(width).fill(0),
      sediment,
      depositionRate: 2
    });
    try {
      const actual = await simulation.run();
      const expected = [...initial];
      expected[lossCell] = 1;
      expect([...actual.elevation]).toEqual(expected);
      expect([...actual.sediment]).toEqual(Array<number>(width).fill(0));
      expect(actual.massBalance.initialMaterial).toBe(2 ** 20);
      expect(actual.massBalance.storedMaterial).toBe(2 ** 20);
      expect(actual.massBalance.residual).toBe(-0.015625);
      expect(actual.iterationCount).toBe(1);
      expect(actual.validity).toBe(1);
      expect(actual.massBalanceExceeded).toBe(1);
      expect(actual.complete).toBe(0);
    } finally {
      simulation.destroy();
    }
  }
});

it('routes sediment through symmetric draining faces across adjacent float32 rates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const rate of [0.25, 0.25 - 2 ** -26]) {
    const input = {
      ...SYMMETRIC_DRAIN_INPUT,
      outflowFlux: SYMMETRIC_DRAIN_INPUT.outflowFlux.map(value => (value ? rate : 0))
    };
    const simulation = createSimulation(device, input);
    try {
      const actual = await simulation.run();
      expect([...actual.waterDepth]).toEqual([0, rate, 0, rate, 1 - 4 * rate, rate, 0, rate, 0]);
      expect([...actual.velocity.slice(8, 10)]).toEqual([0, 0]);
      expect(actual.sediment[4]).toBeLessThan(2 ** -20);
      for (const cell of [1, 3, 5, 7]) {
        expectNear(actual.sediment[cell], 0.25, 2 ** -22);
      }
      compareToOracle(actual, computeHydraulicErosion(input), 1);
    } finally {
      simulation.destroy();
    }
  }
});

it('delivers a representable water volume even when the common limiter scale underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const depth = 2 ** -30;
  const input: ErosionOracleInput = {
    ...EROSION_TEST_SETTINGS,
    width: 2,
    height: 1,
    spacing: () => [1, 1],
    elevation: [0, 0],
    waterDepth: [depth, 0],
    sediment: [0, 0],
    outflowFlux: [2 ** 121, 0, 0, 0, 0, 0, 0, 0],
    pipeArea: 0,
    timeStep: 1
  };
  const simulation = createSimulation(device, input);
  try {
    const actual = await simulation.run();
    expect([...actual.waterDepth]).toEqual([0, depth]);
    expect(actual.outflowFlux[0]).toBe(depth);
    expect(actual.complete).toBe(1);
  } finally {
    simulation.destroy();
  }
});

it('preserves the forward bilinear weight of a 2^-26 cell displacement', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: ErosionOracleInput = {
    ...EROSION_TEST_SETTINGS,
    width: 2,
    height: 1,
    spacing: () => [1, 1],
    elevation: [0, 0],
    waterDepth: [1, 1],
    sediment: [2 ** 26, 0],
    outflowFlux: [2 ** -25, 0, 0, 0, 0, 0, 0, 0],
    pipeArea: 0,
    timeStep: 1
  };
  const simulation = createSimulation(device, input, undefined, 'uniform', 0);
  try {
    const actual = await simulation.run();
    expectNear(actual.velocity[0], 2 ** -26, 0, 2e-6);
    expectNear(actual.sediment[1], 1, 2e-6);
    expectNear(actual.massBalance.residual, 1, 2e-6);
    expect(actual.validity).toBe(1);
    expect(actual.massBalanceExceeded).toBe(1);
  } finally {
    simulation.destroy();
  }
});

it('accumulates tiny deposition on the bed and reports suspension rounding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: ErosionOracleInput = {
    ...EROSION_TEST_SETTINGS,
    width: 1,
    height: 1,
    spacing: () => [1, 1],
    elevation: [0],
    waterDepth: [0],
    sediment: [1],
    timeStep: 1,
    stepCount: 64,
    depositionRate: 2 ** -26
  };
  const simulation = createSimulation(device, input, undefined, 'uniform', 0);
  try {
    const actual = await simulation.run();
    expect(actual.elevation[0]).toBe(2 ** -20);
    expect(actual.sediment[0]).toBe(1);
    expect(actual.massBalance.residual).toBe(2 ** -20);
    expect(actual.iterationCount).toBe(input.stepCount);
    expect(actual.validity).toBe(1);
    expect(actual.massBalanceExceeded).toBe(1);
    expect(actual.complete).toBe(0);
  } finally {
    simulation.destroy();
  }
});

it('routes distinct pipe lanes in raster-axis order on north-increasing and rotated grids', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {
    ...SYMMETRIC_DRAIN_INPUT,
    sediment: Array<number>(9).fill(0),
    outflowFlux: [
      ...Array<number>(16).fill(0),
      1 / 16,
      2 / 16,
      3 / 16,
      4 / 16,
      ...Array<number>(16).fill(0)
    ]
  };
  const northIncreasing = makeGPURasterMetadata({width: 3, height: 3, rowDirection: 'north'});
  const axisComponent = Math.SQRT1_2;
  const rotated: GPURasterMetadata = {
    ...northIncreasing,
    affine: [axisComponent, -axisComponent, 0, axisComponent, axisComponent, 0]
  };
  for (const grid of [northIncreasing, rotated]) {
    const simulation = createSimulation(device, input, grid);
    try {
      const actual = await simulation.run();
      expect([...actual.waterDepth]).toEqual([0, 4 / 16, 0, 3 / 16, 6 / 16, 1 / 16, 0, 2 / 16, 0]);
      expect(actual.complete).toBe(1);
    } finally {
      simulation.destroy();
    }
  }
});

it('approaches the fine-step GPU solution for water and sediment at equal duration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const results: ErosionResult[] = [];
  for (const stepCount of [4, 8, 16]) {
    const input: ErosionOracleInput = {
      ...EROSION_TEST_SETTINGS,
      width: 3,
      height: 1,
      spacing: () => [1, 1],
      elevation: [0.65, 0.3, 0],
      waterDepth: [0.5, 0.5, 0.5],
      sediment: [0.2, 0, 0],
      pipeArea: 0.05,
      depositionRate: 0.2,
      timeStep: 1 / stepCount,
      stepCount
    };
    const simulation = createSimulation(device, input);
    try {
      const actual = await simulation.run();
      compareToOracle(actual, computeHydraulicErosion(input), stepCount);
      expect(actual.waterDepth[0]).toBeLessThan(0.45);
      expect(actual.waterDepth[2]).toBeGreaterThan(0.55);
      expect(actual.elevation[0]).toBeGreaterThan(0.68);
      expect(actual.sediment[1]).toBeGreaterThan(0.01);
      expectNear(
        actual.waterDepth.reduce((total, depth) => total + depth, 0),
        1.5,
        2e-6
      );
      expectNear(actual.massBalance.residual, 0, 2e-6);
      results.push(actual);
    } finally {
      simulation.destroy();
    }
  }
  const [coarse, halfStep, reference] = results;
  for (const [field, cell] of [
    ['waterDepth', 0],
    ['elevation', 0],
    ['sediment', 1]
  ] as const) {
    expect(Math.abs(halfStep[field][cell] - reference[field][cell]), field).toBeLessThan(
      Math.abs(coarse[field][cell] - reference[field][cell])
    );
  }
});

it('keeps the 2^-26 inflow after the middle cell sends all of its old water', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, SMALL_INFLOW_INPUT);
  try {
    const actual = await simulation.run();
    expect([...actual.waterDepth]).toEqual([0, 2 ** -26, 1]);
    compareToOracle(actual, computeHydraulicErosion(SMALL_INFLOW_INPUT), 1);
  } finally {
    simulation.destroy();
  }
});

it('carries the positive full-deposition capacity through a known remap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, SMALL_CAPACITY_INPUT);
  try {
    const actual = await simulation.run();
    expect(actual.sediment[0]).toBe(0);
    expectNear(actual.sediment[1], 2 ** -25 * Math.SQRT1_2, 1e-13);
    compareToOracle(actual, computeHydraulicErosion(SMALL_CAPACITY_INPUT), 1);
  } finally {
    simulation.destroy();
  }
});

it('publishes a representable zero-step ledger even when unscaled material exceeds float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, {
    ...EROSION_TEST_SETTINGS,
    width: 1,
    height: 1,
    spacing: () => [0.5, 0.5],
    elevation: [2 ** 127],
    waterDepth: [0],
    sediment: [2 ** 127],
    stepCount: 0
  });
  try {
    const actual = await simulation.run();
    expect(actual.massBalance).toEqual({
      initialMaterial: 2 ** 126,
      storedMaterial: 2 ** 126,
      outflow: 0,
      residual: 0
    });
    expect(actual.iterationCount).toBe(0);
    expect(actual.validity).toBe(1);
    expect(actual.complete).toBe(1);
  } finally {
    simulation.destroy();
  }
});

it('commits the first step and rejects a later volume overflow in both one-level and multi-level reductions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const width of [2, 257]) {
    const receiver = width - 1;
    const donor = receiver - 1;
    const waterDepth = Array<number>(width).fill(0);
    waterDepth[donor] = 2 ** 67;
    waterDepth[receiver] = 2 ** 67;
    const outflowFlux = Array<number>(4 * width).fill(0);
    outflowFlux[4 * donor] = 2 ** 127;
    const input: ErosionOracleInput = {
      ...EROSION_TEST_SETTINGS,
      width,
      height: 1,
      spacing: () => [2 ** 30, 2 ** 30],
      elevation: Array<number>(width).fill(1),
      waterDepth,
      sediment: Array<number>(width).fill(0),
      outflowFlux,
      pipeArea: 0,
      timeStep: 1,
      stepCount: 1
    };
    const singleStep = createSimulation(device, input);
    const secondFails = createSimulation(device, {...input, stepCount: 2});
    try {
      const accepted = await singleStep.run();
      expect(accepted.iterationCount).toBe(1);
      expect(accepted.complete).toBe(1);
      expect(accepted.waterDepth[donor]).toBe(0);
      expect(accepted.waterDepth[receiver]).toBe(2 ** 68);
      const stopped = await secondFails.run();
      expect(stopped.iterationCount).toBe(1);
      expect(stopped.validity).toBe(0);
      expect(stopped.complete).toBe(0);
      expect(stopped.approximation).toBe(1);
      for (const field of [
        'elevation',
        'waterDepth',
        'sediment',
        'outflowFlux',
        'velocity'
      ] as const) {
        expect(stopped[field], field).toEqual(accepted[field]);
      }
      expect(stopped.massBalance).toEqual(accepted.massBalance);
    } finally {
      secondFails.destroy();
      singleStep.destroy();
    }
  }
});
