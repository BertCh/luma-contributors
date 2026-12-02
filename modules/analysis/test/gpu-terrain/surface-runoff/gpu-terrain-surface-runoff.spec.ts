// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUTerrainSurfaceRunoff,
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  type GPUTerrainSurfaceRunoffSettings
} from '../../../src/gpu-terrain/surface-runoff';
import type {GPURasterCellSizeMode} from '../../../src/analysis-core/contracts/raster-grid';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  makeGPURasterBand,
  makeGPURasterMetadata,
  type GPURasterMetadataOptions
} from '../../../src/raster-analysis/raster-grid';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {computeSurfaceRunoff, type RunoffOracleInput} from './terrain-surface-runoff-oracle';

const BASE = {
  timeStep: 0.1,
  courantFactor: 0.5,
  rainfallRate: 0,
  manningRoughness: 0,
  infiltrationRate: 0,
  dryDepth: 1e-5,
  stepCount: 1
} as const;

const MASS_FIELDS = [
  'initialStorage',
  'rainIn',
  'infiltrationLoss',
  'outflow',
  'stored',
  'residual'
] as const;

function createSimulation(
  device: Device,
  input: RunoffOracleInput,
  options: {
    grid?: Pick<GPURasterMetadataOptions, 'cellSize' | 'origin' | 'rowDirection'>;
    cellSizeMode?: GPURasterCellSizeMode;
    elevationCalibration?: {
      raw: readonly number[];
      format?: 'float32' | 'uint32' | 'sint32';
      scale: number;
      offset: number;
      noDataValue?: number;
    };
    rainCalibration?: {raw: readonly number[]; scale: number; offset: number; noDataValue: number};
  } = {}
) {
  const {width, height, depth, faceDischarge, maximumDepth} = input;
  const cellCount = width * height;
  const faceCount = getGPUTerrainSurfaceRunoffFaceCount(width, height);
  const grid = makeGPURasterMetadata({width, height, cellSize: input.spacing[0], ...options.grid});
  const graph = new GPUCommandGraph(device, {id: 'surface-runoff-test'});
  const buffers: Buffer[] = [];
  function allocate<Format extends 'float32' | 'uint32' | 'sint32'>(
    id: string,
    format: Format,
    length: number,
    initial?: readonly number[]
  ) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    if (initial) {
      const ArrayType = {float32: Float32Array, uint32: Uint32Array, sint32: Int32Array}[format];
      buffer.write(ArrayType.from(initial));
    }
    return {
      view: importGraphBuffer(graph, id, buffer, format, length),
      buffer,
      read: () => (format === 'float32' ? readFloat32(buffer, length) : readUint32(buffer, length))
    };
  }
  const depthBuffer = allocate('depth', 'float32', cellCount, depth);
  const depthRemainder = allocate('remainder', 'float32', cellCount, input.depthRemainder);
  const dischargeBuffer = allocate('discharge', 'float32', faceCount, faceDischarge);
  const maximumBuffer = allocate('maximum-depth', 'float32', cellCount, maximumDepth);
  const velocity = allocate('velocity', 'float32', cellCount);
  const validity = allocate('valid-cells', 'uint32', cellCount);
  const count = allocate('steps', 'uint32', 1);
  const complete = allocate('complete', 'uint32', 1);
  const approximation = allocate('approximation', 'uint32', 1);
  const statusValidity = allocate('valid-status', 'uint32', 1);
  const cflExceeded = allocate('cfl-overrun', 'uint32', 1);
  const simulatedTime = allocate('simulated-time', 'float32', 1);
  const duration = allocate('step-duration', 'float32', 1);
  const mass = {
    initialStorage: allocate('initial-storage', 'float32', 1),
    rainIn: allocate('rain-in', 'float32', 1),
    infiltrationLoss: allocate('infiltration-loss', 'float32', 1),
    outflow: allocate('outflow', 'float32', 1),
    stored: allocate('stored', 'float32', 1),
    residual: allocate('residual', 'float32', 1)
  };
  const elevationCalibration = options.elevationCalibration;
  const elevation = makeGPURasterBand(
    allocate(
      'elevation',
      elevationCalibration?.format ?? 'float32',
      cellCount,
      elevationCalibration?.raw ?? input.elevation
    ).view,
    grid,
    {
      id: 'elevation',
      scale: elevationCalibration?.scale,
      offset: elevationCalibration?.offset,
      noDataValue: elevationCalibration?.noDataValue,
      validity: input.mask ? allocate('mask', 'uint32', cellCount, input.mask).view : undefined
    }
  );
  const calibration = options.rainCalibration;
  const rainValues = calibration?.raw ?? input.rain;
  const rainfall =
    rainValues &&
    makeGPURasterBand(allocate('rainfall', 'float32', cellCount, rainValues).view, grid, {
      id: 'rainfall',
      scale: calibration?.scale,
      offset: calibration?.offset,
      noDataValue: calibration?.noDataValue
    });
  const roughness =
    input.manning &&
    makeGPURasterBand(allocate('manning', 'float32', cellCount, input.manning).view, grid, {
      id: 'manning'
    });
  const infiltration =
    input.infiltration &&
    makeGPURasterBand(
      allocate('infiltration', 'float32', cellCount, input.infiltration).view,
      grid,
      {id: 'infiltration'}
    );
  const pack = (settings: GPUTerrainSurfaceRunoffSettings) =>
    getGPUTerrainSurfaceRunoffParameterValues(settings, grid, options.cellSizeMode);
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
    values: pack(input)
  });

  graph.add(
    new GPUTerrainSurfaceRunoff({
      grid,
      elevation,
      rainfall,
      roughness,
      infiltration,
      parameters: parameters.importToGraph(graph),
      cellSizeMode: options.cellSizeMode,
      stepCount: input.stepCount,
      boundary: input.open ? 'open' : 'closed',
      timeStepping: input.fixed ? 'fixed' : 'adaptive',
      state: {
        depth: depthBuffer.view,
        depthRemainder: depthRemainder.view,
        faceDischarge: dischargeBuffer.view,
        maximumDepth: maximumBuffer.view
      },
      output: {
        velocityMagnitude: velocity.view,
        validity: validity.view,
        status: {
          iterationCount: count.view,
          complete: complete.view,
          approximation: approximation.view,
          validity: statusValidity.view,
          cflExceeded: cflExceeded.view,
          simulatedTime: simulatedTime.view,
          lastTimeStep: duration.view,
          massBalance: {
            initialStorage: mass.initialStorage.view,
            rainIn: mass.rainIn.view,
            infiltrationLoss: mass.infiltrationLoss.view,
            outflow: mass.outflow.view,
            stored: mass.stored.view,
            residual: mass.residual.view
          }
        }
      }
    })
  );
  const compiled = graph.compile();
  return {
    async run(settings?: GPUTerrainSurfaceRunoffSettings | Float32Array) {
      if (settings) parameters.write(settings instanceof Float32Array ? settings : pack(settings));
      submitGraph(device, compiled, undefined);
      return {
        depth: await depthBuffer.read(),
        depthRemainder: await depthRemainder.read(),
        faceDischarge: await dischargeBuffer.read(),
        maximumDepth: await maximumBuffer.read(),
        velocityMagnitude: await velocity.read(),
        validity: await validity.read(),
        iterationCount: (await count.read())[0],
        complete: (await complete.read())[0],
        approximation: (await approximation.read())[0],
        statusValidity: (await statusValidity.read())[0],
        cflExceeded: (await cflExceeded.read())[0],
        simulatedTime: (await simulatedTime.read())[0],
        lastTimeStep: (await duration.read())[0],
        massBalance: {
          initialStorage: (await mass.initialStorage.read())[0],
          rainIn: (await mass.rainIn.read())[0],
          infiltrationLoss: (await mass.infiltrationLoss.read())[0],
          outflow: (await mass.outflow.read())[0],
          stored: (await mass.stored.read())[0],
          residual: (await mass.residual.read())[0]
        }
      };
    },
    pack,
    destroy() {
      compiled.destroy();
      parameters.destroy();
      buffers.forEach(buffer => buffer.destroy());
    }
  };
}

function compareToOracle(
  actual: Awaited<ReturnType<ReturnType<typeof createSimulation>['run']>>,
  expected: ReturnType<typeof computeSurfaceRunoff>,
  absolute = 1e-5
) {
  const check = (value: number, target: number, label: string, tolerance = absolute) => {
    expect(Number.isFinite(value), label).toBe(true);
    expect(Math.abs(value - target), label).toBeLessThanOrEqual(
      tolerance + 3e-5 * Math.abs(target)
    );
  };
  for (const field of ['depth', 'maximumDepth', 'faceDischarge', 'velocityMagnitude'] as const) {
    expect(actual[field]).toHaveLength(expected[field].length);
    expected[field].forEach((value, index) =>
      check(actual[field][index], value, `${field}[${index}]`)
    );
  }
  for (const field of ['iterationCount', 'complete', 'cflExceeded', 'validity'] as const) {
    expect(actual[field], field).toEqual(expected[field]);
  }
  expect(actual.approximation).toBe(1);
  expect(actual.statusValidity).toBe(1);
  check(actual.simulatedTime, expected.simulatedTime, 'simulated time');
  check(actual.lastTimeStep, expected.lastTimeStep, 'last step');
  for (const field of MASS_FIELDS) {
    const storageScale = Math.max(expected.massBalance.stored, expected.massBalance.initialStorage);
    const tolerance = field === 'residual' ? absolute + 5e-7 * storageScale : absolute;
    check(actual.massBalance[field], expected.massBalance[field], field, tolerance);
  }
}

it('preserves a two-dimensional lake over uneven bed, co-located shorelines and no-data walls', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 4,
    height: 2,
    spacing: [
      [2, 3],
      [2, 3]
    ],
    stepCount: 3,
    elevation: [0, 1, 2, NaN, 0.5, 1.5, 3, 0],
    mask: [1, 1, 1, 1, 1, 1, 1, 0],
    depth: [2, 1, 0, 8, 1.5, 0.5, 0, 3],
    maximumDepth: [3, 0, 0, 9, 0, 0, 0, 5]
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input));
    expect(result.velocityMagnitude).toEqual(new Array<number>(8).fill(0));
    expect(result.massBalance.residual).toBe(0);
  } finally {
    simulation.destroy();
  }
});

it('balances calibrated raster rain, mixed roughness, infiltration and outward-only perimeter flux', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 3,
    height: 2,
    spacing: [
      [2, 1],
      [2, 1]
    ],
    stepCount: 4,
    open: true,
    elevation: [0.4, 0, 0.2, 0, 0, 0],
    mask: [1, 1, 0, 1, 1, 1],
    depth: [0.1, 1.5, 4, 0, 0.1, 0],
    rainfallRate: 0.125,
    manningRoughness: 0.03,
    infiltrationRate: 0.15,
    rain: [0.375, NaN, 1.125, -0.125, 0.125, 0.125],
    manning: [0.1, 0, 0.02, NaN, 0.12, -0.01],
    infiltration: [0, 0.25, 0, 5, NaN, 0]
  };
  const simulation = createSimulation(device, input, {
    rainCalibration: {raw: [1, -999, 4, -1, 0, 0], scale: 0.25, offset: 0.125, noDataValue: -999}
  });
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input));
    expect(result.massBalance.outflow).toBeGreaterThan(0);
    expect(result.massBalance.infiltrationLoss).toBeGreaterThan(0);
    expect(result.faceDischarge[0]).toBeLessThan(0);
    expect(result.faceDischarge[4]).toBeLessThanOrEqual(0);
    expect(result.faceDischarge[7]).toBeGreaterThanOrEqual(0);
    expect(result.faceDischarge[2]).toBe(0);
    expect(result.faceDischarge[13]).toBe(0);
    expect(result.depth.every(value => value >= 0)).toBe(true);
  } finally {
    simulation.destroy();
  }
});

it.each([10, 1e38])('limits four competing open faces seeded at %s m³/s', async magnitude => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 1,
    height: 1,
    spacing: [[1, 1]],
    elevation: [0],
    depth: [1],
    faceDischarge: [-magnitude, magnitude, -magnitude, magnitude],
    open: true
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input));
    expect(result.depth[0]).toBeCloseTo(0, 6);
    expect(result.massBalance.outflow).toBeCloseTo(1, 6);
  } finally {
    simulation.destroy();
  }
});

it('stops after a fixed CFL refusal, resets the ledger on replay, and recovers after invalid controls', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 1,
    height: 1,
    spacing: [[1, 2]],
    elevation: [3],
    depth: [0],
    rainfallRate: 2,
    timeStep: 0.5,
    stepCount: 3,
    fixed: true
  };
  const simulation = createSimulation(device, input);
  try {
    const expected = computeSurfaceRunoff(input);
    compareToOracle(await simulation.run(), expected);
    const controls = {...input, timeStep: 0.05, rainfallRate: 0};
    const recovered = computeSurfaceRunoff({
      ...controls,
      ...{
        depth: expected.depth,
        faceDischarge: expected.faceDischarge,
        maximumDepth: expected.maximumDepth
      }
    });
    compareToOracle(await simulation.run(controls), recovered);
    const invalid = simulation.pack(controls);
    invalid[7] = NaN;
    const result = await simulation.run(invalid);
    expect(result.statusValidity).toBe(0);
    expect(result.complete).toBe(0);
    expect(result.iterationCount).toBe(0);
    expect(result.lastTimeStep).toBe(0);
    expect(result.cflExceeded).toBe(0);
    expect(result.depth).toEqual(recovered.depth);
    expect(result.faceDischarge).toEqual(recovered.faceDischarge);
    expect(result.maximumDepth).toEqual(recovered.maximumDepth);
    expect(result.massBalance.rainIn).toBe(0);
    compareToOracle(await simulation.run(controls), recovered);
  } finally {
    simulation.destroy();
  }
});

it.each([
  {stepCount: 0, fixed: false, timeStep: 0.1, cflExceeded: 0},
  {stepCount: 3, fixed: true, timeStep: 0.3, cflExceeded: 1},
  {stepCount: 3, fixed: false, timeStep: 0.1, cflExceeded: 0}
])('reports a NaN active face with controls %j and preserves state', async controls => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 2,
    height: 1,
    spacing: [[1, 1]],
    elevation: [0, 0],
    depth: [1, 0.25],
    faceDischarge: [0, NaN, 0, 0, 0, 0, 0],
    maximumDepth: [1, 0.5],
    rainfallRate: 1,
    ...controls
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    expect(result.statusValidity).toBe(0);
    expect(result.complete).toBe(0);
    expect(result.iterationCount).toBe(0);
    expect(result.cflExceeded).toBe(controls.cflExceeded);
    expect(result.validity).toEqual([0, 0]);
    expect(result.depthRemainder).toEqual([0, 0]);
    expect(result.depth).toEqual(input.depth);
    expect(result.faceDischarge).toEqual(input.faceDischarge);
    expect(result.maximumDepth).toEqual(input.maximumDepth);
    expect(result.massBalance).toEqual({
      initialStorage: 1.25,
      rainIn: 0,
      infiltrationLoss: 0,
      outflow: 0,
      stored: 1.25,
      residual: 0
    });
  } finally {
    simulation.destroy();
  }
});

it('uses geographic row geometry for adaptive timing and volume', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const spacing = [82.5, 77.5].map(latitude => {
    const radians = (latitude * Math.PI) / 180;
    const eccentricitySquared = 0.0066943799901413165;
    const curvature = 1 - eccentricitySquared * Math.sin(radians) ** 2;
    const metersPerDegree = (6378137 * Math.PI) / 180;
    return [
      (0.01 * metersPerDegree * Math.cos(radians)) / Math.sqrt(curvature),
      (5 * metersPerDegree * (1 - eccentricitySquared)) / curvature ** 1.5
    ] as const;
  });
  const input: RunoffOracleInput = {
    ...BASE,
    width: 2,
    height: 2,
    elevation: [0, 0, 0, 0],
    depth: [1, 1, 1, 1],
    spacing,
    rainfallRate: 0.01,
    timeStep: 200,
    stepCount: 2
  };
  const simulation = createSimulation(device, input, {
    grid: {cellSize: [0.01, 5], origin: [0, 85]},
    cellSizeMode: 'geographic'
  });
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input), 0.002);
    expect(result.faceDischarge).toEqual(new Array<number>(12).fill(0));
    expect(result.lastTimeStep).toBeLessThan(input.timeStep);
    expect(result.lastTimeStep).toBeLessThan(25);
  } finally {
    simulation.destroy();
  }
});

it('compares the evolving flat-bed dam-break front to the oracle across two encodings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 80;
  const input: RunoffOracleInput = {
    ...BASE,
    width,
    height: 1,
    spacing: [[0.5, 1]],
    elevation: new Array<number>(width).fill(0),
    depth: Array.from({length: width}, (_, column) => (column < width / 2 ? 1 : 0)),
    timeStep: 0.04,
    manningRoughness: 0.02,
    stepCount: 12
  };
  const simulation = createSimulation(device, input);
  try {
    const first = computeSurfaceRunoff(input);
    compareToOracle(await simulation.run(), first);
    const second = computeSurfaceRunoff({
      ...input,
      depth: first.depth,
      maximumDepth: first.maximumDepth,
      faceDischarge: first.faceDischarge
    });
    const result = await simulation.run();
    compareToOracle(result, second);
    expect(result.depth[width / 2 + 2]).toBeGreaterThan(0.05);
    expect(result.depth[width - 1]).toBe(0);
    expect(result.massBalance.stored).toBeCloseTo(20, 4);
  } finally {
    simulation.destroy();
  }
});

it('publishes zero-step diagnostics without changing persistent state', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 2,
    height: 1,
    spacing: [[2, 3]],
    elevation: [1, 0],
    mask: [1, 0],
    depth: [4, 9],
    maximumDepth: [7, 10],
    rainfallRate: 1,
    stepCount: 0
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input));
    expect(result.depth).toEqual([4, 9]);
    expect(result.maximumDepth).toEqual([7, 10]);
    expect(result.massBalance.stored).toBe(24);
  } finally {
    simulation.destroy();
  }
});

it.each([
  true,
  false
])('checks both grid axes for the checkerboard CFL bound, fixed=%s', async fixed => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 16;
  const height = 16;
  const input: RunoffOracleInput = {
    ...BASE,
    width,
    height,
    spacing: Array.from({length: height}, () => [1, 1]),
    elevation: new Array<number>(width * height).fill(0),
    courantFactor: 1,
    timeStep: 0.3,
    depth: Array.from({length: width * height}, (_, cell) =>
      (Math.floor(cell / width) + (cell % width)) % 2 === 0 ? 1.0001 : 0.9999
    ),
    fixed,
    stepCount: 1
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input));
    if (fixed) {
      expect(result.depth).toEqual(Array.from(Float32Array.from(input.depth)));
      expect(result.cflExceeded).toBe(1);
      expect(result.iterationCount).toBe(0);
    } else {
      expect(result.lastTimeStep).toBeCloseTo(1 / Math.sqrt(2 * 9.81 * 1.0001), 6);
      expect(result.iterationCount).toBe(1);
    }
  } finally {
    simulation.destroy();
  }
});

it('retains sub-ulp rainfall at 1 mm/hr over four encodings and 256 accepted steps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rainfallRate = 0.001 / 3600;
  const input: RunoffOracleInput = {
    ...BASE,
    width: 1,
    height: 1,
    spacing: [[1, 1]],
    elevation: [0],
    depth: [1],
    rainfallRate,
    timeStep: 0.1,
    stepCount: 64
  };
  const simulation = createSimulation(device, input);
  try {
    for (let encoding = 1; encoding <= 4; encoding++) {
      const result = await simulation.run();
      const expectedChange = encoding * 64 * 0.1 * rainfallRate;
      expect(result.complete).toBe(1);
      expect(result.iterationCount).toBe(64);
      expect(Math.abs(result.depth[0] - 1 - expectedChange)).toBeLessThan(7e-8);
      expect(
        Math.abs(result.depth[0] + result.depthRemainder[0] - 1 - expectedChange)
      ).toBeLessThan(5e-10);
      expect(Math.abs(result.massBalance.rainIn - 64 * 0.1 * rainfallRate)).toBeLessThan(5e-10);
      expect(Math.abs(result.massBalance.residual)).toBeLessThan(5e-10);
    }
  } finally {
    simulation.destroy();
  }
}, 15000);

it.each([
  0, 8192
])('keeps a lake at rest across small calibrated relief with datum %s', async offset => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scale = 2 ** -12;
  const input: RunoffOracleInput = {
    ...BASE,
    width: 3,
    height: 1,
    spacing: [[1, 1]],
    elevation: [0, scale, NaN],
    depth: [1, 1 - scale, 9]
  };
  const simulation = createSimulation(device, input, {
    elevationCalibration: {raw: [0, 1, -9999], scale, offset, noDataValue: -9999}
  });
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input));
    expect(result.depth).toEqual([1, 1 - scale, 0]);
    expect(result.faceDischarge).toEqual(new Array<number>(10).fill(0));
    expect(result.validity).toEqual([1, 1, 0]);
  } finally {
    simulation.destroy();
  }
});

it('does not export water through the pole of a wet open geographic cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const eccentricitySquared = 0.0066943799901413165;
  const metersPerDegree = (6378137 * Math.PI) / 180;
  function spacingAt(latitude: number): [number, number] {
    const radians = (latitude * Math.PI) / 180;
    const curvature = 1 - eccentricitySquared * Math.sin(radians) ** 2;
    return [
      (metersPerDegree * Math.cos(radians)) / Math.sqrt(curvature),
      (metersPerDegree * (1 - eccentricitySquared)) / curvature ** 1.5
    ];
  }
  const southWidth = spacingAt(89)[0];
  const input: RunoffOracleInput = {
    ...BASE,
    width: 1,
    height: 1,
    spacing: [spacingAt(89.5)],
    rowFaceWidths: [0, southWidth],
    elevation: [0],
    depth: [1],
    open: true
  };
  const simulation = createSimulation(device, input, {
    grid: {cellSize: 1, origin: [0, 90]},
    cellSizeMode: 'geographic'
  });
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input), 0.005);
    const [west, east, north, south] = result.faceDischarge;
    expect(west).toBeLessThan(0);
    expect(east).toBeGreaterThan(0);
    expect(north).toBe(0);
    expect(south).toBeGreaterThan(0);
    expect(south / ((southWidth * 9.81 * input.timeStep * 2) / input.spacing[0][1])).toBeCloseTo(
      1,
      5
    );
  } finally {
    simulation.destroy();
  }
});

it('reports a source-scale residual independent of rounded large storage totals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const reservoir = 2 ** 24;
  const input: RunoffOracleInput = {
    ...BASE,
    width: 3,
    height: 1,
    spacing: [[1, 1]],
    elevation: [0, 0, 0],
    mask: [1, 0, 1],
    depth: [reservoir, 0, 0],
    rain: [0, 0, 2 ** 16],
    timeStep: 2 ** -16,
    fixed: true
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    expect(result.complete).toBe(1);
    expect(result.depth).toEqual([reservoir, 0, 1]);
    expect(result.massBalance.rainIn).toBe(1);
    expect(Math.abs(result.massBalance.residual)).toBeLessThan(1e-6 * result.massBalance.rainIn);
  } finally {
    simulation.destroy();
  }
});

it.each([
  true,
  false
])('reaches a refusal in the second reduction workgroup, fixed=%s', async fixed => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 257;
  const depth = Array.from({length: width}, (_, cell) => Number(cell === width - 1));
  const faceDischarge = new Array<number>(getGPUTerrainSurfaceRunoffFaceCount(width, 1)).fill(0);
  // Only the last cell touches this exterior face, so cell 255 cannot expose a truncated reduction.
  if (!fixed) faceDischarge[width] = NaN;
  const input: RunoffOracleInput = {
    ...BASE,
    width,
    height: 1,
    spacing: [[1, 1]],
    elevation: new Array<number>(width).fill(0),
    depth,
    faceDischarge,
    fixed,
    open: true,
    stepCount: 2,
    timeStep: fixed ? 0.3 : 0.1
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    expect(result.complete).toBe(0);
    expect(result.cflExceeded).toBe(fixed ? 1 : 0);
    expect(result.statusValidity).toBe(fixed ? 1 : 0);
    expect(result.iterationCount).toBe(0);
    expect(result.lastTimeStep).toBe(0);
    expect(result.depth).toEqual(depth);
    expect(result.depthRemainder).toEqual(new Array<number>(width).fill(0));
    expect(result.faceDischarge).toEqual(faceDischarge);
    expect(result.maximumDepth).toEqual(new Array<number>(width).fill(0));
    expect(result.massBalance.rainIn).toBe(0);
    expect(result.massBalance.stored).toBe(1);
  } finally {
    simulation.destroy();
  }
});

it('moves water in response to a difference carried entirely in the depth remainders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const correction = 2 ** -25;
  const input: RunoffOracleInput = {
    ...BASE,
    width: 2,
    height: 1,
    spacing: [[1, 1]],
    elevation: [0, 0],
    depth: [1, 1],
    depthRemainder: [correction, -correction]
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input));
    expect(result.faceDischarge[1]).toBeCloseTo(9.81 * input.timeStep * 2 * correction, 10);
  } finally {
    simulation.destroy();
  }
});

it('drains a depth with a negative remainder and advances on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 1,
    height: 1,
    spacing: [[3, 3]],
    elevation: [0],
    depth: [1],
    depthRemainder: [-(2 ** -25)],
    infiltrationRate: 20
  };
  const simulation = createSimulation(device, input);
  try {
    const drained = await simulation.run();
    expect(drained.complete).toBe(1);
    expect(drained.iterationCount).toBe(1);
    expect(drained.depth).toEqual([0]);
    expect(drained.depthRemainder).toEqual([0]);
    expect(drained.massBalance.infiltrationLoss).toBe(
      Math.fround(computeSurfaceRunoff(input).massBalance.infiltrationLoss)
    );
    expect(drained.massBalance.residual).toBe(0);
    const replay = await simulation.run({...input, rainfallRate: 0.25, infiltrationRate: 0});
    expect(replay.complete).toBe(1);
    expect(replay.iterationCount).toBe(1);
    expect(replay.depth[0]).toBeCloseTo(0.025, 7);
    expect(replay.massBalance.initialStorage).toBe(0);
  } finally {
    simulation.destroy();
  }
});

it.each([
  {format: 'uint32', raw: [16777216, 16777217], scale: 1},
  {format: 'uint32', raw: [0xfffffffe, 0xffffffff], scale: 1},
  {format: 'sint32', raw: [-16777216, -16777217], scale: -1}
] as const)('keeps a lake at rest over $format elevations $raw', async ({format, raw, scale}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 2,
    height: 1,
    spacing: [[1, 1]],
    elevation: [0, 1],
    depth: [2, 1]
  };
  const simulation = createSimulation(device, input, {
    elevationCalibration: {format, raw, scale, offset: -raw[0] * scale}
  });
  try {
    const result = await simulation.run();
    compareToOracle(result, computeSurfaceRunoff(input));
    expect(result.faceDischarge[1]).toBe(0);
    expect(result.depth).toEqual(input.depth);
    expect(result.depthRemainder).toEqual([0, 0]);
  } finally {
    simulation.destroy();
  }
});

it.each([
  {name: 'bed difference', elevation: [1024, 2 ** -15], depth: [1, 1025], dryDepth: BASE.dryDepth},
  {
    name: 'depth difference',
    elevation: [0, 1024],
    depth: [1024, 2 ** -15],
    dryDepth: BASE.dryDepth
  },
  {
    name: 'near the dry cutoff',
    elevation: [1024, 2 ** -15],
    depth: [1, 1025],
    dryDepth: 1 + 2 ** -16
  }
])('retains a surface gradient when rounded differences cancel ($name)', async ({
  elevation,
  depth,
  dryDepth
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    elevation,
    depth,
    dryDepth,
    width: 2,
    height: 1,
    spacing: [[1, 1]],
    timeStep: 0.001
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    const expected = computeSurfaceRunoff(input).faceDischarge[1];
    expect(result.complete).toBe(1);
    expect(result.faceDischarge[1]).toBeLessThan(0);
    expect(Math.abs(result.faceDischarge[1] - expected)).toBeLessThan(1e-5 * Math.abs(expected));
  } finally {
    simulation.destroy();
  }
});

it('retains both incoming face volumes and conserves two-word depth', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const faceDischarge = new Array<number>(getGPUTerrainSurfaceRunoffFaceCount(2, 2)).fill(0);
  faceDischarge[1] = -1;
  faceDischarge[8] = -(2 ** -25);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 2,
    height: 2,
    spacing: [
      [1, 1],
      [1, 1]
    ],
    elevation: [0, 0, 0, 0],
    depth: [1, 1, 1, 1],
    timeStep: 1 / 16,
    faceDischarge
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    const depth = result.depth.map((high, cell) => high + result.depthRemainder[cell]);
    expect(result.complete).toBe(1);
    expect(result.faceDischarge).toEqual(faceDischarge);
    expect(depth).toEqual(computeSurfaceRunoff(input).depth);
    expect(depth[0]).toBe(1 + 1 / 16 + 2 ** -29);
    expect(depth.reduce((sum, value) => sum + value, 0)).toBe(4);
    expect(result.massBalance.residual).toBe(0);
  } finally {
    simulation.destroy();
  }
});

it('accumulates short wet steps after the initial dry step in both time and rainfall', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: RunoffOracleInput = {
    ...BASE,
    width: 1,
    height: 1,
    spacing: [[0.001, 0.001]],
    elevation: [0],
    depth: [0],
    timeStep: 4096,
    rainfallRate: 1 / 4096,
    stepCount: 8
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    const expected = computeSurfaceRunoff(input);
    const area = Math.fround(Math.fround(0.001) ** 2);
    const expectedVolume = Math.fround(expected.depth[0] * area);
    expect(result.complete).toBe(1);
    expect(result.iterationCount).toBe(8);
    expect(result.simulatedTime).toBe(Math.fround(expected.simulatedTime));
    expect(result.simulatedTime).toBe(4096.0009765625);
    expect(result.depth[0] + result.depthRemainder[0]).toBeCloseTo(expected.depth[0], 12);
    expect(result.massBalance.stored).toBe(expectedVolume);
    expect(result.massBalance.rainIn).toBe(expectedVolume);
    expect(Math.abs(result.massBalance.residual)).toBeLessThan(1e-18);
  } finally {
    simulation.destroy();
  }
});

it('refuses a domain ledger overflow before committing and can retry from the same checkpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const faceDischarge = [0, 0.25, 0, 0, 0, 0, 0];
  const input: RunoffOracleInput = {
    ...BASE,
    width: 2,
    height: 1,
    spacing: [[1, 1]],
    elevation: [0, 0],
    depth: [0, 0],
    faceDischarge,
    timeStep: 1,
    rainfallRate: 2 ** 127
  };
  const simulation = createSimulation(device, input);
  try {
    const refused = await simulation.run();
    expect(refused.complete).toBe(0);
    expect(refused.statusValidity).toBe(0);
    expect(refused.cflExceeded).toBe(0);
    expect(refused.iterationCount).toBe(0);
    expect(refused.simulatedTime).toBe(0);
    expect(refused.lastTimeStep).toBe(0);
    expect(refused.depth).toEqual(input.depth);
    expect(refused.depthRemainder).toEqual([0, 0]);
    expect(refused.maximumDepth).toEqual([0, 0]);
    expect(refused.faceDischarge).toEqual(faceDischarge);
    expect(refused.massBalance.rainIn).toBe(0);
    expect(refused.massBalance.stored).toBe(0);

    const retry = {...input, rainfallRate: 1};
    compareToOracle(await simulation.run(retry), computeSurfaceRunoff(retry));
  } finally {
    simulation.destroy();
  }
});

it('keeps an accepted step when the next cumulative rain total overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const spacing = 2 ** 60;
  const input: RunoffOracleInput = {
    ...BASE,
    width: 2,
    height: 1,
    spacing: [[spacing, spacing]],
    elevation: [0, 0],
    depth: [0, 0],
    timeStep: 1,
    stepCount: 2,
    rainfallRate: 64,
    infiltrationRate: 32
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    const accepted = computeSurfaceRunoff({...input, stepCount: 1});
    expect(result.complete).toBe(0);
    expect(result.statusValidity).toBe(0);
    expect(result.iterationCount).toBe(1);
    expect(result.simulatedTime).toBe(1);
    expect(result.depth).toEqual(accepted.depth);
    expect(result.maximumDepth).toEqual(accepted.maximumDepth);
    expect(result.massBalance).toEqual(accepted.massBalance);
  } finally {
    simulation.destroy();
  }
});
