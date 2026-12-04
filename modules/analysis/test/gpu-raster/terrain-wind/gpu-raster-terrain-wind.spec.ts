// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterTracerTransportParameterValues,
  GPURasterTracerTransport
} from '../../../src/gpu-terrain/tracer-transport/index';
import {
  GPURasterTerrainWind,
  type GPURasterTerrainWindOutput
} from '../../../src/raster-analysis/terrain-wind/gpu-raster-terrain-wind';
import {getGPURasterTerrainWindParameterValues} from '../../../src/raster-analysis/terrain-wind/terrain-wind-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  makeAnisotropicTerrainWindInput,
  makeTerrainWindManufacturedInput,
  solveTerrainWindOnCPU,
  type TerrainWindOracleGrid
} from './terrain-wind-oracle';

function createProjection(
  device: Device,
  grid: TerrainWindOracleGrid,
  rawElevation: Float32Array,
  ambientVelocity: Float32Array,
  upperSurface: number,
  calibration = {scale: 1, offset: 0},
  addDownstream?: (
    graph: GPUCommandGraph,
    grid: GPURasterMetadata,
    output: GPURasterTerrainWindOutput
  ) => void
) {
  const {width, height, columnStep, rowStep} = grid;
  const cellCount = width * height;
  const graph = new GPUCommandGraph(device);
  const elevationBuffer = createInputBuffer(device, rawElevation);
  const validElevation = new Uint32Array(cellCount).fill(7);
  const maskBuffer = createInputBuffer(device, validElevation);
  // Use an extra row at each end so the scalar-component offset of the vector binding is tested.
  const velocityBuffer = createInputBuffer(
    device,
    Float32Array.of(NaN, NaN, ...ambientVelocity, NaN, NaN)
  );
  const velocityStorage = importGraphBuffer(graph, 'ambient', velocityBuffer, 'float32x2');
  const parameters = new GPUParameterBuffer(device, {
    id: 'upper-surface',
    format: 'float32',
    length: 1,
    values: getGPURasterTerrainWindParameterValues({upperSurfaceElevation: upperSurface})
  });
  const makeOutput = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    length: number,
    format: Format
  ) => {
    const components = format === 'float32x2' ? 2 : 1;
    const buffer = createOutputBuffer(device, (length + 2) * components);
    const sentinel = 571;
    buffer.write(
      format === 'uint32'
        ? new Uint32Array((length + 2) * components).fill(sentinel)
        : new Float32Array((length + 2) * components).fill(sentinel)
    );
    const storage = importGraphBuffer(graph, name, buffer, format);
    const view = graph.createDataView(storage.buffer, {
      format,
      byteOffset: components * 4,
      length
    });
    return {
      view,
      buffer,
      async read() {
        const words = await (format === 'uint32' ? readUint32(buffer) : readFloat32(buffer));
        expect([...words.slice(0, components), ...words.slice(-components)]).toEqual(
          new Array(2 * components).fill(sentinel)
        );
        return words.slice(components, -components);
      }
    };
  };
  const depth = makeOutput('depth', cellCount, 'float32');
  const velocity = makeOutput('velocity', cellCount, 'float32x2');
  const faceDischargeX = makeOutput('column-discharge', (width + 1) * height, 'float32');
  const faceDischargeY = makeOutput('row-discharge', width * (height + 1), 'float32');
  const validity = makeOutput('validity', cellCount, 'uint32');
  const complete = makeOutput('complete', 1, 'uint32');
  const invalidCount = makeOutput('invalid-count', 1, 'uint32');
  const rasterGrid: GPURasterMetadata = {
    width,
    height,
    affine: [columnStep[0], rowStep[0], 5000000, columnStep[1], rowStep[1], -100],
    pixelInterpretation: 'area'
  };
  const output: GPURasterTerrainWindOutput = {
    depth: depth.view,
    velocity: velocity.view,
    faceDischargeX: faceDischargeX.view,
    faceDischargeY: faceDischargeY.view,
    validity: validity.view,
    status: {complete: complete.view, invalidCount: invalidCount.view}
  };
  graph.add(
    new GPURasterTerrainWind({
      grid: rasterGrid,
      elevation: {
        id: 'dem',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'elevation', elevationBuffer, 'float32')
        },
        validity: importGraphBuffer(graph, 'elevation-mask', maskBuffer, 'uint32'),
        noDataValue: -999,
        ...calibration
      },
      velocity: graph.createDataView(velocityStorage.buffer, {
        format: 'float32x2',
        length: cellCount,
        byteOffset: 8
      }),
      parameters: parameters.importToGraph(graph),
      output
    })
  );
  addDownstream?.(graph, rasterGrid, output);
  const compiled = graph.compile();
  return {
    elevationBuffer,
    maskBuffer,
    velocityBuffer,
    parameters,
    async run() {
      submitGraph(device, compiled);
      const [depthValues, speed, columnDischarge, rowDischarge, flags, done, rejected] =
        await Promise.all([
          depth.read(),
          velocity.read(),
          faceDischargeX.read(),
          faceDischargeY.read(),
          validity.read(),
          complete.read(),
          invalidCount.read()
        ]);
      return {
        depth: depthValues,
        velocity: speed,
        faceDischargeX: columnDischarge,
        faceDischargeY: rowDischarge,
        validity: flags,
        complete: done[0],
        invalidCount: rejected[0]
      };
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      for (const buffer of [
        elevationBuffer,
        maskBuffer,
        velocityBuffer,
        depth.buffer,
        velocity.buffer,
        faceDischargeX.buffer,
        faceDischargeY.buffer,
        validity.buffer,
        complete.buffer,
        invalidCount.buffer
      ]) {
        buffer.destroy();
      }
    }
  };
}

type ProjectionResult = Awaited<ReturnType<ReturnType<typeof createProjection>['run']>>;

/** Absolute tolerances for the small fixed fixtures, with metric discharges up to order 100. */
const FIELD_TOLERANCE = 2e-4;
const DIVERGENCE_TOLERANCE = 4e-5;

function expectNear(actual: number, expected: number, tolerance = FIELD_TOLERANCE) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

function expectOracle(
  result: ProjectionResult,
  grid: TerrainWindOracleGrid,
  expected: ReturnType<typeof solveTerrainWindOnCPU>
) {
  const {width, height, columnStep, rowStep} = grid;
  const columnSpacing = Math.hypot(...columnStep);
  const rowSpacing = Math.hypot(...rowStep);
  expect(result.complete).toBe(1);
  expect(result.invalidCount).toBe(0);
  expect(result.validity).toEqual(new Array(width * height).fill(1));
  for (const field of ['depth', 'velocity', 'faceDischargeX', 'faceDischargeY'] as const) {
    result[field].forEach((value, index) => expectNear(value, expected[field][index]));
  }
  let sumColumnFlux = 0;
  let sumRowFlux = 0;
  for (let row = 0; row < height; row++) {
    const columnFaceBase = row * (width + 1);
    expect(result.faceDischargeX[columnFaceBase]).toBe(
      result.faceDischargeX[columnFaceBase + width]
    );
    for (let column = 0; column < width; column++) {
      const west = result.faceDischargeX[columnFaceBase + column];
      const east = result.faceDischargeX[columnFaceBase + column + 1];
      const north = result.faceDischargeY[row * width + column];
      const south = result.faceDischargeY[(row + 1) * width + column];
      expectNear(
        (east - west + south - north) / (columnSpacing * rowSpacing),
        0,
        DIVERGENCE_TOLERANCE
      );
      sumColumnFlux += east / rowSpacing;
      sumRowFlux += south / columnSpacing;
    }
  }
  expect(result.faceDischargeY.slice(0, width)).toEqual(
    result.faceDischargeY.slice(height * width)
  );
  // The periodic gradient has zero sum in each component, so core faces preserve mean flux.
  const count = width * height;
  expectNear(sumColumnFlux / count, expected.initialFluxSum[0] / count);
  expectNear(sumRowFlux / count, expected.initialFluxSum[1] / count);
}

function expectIncomplete(result: ProjectionResult, invalidCount: number) {
  expect(result.complete).toBe(0);
  expect(result.invalidCount).toBe(invalidCount);
  result.validity.forEach(flag => expect(flag).toBe(0));
  for (const field of ['depth', 'velocity', 'faceDischargeX', 'faceDischargeY'] as const) {
    result[field].forEach(value => expect(value).toBeNaN());
  }
}

it('removes both manufactured gradient modes while preserving the analytic uniform flux', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid, elevation, depth, velocity, upperSurface} = makeTerrainWindManufacturedInput();
  const projection = createProjection(device, grid, elevation, velocity, upperSurface);
  try {
    const result = await projection.run();
    expectOracle(result, grid, solveTerrainWindOnCPU(grid, elevation, velocity, upperSurface));
    result.faceDischargeX.forEach(discharge => expectNear(discharge, 24));
    result.faceDischargeY.forEach(discharge => expectNear(discharge, -8));
    for (let index = 0; index < depth.length; index++) {
      expectNear(result.velocity[index * 2], 8 / depth[index]);
      expectNear(result.velocity[index * 2 + 1], -4 / depth[index]);
    }
  } finally {
    projection.destroy();
  }
});

it('matches a dense solve on variable terrain with mixed modes and unequal rotated axes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: TerrainWindOracleGrid = {width: 8, height: 4, columnStep: [3, 4], rowStep: [8, -6]};
  const elevation = Float32Array.from({length: 32}, (_, index) => 3 + ((index * 19) % 29) / 4);
  const velocity = Float32Array.from({length: 64}, (_, index) => (((index * 23) % 29) - 11) / 4);
  const upperSurface = 12;
  const projection = createProjection(device, grid, elevation, velocity, upperSurface);
  try {
    expectOracle(
      await projection.run(),
      grid,
      solveTerrainWindOnCPU(grid, elevation, velocity, upperSurface)
    );
  } finally {
    projection.destroy();
  }
});

it('preserves constant flat-ground wind and rewrites the full frame after bad data and lid changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: TerrainWindOracleGrid = {width: 2, height: 4, columnStep: [0, 2], rowStep: [-3, 0]};
  const rawElevation = new Float32Array(8).fill(4);
  const calibrated = new Float32Array(8).fill(7);
  const velocity = Float32Array.from({length: 16}, (_, index) => (index % 2 === 0 ? 4 : -2));
  const projection = createProjection(device, grid, rawElevation, velocity, 12, {
    scale: 2,
    offset: -1
  });
  try {
    const baseline = await projection.run();
    expectOracle(baseline, grid, solveTerrainWindOnCPU(grid, calibrated, velocity, 12));
    baseline.faceDischargeX.forEach(discharge => expectNear(discharge, -30));
    baseline.faceDischargeY.forEach(discharge => expectNear(discharge, -40));
    baseline.velocity.forEach((value, index) => expectNear(value, velocity[index]));

    projection.maskBuffer.write(Uint32Array.of(0, 7, 7, 7, 7, 7, 7, 7));
    projection.elevationBuffer.write(Float32Array.of(4, -999, 4, NaN, 4, 4, 4, 4));
    const missingWind = velocity.slice();
    missingWind[4] = Infinity;
    projection.velocityBuffer.write(Float32Array.of(NaN, NaN, ...missingWind, NaN, NaN));
    expectIncomplete(await projection.run(), 4);
    projection.maskBuffer.write(new Uint32Array(8).fill(7));
    projection.elevationBuffer.write(rawElevation);
    projection.velocityBuffer.write(Float32Array.of(NaN, NaN, ...velocity, NaN, NaN));
    projection.parameters.write(getGPURasterTerrainWindParameterValues({upperSurfaceElevation: 7}));
    expectIncomplete(await projection.run(), 8);
    projection.parameters.write(getGPURasterTerrainWindParameterValues({upperSurfaceElevation: 9}));
    expectOracle(
      await projection.run(),
      grid,
      solveTerrainWindOnCPU(grid, calibrated, velocity, 9)
    );
  } finally {
    projection.destroy();
  }
});

it('propagates the Poisson conditioning refusal even when all supplied cells are valid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: TerrainWindOracleGrid = {
    width: 4,
    height: 2,
    columnStep: [1, 0],
    rowStep: [0, 32768]
  };
  const elevation = Float32Array.of(0, 1, 0, 1, 1, 0, 1, 0);
  const velocity = Float32Array.of(2, 1, 0, 1, 1, 2, 0, 3, 0, 1, 2, 0, 0, 2, 2, 0);
  const projection = createProjection(device, grid, elevation, velocity, 2);
  try {
    expectIncomplete(await projection.run(), 0);
  } finally {
    projection.destroy();
  }
});

it('withholds certification when rounded potential leaves divergence on a solvable anisotropic grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid, elevation, velocity, upperSurface} = makeAnisotropicTerrainWindInput();
  const projection = createProjection(device, grid, elevation, velocity, upperSurface);
  try {
    expectIncomplete(await projection.run(), 0);
    // The grid itself fits the Poisson conditioning limit. A uniform flow on it is usable.
    const uniformVelocity = new Float32Array(32).fill(1);
    projection.velocityBuffer.write(Float32Array.of(NaN, NaN, ...uniformVelocity, NaN, NaN));
    expectOracle(
      await projection.run(),
      grid,
      solveTerrainWindOnCPU(grid, elevation, uniformVelocity, upperSurface)
    );
  } finally {
    projection.destroy();
  }
});

it('rejects excessive ambient wind before flux arithmetic and recovers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: TerrainWindOracleGrid = {width: 4, height: 2, columnStep: [2, 0], rowStep: [0, 3]};
  const elevation = new Float32Array(8);
  const excessiveWind = Float32Array.from({length: 16}, (_, index) =>
    index % 2 === 0 ? 1.5e38 : 0
  );
  const projection = createProjection(device, grid, elevation, excessiveWind, 1);
  try {
    expectIncomplete(await projection.run(), 8);
    // This also breaches the documented range, and its old unguarded discharge was finite.
    const outsideLimit = excessiveWind.map(value => (value === 0 ? 0 : 2 ** 31));
    projection.velocityBuffer.write(Float32Array.of(NaN, NaN, ...outsideLimit, NaN, NaN));
    expectIncomplete(await projection.run(), 8);
    const velocity = new Float32Array(16).fill(1);
    projection.velocityBuffer.write(Float32Array.of(NaN, NaN, ...velocity, NaN, NaN));
    expectOracle(await projection.run(), grid, solveTerrainWindOnCPU(grid, elevation, velocity, 1));
  } finally {
    projection.destroy();
  }
});

it('refuses a potential outside the projection range after admissible input preparation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: TerrainWindOracleGrid = {
    width: 4,
    height: 4,
    columnStep: [2 ** 20, 0],
    rowStep: [0, 2 ** 20]
  };
  const elevation = new Float32Array(16);
  const columnWind = [2 ** 30, 0, -(2 ** 30), 0];
  const velocity = new Float32Array(32);
  for (let cell = 0; cell < elevation.length; cell++) {
    velocity[cell * 2] = columnWind[cell % 4];
  }
  // Depth 2^30 gives a face gradient of magnitude 2^59 across a spacing of 2^20 metres.
  const projection = createProjection(device, grid, elevation, velocity, 2 ** 30);
  try {
    expectIncomplete(await projection.run(), 0);
  } finally {
    projection.destroy();
  }
});

it.each([
  {diffusivity: 0, expectedMass: [0.25, 0, 0, 0.75, 0, 0, 0, 0]},
  {diffusivity: 0.25, expectedMass: [0.3125, 0, 0.0625, 0.5, 0, 0, 0, 0.125]}
])('advects a wind-driven pulse across the periodic seam with diffusivity $diffusivity', async ({
  diffusivity,
  expectedMass
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: TerrainWindOracleGrid = {width: 4, height: 2, columnStep: [1, 0], rowStep: [0, 1]};
  const elevation = new Float32Array(8);
  const velocity = Float32Array.from({length: 16}, (_, component) => (component % 2 === 0 ? 1 : 0));
  const buffers: Buffer[] = [];
  const own = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  let projection: ReturnType<typeof createProjection> | undefined;
  try {
    const tracerMass = own(createOutputBuffer(device, 8));
    const tracerComplete = own(createOutputBuffer(device, 1));
    const tracerTotal = own(createOutputBuffer(device, 1));
    const tracerInflow = own(createOutputBuffer(device, 1));
    const tracerOutflow = own(createOutputBuffer(device, 1));
    projection = createProjection(
      device,
      grid,
      elevation,
      velocity,
      1,
      undefined,
      (graph, rasterGrid, wind) => {
        const scratch = <Format extends 'uint32' | 'float32'>(
          name: string,
          format: Format,
          length = 1
        ) => createTransientView(graph, `seam-test-${name}`, format, length);
        const initialMass = own(createInputBuffer(device, Float32Array.of(0, 0, 0, 1, 0, 0, 0, 0)));
        const settings = own(
          createInputBuffer(
            device,
            getGPURasterTracerTransportParameterValues({timeStep: 0.25, diffusivity}, rasterGrid)
          )
        );
        graph.add(
          new GPURasterTracerTransport({
            id: 'seam-pulse',
            grid: rasterGrid,
            boundary: 'periodic',
            maximumIterations: 1,
            depth: {
              id: 'wind-depth',
              format: 'float32',
              storage: {kind: 'buffer', values: wind.depth},
              validity: wind.validity
            },
            faceDischargeX: wind.faceDischargeX,
            faceDischargeY: wind.faceDischargeY,
            mass: importGraphBuffer(graph, 'seam-initial-mass', initialMass, 'float32'),
            parameters: importGraphBuffer(graph, 'seam-settings', settings, 'float32'),
            output: {
              mass: importGraphBuffer(graph, 'seam-mass', tracerMass, 'float32'),
              concentration: scratch('concentration', 'float32', 8),
              validity: scratch('cell-validity', 'uint32', 8),
              status: {
                complete: importGraphBuffer(graph, 'seam-complete', tracerComplete, 'uint32'),
                approximation: scratch('approximation', 'uint32'),
                iterationCount: scratch('iteration-count', 'uint32'),
                converged: scratch('converged', 'uint32'),
                iterationLimitReached: scratch('iteration-limit', 'uint32'),
                validity: scratch('status-validity', 'uint32'),
                boundViolationCount: scratch('bound-violations', 'uint32'),
                simulatedTime: scratch('elapsed', 'float32'),
                massBalance: {
                  initialMass: scratch('initial-mass-ledger', 'float32'),
                  totalMass: importGraphBuffer(graph, 'seam-total', tracerTotal, 'float32'),
                  inflow: importGraphBuffer(graph, 'seam-inflow', tracerInflow, 'float32'),
                  outflow: importGraphBuffer(graph, 'seam-outflow', tracerOutflow, 'float32'),
                  reactionLoss: scratch('reaction-loss', 'float32'),
                  residual: scratch('residual', 'float32')
                }
              }
            }
          })
        );
      }
    );
    expect((await projection.run()).complete).toBe(1);
    const [mass, complete, total, inflow, outflow] = await Promise.all([
      readFloat32(tracerMass),
      readUint32(tracerComplete),
      readFloat32(tracerTotal),
      readFloat32(tracerInflow),
      readFloat32(tracerOutflow)
    ]);
    expect(complete).toEqual([1]);
    // With diffusion, each of the four faces transfers 1/16. The north and south faces
    // both connect to the other row on this two-row periodic grid.
    mass.forEach((value, index) => expectNear(value, expectedMass[index], 1e-6));
    expectNear(
      mass.reduce((sum, value) => sum + value, 0),
      1,
      1e-6
    );
    expectNear(total[0], 1, 1e-6);
    expect(inflow).toEqual([0]);
    expect(outflow).toEqual([0]);
  } finally {
    projection?.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});
