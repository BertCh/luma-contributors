// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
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
import {
  GPURasterFireSpread,
  GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH,
  getGPURasterFireSpreadParameterValues,
  type GPURasterFireSpreadSettings
} from '../../../src/raster-analysis/fire-spread/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata,
  type GPURasterBandOptions
} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {computeFireSpread, type FireSpreadOracleInput} from './fire-spread-oracle';

type FixtureOptions = {
  grid: GPURasterMetadata;
  cellSizeMode?: GPURasterCellSizeMode;
  rawRate: Float32Array | Uint32Array | Int32Array;
  rateMetadata?: Omit<GPURasterBandOptions, 'validity'>;
  validity?: Uint32Array;
  ignitions: Uint32Array;
  barriers?: Uint32Array;
  ratios?: Float32Array;
  angles?: Float32Array;
  settings?: GPURasterFireSpreadSettings;
  stencil?: 8 | 16;
  maximumIterations?: number;
};

function createFixture(device: Device, options: FixtureOptions) {
  const {grid} = options;
  const cellCount = grid.width * grid.height;
  const graph = new GPUCommandGraph(device, {id: 'fire-spread-test'});
  const owned: {destroy(): void}[] = [];
  function destroy(): void {
    for (const resource of owned.splice(0).reverse()) resource.destroy();
  }
  function input<Format extends 'float32' | 'uint32' | 'sint32'>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array | Int32Array
  ): {buffer: Buffer; view: GraphDataView<Format>} {
    const buffer = createInputBuffer(device, data);
    owned.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, data.length)};
  }
  function output<Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    rows: number
  ): {buffer: Buffer; view: GraphDataView<Format>} {
    const buffer = createOutputBuffer(device, rows * (format === 'float32x2' ? 2 : 1));
    owned.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, rows)};
  }
  try {
    const parameters = new GPUParameterBuffer(device, {
      id: 'parameters',
      format: 'float32',
      length: GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH,
      values: getGPURasterFireSpreadParameterValues(options.settings ?? {}, grid)
    });
    owned.push(parameters);
    const arrivalTime = output('arrival-time', 'float32', cellCount);
    const spreadDirection = output('spread-direction', 'float32x2', cellCount);
    const converged = output('converged', 'uint32', 1);
    const iterationCount = output('iteration-count', 'uint32', 1);
    const iterationLimitReached = output('iteration-limit-reached', 'uint32', 1);
    const approximation = output('approximation', 'uint32', 1);
    const ignitions = input('ignitions', 'uint32', options.ignitions);
    const rateFormat =
      options.rawRate instanceof Uint32Array
        ? 'uint32'
        : options.rawRate instanceof Int32Array
          ? 'sint32'
          : 'float32';
    graph.add(
      new GPURasterFireSpread({
        grid,
        cellSizeMode: options.cellSizeMode,
        headRate: makeGPURasterBand(input('rate', rateFormat, options.rawRate).view, grid, {
          ...options.rateMetadata,
          validity: options.validity
            ? input('validity', 'uint32', options.validity).view
            : undefined
        }),
        parameters: parameters.importToGraph(graph),
        ignitionMask: ignitions.view,
        barrierMask: options.barriers
          ? input('barriers', 'uint32', options.barriers).view
          : undefined,
        lengthToBreadth: options.ratios
          ? input('ratios', 'float32', options.ratios).view
          : undefined,
        headDirectionRadians: options.angles
          ? input('angles', 'float32', options.angles).view
          : undefined,
        stencil: options.stencil,
        maximumIterations: options.maximumIterations,
        output: {
          arrivalTime: arrivalTime.view,
          spreadDirection: spreadDirection.view,
          status: {
            converged: converged.view,
            iterationCount: iterationCount.view,
            iterationLimitReached: iterationLimitReached.view,
            approximation: approximation.view
          }
        }
      })
    );
    const compiled = graph.compile();
    owned.push(compiled);
    return {
      parameters,
      ignitions: ignitions.buffer,
      async run() {
        submitGraph(device, compiled, undefined);
        const [times, directions, [convergence], [rounds], [limitReached], [approximate]] =
          await Promise.all([
            readFloat32(arrivalTime.buffer),
            readFloat32(spreadDirection.buffer),
            readUint32(converged.buffer),
            readUint32(iterationCount.buffer),
            readUint32(iterationLimitReached.buffer),
            readUint32(approximation.buffer)
          ]);
        return {times, directions, convergence, rounds, limitReached, approximate};
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

type FireSpreadResult = Awaited<ReturnType<ReturnType<typeof createFixture>['run']>>;

function expectMatchesOracle(result: FireSpreadResult, input: FireSpreadOracleInput) {
  const expected = computeFireSpread(input);
  expect(result.convergence).toBe(1);
  expect(result.limitReached).toBe(0);
  for (const [cell, expectedTime] of expected.times.entries()) {
    const direction = result.directions.slice(2 * cell, 2 * cell + 2);
    const actualTime = result.times[cell];
    if (expectedTime === Infinity || expectedTime === 0) {
      expect(actualTime, `arrival at cell ${cell}`).toBe(expectedTime);
      expect(direction, `direction at cell ${cell}`).toEqual([0, 0]);
      continue;
    }
    // Account for WGSL trigonometry and rounding across edges and accumulated travel times.
    const tolerance = 2e-5 * Math.max(1, expectedTime);
    expect(Number.isFinite(actualTime), `finite arrival at cell ${cell}`).toBe(true);
    expect(Math.abs(actualTime - expectedTime), `arrival at cell ${cell}`).toBeLessThanOrEqual(
      tolerance
    );
    // Different round/queue orders may pick different equal-time routes. Accept only a tight
    // incoming edge with the published direction in the discrete metric.
    const tightDirection = expected.incoming[cell].some(
      edge =>
        Math.abs(expected.times[edge.origin] + edge.time - expectedTime) <= tolerance &&
        Math.abs(direction[0] - edge.direction[0]) < 2e-6 &&
        Math.abs(direction[1] - edge.direction[1]) < 2e-6
    );
    expect(tightDirection, `tight incoming direction at cell ${cell}`).toBe(true);
  }
}

it.each([8, 16] as const)('matches Dijkstra for the %i-neighbor uniform stencil', async stencil => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 9;
  const height = 7;
  const grid = makeGPURasterMetadata({width, height});
  const rates = new Float32Array(width * height).fill(1);
  const ignitions = new Uint32Array(rates.length);
  const ignition = 3 * width + 4;
  ignitions[ignition] = 1;
  const fixture = createFixture(device, {
    grid,
    rawRate: rates,
    ignitions,
    stencil,
    maximumIterations: 16
  });
  try {
    const result = await fixture.run();
    expectMatchesOracle(result, {width, height, headRate: rates, ignitionMask: ignitions, stencil});
    expect(result.times[ignition + width + 2]).toBeCloseTo(
      stencil === 16 ? Math.sqrt(5) : 1 + Math.SQRT2,
      6
    );
  } finally {
    fixture.destroy();
  }
});

it('uses the head, backing and flank rates of a rear-focus ellipse and rotates on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 7;
  const height = 7;
  const ignition = 3 * width + 3;
  const grid = makeGPURasterMetadata({width, height});
  const rates = new Float32Array(width * height).fill(5);
  const ignitions = new Uint32Array(rates.length);
  ignitions[ignition] = 1;
  const lengthToBreadth = 5 / 3;
  const fixture = createFixture(device, {
    grid,
    rawRate: rates,
    ignitions,
    settings: {lengthToBreadth},
    maximumIterations: 16
  });
  try {
    for (const [headDirectionRadians, head, flank, back] of [
      [0, ignition + 1, ignition + width, ignition - 1],
      [Math.PI / 2, ignition + width, ignition + 1, ignition - width]
    ]) {
      fixture.parameters.write(
        getGPURasterFireSpreadParameterValues({lengthToBreadth, headDirectionRadians}, grid)
      );
      const result = await fixture.run();
      expectMatchesOracle(result, {
        width,
        height,
        headRate: rates,
        ignitionMask: ignitions,
        lengthToBreadth,
        headDirectionRadians
      });
      expect(result.times[head]).toBeCloseTo(0.2, 6);
      expect(result.times[flank]).toBeCloseTo(1, 5);
      expect(result.times[back]).toBeCloseTo(1.8, 5);
    }
  } finally {
    fixture.destroy();
  }
});

it('integrates heterogeneous knight crossings and honors band validity, calibration and barriers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 9;
  const height = 7;
  const cellCount = width * height;
  const grid = makeGPURasterMetadata({width, height, cellSize: [2, 3]});
  const rawRate = Float32Array.from({length: cellCount}, (_, index) => ((index % 9) + 1) / 4);
  rawRate[1] = 0;
  rawRate[2] = 99;
  rawRate[3] = NaN;
  const headRate = rawRate.map(value => (value === 99 ? NaN : value * 2));
  const validity = new Uint32Array(cellCount).fill(1);
  validity[4] = 0;
  const barriers = new Uint32Array(cellCount);
  for (let row = 0; row < height; row++) {
    if (row !== 4) barriers[row * width + 5] = 7;
  }
  const ratios = Float32Array.from({length: cellCount}, (_, index) => 1 + (index % 4) / 4);
  const angles = Float32Array.from({length: cellCount}, (_, index) => ((index % 7) - 3) * 0.5);
  ratios[6] = 0.5;
  angles[7] = Infinity;
  const ignitions = new Uint32Array(cellCount);
  for (const cell of [0, 1, 2, 3, 4, 5, 6, 7, 6 * width + 2]) ignitions[cell] = 1;
  const fixture = createFixture(device, {
    grid,
    rawRate,
    ignitions,
    validity,
    barriers,
    ratios,
    angles,
    rateMetadata: {scale: 2, noDataValue: 99},
    settings: {lengthToBreadth: 4, headDirectionRadians: Math.PI},
    maximumIterations: 32
  });
  try {
    const result = await fixture.run();
    expectMatchesOracle(result, {
      width,
      height,
      headRate,
      ignitionMask: ignitions,
      validity,
      barrierMask: barriers,
      lengthToBreadth: ratios,
      headDirectionRadians: angles,
      groundCellSize: () => [2, 3]
    });
    expect(result.times.slice(0, 8)).toEqual([0, ...new Array(7).fill(Infinity)]);
    expect(Number.isFinite(result.times[4 * width + 8])).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it('recovers positive integer rates after offset cancellation and rejects raw no-data', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const zeroRate = 2 ** 24;
  for (const [rawRate, scale] of [
    [Uint32Array.of(zeroRate + 1, zeroRate + 1, zeroRate + 2), 1],
    [Int32Array.of(-zeroRate - 1, -zeroRate - 1, -zeroRate - 2), -1]
  ] as const) {
    const fixture = createFixture(device, {
      grid: makeGPURasterMetadata({width: 3, height: 1}),
      rawRate,
      rateMetadata: {scale, offset: -zeroRate, noDataValue: rawRate[2]},
      ignitions: Uint32Array.of(1, 0, 1),
      maximumIterations: 3
    });
    try {
      const result = await fixture.run();
      expect(result.times).toEqual([0, 1, Infinity]);
      expect(result.directions).toEqual([0, 0, 1, 0, 0, 0]);
      expect([result.convergence, result.limitReached]).toEqual([1, 0]);
    } finally {
      fixture.destroy();
    }
  }
});

it('charges all four crossed rates for a one-round knight move', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 3;
  const height = 2;
  const grid = makeGPURasterMetadata({width, height});
  const rates = Float32Array.of(2, 1, 2, 2, 0.5, 2);
  const ignitions = Uint32Array.of(1, 0, 0, 0, 0, 0);
  const fixture = createFixture(device, {grid, rawRate: rates, ignitions, maximumIterations: 1});
  try {
    const result = await fixture.run();
    expect([result.convergence, result.limitReached, result.rounds]).toEqual([0, 1, 1]);
    const oracle = computeFireSpread({width, height, headRate: rates, ignitionMask: ignitions});
    const direct = oracle.incoming[5].find(edge => edge.origin === 0)!;
    expect(result.times[5]).toBeCloseTo(direct.time, 6);
    expect(result.directions[10]).toBeCloseTo(direct.direction[0], 6);
    expect(result.directions[11]).toBeCloseTo(direct.direction[1], 6);
  } finally {
    fixture.destroy();
  }
});

it('does not cut across a blocked diagonal corner or jump a one-cell firebreak', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 3;
  const height = 2;
  const grid = makeGPURasterMetadata({width, height});
  const rates = new Float32Array(6).fill(1);
  const ignitions = Uint32Array.of(1, 0, 0, 0, 0, 0);
  for (const barriers of [Uint32Array.of(0, 1, 0, 1, 0, 0), Uint32Array.of(0, 2, 0, 0, 2, 0)]) {
    const fixture = createFixture(device, {
      grid,
      rawRate: rates,
      ignitions,
      barriers,
      maximumIterations: 4
    });
    try {
      const result = await fixture.run();
      expectMatchesOracle(result, {
        width,
        height,
        headRate: rates,
        ignitionMask: ignitions,
        barrierMask: barriers
      });
      expect(result.times[5]).toBe(Infinity);
    } finally {
      fixture.destroy();
    }
  }
});

it.each([
  0, 1, 2, 16
])('publishes the last completed round for a budget of %i', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 7;
  const grid = makeGPURasterMetadata({width, height: 1, cellSize: [2, 3]});
  const rates = new Float32Array(width).fill(2);
  const ignitions = Uint32Array.of(1, 0, 0, 0, 0, 0, 0);
  const fixture = createFixture(device, {grid, rawRate: rates, ignitions, maximumIterations});
  try {
    const result = await fixture.run();
    const reached = Math.min(maximumIterations + 1, width);
    expect(result.times).toEqual(
      Array.from({length: width}, (_, cell) => (cell < reached ? cell : Infinity))
    );
    expect(result.directions).toEqual(
      Array.from({length: width}, (_, cell) =>
        cell > 0 && cell < reached ? [1, 0] : [0, 0]
      ).flat()
    );
    expect(result.convergence).toBe(maximumIterations === 16 ? 1 : 0);
    expect(result.limitReached).toBe(1 - result.convergence);
    expect(result.rounds).toBe(Math.min(maximumIterations, width));
    expect(result.approximate).toBe(1);
    if (maximumIterations === 16) {
      fixture.ignitions.write(new Uint32Array(width));
      const replay = await fixture.run();
      expect(replay.times).toEqual(new Array(width).fill(Infinity));
      expect(replay.directions).toEqual(new Array(2 * width).fill(0));
      expect([replay.convergence, replay.limitReached, replay.rounds]).toEqual([1, 0, 1]);
    }
  } finally {
    fixture.destroy();
  }
});

it('evaluates geographic ground scale at the midpoint row for distance and direction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 4;
  const height = 4;
  const grid = makeGPURasterMetadata({width, height, cellSize: [0.002, 0.001], origin: [0, 60]});
  const rates = new Float32Array(width * height).fill(2);
  const ignitions = new Uint32Array(rates.length);
  ignitions[width + 1] = 1;
  const fixture = createFixture(device, {
    grid,
    rawRate: rates,
    ignitions,
    cellSizeMode: 'geographic',
    maximumIterations: 8
  });
  try {
    const georeference = getRasterGridGeoreference(grid);
    const result = await fixture.run();
    expectMatchesOracle(result, {
      width,
      height,
      headRate: rates,
      ignitionMask: ignitions,
      groundCellSize: row => getRasterGroundCellSize('geographic', georeference, row, height)
    });
  } finally {
    fixture.destroy();
  }
});

it('treats out-of-range replayed latitude edges as barriers before seeding and recovers on valid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 2, height: 1, origin: [0, 60]});
  const fixture = createFixture(device, {
    grid,
    rawRate: Float32Array.of(1, 1),
    ignitions: Uint32Array.of(1, 0),
    cellSizeMode: 'geographic',
    maximumIterations: 3
  });
  try {
    const valid = getGPURasterFireSpreadParameterValues({}, grid);
    for (const edges of [
      [94, 92],
      [-89, -91]
    ]) {
      const invalid = valid.slice();
      invalid.set(edges, 2);
      fixture.parameters.write(invalid);
      const result = await fixture.run();
      expect(result.times).toEqual([Infinity, Infinity]);
      expect(result.directions).toEqual([0, 0, 0, 0]);
    }
    fixture.parameters.write(valid);
    const recovered = await fixture.run();
    expect(recovered.times[0]).toBe(0);
    expect(recovered.times[1]).toBeGreaterThan(0);
    expect(Number.isFinite(recovered.times[1])).toBe(true);
    expect(recovered.directions).toEqual([0, 0, 1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('retains small travel increments after crossing a region with a very slow rate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const largeTime = 2 ** 24;
  const fixture = createFixture(device, {
    grid: makeGPURasterMetadata({width: 4, height: 1}),
    rawRate: Float32Array.of(2 ** -25, 1, 1, 1),
    ignitions: Uint32Array.of(1, 0, 0, 0),
    maximumIterations: 8
  });
  try {
    const result = await fixture.run();
    // The first edge spends half its length at each endpoint's rate, then two unit-time edges.
    expect(result.times).toEqual([0, largeTime, largeTime + 2, largeTime + 2]);
    expect(result.directions).toEqual([0, 0, 1, 0, 1, 0, 1, 0]);
    expect([result.convergence, result.limitReached, result.rounds]).toEqual([1, 0, 4]);
  } finally {
    fixture.destroy();
  }
});

it('matches the oracle float32 words for normal travel increments below the rounding helper cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 4;
  const height = 1;
  const headRate = Float32Array.of(2 ** 85, 2 ** 110, 2 ** 110, 2 ** 110);
  const ignitionMask = Uint32Array.of(1, 0, 0, 0);
  const fixture = createFixture(device, {
    grid: makeGPURasterMetadata({width, height}),
    rawRate: headRate,
    ignitions: ignitionMask,
    maximumIterations: 8
  });
  try {
    const expected = Float32Array.from(
      computeFireSpread({width, height, headRate, ignitionMask}).times
    );
    const result = await fixture.run();
    expect(new Uint32Array(Float32Array.from(result.times).buffer)).toEqual(
      new Uint32Array(expected.buffer)
    );
    expect([result.convergence, result.limitReached, result.rounds]).toEqual([1, 0, 4]);
  } finally {
    fixture.destroy();
  }
});

it('cancels large ground size against rate before the diagonal length can overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const side = 3 * 2 ** 126;
  const fixture = createFixture(device, {
    grid: makeGPURasterMetadata({width: 2, height: 2, cellSize: side, origin: [0, side]}),
    rawRate: new Float32Array(4).fill(side),
    ignitions: Uint32Array.of(1, 0, 0, 0),
    maximumIterations: 4
  });
  try {
    const result = await fixture.run();
    expect(result.convergence).toBe(1);
    expect(result.times[1]).toBeCloseTo(1, 6);
    expect(result.times[2]).toBeCloseTo(1, 6);
    expect(result.times[3]).toBeCloseTo(Math.SQRT2, 6);
    expect(result.directions[6]).toBeCloseTo(Math.SQRT1_2, 6);
    expect(result.directions[7]).toBeCloseTo(Math.SQRT1_2, 6);
  } finally {
    fixture.destroy();
  }
});

it('reports the physical-front approximation for a narrow ellipse aimed off the stencil', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 5;
  const height = 2;
  const headRate = new Float32Array(width * height).fill(1);
  const ignitionMask = new Uint32Array(headRate.length);
  ignitionMask[0] = 1;
  const lengthToBreadth = 16;
  const headDirectionRadians = Math.atan2(1, 4);
  const fixture = createFixture(device, {
    grid: makeGPURasterMetadata({width, height}),
    rawRate: headRate,
    ignitions: ignitionMask,
    settings: {lengthToBreadth, headDirectionRadians},
    maximumIterations: 8
  });
  try {
    const result = await fixture.run();
    expectMatchesOracle(result, {
      width,
      height,
      headRate,
      ignitionMask,
      lengthToBreadth,
      headDirectionRadians
    });
    // For homogeneous spread, all paths to (4, 1) have the same head projection.
    // The shortest stencil length is two east moves and one knight move.
    const continuous = Math.sqrt(17);
    const stencilLength = 2 + Math.sqrt(5);
    const eccentricity = Math.sqrt(255 / 256);
    const analyticStencil = continuous + (stencilLength - continuous) / (1 - eccentricity);
    expect(result.times[9]).toBeCloseTo(analyticStencil, 3);
    expect(result.times[9] / continuous).toBeGreaterThan(15);
    expect(result.approximate).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('propagates across the relaxation workgroup boundary into the partial final group', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 259;
  const ignitions = new Uint32Array(width);
  ignitions[255] = 1;
  const fixture = createFixture(device, {
    grid: makeGPURasterMetadata({width, height: 1}),
    rawRate: new Float32Array(width).fill(1),
    ignitions,
    maximumIterations: 4
  });
  try {
    const result = await fixture.run();
    expect(result.times.slice(254)).toEqual([1, 0, 1, 2, 3]);
    expect(result.directions.slice(2 * 256)).toEqual([1, 0, 1, 0, 1, 0]);
    expect([result.convergence, result.limitReached, result.rounds]).toEqual([0, 1, 4]);
  } finally {
    fixture.destroy();
  }
});

it('keeps the first D8 direction when opposite ignitions reach a cell in the same round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, {
    grid: makeGPURasterMetadata({width: 3, height: 1}),
    rawRate: Float32Array.of(1, 1, 1),
    ignitions: Uint32Array.of(1, 0, 1),
    maximumIterations: 4
  });
  try {
    const result = await fixture.run();
    expect(result.times).toEqual([0, 1, 0]);
    expect(result.directions).toEqual([0, 0, 1, 0, 0, 0]);
    expect([result.convergence, result.limitReached, result.rounds]).toEqual([1, 0, 2]);
  } finally {
    fixture.destroy();
  }
});
