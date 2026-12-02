// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPURasterSpectralPoisson,
  getGPURasterSpectralPoissonParameterValues,
  MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA
} from '../../../src/raster-analysis/spectral-poisson';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  applyPoissonStencil,
  getForcingMean,
  getRemovedForcingMean,
  makePoissonMode,
  solvePoissonOnCPU,
  type SpectralPoissonOracleGrid
} from './spectral-poisson-oracle';

/** Values are O(1); this absolute tolerance covers both FFT and finite-difference rounding. */
const ABSOLUTE_TOLERANCE = 5e-5;

function createSolve(
  device: Device,
  options: SpectralPoissonOracleGrid,
  rawForcing: Float32Array,
  calibration = {scale: -0.5, offset: 2}
) {
  const {width, height, alpha, boundary, columnSpacing, rowSpacing} = options;
  const cellCount = width * height;
  const graph = new GPUCommandGraph(device);
  const source = createInputBuffer(device, Float32Array.from([NaN, ...rawForcing, NaN]));
  const mask = createInputBuffer(
    device,
    Uint32Array.from({length: cellCount + 2}, (_, index) =>
      index > 0 && index <= cellCount ? 7 : 0
    )
  );
  const values = createOutputBuffer(device, cellCount + 3);
  const validity = createOutputBuffer(device, cellCount + 3);
  const removedMean = createOutputBuffer(device, 1);
  const invalidCount = createOutputBuffer(device, 1);
  const complete = createOutputBuffer(device, 1);
  const parameters = new GPUParameterBuffer(device, {
    id: 'alpha',
    format: 'float32',
    length: 1,
    values: getGPURasterSpectralPoissonParameterValues({alpha})
  });
  values.write(Float32Array.from({length: cellCount + 3}, () => 91));
  validity.write(Uint32Array.from({length: cellCount + 3}, () => 92));

  const sourceView = importGraphBuffer(graph, 'source', source, 'float32');
  const maskView = importGraphBuffer(graph, 'mask', mask, 'uint32');
  const valuesView = importGraphBuffer(graph, 'values', values, 'float32');
  const validityView = importGraphBuffer(graph, 'validity', validity, 'uint32');
  graph.add(
    new GPURasterSpectralPoisson({
      grid: {
        ...makeGPURasterMetadata({width, height}),
        // 90° rotation and reflection. The unequal column and row scales must follow the affine.
        affine: [0, rowSpacing, 15, columnSpacing, 0, -70]
      },
      input: {
        id: 'forcing',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: graph.createDataView(sourceView.buffer, {
            format: 'float32',
            byteOffset: 4,
            length: cellCount + 1
          })
        },
        validity: graph.createDataView(maskView.buffer, {
          format: 'uint32',
          byteOffset: 4,
          length: cellCount + 1
        }),
        // Test canonical calibration and comparison against a raw sentinel before calibration.
        noDataValue: -999,
        ...calibration
      },
      boundary,
      parameters: parameters.importToGraph(graph),
      output: {
        values: graph.createDataView(valuesView.buffer, {
          format: 'float32',
          byteOffset: 4,
          length: cellCount + 1
        }),
        validity: graph.createDataView(validityView.buffer, {
          format: 'uint32',
          byteOffset: 4,
          length: cellCount + 1
        }),
        removedMean: importGraphBuffer(graph, 'removed-mean', removedMean, 'float32'),
        status: {
          invalidCount: importGraphBuffer(graph, 'invalid-count', invalidCount, 'uint32'),
          complete: importGraphBuffer(graph, 'complete', complete, 'uint32')
        }
      }
    })
  );
  const compiled = graph.compile();
  return {
    source,
    mask,
    parameters,
    async run() {
      submitGraph(device, compiled);
      const [solution, flags, mean, invalid, completed] = await Promise.all([
        readFloat32(values),
        readUint32(validity),
        readFloat32(removedMean),
        readUint32(invalidCount),
        readUint32(complete)
      ]);
      expect([solution[0], ...solution.slice(cellCount + 1)]).toEqual([91, 91, 91]);
      expect([flags[0], ...flags.slice(cellCount + 1)]).toEqual([92, 92, 92]);
      return {
        values: solution.slice(1, cellCount + 1),
        validity: flags.slice(1, cellCount + 1),
        removedMean: mean[0],
        invalidCount: invalid[0],
        complete: completed[0]
      };
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      [source, mask, values, validity, removedMean, invalidCount, complete].forEach(buffer =>
        buffer.destroy()
      );
    }
  };
}

function expectInvalidSolution(
  result: Awaited<ReturnType<ReturnType<typeof createSolve>['run']>>,
  invalidCount: number
) {
  expect(result.complete).toBe(0);
  expect(result.invalidCount).toBe(invalidCount);
  expect(result.removedMean).toBeNaN();
  expect(result.validity.every(flag => flag === 0)).toBe(true);
  result.values.forEach(value => expect(value).toBeNaN());
}

function expectNear(actual: number, expected: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(ABSOLUTE_TOLERANCE);
}

function expectValidSolution(
  result: Awaited<ReturnType<ReturnType<typeof createSolve>['run']>>,
  forcing: ArrayLike<number>,
  grid: SpectralPoissonOracleGrid
) {
  expect(result.complete).toBe(1);
  expect(result.invalidCount).toBe(0);
  expect(result.validity).toEqual(Array.from({length: forcing.length}, () => 1));
  const mean = getRemovedForcingMean(forcing, grid);
  expectNear(result.removedMean, mean);
  const expected = solvePoissonOnCPU(forcing, grid);
  result.values.forEach((value, index) => expectNear(value, expected[index]));
  applyPoissonStencil(result.values, grid).forEach((value, index) =>
    expectNear(value, forcing[index] - mean)
  );
  if (grid.alpha === 0 && grid.boundary !== 'dirichlet') {
    expectNear(result.values.reduce((sum, value) => sum + value, 0) / forcing.length, 0);
  }
}

for (const [boundary, alpha, width, height] of [
  ['periodic', 0, 8, 4],
  ['periodic', 0.625, 8, 4],
  ['neumann', 0, 8, 4],
  ['neumann', 0.625, 1, 4],
  ['dirichlet', 0, 4, 8],
  ['dirichlet', 0.625, 4, 8]
] as const) {
  it(`solves ${boundary} on ${width}×${height} at alpha=${alpha} and satisfies the finite-difference residual`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const grid = {width, height, alpha, boundary, columnSpacing: 2, rowSpacing: 3};
    const analytic = makePoissonMode(grid);
    const forcingValues = applyPoissonStencil(analytic, grid);
    const extraMean = alpha === 0 && boundary !== 'dirichlet' ? 3.25 : 0;
    const raw = Float32Array.from(forcingValues, value => (value + extraMean - 2) / -0.5);
    const forcing = Float64Array.from(raw, value => -0.5 * value + 2);
    const solve = createSolve(device, grid, raw);
    try {
      const result = await solve.run();
      expectValidSolution(result, forcing, grid);
      result.values.forEach((value, index) => expectNear(value, analytic[index]));
    } finally {
      solve.destroy();
    }
  });
}

const UNIT_PERIODIC_GRID = {
  width: 2,
  height: 2,
  alpha: 1,
  boundary: 'periodic',
  columnSpacing: 1,
  rowSpacing: 1
} as const;
const IDENTITY_CALIBRATION = {scale: 1, offset: 0} as const;

it('marks an ill-conditioned row mode incomplete and recovers when screening stabilizes it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const epsilon = 2 ** -26;
  const forcing = Float32Array.of(1, -1, epsilon, epsilon, 1, -1, -epsilon, -epsilon);
  const grid = {...UNIT_PERIODIC_GRID, width: 4, rowSpacing: 32768, alpha: 0};
  const expected = solvePoissonOnCPU(forcing, grid);
  expectNear(getForcingMean(expected.subarray(0, 4)), 2);
  expectNear(getForcingMean(expected.subarray(4)), -2);
  const solve = createSolve(device, grid, forcing, IDENTITY_CALIBRATION);
  try {
    expectInvalidSolution(await solve.run(), 0);
    const alpha = 0.5;
    solve.parameters.write(getGPURasterSpectralPoissonParameterValues({alpha}));
    expectValidSolution(await solve.run(), forcing, {...grid, alpha});
    solve.parameters.write(getGPURasterSpectralPoissonParameterValues());
    expectInvalidSolution(await solve.run(), 0);
  } finally {
    solve.destroy();
  }
});

for (const boundary of ['periodic', 'neumann'] as const) {
  it(`preserves the ${boundary} projected solution under large constant forcing shifts`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const grid = {...UNIT_PERIODIC_GRID, boundary, alpha: 0};
    const forcing = Float32Array.of(2, 0, 0, 0);
    const solve = createSolve(device, grid, forcing, IDENTITY_CALIBRATION);
    try {
      const baseline = await solve.run();
      expectValidSolution(baseline, forcing, grid);
      expectNear(baseline.values[0], boundary === 'periodic' ? 0.3125 : 0.625);
      for (const offset of [2 ** 24, -(2 ** 25)]) {
        const shifted = forcing.map(value => value + offset);
        solve.source.write(Float32Array.of(NaN, ...shifted, NaN));
        const result = await solve.run();
        expect(result.complete).toBe(1);
        expect(result.removedMean).toBe(offset);
        result.values.forEach((value, index) => expectNear(value, baseline.values[index]));
      }
    } finally {
      solve.destroy();
    }
  });
}

it('recovers the screened constant and removed mean when the forward FFT loses DC to cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const forcing = new Float32Array([1, -1, 2 ** -26, 2 ** -26, 1, -1, 2 ** -26, 2 ** -26]);
  const grid = {...UNIT_PERIODIC_GRID, width: 4, alpha: 2 ** -27};
  const solve = createSolve(device, grid, forcing, IDENTITY_CALIBRATION);
  try {
    const screened = await solve.run();
    expectValidSolution(screened, forcing, grid);
    expectNear(getForcingMean(screened.values), 1);
    solve.parameters.write(getGPURasterSpectralPoissonParameterValues());
    const poisson = await solve.run();
    expect(poisson.complete).toBe(1);
    // The residual alone cannot see this small mean. Check the exact diagnostic.
    expect(poisson.removedMean).toBe(2 ** -27);
    expectNear(getForcingMean(poisson.values), 0);

    // The exact mean spans more bits than a 96-bit accumulator with a shared scale can retain.
    const wide = [2 ** 120, -(2 ** 120), -(2 ** -40), -(2 ** -40)];
    solve.source.write(new Float32Array([NaN, ...wide, ...wide, NaN]));
    const cancellation = await solve.run();
    expect(cancellation.complete).toBe(1);
    expect(cancellation.removedMean).toBe(-(2 ** -41));
  } finally {
    solve.destroy();
  }
});

it('publishes the correctly rounded subnormal removed mean word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const forcing = new Float32Array(
    Uint32Array.of(0, 0, 0, 0, 0x00800000, 0x00800000, 0x00800000, 0x00800005).buffer
  );
  const grid = {...UNIT_PERIODIC_GRID, width: 4, alpha: 0};
  const solve = createSolve(device, grid, forcing, IDENTITY_CALIBRATION);
  try {
    const result = await solve.run();
    expect(result.complete).toBe(1);
    expect(new Uint32Array(Float32Array.of(result.removedMean).buffer)[0]).toBe(0x00400001);
  } finally {
    solve.destroy();
  }
});

it('distinguishes large representable constant solutions from true reconstruction overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const forcing = new Float32Array(4).fill(2 ** 127);
  const solve = createSolve(device, UNIT_PERIODIC_GRID, forcing, IDENTITY_CALIBRATION);
  try {
    const representable = await solve.run();
    expect(representable.values).toEqual(Array.from(forcing));
    expect(representable.validity).toEqual([1, 1, 1, 1]);
    expect(representable.complete).toBe(1);
    expect(representable.invalidCount).toBe(0);
    solve.parameters.write(getGPURasterSpectralPoissonParameterValues({alpha: 0.5}));
    expectInvalidSolution(await solve.run(), 0);
    solve.parameters.write(getGPURasterSpectralPoissonParameterValues({alpha: 1}));
    expect((await solve.run()).values).toEqual(Array.from(forcing));
  } finally {
    solve.destroy();
  }
});

it('rejects raw subnormal bits and marks calibrated subnormal forcing before any FFT', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {...UNIT_PERIODIC_GRID, alpha: MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA};
  const initial = new Float32Array(4).fill(2 ** -126);
  const raw = createSolve(device, grid, initial, IDENTITY_CALIBRATION);
  try {
    expect((await raw.run()).values).toEqual([1, 1, 1, 1]);
    raw.source.write(Uint32Array.of(0, 0x00400000, 0x00400000, 0x00400000, 0x00400000, 0));
    expectInvalidSolution(await raw.run(), 4);
  } finally {
    raw.destroy();
  }
  const calibrated = createSolve(device, grid, initial, {scale: 0.5, offset: 0});
  try {
    expectInvalidSolution(await calibrated.run(), 4);
  } finally {
    calibrated.destroy();
  }
});

it('invalidates an FFT input whose exponent span exceeds the normal packing range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const forcing = Float32Array.of(2 ** 127, 2 ** -126, 0, 0);
  const solve = createSolve(device, UNIT_PERIODIC_GRID, forcing, IDENTITY_CALIBRATION);
  try {
    expectInvalidSolution(await solve.run(), 0);
  } finally {
    solve.destroy();
  }
});

it('rewrites results and status on screening changes, missing input and arithmetic failure', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {
    width: 4,
    height: 2,
    alpha: 0,
    boundary: 'neumann' as const,
    columnSpacing: 1,
    rowSpacing: 2
  };
  const raw = new Float32Array([1, 0, -1, 2, 3, 0, -2, 1]);
  const forcing = Float64Array.from(raw, value => -0.5 * value + 2);
  const solve = createSolve(device, grid, raw);
  try {
    expectValidSolution(await solve.run(), forcing, grid);
    solve.parameters.write(getGPURasterSpectralPoissonParameterValues({alpha: 0.5}));
    expectValidSolution(await solve.run(), forcing, {...grid, alpha: 0.5});

    solve.mask.write(Uint32Array.from([0, 0, ...raw.slice(1).map(() => 1), 0]));
    solve.source.write(Float32Array.from([NaN, 1, -999, Infinity, ...raw.slice(3), NaN]));
    expectInvalidSolution(await solve.run(), 3);
    solve.mask.write(Uint32Array.from([0, ...raw.map(() => 1), 0]));
    solve.source.write(Float32Array.from([NaN, ...raw, NaN]));
    solve.parameters.write(new Float32Array([1e-43]));
    expectInvalidSolution(await solve.run(), 0);

    solve.parameters.write(
      getGPURasterSpectralPoissonParameterValues({
        alpha: MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA
      })
    );
    const smallScreen = await solve.run();
    expect(smallScreen.complete).toBe(1);
    expect(smallScreen.invalidCount).toBe(0);
    // The DC offset is large enough that the finite nonconstant variations round away on output.
    expect(smallScreen.values).toEqual(Array.from(raw, () => 1.75 * 2 ** 126));
    solve.parameters.write(getGPURasterSpectralPoissonParameterValues());
    expectValidSolution(await solve.run(), forcing, grid);
  } finally {
    solve.destroy();
  }
});
