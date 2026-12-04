// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPULineIntegralConvolutionParameterValues,
  GPULineIntegralConvolution,
  GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT,
  GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH,
  type GPULineIntegralConvolutionSettings
} from '../../../src/raster-analysis/flow-texture/index';
import type {FieldRaster} from '../../../src/raster-analysis/vector-field-common/vector-field-sampling';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  convolveLineIntegralOnCPU,
  getLineIntegralConvolutionNoise
} from '../../oracles/line-integral-convolution-cpu';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  CANCELLATION_CASES,
  CANCELLATION_NOISE,
  CANCELLATION_SETTINGS,
  getCancellationLICReference,
  getExactPixelNumerators,
  NEAR_PARALLEL_VELOCITY,
  ROW_ALIGNED_CANCELLATION_CASE
} from './lic-affine-cancellation-reference';
import {ORDINARY_STEP_CASES, ORDINARY_STEP_COMPARISON_WGSL} from './lic-ordinary-step-fixture';
import {
  getLICSpeedNormalizationReference,
  LIC_INFINITY_WORD,
  LIC_INTERPOLATION_LIMIT,
  LIC_NO_DATA_SPEED_WORD,
  LIC_OVERFLOW_BOUNDARY_CASE,
  LIC_OVERFLOW_BOUNDARY_MINIMUM_WORD,
  SPEED_NORMALIZATION_CASES
} from './lic-speed-normalization-reference';

function createConvolution(
  graph: GPUCommandGraph,
  grid: GPURasterMetadata,
  field: FieldRaster,
  stepCount: number
) {
  const length = grid.width * grid.height;
  return new GPULineIntegralConvolution({
    id: 'affine',
    grid,
    fieldWidth: field.width,
    fieldHeight: field.height,
    stepCount,
    velocities: createTransientView(graph, 'field', 'float32x2', field.width * field.height),
    parameters: createTransientView(
      graph,
      'settings',
      'float32',
      GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH
    ),
    uint32Parameters: createTransientView(graph, 'words', 'uint32', 4),
    output: {
      values: createTransientView(graph, 'values', 'float32', length),
      speeds: createTransientView(graph, 'speeds', 'float32', length)
    }
  });
}

function executeConvolution(
  grid: GPURasterMetadata,
  field: FieldRaster,
  settings: GPULineIntegralConvolutionSettings,
  noise: Float32Array,
  stepCount = 1
) {
  const parameters = getGPULineIntegralConvolutionParameterValues(settings, grid);
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  recordWGSLKernelNodes(graph);
  try {
    const [, convolutionNode] = createConvolution(graph, grid, field, stepCount).getCommandNodes(
      graph
    );
    const memory = createCPUGraphMemory();
    const kernel = getWGSLKernelNodeRecord(graph, convolutionNode.id)!;
    const speedBinding = kernel.bindings.find(binding => binding.name === 'speeds');
    expect(speedBinding?.view.format).toBe('float32');
    expect(speedBinding?.type).toBe('u32');
    const views = Object.fromEntries(kernel.bindings.map(binding => [binding.name, binding.view]));
    memory.write(views['velocities'], field.velocities);
    memory.write(views['parameters'], parameters);
    memory.write(views['noise'], noise);
    executeCommandNodesOnCPU([convolutionNode], memory);
    return {
      values: memory.readFloat32(views['values']),
      speeds: memory.readFloat32(views['speeds']),
      speedWords: memory.readUint32(views['speeds'])
    };
  } finally {
    device.destroy();
  }
}

function reverseRows(values: Float32Array, width: number): Float32Array {
  const height = values.length / width;
  return values.map(
    (_, index) => values[(height - 1 - Math.floor(index / width)) * width + (index % width)]
  );
}

const FIELD_PLACEMENT = {origin: [0, 0], cellSize: [1, 1]} as const;
const ASYMMETRIC_FIELD = {
  width: 3,
  height: 3,
  velocities: Float32Array.of(
    1,
    0.25,
    2,
    0.25,
    3,
    0.25,
    2,
    0.5,
    3,
    0.5,
    4,
    0.5,
    3,
    0.75,
    4,
    0.75,
    5,
    0.75
  )
};

it('north-up and south-up grids convolve the same world image with the same world noise', () => {
  const southFirst: GPURasterMetadata = {
    width: 3,
    height: 3,
    pixelInterpretation: 'area',
    affine: [1, 0, 0, 0, 1, 0]
  };
  const northFirst: GPURasterMetadata = {...southFirst, affine: [1, 0, 0, 0, -1, 3]};
  const settings = {fieldPlacement: FIELD_PLACEMENT, stepLength: 0.86, phase: 0.25, period: 5};
  // The real noise is seeded by pixel index. Reflect the injected noise so the two grids
  // convolve the same world signal, isolating placement from a change in noise realization.
  const noise = Float32Array.of(0.25, 0.5, 0.125, 0, 0.875, 0.75, 0.125, 0.25, 0.625);
  const south = executeConvolution(southFirst, ASYMMETRIC_FIELD, settings, noise);
  const north = executeConvolution(northFirst, ASYMMETRIC_FIELD, settings, reverseRows(noise, 3));
  expect(south.values).not.toEqual(noise);
  expect(reverseRows(north.speeds, 3)).toEqual(south.speeds);
  expect(reverseRows(north.values, 3)).toEqual(south.values);
});

it('a rotated grid samples its world centres and traces world east along the output row axis', () => {
  const grid: GPURasterMetadata = {
    width: 2,
    height: 3,
    pixelInterpretation: 'area',
    affine: [0, -1, 3, 1, 0, 0]
  };
  const field = {
    width: 3,
    height: 2,
    velocities: Float32Array.of(1, 0, 2, 0, 3, 0, 1, 0, 2, 0, 3, 0)
  };
  const noise = Float32Array.of(0, 0.125, 0.25, 0.375, 0.5, 0.625);
  const actual = executeConvolution(
    grid,
    field,
    {fieldPlacement: FIELD_PLACEMENT, stepLength: 0.75},
    noise
  );
  expect(Array.from(actual.speeds)).toEqual([3, 3, 2, 2, 1, 1]);
  expect(actual.values[0]).toBeCloseTo(0.25 / 3, 6);
  expect(actual.values[2]).toBeCloseTo(0.25, 6);
  expect(actual.values[4]).toBeCloseTo((0.5 + 0.5 * 0.25) / 1.5, 6);
});

it('keeps the website wind image when a north-up grid replaces screen-space velocity', () => {
  const screenGrid: GPURasterMetadata = {
    width: 6,
    height: 6,
    pixelInterpretation: 'area',
    affine: [0.5, 0, 0, 0, 0.5, 0]
  };
  const worldGrid: GPURasterMetadata = {...screenGrid, affine: [0.5, 0, 0, 0, -0.5, 3]};
  const screenField = {
    ...ASYMMETRIC_FIELD,
    velocities: ASYMMETRIC_FIELD.velocities.map((value, index) => (index % 2 ? -value : value))
  };
  const noise = Float32Array.from({length: 36}, (_, index) =>
    getLineIntegralConvolutionNoise(index % 6, Math.floor(index / 6), 17)
  );
  const settings = {stepLength: 0.81, phase: 0.25, period: 5};
  const screen = executeConvolution(
    screenGrid,
    screenField,
    {...settings, fieldPlacement: FIELD_PLACEMENT},
    noise,
    3
  );
  const world = executeConvolution(
    worldGrid,
    ASYMMETRIC_FIELD,
    {...settings, fieldPlacement: {origin: [0, 3], cellSize: [1, -1]}},
    noise,
    3
  );
  expect(world).toEqual(screen);
});

it('point samples start at integer affine coordinates while area samples start at half indices', () => {
  const area: GPURasterMetadata = {
    width: 2,
    height: 2,
    pixelInterpretation: 'area',
    affine: [1, 0, 0, 0, 1, 0]
  };
  const point: GPURasterMetadata = {...area, pixelInterpretation: 'point'};
  const translatedPoint: GPURasterMetadata = {...point, affine: [1, 0, 0.5, 0, 1, 0.5]};
  const noise = Float32Array.of(0, 0.25, 0.5, 0.75);
  const settings = {fieldPlacement: FIELD_PLACEMENT, stepLength: 0.85};
  const areaResult = executeConvolution(area, ASYMMETRIC_FIELD, settings, noise);
  const pointResult = executeConvolution(point, ASYMMETRIC_FIELD, settings, noise);
  const translated = executeConvolution(translatedPoint, ASYMMETRIC_FIELD, settings, noise);
  expect(pointResult.speeds[3]).toBeCloseTo(Math.hypot(2, 0.375), 6);
  expect(areaResult.speeds[3]).toBeCloseTo(Math.hypot(3, 0.5), 6);
  expect(translated).toEqual(areaResult);
});

const COLUMN_ALIGNED_FIELD = {
  width: 2,
  height: 2,
  velocities: Float32Array.of(3, 5, 3, 5, 3, 5, 3, 5)
};

function createShearGrid(normalizedDeterminant: number, axisScale: number): GPURasterMetadata {
  // For positive rowY the ratio is (rowY - 5) / (rowY + 5). Opposite product signs give 1.
  const rowY =
    normalizedDeterminant === 1
      ? -5
      : (5 * (1 + normalizedDeterminant)) / (1 - normalizedDeterminant);
  return {
    width: 3,
    height: 3,
    pixelInterpretation: 'point',
    affine: [3 * axisScale, 3 * axisScale, 0, 5 * axisScale, rowY * axisScale, 0]
  };
}

it.each([
  1,
  2 ** -4,
  2 ** -8,
  2 ** -11,
  GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT * (1 + 2 ** -8)
])('convolves a column-aligned field at normalized determinant %s', normalizedDeterminant => {
  for (const axisScale of [1, 2 ** 64, 2 ** -64]) {
    const grid = createShearGrid(normalizedDeterminant, axisScale);
    const fieldCellSize = 32 * axisScale;
    const settings = {
      fieldPlacement: {
        origin: [-fieldCellSize, -fieldCellSize],
        cellSize: [fieldCellSize, fieldCellSize]
      } as const,
      stepLength: 1
    };
    const parameters = getGPULineIntegralConvolutionParameterValues(settings, grid);
    const diagonalProduct = parameters[6] * parameters[7];
    const offDiagonalProduct = parameters[12] * parameters[13];
    const packedRatio =
      Math.abs(diagonalProduct - offDiagonalProduct) /
      (Math.abs(diagonalProduct) + Math.abs(offDiagonalProduct));
    expect(Math.abs(packedRatio - normalizedDeterminant)).toBeLessThan(2 ** -24);
    expect(parameters[15]).toBe(Number(axisScale !== 1));
    const oracle = convolveLineIntegralOnCPU(COLUMN_ALIGNED_FIELD, 3, 3, 1, parameters, 0, 'point');
    const interpreted = executeConvolution(grid, COLUMN_ALIGNED_FIELD, settings, oracle.noise);
    const expected = (oracle.noise[4] + 0.5 * (oracle.noise[3] + oracle.noise[5])) / 2;
    expect(oracle.values[4]).toBeCloseTo(expected, 7);
    expect(interpreted.values[4]).toBeCloseTo(expected, 7);
  }
});

it('rejects a packed output affine just below the minimum normalized determinant', () => {
  const grid = createShearGrid(
    GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT * (1 - 2 ** -8),
    1
  );
  const message =
    / grid\.affine packed normalized determinant must be at least GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT \(0\.000244140625\)$/;
  expect(() =>
    getGPULineIntegralConvolutionParameterValues({fieldPlacement: FIELD_PLACEMENT}, grid)
  ).toThrow(new RegExp(`^GPULineIntegralConvolution${message.source}`));

  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    expect(() => createConvolution(graph, grid, COLUMN_ALIGNED_FIELD, 1)).toThrow(
      new RegExp(`^affine${message.source}`)
    );
  } finally {
    device.destroy();
  }
});

it('convolves a diagonal grid when only the float32 determinant would overflow', () => {
  const cellSize = [2 ** 80, 2 ** 48] as const;
  const grid: GPURasterMetadata = {
    width: 2,
    height: 3,
    pixelInterpretation: 'area',
    affine: [cellSize[0], 0, 0, 0, cellSize[1], 0]
  };
  const field = {
    width: 2,
    height: 3,
    velocities: Float32Array.of(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1)
  };
  const settings = {fieldPlacement: {origin: [0, 0], cellSize} as const, stepLength: 1};
  const parameters = getGPULineIntegralConvolutionParameterValues(settings, grid);
  expect(parameters.every(Number.isFinite)).toBe(true);
  const gpu = executeConvolution(grid, field, settings, Float32Array.of(0, 0, 1, 1, 0, 0));
  // Exact output from the original diagonal shader on the same grid and noise.
  const edge = 0.3333333134651184;
  expect(Array.from(gpu.values)).toEqual([edge, edge, 0.5, 0.5, edge, edge]);
  expect(Array.from(gpu.speeds)).toEqual([1, 1, 1, 1, 1, 1]);
  const cpu = convolveLineIntegralOnCPU(field, 2, 3, 1, parameters, 0);
  expect(cpu.values[2]).toBeCloseTo((cpu.noise[2] + 0.5 * (cpu.noise[0] + cpu.noise[4])) / 2, 7);
});

it.each([
  {name: 'diagonal', shear: 0},
  {name: 'sheared', shear: 0.25}
])('visits neighbouring columns on a highly anisotropic $name grid', ({shear}) => {
  const field = {
    width: 5,
    height: 1,
    velocities: Float32Array.of(1, 0, 1, 0, 1, 0, 1, 0, 1, 0)
  };
  const noise = Float32Array.of(0, 1, 0, 1, 0);
  const run = (cellSize: readonly [number, number]) => {
    const grid: GPURasterMetadata = {
      width: 5,
      height: 1,
      pixelInterpretation: 'area',
      affine: [cellSize[0], shear * cellSize[0], 0, 0, cellSize[1], 0]
    };
    const settings = {fieldPlacement: {origin: [0, 0], cellSize} as const, stepLength: 1};
    const parameters = getGPULineIntegralConvolutionParameterValues(settings, grid);
    return {
      gpu: executeConvolution(grid, field, settings, noise),
      cpu: convolveLineIntegralOnCPU(field, 5, 1, 1, parameters, 0),
      scaledInverse: parameters[15]
    };
  };
  const unit = run([1, 1]);
  const anisotropic = run([2 ** 40, 2 ** -120]);
  expect(anisotropic.scaledInverse).toBe(1);
  expect(unit.gpu.values[2]).toBe(0.4999999701976776);
  expect(anisotropic.gpu).toEqual(unit.gpu);
  const {noise: oracleNoise} = anisotropic.cpu;
  expect(anisotropic.cpu.values[2]).toBeCloseTo(
    (oracleNoise[2] + 0.5 * (oracleNoise[1] + oracleNoise[3])) / 2,
    7
  );
  expect(anisotropic.cpu).toEqual(unit.cpu);
});

it('derives the lost negative column numerator independently in binary rationals', () => {
  const {grid} = CANCELLATION_CASES[0];
  const {column, row, orientation} = getExactPixelNumerators(grid, NEAR_PARALLEL_VELOCITY);
  expect(column).toBe(-(1n << 252n)); // -2^-46 in units of 2^-298.
  expect(row).toBe((1n << 198n) + (1n << 175n)); // 2^-100 + 2^-123.
  expect(orientation).toBe(1);
  const [velocityX, velocityY] = NEAR_PARALLEL_VELOCITY;
  expect(Math.fround(grid.affine[4] * velocityX)).toBe(Math.fround(grid.affine[1] * velocityY));
});

it('the shared LIC oracle samples forward at index 3 on the roadmap affine', () => {
  const {grid} = CANCELLATION_CASES[0];
  const parameters = getGPULineIntegralConvolutionParameterValues(CANCELLATION_SETTINGS, grid);
  const field = {width: 1, height: 1, velocities: Float32Array.from(NEAR_PARALLEL_VELOCITY)};
  const {values, noise} = convolveLineIntegralOnCPU(
    field,
    grid.width,
    grid.height,
    1,
    parameters,
    0
  );
  const expected = getCancellationLICReference(
    grid,
    NEAR_PARALLEL_VELOCITY,
    noise,
    CANCELLATION_SETTINGS
  );
  expect(expected.forwardLandings[4]).toBe(3);
  expect(values[4]).toBeCloseTo(expected.values[4], 7);
});

it('the shared LIC oracle stays in the same column when speed division creates a residual', () => {
  const {grid, settings, velocity} = ROW_ALIGNED_CANCELLATION_CASE;
  const speed = Math.fround(Math.sqrt(37));
  const firstColumn = Math.fround(6 * Math.fround(1 / speed));
  const secondColumn = Math.fround(6 / speed);
  expect(firstColumn - secondColumn).toBe(2 ** -24);

  // The input velocity is exactly the affine's row basis, so the inverse step is (0, 1).
  const {column, row, orientation} = getExactPixelNumerators(grid, velocity);
  expect(column).toBe(0n);
  expect(row).toBe(6n << 274n);
  expect(orientation).toBe(1);
  const parameters = getGPULineIntegralConvolutionParameterValues(settings, grid);
  const field = {width: 1, height: 1, velocities: Float32Array.from(velocity)};
  const {values, noise} = convolveLineIntegralOnCPU(
    field,
    grid.width,
    grid.height,
    1,
    parameters,
    0
  );
  const expected = getCancellationLICReference(grid, velocity, noise, settings);
  expect(expected.forwardLandings[4]).toBe(7);
  expect(values[4]).toBeCloseTo(expected.values[4], 7);
});

it.each(SPEED_NORMALIZATION_CASES)('checks the speed and landing for $name', fixture => {
  const expected = getLICSpeedNormalizationReference(fixture);
  expect(expected.forwardLandings[4]).toBe(fixture.forwardLanding);
  if (fixture.backwardLanding !== undefined) {
    expect(expected.backwardLandings[4]).toBe(fixture.backwardLanding);
  }
  expect(expected.values[4]).toBeCloseTo(fixture.centreValue, 7);
  const velocities = Float32Array.from(fixture.velocity);
  expect(velocities.every(Number.isFinite)).toBe(true);
  const squaredX = Math.fround(velocities[0] * velocities[0]);
  const squaredY = Math.fround(velocities[1] * velocities[1]);
  expect(Math.fround(squaredX + squaredY)).toBe(fixture.unscaledSquaredSpeed);

  const {grid, settings, noise} = expected;
  const field = {width: 1, height: 1, velocities};
  const actual = executeConvolution(grid, field, settings, noise);
  const parameters = getGPULineIntegralConvolutionParameterValues(settings, grid);
  const oracle = convolveLineIntegralOnCPU(field, grid.width, grid.height, 1, parameters, 0);
  const expectedSeeded = getLICSpeedNormalizationReference({...fixture, noise: oracle.noise});
  for (let index = 0; index < expected.values.length; index++) {
    expect(oracle.values[index]).toBeCloseTo(expectedSeeded.values[index], 6);
    expect(oracle.speeds[index]).toBe(expected.speed);
    expect(actual.values[index]).toBeCloseTo(expected.values[index], 6);
    if (fixture.nearOverflowBoundary) {
      expect(actual.speedWords[index]).toBeGreaterThanOrEqual(LIC_OVERFLOW_BOUNDARY_MINIMUM_WORD);
      expect(actual.speedWords[index]).toBeLessThanOrEqual(LIC_INFINITY_WORD);
    } else if (expected.speed === 0 || expected.speed === Infinity) {
      expect(actual.speedWords[index]).toBe(expected.speed === 0 ? 0 : LIC_INFINITY_WORD);
    } else {
      expect(Math.abs(actual.speeds[index] / expected.speed - 1)).toBeLessThan(2 ** -20);
    }
  }
});

it('qualifies the mixed underflow guard even when the interpreter preserves subnormal squares', () => {
  const grid: GPURasterMetadata = {
    width: 1,
    height: 1,
    pixelInterpretation: 'area',
    affine: [1, 0, 0, 0, 1, 0]
  };
  const velocities = Float32Array.of(2 ** -63, 2 ** -64);
  const minimumSpeed = (17 / 16) * 2 ** -63;
  expect(velocities[0]).toBeLessThan(minimumSpeed);
  expect(Math.hypot(...velocities)).toBeGreaterThan(minimumSpeed);
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const field = {width: 1, height: 1, velocities};
    const [, convolution] = createConvolution(graph, grid, field, 1).getCommandNodes(graph);
    const {bindings, declarations} = getWGSLKernelNodeRecord(graph, convolution.id)!;
    const memory = createCPUGraphMemory();
    memory.write(bindings.find(binding => binding.name === 'velocities')!.view, velocities);
    const probe = createWGSLKernelNode(graph, {
      id: 'mixed-speed-guard',
      operation: 'LICSpeedGuardFixture',
      invocationCount: 1,
      bindings,
      declarations,
      body: `let velocity = vec2<f32>(velocities[velocitiesOffset], velocities[velocitiesOffset + 1u]);
  speeds[speedsOffset] = select(0u, 1u, needsScaledLICSpeed(velocity));`
    });
    executeCommandNodesOnCPU([probe], memory);
    const speedView = bindings.find(binding => binding.name === 'speeds')!.view;
    expect(memory.readUint32(speedView)[0]).toBe(1);
  } finally {
    device.destroy();
  }
});

it('derives the overflow rounding ambiguity from the significands', () => {
  const [largest, smallest] = LIC_OVERFLOW_BOUNDARY_CASE.velocity.map(value =>
    BigInt(value / 2 ** 104)
  );
  // The halfway value between maxFloat32 and 2^128, in units of 2^103.
  const midpoint = (1n << 25n) - 1n;
  expect(4n * (largest ** 2n + smallest ** 2n) - midpoint ** 2n).toBe(3n);
  expect(getLICSpeedNormalizationReference(LIC_OVERFLOW_BOUNDARY_CASE).speed).toBe(Infinity);
  const scaledLargest = Number(largest) * 2 ** -24;
  const scaledSmallest = Number(smallest) * 2 ** -24;
  const roundedScaledSquare = Math.fround(
    Math.fround(scaledLargest ** 2) + Math.fround(scaledSmallest ** 2)
  );
  expect(roundedScaledSquare).toBe(1 - 2 ** -24);
  expect(Math.fround(Math.sqrt(roundedScaledSquare))).toBe(1 - 2 ** -24);
});

it('exposes the interpolation limit for two normal field cells and the missing speed word', () => {
  const {grid, settings, velocity, noise, centreSpeedWord, midpointSpeedWords} =
    LIC_INTERPOLATION_LIMIT;
  const field = {width: 2, height: 1, velocities: Float32Array.of(...velocity, ...velocity)};
  const halfProduct = Math.fround(velocity[0] / 2);
  expect(halfProduct).toBe(2 ** -127);
  expect(halfProduct + halfProduct).toBe(velocity[0]);
  const parameters = getGPULineIntegralConvolutionParameterValues(settings, grid);
  const oracle = convolveLineIntegralOnCPU(field, grid.width, grid.height, 0, parameters, 0);
  expect(oracle.speeds[1]).toBe(velocity[0]);
  const {speedWords} = executeConvolution(grid, field, settings, noise, 0);
  expect(speedWords[0]).toBe(centreSpeedWord);
  expect(midpointSpeedWords).toContain(speedWords[1]);
  expect(speedWords[2]).toBe(centreSpeedWord);
  expect(speedWords[3]).toBe(LIC_NO_DATA_SPEED_WORD);
});

it.each(CANCELLATION_CASES)('follows the exact signed pixel axis for the $name', ({
  grid,
  scaledInverse,
  forwardLanding,
  velocity = NEAR_PARALLEL_VELOCITY,
  settings = CANCELLATION_SETTINGS,
  noise = CANCELLATION_NOISE,
  probePixel = 4
}) => {
  const parameters = getGPULineIntegralConvolutionParameterValues(settings, grid);
  expect(parameters[15]).toBe(scaledInverse);
  const expected = getCancellationLICReference(grid, velocity, noise, settings);
  expect(expected.forwardLandings[probePixel]).toBe(forwardLanding);
  const actual = executeConvolution(
    grid,
    {width: 1, height: 1, velocities: Float32Array.from(velocity)},
    settings,
    noise
  );
  for (let index = 0; index < expected.values.length; index++) {
    expect(actual.values[index]).toBeCloseTo(expected.values[index], 6);
  }
});

it.each(ORDINARY_STEP_CASES)('preserves the ordinary step words on a $name', ({
  affine,
  velocity = NEAR_PARALLEL_VELOCITY,
  stepLength = 1,
  expectedWords
}) => {
  const grid: GPURasterMetadata = {width: 3, height: 3, pixelInterpretation: 'area', affine};
  const parameters = getGPULineIntegralConvolutionParameterValues(
    {...CANCELLATION_SETTINGS, stepLength},
    grid
  );
  const field = {width: 1, height: 1, velocities: Float32Array.from(velocity)};
  expect(parameters[15]).toBe(0);
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    createConvolution(graph, grid, field, 1).getCommandNodes(graph);
    const convolution = getWGSLKernelNodeRecord(graph, 'affine-convolve')!;
    const memory = createCPUGraphMemory();
    const views = Object.fromEntries(
      convolution.bindings.map(binding => [binding.name, binding.view])
    );
    memory.write(views['velocities'], field.velocities);
    memory.write(views['parameters'], parameters);
    const probe = createWGSLKernelNode(graph, {
      id: 'ordinary-step-words',
      operation: 'LICOrdinaryStepFixture',
      invocationCount: 1,
      bindings: convolution.bindings,
      declarations: convolution.declarations,
      body: ORDINARY_STEP_COMPARISON_WGSL
    });
    executeCommandNodesOnCPU([probe], memory);
    const words = memory.readUint32(views['values'], 5);
    expect(words.slice(0, 2)).toEqual(words.slice(2, 4));
    expect(words[4]).toBe(0);
    if (expectedWords) expect(Array.from(words.slice(0, 2))).toEqual(expectedWords);
    expect(Math.hypot(...memory.readFloat32(views['values'], 2))).toBeCloseTo(stepLength, 6);
  } finally {
    device.destroy();
  }
});

// Float32 value and speed words captured from the pre-fix WGSL. The diagonal cases
// also match bed78b077; point placement and shear were introduced during the release pass.
it.each([
  {
    name: 'axis-aligned area grid',
    affine: [0.75, 0, 0.25, 0, 0.625, 0.125],
    pixelInterpretation: 'area',
    before: [
      1059501622, 1060845493, 1062913120, 1056994805, 1051958259, 1054733738, 1060790117,
      1054438408, 1051176827, 1066632001, 1072832442, 1076413083, 1071494694, 1075707282,
      1078822578, 1075320076, 1078401465, 1081507674
    ]
  },
  {
    name: 'reflected area grid',
    affine: [0.75, 0, 0.25, 0, -0.625, 2.125],
    pixelInterpretation: 'area',
    before: [
      1059427843, 1060845493, 1062902630, 1056994805, 1051958259, 1055059449, 1060606573,
      1054438408, 1051502539, 1075860458, 1078940680, 1082045352, 1072575388, 1076245804,
      1079359073, 1067172248, 1073369566, 1076680332
    ]
  },
  {
    name: 'sheared point grid',
    affine: [0.75, 0.125, 0.25, -0.125, 0.75, 0.5],
    pixelInterpretation: 'point',
    before: [
      1056969578, 1060845493, 1063419661, 1055467656, 1051958259, 1054773316, 1063977531,
      1055279157, 1050888121, 1065611387, 1069721086, 1074848476, 1072096472, 1074942994,
      1077513985, 1076161690, 1078694903, 1081257819
    ]
  }
] satisfies {
  name: string;
  affine: GPURasterMetadata['affine'];
  pixelInterpretation: GPURasterMetadata['pixelInterpretation'];
  before: number[];
}[])('preserves ordinary output words on a $name', ({affine, pixelInterpretation, before}) => {
  const grid: GPURasterMetadata = {
    width: 3,
    height: 3,
    pixelInterpretation,
    affine
  };
  const noise = Float32Array.from({length: 9}, (_, index) =>
    getLineIntegralConvolutionNoise(index % 3, Math.floor(index / 3), 17)
  );
  const actual = executeConvolution(
    grid,
    ASYMMETRIC_FIELD,
    {fieldPlacement: FIELD_PLACEMENT, stepLength: 0.81, phase: 0.25, period: 5},
    noise,
    3
  );
  expect([
    ...new Uint32Array(actual.values.buffer),
    ...new Uint32Array(actual.speeds.buffer)
  ]).toEqual(before);
});
