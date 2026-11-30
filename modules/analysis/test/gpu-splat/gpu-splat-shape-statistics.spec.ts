// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatShapeStatistics,
  GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_AMBIGUOUS_NORMAL,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_INVALID,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE,
  getGPUSplatShapeStatisticsParameterValues,
  getSplatNadirCamera
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {shapeFixture} from './gpu-splat-shape-statistics-fixture';
import {computeSplatFrameOnCPU} from './reference/splat-reference';

function expectTriplets(
  actual: number[],
  expected: readonly number[],
  label: string,
  absoluteTolerance: number,
  relativeTolerance: number
) {
  expect(actual.length, label).toBe(expected.length);
  for (const [index, target] of expected.entries()) {
    const value = actual[index];
    const description = `${label}, row ${Math.floor(index / 3)}, component ${index % 3}: ${value} vs ${target}`;
    expect(Number.isFinite(value), description).toBe(true);
    expect(Math.abs(value - target), description).toBeLessThanOrEqual(
      absoluteTolerance + relativeTolerance * Math.abs(target)
    );
  }
}

function expectShapeRatios(actual: number[], expected: readonly number[], label: string) {
  expect(actual.length, label).toBe(expected.length);
  for (const [index, target] of expected.entries()) {
    const value = actual[index];
    const rounded = Math.fround(target);
    const description = `${label}, row ${Math.floor(index / 3)}, component ${index % 3}: ${value} vs ${target}`;
    expect(Number.isFinite(value) && value >= 0, description).toBe(true);
    if (rounded === 0) {
      expect(value === 0, description).toBe(true);
    } else if (rounded < 2 ** -126) {
      // WebGPU arithmetic may flush a subnormal result. Otherwise allow four subnormal ULPs.
      expect(value === 0 || Math.abs(value - rounded) <= 4 * 2 ** -149, description).toBe(true);
    } else {
      // The close-scale gap is exact in integer arithmetic. For separated scales, allow
      // rounding in the subtraction, significand division, and final power-of-two scaling.
      expect(Math.abs(value - target), description).toBeLessThanOrEqual(
        Math.min(2e-7, 5e-7 * target)
      );
    }
  }
}

function makeReviewScene(
  fixture: ReturnType<typeof makeSpatialFixture>,
  scales: number[],
  rotations: number[],
  positions = new Array<number>(scales.length).fill(0)
) {
  const rowCount = scales.length / 3;
  const rotationBuffer = fixture.view('float32', new Float32Array(rotations));
  return {
    positions: fixture.view('float32x3', new Float32Array(positions)).view,
    scales: fixture.view('float32x3', new Float32Array(scales)).view,
    rotations: fixture.graph.createDataView(rotationBuffer.view.buffer, {
      format: 'float32x4',
      length: rowCount
    }),
    opacities: fixture.view('float32', new Float32Array(rowCount).fill(1)).view
  };
}

it('matches independent Gaussian descriptors and rewrites results and summaries on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'shape-parameters',
    format: 'float32',
    length: GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH,
    values: getGPUSplatShapeStatisticsParameterValues(shapeFixture.frames[0].settings)
  });
  try {
    const {positions, scales, rotations, opacities, frames} = shapeFixture;
    const rowCount = opacities.length;
    const rotationsBacking = fixture.view('float32', new Float32Array(rotations), 16);
    const rotationsView = fixture.graph.createDataView(rotationsBacking.view.buffer, {
      format: 'float32x4',
      length: rowCount,
      byteOffset: 16
    });
    const mask = fixture.view('uint32', new Uint32Array(frames[0].mask));
    const normals = fixture.view('float32x3', new Float32Array(rowCount * 3).fill(NaN));
    const sortedScales = fixture.view('float32x3', new Float32Array(rowCount * 3).fill(NaN));
    const shapes = fixture.view('float32x3', new Float32Array(rowCount * 3).fill(NaN), 16);
    const measures = fixture.view('float32x3', new Float32Array(rowCount * 3).fill(NaN));
    const status = fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff));
    const summary = fixture.view('uint32', new Uint32Array([0xffffffff, 0xffffffff]));
    const flaggedCount = fixture.graph.createDataView(summary.view.buffer, {
      format: 'uint32',
      length: 1
    });
    const invalidCount = fixture.graph.createDataView(summary.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene: {
          positions: fixture.view('float32x3', new Float32Array(positions)).view,
          scales: fixture.view('float32x3', new Float32Array(scales)).view,
          rotations: rotationsView,
          opacities: fixture.view('float32', new Float32Array(opacities)).view,
          mask: mask.view
        },
        parameters: parameters.importToGraph(fixture.graph),
        output: {
          normals: normals.view,
          sortedScales: sortedScales.view,
          shapes: shapes.view,
          measures: measures.view,
          rowStatus: status.view,
          status: {flaggedCount, invalidCount}
        }
      })
    );

    for (const [frameIndex, {settings, mask: maskValues, expected}] of frames.entries()) {
      const label = `shape frame ${frameIndex}`;
      mask.buffer.write(new Uint32Array(maskValues));
      parameters.write(getGPUSplatShapeStatisticsParameterValues(settings));
      await fixture.run();

      const actualNormals = await readFloats(normals.buffer);
      const actualShapes = await readFloats(shapes.buffer, 16);
      const actualMeasures = await readFloats(measures.buffer);
      const actualStatus = await readIntegers(status.buffer);
      // Allow float32 rounding in normalized quaternion, scale ratios, and products.
      expectTriplets(actualNormals, expected.normals, `${label} normal`, 5e-7, 0);
      expectShapeRatios(actualShapes, expected.shapes, `${label} shape`);
      expectTriplets(actualMeasures, expected.measures, `${label} measure`, 1e-37, 1e-6);
      expect(await readFloats(sortedScales.buffer), `${label} sorted scales`).toEqual(
        expected.sortedScales
      );
      expect(actualStatus, `${label} row flags`).toEqual(expected.status);
      expect(await readIntegers(summary.buffer), `${label} flagged and invalid rows`).toEqual([
        expected.count,
        expected.invalidCount
      ]);
      expect(await readIntegers(summary.buffer, 4), `${label} invalid rows`).toEqual([
        expected.invalidCount
      ]);
      const grid = {width: 8, height: 8, westEdge: -4, northEdge: 4, cellSize: 1};
      const referenceFrame = computeSplatFrameOnCPU(
        {positions, scales, rotations, opacities, mask: maskValues},
        getSplatNadirCamera(grid, {topElevation: 16, bottomElevation: 0}),
        grid
      );
      expect(
        await readIntegers(summary.buffer, 4),
        `${label} shared scene validity reference`
      ).toEqual([referenceFrame.invalidCount]);

      // Squaring the scales first produces ratios 5/9, 3/9, 1/9 rather than three thirds.
      // Keeping a constant up vector misses the quarter turn about x; row 1 points toward +Y here.
      const firstNormal = frameIndex === 0 ? [0, 0, -1] : [0, 0, 1];
      expectTriplets(actualNormals.slice(0, 3), firstNormal, `${label} identity axis`, 5e-7, 0);
      expectTriplets(
        actualShapes.slice(0, 3),
        [1 / 3, 1 / 3, 1 / 3],
        `${label} (3, 2, 1)`,
        2e-7,
        0
      );
      expectTriplets(
        actualMeasures.slice(0, 3),
        [8 * Math.PI, 6 * Math.PI, 3 * (2 * Math.PI) ** 1.5],
        `${label} closed-form measures`,
        0,
        1e-6
      );
      expect(actualStatus[2], `${label} isotropic ambiguity`).toBe(
        GPU_SPLAT_SHAPE_STATISTICS_STATUS_AMBIGUOUS_NORMAL
      );
      expectTriplets(actualNormals.slice(6, 9), [1, 0, 0], `${label} x-first tie`, 5e-7, 0);
      if (frameIndex === 0) {
        expectTriplets(actualNormals.slice(3, 6), [0, 1, 0], `${label} quarter-turn axis`, 5e-7, 0);
      } else {
        expect(actualStatus[1], `${label} mask replay`).toBe(
          GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED
        );
        expect(actualNormals.slice(3, 6), `${label} prior normal cleared`).toEqual([0, 0, 0]);
        expectTriplets(actualNormals.slice(18, 21), [0, 0, 1], `${label} up orientation`, 5e-7, 0);
      }
    }
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

it('writes zero summaries for an empty scene with only status outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const summary = fixture.view('uint32', new Uint32Array([0xffffffff, 0xffffffff]));
    const flaggedCount = fixture.graph.createDataView(summary.view.buffer, {
      format: 'uint32',
      length: 1
    });
    const invalidCount = fixture.graph.createDataView(summary.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const rotations = fixture.view('float32', new Float32Array(4));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene: {
          positions: fixture.view('float32x3', new Float32Array()).view,
          scales: fixture.view('float32x3', new Float32Array()).view,
          rotations: fixture.graph.createDataView(rotations.view.buffer, {
            format: 'float32x4',
            length: 0
          }),
          opacities: fixture.view('float32', new Float32Array()).view
        },
        output: {
          rowStatus: fixture.view('uint32', new Uint32Array()).view,
          status: {flaggedCount, invalidCount}
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(summary.buffer), 'empty adjacent summary words').toEqual([0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('classifies exact uploaded ratios on both sides of a rounded threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeReviewScene(
      fixture,
      [1.1, 0.825, 0.25, 4, 3, 1, 1.1, 0.825 + 2 ** -24, 0.25, 1.1, 0.825, 2 ** -30, 4, 3.5, 0.5],
      Array.from({length: 5}, () => [1, 0, 0, 0]).flat()
    );
    const parameters = fixture.view(
      'float32',
      getGPUSplatShapeStatisticsParameterValues({needleThreshold: 0.75})
    );
    const status = fixture.view('uint32', new Uint32Array(5));
    const flaggedCount = fixture.view('uint32', new Uint32Array(1));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene,
        parameters: parameters.view,
        output: {rowStatus: status.view, status: {flaggedCount: flaggedCount.view}}
      })
    );
    await fixture.run();
    // f32(0.825) / f32(1.1) is strictly below 0.75 but rounds to 0.75.
    const needle = GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE;
    expect(
      await readIntegers(status.buffer),
      'strict needle crossing, exact tie and above-threshold control'
    ).toEqual([needle, 0, 0, needle, 0]);
    expect(await readIntegers(flaggedCount.buffer), 'strict needle flagged count').toEqual([2]);

    parameters.buffer.write(
      getGPUSplatShapeStatisticsParameterValues({
        needleThreshold: 0,
        ambiguousNormalThreshold: 0.75
      })
    );
    await fixture.run();
    // In row 3, subtracting 2^-30 leaves the gap strictly below a threshold to which it still rounds.
    const ambiguous = GPU_SPLAT_SHAPE_STATISTICS_STATUS_AMBIGUOUS_NORMAL;
    expect(
      await readIntegers(status.buffer),
      'strict relative gap crossing and exact gap tie'
    ).toEqual([ambiguous, ambiguous, ambiguous, ambiguous, 0]);
    expect(await readIntegers(flaggedCount.buffer), 'strict ambiguity flagged count').toEqual([4]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {viewpoint: [4096, 4096, 0] as const, perturbation: 2 ** -14},
  {viewpoint: [1, 1, 0] as const, perturbation: 2 ** -26}
])('orients normals on both sides of viewpoint $viewpoint and preserves the tangent sign', async ({
  viewpoint,
  perturbation
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeReviewScene(
      fixture,
      [3, 2, 1, 3, 2, 1, 3, 2, 1],
      [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
      [perturbation, 0, 0, -perturbation, 0, 0, 0, 0, 0]
    );
    const normals = fixture.view('float32x3', new Float32Array(9).fill(NaN));
    const status = fixture.view('uint32', new Uint32Array(3));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene,
        orientation: 'viewpoint',
        viewpoint,
        output: {normals: normals.view, rowStatus: status.view}
      })
    );
    await fixture.run();
    // The unnormalized z column is (2,-2,-1). The dot numerator is -2*centre.x.
    // Pre-subtracting the coordinates in float32 erases both nonzero centre offsets.
    const axis = [2 / 3, -2 / 3, -1 / 3];
    expectTriplets(
      await readFloats(normals.buffer),
      [...axis.map(value => -value), ...axis, ...axis],
      'negative, positive and exactly tangent facing',
      5e-7,
      0
    );
    expect(await readIntegers(status.buffer), 'valid viewpoint rows').toEqual([0, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the shared rotation for exactly zero diagonals of thin Gaussians', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const thin = 2 ** -14;
    const scene = makeReviewScene(fixture, [3, 2, thin, thin, 3, 2], [1, 5, 5, 7, 1, 7, 5, 5]);
    const normals = fixture.view('float32x3', new Float32Array(6).fill(NaN));
    const rowStatus = fixture.view('uint32', new Uint32Array(2).fill(0xffffffff));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene,
        output: {normals: normals.view, rowStatus: rowStatus.view}
      })
    );
    await fixture.run();
    const values = await readFloats(normals.buffer);
    // Both quaternion squared norms are 100. The column numerators are (80,60,0)
    // and (0,80,60). The zero components must survive the unequal pairs of squares.
    expectTriplets(values, [0.8, 0.6, 0, 0, 0.8, 0.6], 'thin axes', 5e-7, 0);
    expect(values[2] === 0, 'Rzz cancels exactly').toBe(true);
    expect(values[3] === 0, 'Rxx cancels exactly').toBe(true);
    expect(await readIntegers(rowStatus.buffer)).toEqual([0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('counts invalid scene rows only after applying the mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const mask = fixture.view('uint32', new Uint32Array([0, 1]));
    const scene = {
      ...makeReviewScene(fixture, [0, 1, 1, 2 ** 64, 2, 1], [1, 0, 0, 0, 1, 0, 0, 0]),
      mask: mask.view
    };
    const rowStatus = fixture.view('uint32', new Uint32Array(2).fill(0xffffffff));
    const flaggedCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const invalidCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene,
        output: {
          rowStatus: rowStatus.view,
          status: {flaggedCount: flaggedCount.view, invalidCount: invalidCount.view}
        }
      })
    );
    const largeRowFlags =
      GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE | GPU_SPLAT_SHAPE_STATISTICS_STATUS_AMBIGUOUS_NORMAL;
    await fixture.run();
    expect(await readIntegers(rowStatus.buffer)).toEqual([
      GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED,
      largeRowFlags
    ]);
    expect(await readIntegers(flaggedCount.buffer)).toEqual([2]);
    expect(await readIntegers(invalidCount.buffer)).toEqual([0]);

    mask.buffer.write(new Uint32Array([1, 1]));
    await fixture.run();
    expect(await readIntegers(rowStatus.buffer)).toEqual([
      GPU_SPLAT_SHAPE_STATISTICS_STATUS_INVALID,
      largeRowFlags
    ]);
    expect(await readIntegers(flaggedCount.buffer)).toEqual([2]);
    expect(await readIntegers(invalidCount.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('retains order-one descriptors from subnormal inputs and resolves small normal ratios', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const minimum = 2 ** -149;
    const scene = makeReviewScene(
      fixture,
      [4 * minimum, 2 * minimum, minimum, 3, 2, 1, 100, 0.001, 0.000999],
      [1, 0, 0, 0, minimum, minimum, 0, 0, 1, 0, 0, 0]
    );
    const sortedScales = fixture.view('float32x3', new Float32Array(9).fill(NaN));
    const shapes = fixture.view('float32x3', new Float32Array(9).fill(NaN));
    const normals = fixture.view('float32x3', new Float32Array(9).fill(NaN));
    const status = fixture.view('uint32', new Uint32Array(3));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene,
        output: {
          sortedScales: sortedScales.view,
          shapes: shapes.view,
          normals: normals.view,
          rowStatus: status.view
        }
      })
    );
    await fixture.run();
    expect(
      (await readFloats(sortedScales.buffer)).slice(0, 3),
      'distinct subnormal scales'
    ).toEqual([4 * minimum, 2 * minimum, minimum]);
    const middle = Math.fround(0.001);
    const smallest = Math.fround(0.000999);
    expectShapeRatios(
      await readFloats(shapes.buffer),
      [
        0.5,
        0.25,
        0.25,
        1 / 3,
        1 / 3,
        1 / 3,
        (100 - middle) / 100,
        (middle - smallest) / 100,
        smallest / 100
      ],
      'subnormal scale ratios and nonzero millimetre-gap planarity'
    );
    expectTriplets(
      await readFloats(normals.buffer),
      [0, 0, 1, 0, -1, 0, 0, 0, 1],
      'identity, subnormal quarter turn and identity',
      5e-7,
      0
    );
    expect(
      await readIntegers(status.buffer),
      'no false tie between distinct subnormal scales'
    ).toEqual([
      0,
      0,
      GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE | GPU_SPLAT_SHAPE_STATISTICS_STATUS_AMBIGUOUS_NORMAL
    ]);
  } finally {
    fixture.destroy();
  }
});
