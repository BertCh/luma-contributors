// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getSplatCovarianceValues,
  getSplatRotationMatrixValues,
  isSplatRowValid
} from '../../src/splat-analysis/operations/splat-covariance-wgsl';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {makeSplatTestRandomScene, packSplatTestScene} from './reference/splat-test-scenes';
import {
  createSplatCovarianceProbeNode,
  createSplatRotationWordProbe,
  SPLAT_COVARIANCE_PROBE_INPUT_STRIDE,
  SPLAT_COVARIANCE_PROBE_OUTPUT_STRIDE
} from './splat-covariance-wgsl-probe';

const SMALLEST_FLOAT32 = 2 ** -149;
const IDENTITY_QUATERNION = [1, 0, 0, 0] as const;

function makeInputs(): Float32Array {
  const scene = packSplatTestScene(makeSplatTestRandomScene());
  const ordinary = Array.from({length: 34}, (_, row) => [
    ...scene.positions.subarray(row * 3, row * 3 + 3),
    ...scene.scales.subarray(row * 3, row * 3 + 3),
    ...scene.rotations.subarray(row * 4, row * 4 + 4),
    scene.opacities[row]
  ]);
  const extreme = [
    // The first two rows represent the same quarter turn. A flushed or overflowing reciprocal
    // for normalizing the first quaternion changes its rotation, not just its length.
    [0, 0, 0, 2, 3, 4, SMALLEST_FLOAT32, 0, 0, SMALLEST_FLOAT32, 1],
    [0, 0, 0, 2, 3, 4, 1e30, 0, 0, 1e30, 1],
    [0, 0, 0, 2, 3, 4, 2 ** -126, 0, 0, -(2 ** -127), 1],
    [0, 0, 0, 2, 3, 4, 3e38, 0, 0, -3e38, 1],
    [0, 0, 0, 2, 3, 4, 0, -0, 0, 0, 0.5],
    [0, 0, 0, 2, 3, 4, 1, NaN, 0, 0, 0.5],
    [0, 0, 0, 2, 3, 4, 1, 0, 0, -Infinity, 0.5],
    [0, 0, 0, 1e30, 2, 2, ...IDENTITY_QUATERNION, 0.5],
    // The scene row is valid even though its first variance is not representable.
    [0, 0, 0, 2 ** 64, 2, 1, ...IDENTITY_QUATERNION, 1],
    [0, 0, 0, 1e20, 1e-19, 1, ...IDENTITY_QUATERNION, 0.5],
    [0, 0, 0, 1e19, 1e-19, 1, ...IDENTITY_QUATERNION, 0.5],
    [0, 0, 0, 0.001, 1, 100, ...IDENTITY_QUATERNION, 1],
    [0, 0, 0, 2 * SMALLEST_FLOAT32, SMALLEST_FLOAT32, 1, ...IDENTITY_QUATERNION, -0],
    [0, 0, 0, 0, 2, 3, ...IDENTITY_QUATERNION, 0.5],
    [0, 0, 0, -1, 2, 3, ...IDENTITY_QUATERNION, 0.5],
    [0, 0, 0, 1, NaN, 3, ...IDENTITY_QUATERNION, 0.5],
    [0, 0, 0, 1, Infinity, 3, ...IDENTITY_QUATERNION, 0.5],
    [NaN, 0, 0, 1, 1, 2, ...IDENTITY_QUATERNION, 0.5],
    [Infinity, 0, 0, 1, 2, 1, ...IDENTITY_QUATERNION, 0.5],
    [0, 0, 0, 2, 1, 1, ...IDENTITY_QUATERNION, 1.5],
    [0, 0, 0, 1, 1, 1, ...IDENTITY_QUATERNION, -SMALLEST_FLOAT32],
    [0, 0, 0, 1, 1, 1, ...IDENTITY_QUATERNION, NaN],
    [0, 0, 0, 256, 1 / 1024, 1, 1, 0, 0, 1, 1],
    [0, 0, 0, 2, 1, 3, 2, 3, 2, 3, 1],
    [0, 0, 0, 2, 1, 3, 1, 2, 3, 5, 1],
    [2, 0, 7, 2, 1, 3, ...IDENTITY_QUATERNION, 1],
    [2 ** -20, 0, 1, 1, 1, 2 ** -20, 1, 5, 5, 7, 0.75],
    [0, 0, 0, 2 ** -30, 2, 2, 1, 7, 5, 5, 1]
  ];
  return Float32Array.from([...extreme, ...ordinary].flat());
}

function expectNumeric(actual: number, expected: number, tolerance: number, label: string) {
  const message = `${label}: received ${actual}, expected ${expected}, tolerance ${tolerance}`;
  expect(Number.isFinite(actual), message).toBe(true);
  expect(Math.abs(actual - expected), message).toBeLessThanOrEqual(tolerance);
}

function expectMatrix(
  actual: number[],
  expected: number[] | undefined,
  scales: readonly number[],
  axes: number[],
  expectedAxes: number[],
  label: string
) {
  if (expected === undefined) {
    expect(
      actual.every(Number.isNaN),
      `${label}: expected overflow marker; received ${actual}`
    ).toBe(true);
    return;
  }
  for (const [component, value] of expected.entries()) {
    const row = Math.floor(component / 3);
    const column = component % 3;
    // Diagonals add nonnegative terms. Test each variance on its own scale.
    // The minimum normal is the absolute floor because subnormal results can flush to zero.
    let tolerance = Math.max(1e-5 * Math.abs(value), 2 ** -126);
    if (row !== column) {
      let termAllowance = 0;
      for (let axis = 0; axis < 3; axis++) {
        const variance = scales[axis] ** 2;
        const term = axes[row * 3 + axis] * axes[column * 3 + axis] * variance;
        const expectedTerm =
          expectedAxes[row * 3 + axis] * expectedAxes[column * 3 + axis] * variance;
        // Bound the measured axis rounding and allow 1e-6 of each term before cancellation.
        termAllowance += Math.abs(term - expectedTerm) + 1e-6 * Math.abs(term);
      }
      tolerance += termAllowance;
    }
    expectNumeric(actual[component], value, tolerance, `${label} component ${component}`);
  }
}

function isRepresentableVariance(scale: number): boolean {
  return Number.isFinite(Math.fround(scale ** 2));
}

function validateProbe(input: Float32Array, values: number[], flags: number[], replay: string) {
  const rowCount = input.length / SPLAT_COVARIANCE_PROBE_INPUT_STRIDE;
  expect(flags, `${replay}: number of flag words`).toHaveLength(rowCount);
  expect(values, `${replay}: number of numeric words`).toHaveLength(
    rowCount * SPLAT_COVARIANCE_PROBE_OUTPUT_STRIDE
  );
  for (const [row, flag] of flags.entries()) {
    const offset = row * SPLAT_COVARIANCE_PROBE_INPUT_STRIDE;
    const [
      positionX,
      positionY,
      positionZ,
      scaleX,
      scaleY,
      scaleZ,
      first,
      second,
      third,
      fourth,
      opacity
    ] = input.subarray(offset, offset + SPLAT_COVARIANCE_PROBE_INPUT_STRIDE);
    const position = [positionX, positionY, positionZ] as const;
    const scale = [scaleX, scaleY, scaleZ] as const;
    const rotation = [first, second, third, fourth] as const;
    const label = `${replay} row ${row}, position [${position}], scale [${scale}], rotation [${rotation}], opacity ${opacity}`;
    const expectedFlags =
      Number(isSplatRowValid(position, scale, rotation, opacity)) |
      (Number(Number.isFinite(positionX)) << 1) |
      (Number(Number.isFinite(opacity)) << 2);
    expect(flag, `${label}: validity flags`).toBe(expectedFlags);

    const start = row * SPLAT_COVARIANCE_PROBE_OUTPUT_STRIDE;
    const unitLength = Math.hypot(...rotation);
    const unit =
      unitLength > 0 && Number.isFinite(unitLength)
        ? rotation.map(value => value / unitLength)
        : IDENTITY_QUATERNION;
    const axes = values.slice(start + 4, start + 13);
    if (positionX === 2 && positionY === 0 && positionZ === 7) {
      // The power-of-two normalizer computes (0.5, 0, 1.75) / sqrt(3.3125).
      expect(values[start + 54], label).toBe(0.9615238904953003);
    }
    const baseline = values.slice(start + 43, start + 52);
    for (const [word, original] of baseline.entries()) {
      if (word % 4 === 0 && Math.abs(original) <= 2 ** -12) continue;
      expect(axes[word], `${label}: unaffected rotation word ${word}`).toBe(original);
    }
    const expectedAxes = getSplatRotationMatrixValues(rotation);
    // Absolute 1e-6 on unit-quaternion components, rotation entries and orthonormality.
    for (const [component, value] of unit.entries()) {
      expectNumeric(values[start + component], value, 1e-6, `${label}: quaternion ${component}`);
    }
    for (const [component, value] of expectedAxes.entries()) {
      expectNumeric(axes[component], value, 1e-6, `${label}: matrix entry ${component}`);
    }
    for (let firstRow = 0; firstRow < 3; firstRow++) {
      for (let secondRow = firstRow; secondRow < 3; secondRow++) {
        let product = 0;
        for (let column = 0; column < 3; column++) {
          product += axes[firstRow * 3 + column] * axes[secondRow * 3 + column];
        }
        expectNumeric(
          product,
          Number(firstRow === secondRow),
          1e-6,
          `${label}: row dot product ${firstRow},${secondRow}`
        );
      }
    }

    expectMatrix(
      values.slice(start + 13, start + 22),
      scale.every(isRepresentableVariance) ? getSplatCovarianceValues(scale, rotation) : undefined,
      scale,
      axes,
      expectedAxes,
      `${label}: covariance`
    );
    if (scaleX === 256 && scaleY === 1 / 1024 && first === 1 && fourth === 1) {
      // An exact quarter turn swaps the first two axes. A small spurious x component
      // of the 256-unit axis would dominate the cross term and distort Cxx.
      expect(Math.abs(axes[0]), `${label}: quarter-turn rotation diagonal`).toBe(0);
      expect(Math.abs(values[start + 14]), `${label}: quarter-turn covariance cross term`).toBe(0);
      expectNumeric(values[start + 13], 2 ** -20, 1e-5 * 2 ** -20, `${label}: quarter-turn Cxx`);
    }
    if (scaleZ === 2 ** -20 && first === 1 && second === 5 && third === 5 && fourth === 7) {
      expect(axes[8], `${label}: axial rotation component`).toBe(0);
      // Independent ray oracle for the review's point segment at t = 1. In local
      // coordinates the thin-axis displacement is 0.8 * 2^-20 and d.z is zero.
      const offset = [axes[0] * positionX, axes[1] * positionX, axes[2] * positionX];
      const direction = axes.slice(6, 9);
      const whitenedOffset = offset.map((value, axis) => value / scale[axis]);
      const whitenedDirection = direction.map((value, axis) => value / scale[axis]);
      const along = whitenedOffset.reduce(
        (sum, value, axis) => sum + value * whitenedDirection[axis],
        0
      );
      const norm = whitenedDirection.reduce((sum, value) => sum + value * value, 0);
      expect(Math.fround(1 + along / norm)).toBe(1);
      const distanceSquared = whitenedOffset.reduce((sum, value) => sum + value * value, 0);
      expectNumeric(
        opacity * Math.exp(-distanceSquared / 2),
        0.75 * Math.exp(-0.32),
        2 ** -20,
        `${label}: point-segment alpha`
      );
    }
    if (scaleX === 2 ** -30 && first === 1 && second === 7 && third === 5 && fourth === 5) {
      expect(axes[0], `${label}: thin-axis displacement for voxel [1,0,0]`).toBe(0);
      const distanceSquared = axes
        .slice(0, 3)
        .reduce((sum, value, axis) => sum + (value / scale[axis]) ** 2, 0);
      expectNumeric(
        Math.exp(-distanceSquared / 2),
        Math.exp(-0.125),
        2 ** -20,
        `${label}: voxel density`
      );
    }
    const inverseScale = [1 / scaleX, 1 / scaleY, 1 / scaleZ] as const;
    expectMatrix(
      values.slice(start + 22, start + 31),
      scale.every(value => value > 0 && Number.isFinite(value)) &&
        inverseScale.every(isRepresentableVariance)
        ? getSplatCovarianceValues(inverseScale, rotation)
        : undefined,
      inverseScale,
      axes,
      expectedAxes,
      `${label}: inverse covariance`
    );
    const probeScales = [1, 2, 3] as const;
    expectMatrix(
      values.slice(start + 31, start + 40),
      getSplatCovarianceValues(probeScales, rotation),
      probeScales,
      axes,
      expectedAxes,
      `${label}: scaled covariance`
    );

    if (scale.every(value => value > 0 && Number.isFinite(value))) {
      const shortestAxis = scale.indexOf(Math.min(...scale));
      for (let component = 0; component < 3; component++) {
        expectNumeric(
          values[start + 40 + component],
          expectedAxes[component * 3 + shortestAxis],
          1e-6,
          `${label}: shortest axis ${component}`
        );
      }
    }
  }
}

it('compares the public shader rotation path with independent historical rotation words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rotations = [
      [1, 0, 0, 1],
      [2, 3, 2, 3],
      [1, 2, 3, 5]
    ];
    const input = fixture.view('float32', Float32Array.from(rotations.flat()));
    const historical = fixture.view('float32', new Float32Array(rotations.length * 9).fill(NaN));
    const current = fixture.view('float32', new Float32Array(rotations.length * 9).fill(NaN));
    fixture.graph.add({
      getCommandNodes: graph => [
        createSplatRotationWordProbe(graph, input.view, historical.view, true),
        createSplatRotationWordProbe(graph, input.view, current.view, false)
      ]
    });
    await fixture.run();
    const expected = await readFloats(historical.buffer);
    const actual = await readFloats(current.buffer);
    for (const [index, original] of expected.entries()) {
      const row = Math.floor(index / 9);
      const lane = index % 9;
      const label = `rotation [${rotations[row]}], lane ${lane}`;
      if (lane % 4 === 0 && Math.abs(original) <= 2 ** -12) {
        expect(actual[index], label).toBe(0);
      } else if (row === 1 && (lane === 1 || lane === 5)) {
        // These analytically zero lanes subtract equal products in [1/8, 1/4).
        // One fused product can leave a residual of at most one product ULP (2^-26)
        // after the outer factor of two. Round both words to the same 2^-24 grid.
        for (const value of [actual[index], original]) {
          expect(Math.abs(value), label).toBeLessThanOrEqual(2 ** -26);
          expect(Math.abs(Math.round(value * 2 ** 24)), label).toBe(0);
        }
      } else {
        expect(actual[index], label).toBe(original);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('matches covariance host twins for ordinary, extreme and invalid inputs and rewrites on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const initial = makeInputs();
    const rows = initial.length / SPLAT_COVARIANCE_PROBE_INPUT_STRIDE;
    const inputs = fixture.view('float32', initial);
    const values = fixture.view(
      'float32',
      new Float32Array(rows * SPLAT_COVARIANCE_PROBE_OUTPUT_STRIDE).fill(NaN)
    );
    const flags = fixture.view('uint32', new Uint32Array(rows).fill(0xffffffff));
    fixture.graph.add({
      getCommandNodes: graph => [
        createSplatCovarianceProbeNode(graph, inputs.view, values.view, flags.view)
      ]
    });
    await fixture.run();
    validateProbe(
      initial,
      await readFloats(values.buffer),
      await readIntegers(flags.buffer),
      'initial'
    );

    // Move the zero/invalid and valid rows through the same compiled dispatch.
    const replay = initial.slice();
    const words = SPLAT_COVARIANCE_PROBE_INPUT_STRIDE;
    replay.set(initial.subarray(words * 4, words * 5), 0);
    replay.set(initial.subarray(0, words), words * 4);
    inputs.buffer.write(replay);
    await fixture.run();
    validateProbe(
      replay,
      await readFloats(values.buffer),
      await readIntegers(flags.buffer),
      'replay'
    );
  } finally {
    fixture.destroy();
  }
});
