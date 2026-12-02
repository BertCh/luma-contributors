// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatSelection,
  getGPUSplatSelectionParameterValues
} from '../../../src/splat-analysis/operations/gpu-splat-selection';
import {
  GPUSplatTransform,
  getGPUSplatTransformParameterValues
} from '../../../src/splat-analysis/operations/gpu-splat-transform';
import {GPUSplatSHRotation} from '../../../src/splat-analysis/view-color/gpu-splat-sh-rotation';
import {GPUSplatViewColor} from '../../../src/splat-analysis/view-color/gpu-splat-view-color';
import {
  getGPUSplatSHRotationParameterValues,
  getGPUSplatViewColorParameterValues
} from '../../../src/splat-analysis/view-color/splat-sh-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {makeSplatTransformRotationView} from '../gpu-splat-transform-test-utils';
import {
  evaluateSHReference,
  evaluateViewColorReference,
  makeRotationReference,
  makeSHReferenceDirections,
  MAXIMUM_FLOAT32,
  rotateDirectionReference
} from './splat-sh-reference';

const DEGREES = [0, 1, 2, 3] as const;
const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
// Absolute tolerances for radiance, band inner products and SH equivariance at unit-scale inputs.
const COLOR_TOLERANCE = 1.2e-5;
const ROTATION_TOLERANCE = 6e-6;
const GUARD = 73;

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Vector3 = readonly [number, number, number];

function expectClose(
  actual: readonly number[],
  expected: readonly number[],
  tolerance: number,
  label: string
) {
  expect(actual.length, label).toBe(expected.length);
  actual.forEach((value, word) => {
    const message = `${label}, word ${word}: expected ${expected[word]}, got ${value}`;
    if (Number.isNaN(expected[word])) {
      expect(Number.isNaN(value), message).toBe(true);
    } else {
      expect(Number.isFinite(value), message).toBe(true);
      expect(Math.abs(value - expected[word]), message).toBeLessThanOrEqual(tolerance);
    }
  });
}

function makeColorOutput(fixture: Fixture, rows: number) {
  const colorData = new Float32Array(rows * 4 + 1).fill(GUARD);
  const colors = fixture.view('float32', colorData, 12);
  const validity = fixture.view('uint32', new Uint32Array(rows).fill(17), 4);
  const invalid = fixture.view('uint32', new Uint32Array([17]), 8);
  return {
    output: {
      colors: fixture.graph.createDataView(colors.view.buffer, {
        format: 'float32x4',
        length: rows,
        byteOffset: 12
      }),
      validity: validity.view,
      status: {invalidCount: invalid.view}
    },
    readColors: () => readFloats(colors.buffer, 12),
    readValidity: () => readIntegers(validity.buffer, 4),
    readInvalid: () => readIntegers(invalid.buffer, 8)
  };
}

function makeRotationOutput(fixture: Fixture, rows: number, coefficientCount: number) {
  const coefficients = fixture.view(
    'float32x3',
    new Float32Array(rows * coefficientCount * 3).fill(GUARD),
    20
  );
  const validity = fixture.view('uint32', new Uint32Array(rows).fill(17), 4);
  const invalid = fixture.view('uint32', new Uint32Array([17]), 8);
  return {
    output: {
      coefficients: coefficients.view,
      validity: validity.view,
      status: {invalidCount: invalid.view}
    },
    readCoefficients: () => readFloats(coefficients.buffer, 20),
    readCoefficientWords: () => readIntegers(coefficients.buffer, 20),
    readValidity: () => readIntegers(validity.buffer, 4),
    readInvalid: () => readIntegers(invalid.buffer, 8)
  };
}

it('evaluates every degree against a float64 angular oracle and refreshes validity on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const eye: Vector3 = [1, -2, 0.5];
    const centres = [
      [2, -2, 0.5],
      [0, -2, 0.5],
      [1e20, 2e20, -1e20],
      eye,
      [-3, 4, 2],
      [Infinity, 2, 0],
      [NaN, 0, 0]
    ] as const;
    const positionWords = new Float32Array(centres.flat());
    const positions = fixture.view('float32x3', positionWords, 8);
    const mask = [7, 1, 1, 1, 1, 1, 0];
    const maskView = fixture.view('uint32', new Uint32Array(mask), 16);
    const parameters = fixture.view(
      'float32',
      getGPUSplatViewColorParameterValues({cameraPosition: eye}),
      4
    );
    const cases = DEGREES.map(degree => {
      const wordCount = 3 * (degree + 1) ** 2;
      const coefficients = new Float32Array(centres.length * wordCount);
      for (let row = 0; row < centres.length; row++) {
        const rowStart = row * wordCount;
        for (let word = 0; word < wordCount; word++) {
          coefficients[rowStart + word] = (((row * 13 + word * 7) % 19) - 9) / 20;
        }
      }
      coefficients.set([-3, 0, 3]); // Degree zero exercises both the lower clamp and HDR.
      coefficients[4 * wordCount + wordCount - 1] = NaN;
      const result = makeColorOutput(fixture, centres.length);
      fixture.graph.add(
        new GPUSplatViewColor({
          id: `color-${degree}`,
          degree,
          positions: positions.view,
          coefficients: fixture.view('float32x3', coefficients, 4).view,
          parameters: parameters.view,
          mask: maskView.view,
          output: result.output
        })
      );
      return {degree, wordCount, coefficients, result};
    });

    for (const camera of [eye, [0, -2, 0.5] as const, [NaN, -2, 0.5] as const]) {
      parameters.buffer.write(new Float32Array(camera), 4);
      await fixture.run();
      for (const {degree, wordCount, coefficients, result} of cases) {
        const expected = centres.map((_, row) => {
          const position: Vector3 = [
            positionWords[row * 3],
            positionWords[row * 3 + 1],
            positionWords[row * 3 + 2]
          ];
          return evaluateViewColorReference(
            degree,
            coefficients.subarray(row * wordCount, (row + 1) * wordCount),
            position,
            camera,
            mask[row] !== 0
          );
        });
        expectClose(
          await result.readColors(),
          [...expected.flatMap(value => value.color), GUARD],
          COLOR_TOLERANCE,
          `degree ${degree}, camera ${camera}`
        );
        expect(await result.readValidity()).toEqual(expected.map(value => value.validity));
        expect(await result.readInvalid()).toEqual([
          expected.reduce((sum, value) => sum + value.invalidCount, 0)
        ]);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('rotates every basis vector with orthonormal, band-preserving blocks and matches SH at rotated directions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rotation = getGPUSplatSHRotationParameterValues({
      rotation: makeRotationReference([2, -3, 5], 1.13)
    });
    const parameters = fixture.view('float32', rotation, 12);
    const cases = DEGREES.map(degree => {
      const coefficientCount = (degree + 1) ** 2;
      const wordCount = 3 * coefficientCount;
      const input = new Float32Array(wordCount * (coefficientCount + 1));
      for (let basis = 0; basis < coefficientCount; basis++) {
        input[basis * wordCount + basis * 3] = 1;
      }
      const denseOffset = wordCount * coefficientCount;
      for (let word = 0; word < wordCount; word++)
        input[denseOffset + word] = (((word * 13) % 29) - 14) / 17;
      const result = makeRotationOutput(fixture, coefficientCount + 1, coefficientCount);
      fixture.graph.add(
        new GPUSplatSHRotation({
          id: `rotation-${degree}`,
          degree,
          coefficients: fixture.view('float32x3', input, 8).view,
          parameters: parameters.view,
          output: result.output
        })
      );
      return {input, result, coefficientCount, wordCount, degree};
    });

    await fixture.run();
    const directions = makeSHReferenceDirections(24);
    for (const {input, result, coefficientCount, wordCount, degree} of cases) {
      const rotated = await result.readCoefficients();
      expect(await result.readValidity()).toEqual(Array(coefficientCount + 1).fill(1));
      expect(await result.readInvalid()).toEqual([0]);
      for (let basis = 0; basis < coefficientCount; basis++) {
        const band = Math.floor(Math.sqrt(basis));
        const row = rotated.slice(basis * wordCount, (basis + 1) * wordCount);
        for (let target = 0; target < coefficientCount; target++) {
          if (Math.floor(Math.sqrt(target)) !== band) expect(Math.abs(row[target * 3])).toBe(0);
          expect(Math.abs(row[target * 3 + 1])).toBe(0);
          expect(Math.abs(row[target * 3 + 2])).toBe(0);
        }
        for (let other = band * band; other < (band + 1) ** 2; other++) {
          let innerProduct = 0;
          for (let target = band * band; target < (band + 1) ** 2; target++) {
            innerProduct += row[target * 3] * rotated[other * wordCount + target * 3];
          }
          expectClose(
            [innerProduct],
            [Number(basis === other)],
            ROTATION_TOLERANCE,
            `degree ${degree}, inner product of columns ${basis} and ${other}`
          );
        }
      }
      for (let row = 0; row <= coefficientCount; row++) {
        const original = input.subarray(row * wordCount, (row + 1) * wordCount);
        const rotatedRow = rotated.slice(row * wordCount, (row + 1) * wordCount);
        expect(rotatedRow.slice(0, 3)).toEqual(Array.from(original.slice(0, 3)));
        for (const direction of directions) {
          expectClose(
            evaluateSHReference(degree, rotatedRow, rotateDirectionReference(rotation, direction)),
            evaluateSHReference(degree, original, direction),
            ROTATION_TOLERANCE,
            `degree ${degree}, Gaussian ${row} at ${direction}`
          );
        }
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('rejects reflection, shear and nonfinite rotations on replay while keeping masked rows out of the tally', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const wordCount = 48;
    const sourceWords = new Float32Array(3 * wordCount);
    sourceWords[0] = 0.125;
    sourceWords[3 * 3] = 1; // Red degree-1 x lobe.
    sourceWords[2 * wordCount + 47] = NaN;
    const coefficients = fixture.view('float32x3', sourceWords, 4);
    const parameters = fixture.view('float32', new Float32Array(IDENTITY), 4);
    const result = makeRotationOutput(fixture, 3, 16);
    fixture.graph.add(
      new GPUSplatSHRotation({
        degree: 3,
        coefficients: coefficients.view,
        parameters: parameters.view,
        mask: fixture.view('uint32', new Uint32Array([1, 0, 1])).view,
        output: result.output
      })
    );
    for (const matrix of [
      [0, 1, 0, -1, 0, 0, 0, 0, 1], // Quarter turn moves the x lobe to y.
      [-1, 0, 0, 0, 1, 0, 0, 0, 1],
      [1, 0, 0, 0.25, 1, 0, 0, 0, 1],
      [NaN, 0, 0, 0, 1, 0, 0, 0, 1],
      IDENTITY
    ]) {
      parameters.buffer.write(new Float32Array(matrix), 4);
      await fixture.run();
      const validRotation = matrix === IDENTITY || matrix[0] === 0;
      expect(await result.readValidity()).toEqual([Number(validRotation), 0, 0]);
      expect(await result.readInvalid()).toEqual([validRotation ? 1 : 2]);
      const expected = new Float32Array(3 * wordCount).fill(NaN);
      if (validRotation) {
        expected.fill(0, 0, wordCount);
        expected[0] = 0.125;
        expected[matrix === IDENTITY ? 3 * 3 : 3] = 1;
      }
      expectClose(
        await result.readCoefficients(),
        [...expected],
        ROTATION_TOLERANCE,
        `replay rotation ${matrix}`
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps view color invariant through GPUSplatTransform and masks invalid geometry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const axis: Vector3 = [0, 0, 1];
    const angle = Math.PI / 2;
    const axisMultiplier = Math.sin(angle / 2) / Math.hypot(...axis);
    const quaternion = [
      Math.cos(angle / 2),
      axis[0] * axisMultiplier,
      axis[1] * axisMultiplier,
      axis[2] * axisMultiplier
    ] as const;
    const scale = 0.75;
    const translation: Vector3 = [13, -7, 2];
    const eye: Vector3 = [0, 0, 0];
    const centres = [
      [3, -1, 2.5],
      [1, 0, 0]
    ] as const;
    const rowCount = centres.length;
    const rotation = makeRotationReference(axis, angle);
    const rotatedEye = rotateDirectionReference(rotation, eye);
    const transformedEye: Vector3 = [
      scale * rotatedEye[0] + translation[0],
      scale * rotatedEye[1] + translation[1],
      scale * rotatedEye[2] + translation[2]
    ];
    const positions = fixture.view('float32x3', new Float32Array(centres.flat()));
    const coefficientWords = Float32Array.from(
      {length: rowCount * 48},
      (_, word) => (((word * 7) % 23) - 11) / 13
    );
    coefficientWords.fill(0, 48);
    coefficientWords[48 + 9] = 1; // Finite x-dipole on the zero-scale Gaussian.
    const coefficients = fixture.view('float32x3', coefficientWords);
    const scales = fixture.view('float32x3', new Float32Array([1, 1, 1, 0, 1, 1]));
    const rotations = makeSplatTransformRotationView(fixture, [1, 0, 0, 0, 1, 0, 0, 0]);
    const opacities = fixture.view('float32', new Float32Array(rowCount).fill(0.25));
    const scene = {
      positions: positions.view,
      scales: scales.view,
      rotations: rotations.view,
      opacities: opacities.view
    };
    const eligible = fixture.view('uint32', new Uint32Array(rowCount));
    const selectionInvalid = fixture.view('uint32', new Uint32Array(1));
    fixture.graph.add(
      new GPUSplatSelection({
        scene,
        criteria: {},
        parameters: fixture.view('uint32', getGPUSplatSelectionParameterValues({}, {})).view,
        output: {
          mask: eligible.view,
          status: {
            invalidCount: selectionInvalid.view,
            keptCount: fixture.view('uint32', new Uint32Array(1)).view
          }
        }
      })
    );
    const transformedPositions = fixture.view('float32x3', new Float32Array(rowCount * 3));
    const transformInvalid = fixture.view('uint32', new Uint32Array(1));
    fixture.graph.add(
      new GPUSplatTransform({
        scene,
        parameters: fixture.view(
          'float32',
          getGPUSplatTransformParameterValues({
            rotation: quaternion,
            scale,
            translation
          })
        ).view,
        output: {
          positions: transformedPositions.view,
          scales: fixture.view('float32x3', new Float32Array(rowCount * 3)).view,
          rotations: makeSplatTransformRotationView(fixture, new Array(rowCount * 4).fill(0)).view,
          status: {invalidCount: transformInvalid.view}
        }
      })
    );
    const rotated = makeRotationOutput(fixture, rowCount, 16);
    fixture.graph.add(
      new GPUSplatSHRotation({
        degree: 3,
        coefficients: coefficients.view,
        mask: eligible.view,
        parameters: fixture.view('float32', getGPUSplatSHRotationParameterValues({rotation})).view,
        output: rotated.output
      })
    );
    const original = makeColorOutput(fixture, rowCount);
    const transformed = makeColorOutput(fixture, rowCount);
    fixture.graph.add(
      new GPUSplatViewColor({
        id: 'original-colors',
        degree: 3,
        positions: positions.view,
        coefficients: coefficients.view,
        mask: eligible.view,
        parameters: fixture.view(
          'float32',
          getGPUSplatViewColorParameterValues({cameraPosition: eye})
        ).view,
        output: original.output
      })
    );
    fixture.graph.add(
      new GPUSplatViewColor({
        id: 'transformed-colors',
        degree: 3,
        positions: transformedPositions.view,
        coefficients: rotated.output.coefficients,
        mask: rotated.output.validity,
        parameters: fixture.view(
          'float32',
          getGPUSplatViewColorParameterValues({cameraPosition: transformedEye})
        ).view,
        output: transformed.output
      })
    );
    await fixture.run();
    expect(await readIntegers(selectionInvalid.buffer)).toEqual([1]);
    expect(await readIntegers(transformInvalid.buffer)).toEqual([1]);
    expect((await readFloats(transformedPositions.buffer)).slice(3)).toEqual([1, 0, 0]);
    expect(await rotated.readValidity()).toEqual([1, 0]);
    expect(await rotated.readInvalid()).toEqual([0]);
    const expected = evaluateViewColorReference(
      3,
      coefficientWords.subarray(0, 48),
      centres[0],
      eye,
      true
    ).color;
    expected.push(NaN, NaN, NaN, 0);
    for (const result of [original, transformed]) {
      expectClose(await result.readColors(), [...expected, GUARD], COLOR_TOLERANCE, 'similarity');
      expect(await result.readValidity()).toEqual([1, 0]);
      expect(await result.readInvalid()).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('clears caller status on empty batches without writing a color row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const coefficients = fixture.view('float32x3', new Float32Array());
    const rotation = makeRotationOutput(fixture, 0, 16);
    const color = makeColorOutput(fixture, 0);
    fixture.graph.add(
      new GPUSplatSHRotation({
        degree: 3,
        coefficients: coefficients.view,
        parameters: fixture.view('float32', new Float32Array(IDENTITY)).view,
        output: rotation.output
      })
    );
    fixture.graph.add(
      new GPUSplatViewColor({
        degree: 3,
        positions: fixture.view('float32x3', new Float32Array()).view,
        coefficients: coefficients.view,
        parameters: fixture.view('float32', new Float32Array(3)).view,
        output: color.output
      })
    );
    await fixture.run();
    expect(await rotation.readInvalid()).toEqual([0]);
    expect(await color.readInvalid()).toEqual([0]);
    expect(await color.readColors()).toEqual([GUARD]);
  } finally {
    fixture.destroy();
  }
});

it('keeps the analytic dipole after cancellation and near a pole', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const coefficients = new Float32Array(36);
    // At (1, 1, 1)/sqrt(3), coeff[-1] Y[-1] and coeff[+1] Y[+1] cancel
    // exactly, leaving coeff[0] Y[0] = 1/sqrt(4π). Test both sum scales.
    for (const [row, magnitude] of [2 ** 28, 2 ** 124].entries()) {
      coefficients[row * 12 + 3] = magnitude;
      coefficients[row * 12 + 6] = 1;
      coefficients[row * 12 + 9] = -magnitude;
    }
    coefficients[24 + 9] = 2 ** 30;
    const result = makeColorOutput(fixture, 3);
    fixture.graph.add(
      new GPUSplatViewColor({
        degree: 1,
        coefficients: fixture.view('float32x3', coefficients).view,
        positions: fixture.view('float32x3', new Float32Array([1, 1, 1, 1, 1, 1, 2 ** -30, 0, 1]))
          .view,
        parameters: fixture.view('float32', new Float32Array(3)).view,
        output: result.output
      })
    );
    await fixture.run();
    const cancellation = 0.5 + Math.sqrt(1 / (4 * Math.PI));
    const nearPole = 0.5 - Math.sqrt(3 / (4 * Math.PI));
    expectClose(
      await result.readColors(),
      [cancellation, 0.5, 0.5, 1, cancellation, 0.5, 0.5, 1, nearPole, 0.5, 0.5, 1, GUARD],
      COLOR_TOLERANCE,
      'analytic dipoles'
    );
    expect(await result.readValidity()).toEqual([1, 1, 1]);
    expect(await result.readInvalid()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('retains the DC color through two cancellation scales and the normal xz contribution near a pole', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const coefficients = new Float32Array(96);
    // At x = y and z = 0, basis 9 is the opposite of basis 15 and bases 11 and 13 are equal.
    coefficients[0] = 1;
    coefficients[9 * 3] = coefficients[15 * 3] = 2 ** 60;
    coefficients[11 * 3] = 2 ** 30;
    coefficients[13 * 3] = -(2 ** 30);
    coefficients[48 + 7 * 3] = -(2 ** 126);
    const result = makeColorOutput(fixture, 2);
    fixture.graph.add(
      new GPUSplatViewColor({
        degree: 3,
        positions: fixture.view('float32x3', Float32Array.of(1, 1, 0, 2 ** -126, 0, 1)).view,
        coefficients: fixture.view('float32x3', coefficients).view,
        parameters: fixture.view('float32', new Float32Array(3)).view,
        output: result.output
      })
    );
    await fixture.run();
    const cancellation = 0.5 + 1 / Math.sqrt(4 * Math.PI);
    const nearPole = 0.5 + Math.sqrt(15 / (4 * Math.PI));
    expectClose(
      await result.readColors(),
      [cancellation, 0.5, 0.5, 1, nearPole, 0.5, 0.5, 1, GUARD],
      COLOR_TOLERANCE,
      'analytic cancellation and xz color'
    );
    expect(await result.readValidity()).toEqual([1, 1]);
    expect(await result.readInvalid()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('copies every coefficient word of an identity rotation at the finite range limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const coefficientWords = new Uint32Array(48);
    for (const basisIndex of [1, 4, 9]) coefficientWords[basisIndex * 3] = 0x7f7fffff;
    coefficientWords[4 * 3 + 1] = 0x80000000; // Negative zero.
    coefficientWords[9 * 3 + 2] = 1; // Smallest positive subnormal.
    const result = makeRotationOutput(fixture, 1, 16);
    fixture.graph.add(
      new GPUSplatSHRotation({
        degree: 3,
        coefficients: fixture.view('float32x3', new Float32Array(coefficientWords.buffer)).view,
        parameters: fixture.view('float32', Float32Array.from(IDENTITY)).view,
        output: result.output
      })
    );
    await fixture.run();
    expect(await result.readCoefficientWords()).toEqual([...coefficientWords]);
    expect(await result.readValidity()).toEqual([1]);
    expect(await result.readInvalid()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('distinguishes a subnormal displacement from coincidence and handles opposite-sign extreme centres', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const minimumNormal = 2 ** -126;
    const nextNormal = minimumNormal + 2 ** -149;
    const coefficients = new Float32Array(24);
    coefficients[9] = 1;
    coefficients[21] = 1;
    const coefficientView = fixture.view('float32x3', coefficients).view;
    const setups: {camera: Vector3; centres: readonly Vector3[]}[] = [
      {
        camera: [minimumNormal, 1e30, 0],
        centres: [
          [nextNormal, 1e30, 0],
          [minimumNormal, 1e30, 0]
        ]
      },
      {
        camera: [-MAXIMUM_FLOAT32, 0, 0],
        centres: [
          [MAXIMUM_FLOAT32, 0, 0],
          [-MAXIMUM_FLOAT32, 0, 0]
        ]
      }
    ];
    const results = setups.map(({camera, centres}, setup) => {
      const result = makeColorOutput(fixture, 2);
      fixture.graph.add(
        new GPUSplatViewColor({
          id: `extreme-coordinates-${setup}`,
          degree: 1,
          coefficients: coefficientView,
          positions: fixture.view('float32x3', new Float32Array(centres.flat())).view,
          parameters: fixture.view(
            'float32',
            getGPUSplatViewColorParameterValues({cameraPosition: camera})
          ).view,
          output: result.output
        })
      );
      return result;
    });
    await fixture.run();
    for (const [setup, result] of results.entries()) {
      const expected = 0.5 - Math.sqrt(3 / (4 * Math.PI));
      expectClose(
        await result.readColors(),
        [expected, 0.5, 0.5, 1, NaN, NaN, NaN, 0, GUARD],
        COLOR_TOLERANCE,
        `coordinate setup ${setup}`
      );
      expect(await result.readValidity()).toEqual([1, 0]);
      expect(await result.readInvalid()).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});

it('rejects out-of-range colour and rotated coefficients, clearing and recovering whole rows on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = 2;
    const degree = 2;
    const coefficientCount = (degree + 1) ** 2;
    const rowWords = coefficientCount * 3;
    const ordinary = new Float32Array(rowCount * rowWords);
    ordinary[0] = 0.25;
    ordinary[rowWords + 1] = 0.125;
    const colorWords = fixture.view('float32x3', ordinary, 8);
    const rotationWords = fixture.view('float32x3', ordinary, 12);
    const color = makeColorOutput(fixture, rowCount);
    const rotation = makeRotationOutput(fixture, rowCount, coefficientCount);
    fixture.graph.add(
      new GPUSplatViewColor({
        degree,
        positions: fixture.view('float32x3', new Float32Array([0, 0, 1, 0, 0, 2])).view,
        coefficients: colorWords.view,
        parameters: fixture.view('float32', new Float32Array(3)).view,
        output: color.output
      })
    );
    fixture.graph.add(
      new GPUSplatSHRotation({
        degree,
        coefficients: rotationWords.view,
        parameters: fixture.view(
          'float32',
          getGPUSplatSHRotationParameterValues({
            rotation: makeRotationReference([0, 0, 1], Math.PI / 4)
          })
        ).view,
        output: rotation.output
      })
    );
    const overflowingColor = ordinary.slice();
    for (const basis of [0, 2, 6]) {
      overflowingColor[basis * 3] = MAXIMUM_FLOAT32;
      overflowingColor[rowWords + basis * 3] = -MAXIMUM_FLOAT32;
    }
    const overflowingRotation = ordinary.slice();
    // Two positive components in the first rotation band give a coefficient of sqrt(2) * f32Max.
    overflowingRotation[3] = MAXIMUM_FLOAT32;
    overflowingRotation[9] = MAXIMUM_FLOAT32;

    for (const overflow of [false, true, false]) {
      const colorInput = overflow ? overflowingColor : ordinary;
      colorWords.buffer.write(colorInput, 8);
      rotationWords.buffer.write(overflow ? overflowingRotation : ordinary, 12);
      await fixture.run();
      const expectedColor = [0, 1].flatMap(
        row =>
          evaluateViewColorReference(
            degree,
            colorInput.subarray(row * rowWords, (row + 1) * rowWords),
            [0, 0, 1],
            [0, 0, 0],
            true
          ).color
      );
      expectClose(
        await color.readColors(),
        [...expectedColor, GUARD],
        COLOR_TOLERANCE,
        'colour range replay'
      );
      const expectedRotation = ordinary.slice();
      if (overflow) expectedRotation.fill(NaN, 0, rowWords);
      expectClose(
        await rotation.readCoefficients(),
        [...expectedRotation],
        ROTATION_TOLERANCE,
        'rotation range replay'
      );
      for (const result of [color, rotation]) {
        expect(await result.readValidity()).toEqual([overflow ? 0 : 1, 1]);
        expect(await result.readInvalid()).toEqual([Number(overflow)]);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('removes admitted matrix scale before rotating the degree-three band', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // The determinant is the tightest check for this uniform scale. Its deviation is
    // about 8.58e-6, below 1e-5; without correction the squared band norm is off by 1.72e-5.
    const scale = 1 + 3 * 2 ** -20;
    const parameters = fixture.view(
      'float32',
      getGPUSplatSHRotationParameterValues({
        rotation: [scale, 0, 0, 0, scale, 0, 0, 0, scale]
      })
    );
    const coefficients = new Float32Array(48);
    coefficients[12 * 3] = 1;
    const result = makeRotationOutput(fixture, 1, 16);
    fixture.graph.add(
      new GPUSplatSHRotation({
        degree: 3,
        coefficients: fixture.view('float32x3', coefficients).view,
        parameters: parameters.view,
        output: result.output
      })
    );
    await fixture.run();
    expect(await result.readValidity()).toEqual([1]);
    expect(await result.readInvalid()).toEqual([0]);
    const actual = await result.readCoefficients();
    expectClose(actual, [...coefficients], ROTATION_TOLERANCE, 'corrected identity coefficients');
    const squaredNorm = actual.reduce((sum, coefficient) => sum + coefficient ** 2, 0);
    expectClose([squaredNorm], [1], ROTATION_TOLERANCE, 'corrected band norm');
  } finally {
    fixture.destroy();
  }
});
