// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import fixtures from './interferometric-coherence-fixtures.json';

export type ReferenceBand = {
  values: readonly (number | null)[];
  validity?: readonly number[];
  scale?: number;
  offset?: number;
  noDataValue?: number;
};

type ReferenceImage = {real: ReferenceBand; imaginary: ReferenceBand};

export type CoherenceInput = {
  width: number;
  height: number;
  radius: number;
  reference: ReferenceImage;
  secondary: ReferenceImage;
};

export type CoherenceResult = {
  magnitude: number[];
  validCount: number[];
  validity: number[];
  phase: number[];
};

export type CoherenceExpected = {
  magnitude: (number | null)[];
  validCount: number[];
  phase: (number | null)[];
};

export const COHERENCE_FIXTURES: readonly (CoherenceInput & {
  name: string;
  expected: CoherenceExpected;
  fusedCalibrationExpected?: CoherenceExpected;
})[] = fixtures.cases;

export function decodeCoherenceExpected(expected: CoherenceExpected): CoherenceResult {
  return {
    magnitude: expected.magnitude.map(value => value ?? NaN),
    validCount: expected.validCount,
    validity: expected.magnitude.map(value => Number(value !== null)),
    phase: expected.phase.map(value => value ?? NaN)
  };
}

type CalibrationRounding = 'separate' | 'fused';

function readBand(band: ReferenceBand, cell: number, rounding: CalibrationRounding): number {
  const sourceValue = Math.fround(band.values[cell] ?? NaN);
  if (
    band.validity?.[cell] === 0 ||
    sourceValue === Math.fround(band.noDataValue ?? NaN) ||
    !Number.isFinite(sourceValue)
  ) {
    return NaN;
  }
  const product = sourceValue * Math.fround(band.scale ?? 1);
  const scaled = rounding === 'separate' ? Math.fround(product) : product;
  return Math.fround(scaled + Math.fround(band.offset ?? 0));
}

// Products of two binary32 values fit exactly in binary64. Their common smallest unit is
// 2^-298, the square of the smallest binary32 subnormal. Sum the products as exact integers.
const CROSS_PRODUCT_UNIT = 2 ** -298;

export function computeCoherenceReference(
  input: CoherenceInput,
  rounding: CalibrationRounding = 'separate'
): CoherenceResult {
  const {width, height, radius, reference, secondary} = input;
  const result: CoherenceResult = {magnitude: [], validCount: [], validity: [], phase: []};
  const pairs = Array.from({length: width * height}, (_, cell) => [
    readBand(reference.real, cell, rounding),
    readBand(reference.imaginary, cell, rounding),
    readBand(secondary.real, cell, rounding),
    readBand(secondary.imaginary, cell, rounding)
  ]);
  for (let center = 0; center < pairs.length; center++) {
    const centerRow = Math.floor(center / width);
    const centerColumn = center % width;
    const window = pairs.filter(
      (pair, cell) =>
        Math.abs(Math.floor(cell / width) - centerRow) <= radius &&
        Math.abs((cell % width) - centerColumn) <= radius &&
        pair.every(Number.isFinite)
    );
    let crossReal = 0n;
    let crossImaginary = 0n;
    let referencePower = 0;
    let secondaryPower = 0;
    for (const [referenceReal, referenceImaginary, secondaryReal, secondaryImaginary] of window) {
      crossReal +=
        BigInt((secondaryReal * referenceReal) / CROSS_PRODUCT_UNIT) +
        BigInt((secondaryImaginary * referenceImaginary) / CROSS_PRODUCT_UNIT);
      crossImaginary +=
        BigInt((secondaryReal * referenceImaginary) / CROSS_PRODUCT_UNIT) -
        BigInt((secondaryImaginary * referenceReal) / CROSS_PRODUCT_UNIT);
      referencePower += referenceReal ** 2 + referenceImaginary ** 2;
      secondaryPower += secondaryReal ** 2 + secondaryImaginary ** 2;
    }
    const denominator = Math.sqrt(referencePower) * Math.sqrt(secondaryPower);
    const real = Number(crossReal) * CROSS_PRODUCT_UNIT;
    const imaginary = Number(crossImaginary) * CROSS_PRODUCT_UNIT;
    const crossNorm = Math.hypot(real, imaginary);
    result.validCount.push(window.length);
    result.validity.push(Number(denominator > 0));
    result.magnitude.push(denominator > 0 ? Math.min(crossNorm / denominator, 1) : NaN);
    result.phase.push(denominator > 0 && crossNorm > 0 ? Math.atan2(imaginary, real) : NaN);
  }
  return result;
}
