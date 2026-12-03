// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Compute the unrounded numerators with integers. The large cancelling terms never share a
// float64 accumulator with the residuals. Convert only the inputs and the final small fractions.
function computeSectionCancellation(colorUnits: bigint[], unit: number) {
  const numerator = Number(colorUnits.reduce((sum, term) => sum + term, 0n)) * unit;
  const density = colorUnits.length;
  return {
    colors: colorUnits.map(units => Number(units) * unit),
    density,
    numerator,
    mean: Math.fround(numerator / density)
  };
}

export const CROSS_SECTION_CANCELLATION = computeSectionCancellation(
  [1n << 217n, 1n << 217n, -(1n << 217n), -(1n << 217n), 1n << 90n, 1n, -(1n << 90n)],
  2 ** -90
);

// The first six terms sum to zero in units of 2^-103. In the scaled float32 pair
// the main sum and the correction end that prefix at -2^-17 and +2^-17.
export const CROSS_SECTION_OPPOSITE_WORD_CANCELLATION = computeSectionCancellation(
  [
    1n << 230n,
    1n << 230n,
    1n << 103n,
    -(1n << 230n),
    -(1n << 230n),
    -(1n << 103n),
    1n << 25n,
    1n,
    -(1n << 25n)
  ],
  2 ** -103
);

const PRODUCT_OPERAND_UNIT = 1n << 23n;

export const ROUNDED_PRODUCT_CANCELLATION = {
  alpha: Number(PRODUCT_OPERAND_UNIT - 1n) * 2 ** -24,
  value: Number(PRODUCT_OPERAND_UNIT + 1n) * 2 ** -23,
  // The exact product is (2^46 - 1) * 2^-47. The first term rounds to 0.5,
  // so fusing the second product with that rounded value leaves 2^-47.
  product: Number((PRODUCT_OPERAND_UNIT - 1n) * (PRODUCT_OPERAND_UNIT + 1n)) * 2 ** -47
};

function computeAttributeCancellation(attributeValues: bigint[]) {
  const weightDenominator = 1n << BigInt(attributeValues.length);
  const weightUnits = attributeValues.map((_, row) => weightDenominator >> BigInt(row + 1));
  const totalWeightUnits = weightUnits.reduce((sum, weight) => sum + weight, 0n);
  const weightedAttributeUnits = attributeValues.reduce(
    (sum, attribute, row) => sum + attribute * weightUnits[row],
    0n
  );
  return {
    attributes: attributeValues.map(Number),
    opacity: Number(totalWeightUnits) / Number(weightDenominator),
    premultiplied: Math.fround(Number(weightedAttributeUnits) / Number(weightDenominator)),
    mean: Math.fround(Number(weightedAttributeUnits) / Number(totalWeightUnits))
  };
}

export const ATTRIBUTE_RASTER_CANCELLATION = computeAttributeCancellation([
  1n << 111n,
  -(1n << 112n),
  8n,
  1n << 29n,
  -(1n << 30n)
]);

export const ATTRIBUTE_RASTER_CORRECTION_RESIDUAL = computeAttributeCancellation([
  1n << 112n,
  4n,
  1n << 28n,
  -(1n << 115n),
  -(1n << 30n)
]);
