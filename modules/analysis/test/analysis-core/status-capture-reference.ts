// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export function getCardinalityReference(keys: readonly number[], capacity: number) {
  const distinctKeys = [...new Set(keys)].sort((first, second) => first - second);
  const keptKeys = distinctKeys.slice(0, capacity);
  return {
    count: keptKeys.length,
    overflow: Number(keptKeys.length < distinctKeys.length),
    requiredCount: distinctKeys.length,
    keys: keptKeys,
    rowCount: keptKeys.map(key => keys.filter(value => value === key).length)
  };
}

/** All rows in this fixture occupy one common cell. */
export function getSingleCellComparisonReference(
  before: readonly number[],
  after: readonly number[]
) {
  const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0);
  return {count: 1, overflow: 0, requiredCount: 1, delta: sum(after) - sum(before)};
}

/** Two groups with the same slope and nonzero residuals. The HAC kernel is the identity. */
export function createHACReferenceInput() {
  return {
    predictors: Float32Array.of(0, 0, 1, 1, 2, 2, 3, 3),
    regimes: Uint32Array.of(0, 1, 0, 1, 0, 1, 0, 1),
    response: Float32Array.of(1, 5, 0, 4, 2, 6, 6, 10),
    offsets: Uint32Array.of(0, 1, 2, 3, 4, 5, 6, 7, 8),
    neighbors: Uint32Array.of(0, 1, 2, 3, 4, 5, 6, 7),
    weights: Float32Array.of(1, 1, 1, 1, 1, 1, 1, 1)
  };
}
