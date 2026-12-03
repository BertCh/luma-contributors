// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export function selectRangeOnCPU(
  values: readonly number[],
  validity: readonly number[],
  minimum: number,
  maximum: number
): number[] {
  return values.map((value, row) =>
    Number(Boolean(validity[row]) && minimum <= value && value <= maximum)
  );
}

export function sortSourceRowsOnCPU(
  values: readonly number[],
  validity: readonly number[],
  direction: 'ascending' | 'descending'
): number[] {
  const numeric: number[] = [];
  const unordered: number[] = [];
  const missing: number[] = [];
  for (const [row, value] of values.entries()) {
    if (!validity[row]) missing.push(row);
    else if (Number.isNaN(value)) unordered.push(row);
    else numeric.push(row);
  }
  const sign = direction === 'ascending' ? 1 : -1;
  numeric.sort((left, right) => sign * (values[left] - values[right]) || left - right);
  return [...numeric, ...unordered, ...missing];
}
