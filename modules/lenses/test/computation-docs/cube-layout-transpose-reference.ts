// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Read each period across the cell rows, in output order. */
export function referencePeriodMajorCube(
  cellMajorWords: readonly number[],
  cellCount: number,
  periodCount: number
): number[] {
  const words: number[] = [];
  for (let period = 0; period < periodCount; period++) {
    for (let cell = 0; cell < cellCount; cell++) {
      words.push(cellMajorWords[cell * periodCount + period]);
    }
  }
  return words;
}
