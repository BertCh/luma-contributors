// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Center-only sampling of otherwise valid splats, with a fixed slot per source row. */
export function sampleSplatCentresOnCPU(
  centres: readonly number[],
  mask: readonly number[]
): {positions: number[]; sourceRows: number[]; validity: number[]; count: number} {
  const sourceRows = mask.map((keep, row) => (keep !== 0 ? row : 0xffffffff));
  const validity = mask.map(keep => Number(keep !== 0));
  return {
    positions: centres.map((coordinate, word) =>
      mask[Math.floor(word / 3)] !== 0 ? Math.fround(coordinate) : NaN
    ),
    sourceRows,
    validity,
    count: validity.reduce((count, valid) => count + valid, 0)
  };
}
