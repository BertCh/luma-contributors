// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** The CPU color upload that the ISRA run used before drawing the resident result. */
export function getLegacyAbundanceColors(values: Float32Array): Float32Array {
  const colors: number[] = [];
  for (let index = 0; index < values.length; index += 2) {
    const warm = values[index];
    const cool = values[index + 1];
    colors.push(
      ...(Number.isFinite(warm + cool)
        ? [Math.min(1, warm), Math.min(1, 0.34 * warm + 0.56 * cool), Math.min(1, cool), 1]
        : [0, 0, 0, 0])
    );
  }
  return Float32Array.from(colors);
}

/** The cells the previous categorical-mask upload would have colored white. */
export function getLegacySelectedCells(ids: Uint32Array, selectedId: number): number[] {
  return Array.from(ids, (id, cell) => (id === selectedId && id !== 0xffffffff ? cell : -1)).filter(
    cell => cell >= 0
  );
}
