// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type DensityRow = readonly [positionX: number, positionY: number, weight: number];

export const GRID_SIZE = [3, 2] as const;
export const BOUNDS = [0, 0, 6, 2] as const;
export const POPULATION: readonly DensityRow[] = [
  [0, 0, 2],
  [1.5, 0.5, 1],
  [7, 2, 5], // Out of bounds.
  [2, 0.5, 0], // Internal vertical edge, with zero weighted contribution.
  [NaN, 0, 4],
  [4, 1, 5], // Internal corner belongs to the upper-right cell.
  [6, 2, 5], // Inclusive outer maximum.
  [5.5, 1.75, 5]
];
export const MAXIMUM_CONTRIBUTION = 5;
export const BATCH_ENDS = [0, 2, 4, 5, 8] as const;

export const ROUNDING_BOUNDARY_GRID = {gridSize: [2, 1], bounds: [-1, 0, 1, 1]} as const;
export const ROUNDING_BOUNDARY_ROW: DensityRow = [-(2 ** -26), 0.5, 1];
// The point is left of zero, but rounding the distance to the minimum to nearest gives 1.
export const GEOMETRIC_BOUNDARY_COUNTS = [1, 0];
export const ROUNDED_BOUNDARY_COUNTS = [0, 1];

export function computeDensityCensus(rows: readonly DensityRow[], weighted: boolean): number[] {
  const [columns, rowCount] = GRID_SIZE;
  const [minimumX, minimumY, maximumX, maximumY] = BOUNDS;
  const width = (maximumX - minimumX) / columns;
  const height = (maximumY - minimumY) / rowCount;
  // Test membership against each cell's edges. No inverse scale or flattened-key rounding.
  return Array.from({length: columns * rowCount}, (_, cell) => {
    const column = cell % columns;
    const row = Math.floor(cell / columns);
    const left = minimumX + column * width;
    const bottom = minimumY + row * height;
    const right = left + width;
    const top = bottom + height;
    return rows.reduce((sum, [positionX, positionY, weight]) => {
      const inColumn =
        positionX >= left && (positionX < right || (column === columns - 1 && positionX === right));
      const inRow =
        positionY >= bottom && (positionY < top || (row === rowCount - 1 && positionY === top));
      return inColumn && inRow ? sum + (weighted ? weight : 1) : sum;
    }, 0);
  });
}

export function computeDensityInterval(
  prefix: readonly DensityRow[],
  remainingRowCount: number,
  weighted: boolean,
  maximumContribution: number
): {values: number[]; upperBound: number[]} {
  const values = computeDensityCensus(prefix, weighted);
  const upperBound = values.map((_, cell) => {
    // A possible suffix puts every unseen row at this cell's center at the allowed maximum.
    // Construct a separate census for each upper endpoint.
    const column = cell % GRID_SIZE[0];
    const row = Math.floor(cell / GRID_SIZE[0]);
    const rowAtMaximum: DensityRow = [2 * column + 1, row + 0.5, maximumContribution];
    const suffix = Array.from({length: remainingRowCount}, () => rowAtMaximum);
    return computeDensityCensus([...prefix, ...suffix], weighted)[cell];
  });
  return {values, upperBound};
}
