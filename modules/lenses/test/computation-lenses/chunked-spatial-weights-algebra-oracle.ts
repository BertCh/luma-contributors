// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Dense reference. Null denotes absence, so a stored zero can survive subgraph selection. */
export function referenceSubgraph(
  matrix: readonly (readonly (number | null)[])[],
  mask: readonly number[],
  rowStart = 0,
  rowCount = matrix.length
) {
  const rows = matrix
    .slice(rowStart, rowStart + rowCount)
    .map((weights, localRow) =>
      weights.flatMap((weight, neighbor) =>
        mask[rowStart + localRow] && mask[neighbor] && weight !== null ? [{neighbor, weight}] : []
      )
    );
  const edges = rows.flat();
  return {
    offsets: [0, ...rows.map((_, row) => rows.slice(0, row + 1).flat().length)],
    neighbors: edges.map(edge => edge.neighbor),
    weights: edges.map(edge => edge.weight)
  };
}
