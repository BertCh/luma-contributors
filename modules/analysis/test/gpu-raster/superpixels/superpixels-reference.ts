// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING = 0xffffffff;

type FeatureBand = {
  values: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
};

export type SuperpixelScene = {
  width: number;
  height: number;
  seedSpacing: number;
  bands: FeatureBand[];
};

type Center = {
  column: number;
  row: number;
  features: number[];
  tileColumn: number;
  tileRow: number;
};

/** Float64 reference using seed-first scoring, whole-image grouping and an independent flood. */
export function computeSuperpixels(
  scene: SuperpixelScene,
  compactness: number,
  maximumIterations: number,
  connectivity: 4 | 'none' = 'none'
) {
  const {width, height, seedSpacing, bands} = scene;
  const positions = Array.from({length: width * height}, (_, index) => ({
    column: index % width,
    row: Math.floor(index / width)
  }));
  const usable = positions.map((_, index) =>
    bands.every(({values, validity, noDataValue}) => {
      const value = values[index];
      return (
        Number.isFinite(value) &&
        Math.abs(value) <= 2 ** 50 &&
        (validity === undefined || validity[index] !== 0) &&
        value !== (noDataValue === undefined ? undefined : Math.fround(noDataValue))
      );
    })
  );
  const centers: Center[] = [];
  for (let rowOrigin = 0; rowOrigin < height; rowOrigin += seedSpacing) {
    for (let columnOrigin = 0; columnOrigin < width; columnOrigin += seedSpacing) {
      const offset = Math.floor(seedSpacing / 2);
      const column = Math.min(columnOrigin + offset, width - 1);
      const row = Math.min(rowOrigin + offset, height - 1);
      const cell = row * width + column;
      centers.push({
        column,
        row,
        tileColumn: columnOrigin / seedSpacing,
        tileRow: rowOrigin / seedSpacing,
        features: bands.map(band => (usable[cell] ? band.values[cell] : 0))
      });
    }
  }

  let assignments = positions.map(() => MISSING);
  let converged = false;
  let iterationCount = 0;
  while (iterationCount < maximumIterations && !converged) {
    const bestDistances = positions.map(() => Infinity);
    const next = positions.map(() => MISSING);
    for (const [seed, center] of centers.entries()) {
      for (const [cell, {column, row}] of positions.entries()) {
        if (
          !usable[cell] ||
          Math.abs(Math.floor(column / seedSpacing) - center.tileColumn) > 1 ||
          Math.abs(Math.floor(row / seedSpacing) - center.tileRow) > 1
        ) {
          continue;
        }
        const columnDelta = column - center.column;
        const rowDelta = row - center.row;
        const spatial =
          (columnDelta * columnDelta + rowDelta * rowDelta) * (compactness / seedSpacing) ** 2;
        const distance = bands.reduce(
          (total, band, channel) => total + (band.values[cell] - center.features[channel]) ** 2,
          spatial
        );
        if (distance < bestDistances[cell]) {
          bestDistances[cell] = distance;
          next[cell] = seed;
        }
      }
    }
    converged = next.every((seed, cell) => assignments[cell] === seed);
    iterationCount++;
    assignments = next;

    const groups: number[][] = centers.map(() => []);
    for (const [cell, seed] of assignments.entries()) {
      if (seed !== MISSING) groups[seed].push(cell);
    }
    for (const [seed, members] of groups.entries()) {
      if (members.length === 0) continue;
      const center = centers[seed];
      center.column =
        members.reduce((sum, cell) => sum + positions[cell].column, 0) / members.length;
      center.row = members.reduce((sum, cell) => sum + positions[cell].row, 0) / members.length;
      center.features = bands.map(
        ({values}) => members.reduce((sum, cell) => sum + values[cell], 0) / members.length
      );
    }
  }
  return {
    labels: connectivity === 4 ? splitFourConnectedLabels(assignments, width, height) : assignments,
    validity: usable.map(Number),
    converged: Number(converged),
    iterationCount
  };
}

export function splitFourConnectedLabels(
  assignments: number[],
  width: number,
  height: number
): number[] {
  const labels = assignments.map(() => MISSING);
  for (const [root, seed] of assignments.entries()) {
    if (seed === MISSING || labels[root] !== MISSING) continue;
    labels[root] = root;
    const pending = [root];
    for (const cell of pending) {
      const column = cell % width;
      const row = Math.floor(cell / width);
      for (const [stepColumn, stepRow] of [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1]
      ]) {
        const nextColumn = column + stepColumn;
        const nextRow = row + stepRow;
        if (nextColumn < 0 || nextColumn >= width || nextRow < 0 || nextRow >= height) continue;
        const neighbor = nextRow * width + nextColumn;
        if (labels[neighbor] === MISSING && assignments[neighbor] === seed) {
          labels[neighbor] = root;
          pending.push(neighbor);
        }
      }
    }
  }
  return labels;
}

export function stripedScene(seedSpacing: 3 | 9): SuperpixelScene {
  const side = 2 * seedSpacing;
  return {
    width: side,
    height: side,
    seedSpacing,
    bands: [
      {
        values: Float32Array.from({length: side * side}, (_, cell) =>
          Number(cell % side < seedSpacing / 3)
        )
      }
    ]
  };
}

/**
 * Hand-derived partition with the same grid, grayscale features, and unmerged labels as
 * scikit-image's public SLIC call for the 6x6 fixture. See generate-scikit-image-superpixels.py.
 */
export function expectedStripedLabels(seedSpacing: number, boundaryColumn: number): number[] {
  const side = 2 * seedSpacing;
  return Array.from(
    {length: side * side},
    (_, cell) => 2 * Number(cell >= side * seedSpacing) + Number(cell % side >= boundaryColumn)
  );
}

export function clippedTileScene(): SuperpixelScene {
  return {
    width: 7,
    height: 1,
    seedSpacing: 3,
    bands: [{values: new Float32Array(7)}, {values: Float32Array.of(2, 2, 2, 2, 1, 1, 2)}]
  };
}

export function tieScene(featureCount: 1 | 4): SuperpixelScene {
  const bands = Array.from({length: featureCount}, () => ({values: new Float32Array(6)}));
  bands[featureCount - 1].values[5] = 1;
  return {width: 3, height: 2, seedSpacing: 2, bands};
}

export function spatialCentroidScene(): SuperpixelScene {
  return {
    width: 8,
    height: 1,
    seedSpacing: 4,
    bands: [
      {
        values: new Float32Array(8),
        validity: Uint32Array.of(1, 1, 0, 0, 1, 1, 1, 1)
      }
    ]
  };
}

export function islandsScene(): SuperpixelScene {
  return {
    width: 5,
    height: 4,
    // The only seed lands on the unusable pixel at column 3, row 3.
    seedSpacing: 6,
    bands: [
      {
        values: Float32Array.of(2, 2, 2, -99, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, -99, 2, 2, 2),
        validity: Uint32Array.of(1, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1),
        noDataValue: -99
      },
      {
        values: Float32Array.of(
          3,
          3,
          3,
          3,
          3,
          3,
          NaN,
          3,
          3,
          3,
          Infinity,
          3,
          3,
          -(2 ** 51),
          3,
          3,
          3,
          3,
          NaN,
          3
        ),
        validity: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
      }
    ]
  };
}

export const ISLAND_LABELS = [
  0,
  0,
  MISSING,
  MISSING,
  4,
  0,
  MISSING,
  MISSING,
  4,
  4,
  MISSING,
  11,
  11,
  MISSING,
  4,
  MISSING,
  MISSING,
  11,
  MISSING,
  4
];

export const ISLAND_VALIDITY = [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1];
