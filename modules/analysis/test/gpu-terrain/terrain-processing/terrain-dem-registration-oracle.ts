// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUTerrainDEMRegistrationModel} from '../../../src/gpu-terrain/terrain-processing/dem-registration/dem-registration-parameters';

export type DEMRegistrationFixture = {
  grid: GPURasterMetadata;
  reference: Float32Array;
  moving: Float32Array;
  stableMask: Uint32Array;
  validity: Uint32Array;
  differenceVariance: Float32Array;
};

type Pair = [number, number];

function median(values: readonly number[]): number {
  const sorted = [...values].sort((first, second) => first - second);
  return (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
}

function dot(first: readonly number[], second: readonly number[]): number {
  return first.reduce((sum, value, index) => sum + value * second[index], 0);
}

/** Float64 modified Gram–Schmidt, independent of the GPU's normal equations and Cholesky. */
function regress(rows: number[][], response: number[]): number[] | undefined {
  if (rows.length < 3) return undefined;
  const orthogonal: number[][] = [];
  const triangular: number[][] = [[], [], []];
  for (let column = 0; column < 3; column++) {
    let vector = rows.map(row => row[column]);
    for (let previous = 0; previous < column; previous++) {
      const projection = dot(vector, orthogonal[previous]);
      triangular[previous][column] = projection;
      vector = vector.map((value, row) => value - projection * orthogonal[previous][row]);
    }
    const norm = Math.sqrt(dot(vector, vector));
    if (!(norm > 1e-8)) return undefined;
    triangular[column][column] = norm;
    orthogonal.push(vector.map(value => value / norm));
  }
  const coefficients = [0, 0, 0];
  for (let column = 2; column >= 0; column--) {
    let residual = dot(orthogonal[column], response);
    for (let later = column + 1; later < 3; later++) {
      residual -= triangular[column][later] * coefficients[later];
    }
    coefficients[column] = residual / triangular[column][column];
  }
  return coefficients;
}

export function makeTranslatedDEM(width = 7, height = 7): DEMRegistrationFixture {
  const centerColumn = (width - 1) / 2;
  const centerRow = (height - 1) / 2;
  const cellCount = width * height;
  // The moving surface is a translated bilinear saddle with an additional vertical offset.
  const reference = Float32Array.from(
    {length: cellCount},
    (_, cell) => ((cell % width) - centerColumn) * (Math.floor(cell / width) - centerRow)
  );
  const moving = Float32Array.from(
    {length: cellCount},
    (_, cell) =>
      ((cell % width) - centerColumn - 0.5) * (Math.floor(cell / width) - centerRow + 0.5) + 5
  );
  const stableMask = Uint32Array.from({length: cellCount}, (_, cell) =>
    Number(
      Math.abs((cell % width) - centerColumn) <= 1 &&
        Math.abs(Math.floor(cell / width) - centerRow) <= 1
    )
  );
  const validity = new Uint32Array(cellCount).fill(1);
  validity[0] = 0;
  const differenceVariance = new Float32Array(cellCount).fill(4);
  differenceVariance[2 * width + 1] = -1;
  return {
    grid: {width, height, affine: [2, 1, 1024, -1, -3, -2048], pixelInterpretation: 'area'},
    reference,
    moving,
    stableMask,
    validity,
    differenceVariance
  };
}

export function makeTiltedDEM(): DEMRegistrationFixture {
  const fixture = makeTranslatedDEM(5, 5);
  const {reference, moving, stableMask, validity, differenceVariance} = fixture;
  moving.set(
    reference.map((elevation, cell) => {
      const column = (cell % 5) - 2;
      const row = Math.floor(cell / 5) - 2;
      const worldX = 2 * column + row;
      const worldY = -column - 3 * row;
      return elevation + 7 + worldX - 0.5 * worldY;
    })
  );
  stableMask.fill(0);
  for (const cell of [7, 11, 12, 13, 17]) {
    stableMask[cell] = 1;
    moving[cell] += cell === 12 ? -4 : 1;
  }
  moving[24] += 9;
  validity[0] = 0;
  differenceVariance.fill(4);
  differenceVariance[6] = -1;
  return fixture;
}

/** An axis-aligned local grid with zero reference and unit destination variance. */
export function makeFlatDEM(width: number, height: number): DEMRegistrationFixture {
  const cellCount = width * height;
  return {
    grid: {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    reference: new Float32Array(cellCount),
    moving: new Float32Array(cellCount),
    stableMask: new Uint32Array(cellCount),
    validity: new Uint32Array(cellCount).fill(1),
    differenceVariance: new Float32Array(cellCount).fill(1)
  };
}

/** A full-rank 2 × 2 stable patch can support the plane anywhere on the wide raster. */
export function makeWideTiltedDEM(firstStableColumn: number): DEMRegistrationFixture {
  const fixture = makeFlatDEM(4096, 4);
  const {width} = fixture.grid;
  for (let cell = 0; cell < fixture.moving.length; cell++) {
    fixture.moving[cell] = (cell % width) + Math.floor(cell / width);
  }
  for (const row of [1, 2]) {
    const first = row * width + firstStableColumn;
    fixture.stableMask.fill(1, first, first + 2);
  }
  return fixture;
}

/** Three fit rows precede index 256. The only nonzero fitting residual lies in the tail. */
export function makeAsymmetricGradientDEM(): DEMRegistrationFixture {
  const fixture = makeFlatDEM(18, 16);
  const {width} = fixture.grid;
  for (const [column, row, gradientColumn, gradientRow] of [
    [3, 3, 2, 0],
    [7, 5, -2, 0],
    [12, 8, 0, 2],
    [9, 14, 0, -4]
  ]) {
    const cell = row * width + column;
    fixture.stableMask[cell] = 1;
    fixture.reference[cell - 1] = -gradientColumn;
    fixture.reference[cell + 1] = gradientColumn;
    fixture.reference[cell - width] = -gradientRow;
    fixture.reference[cell + width] = gradientRow;
  }
  fixture.moving.set(fixture.reference);
  fixture.moving[14 * width + 9] = 4;
  return fixture;
}

/** Two of the five stable stencils touch masked moving taps at some candidate offsets. */
export function makeCommonSupportDEM(): DEMRegistrationFixture {
  const fixture = makeFlatDEM(22, 5);
  const {width} = fixture.grid;
  const patches = [
    {column: 2, constant: 0, columnSlope: 0, rowSlope: 0},
    {column: 6, constant: 11, columnSlope: 10, rowSlope: 32},
    {column: 10, constant: 100, columnSlope: 0, rowSlope: 0},
    {column: 14, constant: 0, columnSlope: 60, rowSlope: 5},
    {column: 18, constant: 0, columnSlope: 120, rowSlope: 9}
  ];
  for (const {column, constant, columnSlope, rowSlope} of patches) {
    const center = 2 * width + column;
    fixture.stableMask[center] = 1;
    for (const rowOffset of [-1, 0, 1]) {
      for (const columnOffset of [-1, 0, 1]) {
        fixture.moving[center + rowOffset * width + columnOffset] =
          constant + columnOffset * columnSlope + rowOffset * rowSlope;
      }
    }
  }
  fixture.validity[3 * width + 13] = 0;
  fixture.validity[3 * width + 17] = 0;
  return fixture;
}

export function referenceDEMRegistration(
  fixture: DEMRegistrationFixture,
  model: GPUTerrainDEMRegistrationModel,
  maximumIterations = 10,
  setting = model === 'horizontal' ? 0.5 : 0.001,
  useCommonSupport = true
) {
  const {grid, reference, moving, stableMask, validity, differenceVariance} = fixture;
  const {width, height} = grid;
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const cells = Array.from({length: reference.length}, (_, cell) => cell);
  const read = (values: Float32Array, column: number, row: number) => {
    if (column < 0 || column >= width || row < 0 || row >= height) return NaN;
    const cell = row * width + column;
    return validity[cell] ? values[cell] : NaN;
  };
  const getDifference = (cell: number, [columnShift, rowShift]: Pair): number => {
    const column = cell % width;
    const row = Math.floor(cell / width);
    const sampleColumn = column + columnShift;
    const sampleRow = row + rowShift;
    // Separable convex sums over unique taps, with integer coordinates requiring only one tap.
    const lowerColumn = Math.floor(sampleColumn);
    const lowerRow = Math.floor(sampleRow);
    let elevation = 0;
    for (let tapRow = lowerRow; tapRow <= Math.ceil(sampleRow); tapRow++) {
      for (let tapColumn = lowerColumn; tapColumn <= Math.ceil(sampleColumn); tapColumn++) {
        const weight =
          (1 - Math.abs(sampleColumn - tapColumn)) * (1 - Math.abs(sampleRow - tapRow));
        elevation += weight * read(moving, tapColumn, tapRow);
      }
    }
    return elevation - read(reference, column, row);
  };
  const world = (cell: number): Pair => {
    const column = (cell % width) - (width - 1) / 2;
    const row = Math.floor(cell / width) - (height - 1) / 2;
    return [columnX * column + rowX * row, columnY * column + rowY * row];
  };
  const stable = cells.filter(cell => validity[cell] !== 0 && stableMask[cell] !== 0);
  let shift: Pair = [0, 0];
  let plane = [0, 0, 0];
  let iterationMedian = NaN;
  let iterationCount = 0;
  let converged = false;
  let usable = true;
  if (model === 'horizontal') {
    const candidates: Pair[] = [];
    for (const column of [-2, -1, 0, 1, 2]) {
      for (const row of [-2, -1, 0, 1, 2]) candidates.push([column * setting, row * setting]);
    }
    const support = useCommonSupport
      ? stable.filter(cell =>
          candidates.every(candidate => Number.isFinite(getDifference(cell, candidate)))
        )
      : stable;
    const scores = candidates
      .map(candidate => {
        const residuals = support
          .map(cell => getDifference(cell, candidate))
          .filter(Number.isFinite);
        if (residuals.length < 3) return {candidate, score: Infinity};
        const center = median(residuals);
        return {candidate, score: median(residuals.map(value => Math.abs(value - center)))};
      })
      .sort((first, second) => first.score - second.score);
    usable = Number.isFinite(scores[0].score) && scores[0].score < scores[1].score;
    shift = scores[0].candidate;
    converged = usable;
  } else if (model === 'nuth-kaab') {
    const gradient = stable
      .map(cell => {
        const column = cell % width;
        const row = Math.floor(cell / width);
        const left = Math.max(0, column - 1);
        const right = Math.min(width - 1, column + 1);
        const above = Math.max(0, row - 1);
        const below = Math.min(height - 1, row + 1);
        const across = (read(reference, right, row) - read(reference, left, row)) / (right - left);
        const down =
          (read(reference, column, below) - read(reference, column, above)) / (below - above);
        const magnitude = Math.hypot(across, down);
        return {cell, magnitude, direction: [across / magnitude, down / magnitude]};
      })
      .filter(({magnitude}) => magnitude > 1e-8);
    for (; iterationCount < maximumIterations && usable && !converged; iterationCount++) {
      const rows = gradient
        .map(row => ({...row, residual: getDifference(row.cell, shift)}))
        .filter(({residual}) => Number.isFinite(residual));
      const center = median(rows.map(({residual}) => residual));
      const coefficients = regress(
        rows.map(({direction}) => [1, ...direction]),
        rows.map(({magnitude, residual}) => (residual - center) / magnitude)
      );
      if (!coefficients) {
        usable = false;
        continue;
      }
      const [, columnError, rowError] = coefficients;
      shift = [shift[0] - columnError, shift[1] - rowError];
      iterationMedian = center;
      usable = Math.abs(shift[0]) < width && Math.abs(shift[1]) < height;
      converged = usable && iterationCount + 1 >= 3 && Math.hypot(columnError, rowError) < setting;
    }
  } else {
    const observations = stable
      .map(cell => ({cell, residual: getDifference(cell, [0, 0])}))
      .filter(({residual}) => Number.isFinite(residual));
    const coefficients = regress(
      observations.map(({cell}) => [1, ...world(cell)]),
      observations.map(({residual}) => residual)
    );
    if (coefficients) plane = coefficients;
    usable = converged = coefficients !== undefined;
  }

  const residuals = cells.map(cell =>
    usable ? getDifference(cell, shift) - dot([1, ...world(cell)], plane) : NaN
  );
  const stableResiduals = stable.map(cell => residuals[cell]).filter(Number.isFinite);
  const bias = median(stableResiduals);
  const appliedBias = model === 'nuth-kaab' && maximumIterations > 0 ? iterationMedian : bias;
  const deviation = 1.4826022 * median(stableResiduals.map(value => Math.abs(value - bias)));
  const biasError =
    model === 'tilt'
      ? NaN
      : stableResiduals.length >= 2
        ? (1.2533141 * deviation) / Math.sqrt(stableResiduals.length)
        : NaN;
  const commonError = model === 'tilt' ? 0 : biasError;
  const outputValidity = cells.map(cell =>
    Number(
      Number.isFinite(residuals[cell]) &&
        Number.isFinite(commonError) &&
        Number.isFinite(differenceVariance[cell]) &&
        differenceVariance[cell] >= 0
    )
  );
  const differences = cells.flatMap(cell =>
    outputValidity[cell]
      ? [
          residuals[cell] - (model === 'tilt' ? 0 : appliedBias),
          Math.hypot(Math.sqrt(differenceVariance[cell]), commonError)
        ]
      : [NaN, NaN]
  );
  const validCells = cells.filter(cell => outputValidity[cell] !== 0);
  const area = Math.abs(columnX * rowY - rowX * columnY);
  const validCount = validCells.length;
  usable = usable && validCount > 0;
  return {
    transform: usable
      ? [
          -(shift[0] * columnX + shift[1] * rowX),
          -(shift[0] * columnY + shift[1] * rowY),
          model === 'tilt' ? -plane[0] : -appliedBias,
          -plane[1],
          -plane[2]
        ]
      : new Array<number>(5).fill(NaN),
    fit: [bias, deviation, stableResiduals.length, biasError],
    differences,
    validity: outputValidity,
    volume: [
      usable ? area * validCells.reduce((total, cell) => total + differences[2 * cell], 0) : NaN,
      usable
        ? area *
          Math.sqrt(
            validCells.reduce((total, cell) => total + differenceVariance[cell], 0) +
              (validCount * commonError) ** 2
          )
        : NaN,
      area * validCount
    ],
    status: {
      validity: Number(usable),
      converged: Number(usable && converged),
      iterationCount,
      iterationLimitReached: Number(usable && !converged && model === 'nuth-kaab'),
      complete: Number(usable && converged),
      approximation: Number(usable && model === 'horizontal')
    }
  };
}
