// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type DiffusionOracleOptions = {
  width: number;
  height: number;
  cellSize?: number;
  timeStep: number;
  diffusivity: number | readonly number[];
  source?: readonly number[];
  validity?: readonly number[];
  dirichletValue?: number;
};

type DiffusionFace = {first: number; second: number; weight: number};

/** Small-grid oracle. Enumerates undirected faces once, independently of the shader gather. */
function getDomain(state: readonly number[], options: DiffusionOracleOptions) {
  const {width, height, timeStep, cellSize = 1, dirichletValue} = options;
  const diffusivity = options.diffusivity;
  const active = state.map(
    (value, index) => !Number.isNaN(value) && options.validity?.[index] !== 0
  );
  const pinned = state.map(
    (_, index) =>
      active[index] &&
      dirichletValue !== undefined &&
      (index % width === 0 ||
        index % width === width - 1 ||
        index < width ||
        index >= (height - 1) * width)
  );
  const getCoefficient = (index: number) =>
    typeof diffusivity === 'number' ? diffusivity : diffusivity[index];
  const faces: DiffusionFace[] = [];
  const connect = (first: number, second: number) => {
    if (!active[first] || !active[second]) return;
    const left = getCoefficient(first);
    const right = getCoefficient(second);
    if (left > 0 && right > 0) {
      const harmonic = 2 / (1 / left + 1 / right);
      faces.push({first, second, weight: (timeStep * harmonic) / cellSize ** 2});
    }
  };
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const first = row * width + column;
      if (column + 1 < width) connect(first, first + 1);
      if (row + 1 < height) connect(first, first + width);
    }
  }
  return {active, pinned, faces};
}

/** Float64 conservative face scattering, rounded at the end of each explicit time step. */
export function stepExplicit(
  state: readonly number[],
  options: DiffusionOracleOptions,
  stepCount = 1
): number[] {
  const {active, pinned, faces} = getDomain(state, options);
  let current = [...state];
  for (let iteration = 0; iteration < stepCount; iteration++) {
    const previous = current.map((value, index) =>
      pinned[index] ? (options.dirichletValue ?? 0) : value
    );
    current = [...previous];
    for (const {first, second, weight} of faces) {
      const transfer = weight * (previous[second] - previous[first]);
      if (!pinned[first]) current[first] += transfer;
      if (!pinned[second]) current[second] -= transfer;
    }
    current = current.map((value, index) =>
      Math.fround(
        active[index] && !pinned[index]
          ? value + options.timeStep * (options.source?.[index] ?? 0)
          : value
      )
    );
  }
  return current;
}

/** Dense backward-Euler oracle via pivoted elimination, independent of Jacobi convergence. */
export function stepBackwardEuler(
  state: readonly number[],
  options: DiffusionOracleOptions
): number[] {
  const {active, pinned, faces} = getDomain(state, options);
  const size = state.length;
  const matrix = state.map((value, index) => {
    const row = new Float64Array(size + 1);
    row[index] = 1;
    row[size] = !active[index]
      ? 0
      : pinned[index]
        ? (options.dirichletValue ?? 0)
        : value + options.timeStep * (options.source?.[index] ?? 0);
    return row;
  });
  for (const {first, second, weight} of faces) {
    if (!pinned[first]) {
      matrix[first][first] += weight;
      matrix[first][second] -= weight;
    }
    if (!pinned[second]) {
      matrix[second][second] += weight;
      matrix[second][first] -= weight;
    }
  }
  for (let column = 0; column < size; column++) {
    let pivot = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(matrix[row][column]) > Math.abs(matrix[pivot][column])) pivot = row;
    }
    [matrix[column], matrix[pivot]] = [matrix[pivot], matrix[column]];
    const diagonal = matrix[column][column];
    for (let entry = column; entry <= size; entry++) matrix[column][entry] /= diagonal;
    for (let row = 0; row < size; row++) {
      if (row === column) continue;
      const multiplier = matrix[row][column];
      for (let entry = column; entry <= size; entry++) {
        matrix[row][entry] -= multiplier * matrix[column][entry];
      }
    }
  }
  return matrix.map((row, index) => (active[index] ? row[size] : state[index]));
}

export function getRasterMass(
  state: readonly number[],
  cellArea = 1,
  validity?: readonly number[]
) {
  return (
    cellArea *
    state.reduce(
      (sum, value, index) => sum + (Number.isNaN(value) || validity?.[index] === 0 ? 0 : value),
      0
    )
  );
}

/** Cell-centered Neumann eigenmode. Backward Euler scales its amplitude once per time step. */
export function getNeumannCosineRaster(options: {
  width: number;
  height: number;
  columnMode: number;
  rowMode: number;
  mean: number;
  amplitude: number;
  timeStep: number;
  cellSize: number;
  diffusivity: number;
  stepCount: number;
}): number[] {
  const {
    width,
    height,
    columnMode,
    rowMode,
    mean,
    amplitude,
    timeStep,
    cellSize,
    diffusivity,
    stepCount
  } = options;
  const columnAngle = (Math.PI * columnMode) / width;
  const rowAngle = (Math.PI * rowMode) / height;
  const eigenvalue =
    (4 * (Math.sin(columnAngle / 2) ** 2 + Math.sin(rowAngle / 2) ** 2)) /
    cellSize ** 2;
  const attenuatedAmplitude = amplitude / (1 + timeStep * diffusivity * eigenvalue) ** stepCount;
  return Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    const columnValue = Math.cos(columnAngle * (column + 0.5));
    const rowValue = Math.cos(rowAngle * (row + 0.5));
    return mean + attenuatedAmplitude * columnValue * rowValue;
  });
}

/** Variance per axis of the infinite-domain Gaussian solution at elapsed time. */
export function getAnalyticDiffusionVariance(
  initialVariance: number,
  diffusivity: number,
  elapsedTime: number
): number {
  return initialVariance + 2 * diffusivity * elapsedTime;
}

/** Truncated Gaussian with unit discrete mass on a square grid, centered on one pixel. */
export function getGaussianRaster(width: number, variance: number): number[] {
  const center = (width - 1) / 2;
  const samples = Array.from({length: width ** 2}, (_, index) => {
    const horizontal = (index % width) - center;
    const vertical = Math.floor(index / width) - center;
    return Math.exp(-(horizontal ** 2 + vertical ** 2) / (2 * variance));
  });
  const mass = getRasterMass(samples);
  return samples.map(sample => Math.fround(sample / mass));
}

export function getRasterHorizontalVariance(values: readonly number[], width: number): number {
  const center = (width - 1) / 2;
  return (
    values.reduce((moment, value, index) => moment + ((index % width) - center) ** 2 * value, 0) /
    getRasterMass(values)
  );
}
