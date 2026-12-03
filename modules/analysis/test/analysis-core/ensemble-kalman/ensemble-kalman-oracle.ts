// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Observation = {
  cell: number;
  value: number;
  variance: number;
  keep?: boolean;
  perturbations?: readonly number[];
};

export type EnsembleOracleInput = {
  width: number;
  /** One array of members per grid cell, in row-major cell order. */
  background: readonly (readonly number[])[];
  observations: readonly Observation[];
  method: 'letkf' | 'stochastic';
  inflation?: number;
  localizationRadius?: number;
};

function dot(first: readonly number[], second: readonly number[]): number {
  return first.reduce((sum, value, index) => sum + value * second[index], 0);
}

function identity(size: number): number[][] {
  return Array.from({length: size}, (_, row) =>
    Array.from({length: size}, (_, column) => Number(row === column))
  );
}

/** Gauss–Jordan in float64 on the small oracle matrices, independent of the GPU factors. */
function inverse(matrix: number[][]): number[][] {
  const size = matrix.length;
  const unit = identity(size);
  const augmented = matrix.map((row, index) => [...row, ...unit[index]]);
  for (let column = 0; column < size; column++) {
    let pivotRow = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivotRow][column])) {
        pivotRow = row;
      }
    }
    [augmented[column], augmented[pivotRow]] = [augmented[pivotRow], augmented[column]];
    const pivot = augmented[column][column];
    augmented[column] = augmented[column].map(value => value / pivot);
    for (let row = 0; row < size; row++) {
      if (row === column) continue;
      const multiplier = augmented[row][column];
      augmented[row] = augmented[row].map(
        (value, index) => value - multiplier * augmented[column][index]
      );
    }
  }
  return augmented.map(row => row.slice(size));
}

/** Denman–Beavers for the symmetric root of the oracle's well-conditioned SPD fixtures. */
function symmetricRoot(matrix: number[][]): number[][] {
  let root = matrix;
  let reciprocalRoot = identity(matrix.length);
  for (let iteration = 0; iteration < 12; iteration++) {
    const inverseRoot = inverse(root);
    const inverseReciprocalRoot = inverse(reciprocalRoot);
    root = root.map((row, rowIndex) =>
      row.map((value, column) => (value + inverseReciprocalRoot[rowIndex][column]) / 2)
    );
    reciprocalRoot = reciprocalRoot.map((row, rowIndex) =>
      row.map((value, column) => (value + inverseRoot[rowIndex][column]) / 2)
    );
  }
  return root;
}

/** Analysis in observation space using the textbook gain, plus an independent symmetric root. */
export function computeEnsembleKalmanOracle(input: EnsembleOracleInput): number[][] {
  const {background, method, width, inflation = 1, localizationRadius = 0} = input;
  const memberCount = background[0].length;
  const sampleDivisor = memberCount - 1;
  const means = background.map(
    values => values.reduce((sum, value) => sum + value, 0) / memberCount
  );
  const anomalies = background.map((values, cell) =>
    values.map(value => (value - means[cell]) * Math.sqrt(inflation))
  );
  const observations = input.observations.filter(
    observation =>
      observation.keep !== false &&
      Number.isInteger(observation.cell) &&
      observation.cell >= 0 &&
      observation.cell < background.length &&
      Number.isFinite(observation.value) &&
      Number.isFinite(observation.variance) &&
      observation.variance > 0 &&
      anomalies[observation.cell].every(Number.isFinite) &&
      (method === 'letkf' ||
        (observation.perturbations?.length === memberCount &&
          observation.perturbations.every(Number.isFinite)))
  );

  return anomalies.map((cellAnomalies, cell) => {
    if (!cellAnomalies.every(Number.isFinite)) return cellAnomalies.map(() => NaN);
    const prior = cellAnomalies.map(value => means[cell] + value);
    const selected = observations.filter(
      observation =>
        method === 'stochastic' ||
        Math.hypot(
          (cell % width) - (observation.cell % width),
          Math.floor(cell / width) - Math.floor(observation.cell / width)
        ) <= localizationRadius
    );
    if (!selected.length) return prior;
    const observedAnomalies = selected.map(observation => anomalies[observation.cell]);
    const innovationCovariance = observedAnomalies.map((row, rowIndex) =>
      observedAnomalies.map(
        (column, columnIndex) =>
          dot(row, column) / sampleDivisor +
          (rowIndex === columnIndex ? selected[rowIndex].variance : 0)
      )
    );
    const inverseInnovationCovariance = inverse(innovationCovariance);
    const crossCovariance = observedAnomalies.map(row => dot(cellAnomalies, row) / sampleDivisor);
    const gain = inverseInnovationCovariance.map(row => dot(row, crossCovariance));
    const innovation = selected.map(observation => observation.value - means[observation.cell]);
    if (method === 'stochastic') {
      return prior.map(
        (value, member) =>
          value +
          dot(
            gain,
            selected.map(
              (observation, observationIndex) =>
                innovation[observationIndex] +
                Math.sqrt(observation.variance) * observation.perturbations![member] -
                observedAnomalies[observationIndex][member]
            )
          )
      );
    }

    // C = I - Y^T (YY^T / (k - 1) + R)^-1 Y / (k - 1), by the matrix inversion lemma.
    const memberColumns = cellAnomalies.map((_, member) =>
      observedAnomalies.map(row => row[member])
    );
    const posteriorTransformCovariance = memberColumns.map((column, member) => {
      const solved = inverseInnovationCovariance.map(row => dot(row, column));
      return memberColumns.map(
        (other, otherMember) => Number(member === otherMember) - dot(solved, other) / sampleDivisor
      );
    });
    const transform = symmetricRoot(posteriorTransformCovariance);
    const analysisMean = means[cell] + dot(gain, innovation);
    return transform.map(row => analysisMean + dot(row, cellAnomalies));
  });
}
