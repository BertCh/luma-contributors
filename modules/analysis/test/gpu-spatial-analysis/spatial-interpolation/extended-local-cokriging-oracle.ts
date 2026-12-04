// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number];
export type CokrigingSupport = {position: Point; weight: number};
export type CokrigingObservation = {
  position: Point;
  value: number;
  error: number;
  variable: number;
};
type CokrigingStructure = {
  model?: 'spherical' | 'exponential';
  range: number;
  sill: number;
  nugget: number;
  matrix: readonly number[];
};
export type CokrigingOracleInput = {
  variableCount: number;
  targetVariable: number;
  observations: readonly CokrigingObservation[];
  supports: readonly CokrigingSupport[];
  structures: readonly CokrigingStructure[];
  means?: readonly number[];
  ordinary?: boolean;
};

/** Dense float64 Gauss–Jordan solve. Status records mathematical failure, without a GPU pivot-ratio cutoff. */
export function solveCokrigingOnCPU(input: CokrigingOracleInput) {
  const {observations, supports, targetVariable, variableCount, structures} = input;
  const variables = input.ordinary
    ? [...new Set([targetVariable, ...observations.map(row => row.variable)])]
    : [];
  const size = observations.length + variables.length;
  if (!observations.length || observations.length < variables.length) {
    return {status: 1, prediction: NaN, variance: NaN, weights: []};
  }
  const covariance = (left: Point, right: Point, leftVariable: number, rightVariable: number) =>
    structures.reduce((sum, structure) => {
      const distance = Math.hypot(left[0] - right[0], left[1] - right[1]);
      const scaled = distance / structure.range;
      const correlation =
        structure.model === 'exponential'
          ? Math.exp(-3 * scaled)
          : scaled >= 1
            ? 0
            : 1 - 1.5 * scaled + 0.5 * scaled ** 3;
      return (
        sum +
        structure.matrix[leftVariable * variableCount + rightVariable] *
          (correlation * structure.sill + (distance === 0 ? structure.nugget : 0))
      );
    }, 0);
  const weightSum = supports.reduce((sum, support) => sum + support.weight, 0);
  const cross = observations.map(
    observation =>
      supports.reduce(
        (sum, support) =>
          sum +
          support.weight *
            covariance(
              observation.position,
              support.position,
              observation.variable,
              targetVariable
            ),
        0
      ) / weightSum
  );
  const constraint = variables.map(variable => Number(variable === targetVariable));
  const rightSide = [...cross, ...constraint];
  const system = [
    ...observations.map((left, row) => [
      ...observations.map(
        (right, column) =>
          covariance(left.position, right.position, left.variable, right.variable) +
          (row === column ? left.error : 0)
      ),
      ...variables.map(variable => Number(variable === left.variable)),
      rightSide[row]
    ]),
    ...variables.map((variable, column) => [
      ...observations.map(observation => Number(variable === observation.variable)),
      ...variables.map(() => 0),
      constraint[column]
    ])
  ];
  for (let column = 0; column < size; column++) {
    let pivot = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(system[row][column]) > Math.abs(system[pivot][column])) pivot = row;
    }
    const diagonal = system[pivot][column];
    if (!Number.isFinite(diagonal) || Math.abs(diagonal) < 1e-12) {
      return {status: 2, prediction: NaN, variance: NaN, weights: []};
    }
    [system[pivot], system[column]] = [system[column], system[pivot]];
    system[column] = system[column].map(value => value / diagonal);
    for (let row = 0; row < size; row++) {
      if (row === column) continue;
      const multiplier = system[row][column];
      system[row] = system[row].map((value, entry) => value - multiplier * system[column][entry]);
    }
  }
  const solution = system.map(row => row[size]);
  const weights = solution.slice(0, observations.length);
  const mean = (variable: number) => (input.ordinary ? 0 : (input.means?.[variable] ?? 0));
  const prediction = weights.reduce(
    (sum, weight, row) =>
      sum + weight * (observations[row].value - mean(observations[row].variable)),
    mean(targetVariable)
  );
  const prior =
    supports.reduce(
      (sum, left) =>
        sum +
        supports.reduce(
          (subtotal, right) =>
            subtotal +
            left.weight *
              right.weight *
              covariance(left.position, right.position, targetVariable, targetVariable),
          0
        ),
      0
    ) /
    weightSum ** 2;
  const variance = solution.reduce(
    (remaining, value, index) => remaining - value * rightSide[index],
    prior
  );
  return {status: 0, prediction, variance: Math.max(0, variance), weights};
}

/** Eight distinct spherical ranges and signed first/last-variable coupling, with dyadic inputs. */
export function getCokrigingFixture(variableCount = 8, structureCount = 8) {
  const targetVariable = variableCount - 1;
  const observations: CokrigingObservation[] = Array.from(
    {length: 2 * variableCount},
    (_, row) => ({
      position: [row / 8, (row % 3) / 4],
      value: row % 2 === 0 ? row / 2 - 1 : 5 - row / 4,
      error: 0.25 + (row % 4) / 8,
      variable: Math.floor(row / 2)
    })
  );
  const supports: CokrigingSupport[] = [
    {position: [0.125, 0.125], weight: 1},
    {position: [0.625, 0.25], weight: 3}
  ];
  const means = Array.from({length: variableCount}, (_, variable) => variable / 2);
  const structures = Array.from({length: structureCount}, (_, structure) => {
    const coupling = -(structure + 1) / 8;
    const covariance = {
      model: 'spherical' as const,
      range: 2 + structure / 2,
      sill: (structure + 1) / 8,
      nugget: (structure % 2) / 8
    };
    const matrix = Array.from({length: variableCount ** 2}, (_, index) => {
      const left = Math.floor(index / variableCount);
      const right = index % variableCount;
      if (left === right) return left === targetVariable ? 1 + coupling ** 2 : 1;
      return (left === 0 && right === targetVariable) || (right === 0 && left === targetVariable)
        ? coupling
        : 0;
    });
    const loadings = Array.from({length: variableCount ** 2}, (_, index) =>
      index === targetVariable * variableCount
        ? coupling
        : Number(index % (variableCount + 1) === 0)
    );
    return {...covariance, covariance, matrix, loadings};
  });
  return {variableCount, targetVariable, observations, supports, structures, means};
}

/** Hand-packed default-layout point predictor, with the target's unit variance in slot four. */
export function getLegacyCokrigingFixture() {
  const variableCount = 4;
  const targetVariable = 3;
  const observations: CokrigingObservation[] = [
    {position: [0, 0], value: 6, error: 1, variable: targetVariable}
  ];
  const supports: CokrigingSupport[] = [{position: [0, 0], weight: 1}];
  const matrices = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 1]
  ];
  const structures = matrices.map((matrix, structure) => {
    const covariance = {
      model: 'spherical' as const,
      range: structure + 1,
      sill: 0,
      nugget: structure === 0 ? 2 : 1
    };
    const loadings = Array.from({length: 16}, (_, index) =>
      structure === 3 ? Number(index === 0) - Number(index === 12) : Number(index === 5 * structure)
    );
    return {...covariance, covariance, loadings, matrix};
  });
  const legacyParameters = Float32Array.of(
    2,
    0,
    0,
    0,
    0,
    2,
    0,
    1,
    0,
    1,
    0,
    2,
    0,
    1,
    0,
    3,
    0,
    1,
    0,
    4,
    ...matrices.flat()
  );
  return {
    variableCount,
    targetVariable,
    observations,
    supports,
    structures,
    legacyParameters,
    means: [0, 0, 0, 2],
    // C = 1 and K = 2. The unrelated first structure sets scale 2, making the solve diagonal 1.
    // w = 1/2, prediction = 2 + w * (6 - 2), variance = 1 - w.
    legacyValues: Float32Array.of(4, 0.5, 1, 1),
    legacyWeights: Float32Array.of(0.5)
  };
}

export function getIllConditionedCokrigingFixture() {
  const fixture = getLegacyCokrigingFixture();
  const first = {...fixture.observations[0], error: Math.fround(1e-5)};
  return {...fixture, observations: [first, {...first, value: 2}]};
}

/** Correlated smooth component in slot eight and seven equal nugget shapes. */
export function getCokrigingFitFixture(
  variableCount = 8,
  smoothModel: 'spherical' | 'exponential' = 'spherical'
) {
  const fixture = getCokrigingFixture(variableCount);
  const {targetVariable} = fixture;
  const nugget = fixture.structures.map((_, structure) => ({
    model: 'spherical' as const,
    sill: 0,
    nugget: 1,
    range: 1,
    matrix: Array.from({length: variableCount ** 2}, (_, index) =>
      structure === 0 && index % (variableCount + 1) === 0 ? 0.5 : 0
    )
  }));
  const smooth = {
    model: smoothModel,
    sill: 1,
    nugget: 0,
    range: 2,
    matrix: Array.from({length: variableCount ** 2}, (_, index) => {
      if (index % (variableCount + 1) === 0) return 1;
      return index === targetVariable || index === targetVariable * variableCount
        ? smoothModel === 'spherical'
          ? -0.375
          : 0.5
        : 0;
    })
  };
  const structures = [...nugget.slice(0, -1), smooth];
  const distances = Float32Array.of(0.125, 2);
  const pairCounts = Uint32Array.of(4, 1);
  // At h = 0.125, h/range = 1/16 and the spherical semivariogram is 767/8192.
  const shapes =
    smoothModel === 'spherical'
      ? [767 / 8192, 1]
      : Array.from(distances, distance => -Math.expm1((-3 * distance) / smooth.range));
  const semivariances = Float32Array.from(
    shapes.flatMap(shape =>
      Array.from({length: variableCount}, (_, row) =>
        Array.from({length: variableCount - row}, (_, offset) => {
          const column = row + offset;
          return (row === column ? 0.5 : 0) + shape * smooth.matrix[row * variableCount + column];
        })
      ).flat()
    )
  );
  return {...fixture, structures, distances, pairCounts, semivariances};
}

/** GPU ordering for the two fixed supports, used only to compare published weights. */
export function orderCokrigingObservations(
  observations: readonly CokrigingObservation[],
  supports: readonly CokrigingSupport[]
): CokrigingObservation[] {
  const weightSum = supports.reduce((sum, support) => sum + support.weight, 0);
  const center = [0, 1].map(
    axis =>
      supports.reduce((sum, support) => sum + support.position[axis] * support.weight, 0) /
      weightSum
  );
  const distance = (row: CokrigingObservation) =>
    Math.hypot(row.position[0] - center[0], row.position[1] - center[1]);
  return [...observations].sort((left, right) => distance(left) - distance(right));
}
