// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type PoseGraphFixture = {
  initialPoses: Float32Array;
  edgeNodes: Uint32Array;
  relativePoses: Float32Array;
  information: Float32Array;
};

type Pose = {rotation: number[]; translation: number[]};

function identity(size: number): number[][] {
  return Array.from({length: size}, (_, row) =>
    Array.from({length: size}, (_, column) => Number(row === column))
  );
}

function multiply(matrix: number[][], vector: number[]): number[] {
  return matrix.map(row => dot(row, vector));
}

function dot(left: number[], right: number[]): number {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

/** Independent float64 elimination with partial pivoting, used for both Log and the dense solve. */
function solve(matrix: number[][], right: number[]): number[] {
  const size = right.length;
  const augmented = matrix.map((row, index) => [...row, right[index]]);
  for (let column = 0; column < size; column++) {
    let pivot = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) {
        pivot = row;
      }
    }
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    if (Math.abs(augmented[column][column]) < 1e-14) {
      throw new Error('pose graph oracle needs a nonsingular system');
    }
    for (let row = column + 1; row < size; row++) {
      const scale = augmented[row][column] / augmented[column][column];
      for (let word = column + 1; word <= size; word++) {
        augmented[row][word] -= scale * augmented[column][word];
      }
    }
  }
  const result: number[] = Array(size).fill(0);
  for (let row = size - 1; row >= 0; row--) {
    const remainder = dot(augmented[row].slice(row + 1, size), result.slice(row + 1));
    result[row] = (augmented[row][size] - remainder) / augmented[row][row];
  }
  return result;
}

function quaternionProduct(left: number[], right: number[]): number[] {
  const [leftX, leftY, leftZ, leftW] = left;
  const [rightX, rightY, rightZ, rightW] = right;
  return [
    leftW * rightX + leftX * rightW + leftY * rightZ - leftZ * rightY,
    leftW * rightY - leftX * rightZ + leftY * rightW + leftZ * rightX,
    leftW * rightZ + leftX * rightY - leftY * rightX + leftZ * rightW,
    leftW * rightW - leftX * rightX - leftY * rightY - leftZ * rightZ
  ];
}

function conjugate(rotation: number[]): number[] {
  return rotation.map((value, index) => (index === 3 ? value : -value));
}

function rotate(rotation: number[], position: number[]): number[] {
  return quaternionProduct(
    quaternionProduct(rotation, [...position, 0]),
    conjugate(rotation)
  ).slice(0, 3);
}

function compose(left: Pose, right: Pose): Pose {
  return {
    rotation: quaternionProduct(left.rotation, right.rotation),
    translation: rotate(left.rotation, right.translation).map(
      (value, index) => value + left.translation[index]
    )
  };
}

function inverse(pose: Pose): Pose {
  const rotation = conjugate(pose.rotation);
  return {rotation, translation: rotate(rotation, pose.translation).map(value => -value)};
}

function unpackPose(words: ArrayLike<number>, row: number): Pose {
  const first = row * 7;
  const quaternion = Array.from({length: 4}, (_, index) => words[first + index]);
  const norm = Math.hypot(...quaternion);
  return {
    rotation: quaternion.map(value => value / norm),
    translation: [words[first + 4], words[first + 5], words[first + 6]]
  };
}

function packPose(pose: Pose): number[] {
  return [...pose.rotation, ...pose.translation];
}

/** Integrates R(s) over 0 <= s <= 1 to map the linear part of an SE(3) tangent. */
function translationJacobian(rotation: number[]): number[][] {
  const [rotationX, rotationY, rotationZ] = rotation;
  const skew = [
    [0, -rotationZ, rotationY],
    [rotationZ, 0, -rotationX],
    [-rotationY, rotationX, 0]
  ];
  const squared = dot(rotation, rotation);
  const angle = Math.sqrt(squared);
  const first =
    angle < 1e-3 ? 0.5 - squared / 24 + squared ** 2 / 720 : (1 - Math.cos(angle)) / squared;
  const second =
    angle < 1e-3
      ? 1 / 6 - squared / 120 + squared ** 2 / 5040
      : (angle - Math.sin(angle)) / (angle * squared);
  return identity(3).map((row, rowIndex) =>
    row.map(
      (value, column) =>
        value +
        first * skew[rowIndex][column] +
        second *
          dot(
            skew[rowIndex],
            skew.map(skewRow => skewRow[column])
          )
    )
  );
}

function exponential(tangent: number[]): Pose {
  const rotation = tangent.slice(0, 3);
  const angle = Math.hypot(...rotation);
  const factor = angle === 0 ? 0.5 : Math.sin(angle / 2) / angle;
  return {
    rotation: [...rotation.map(value => value * factor), Math.cos(angle / 2)],
    translation: multiply(translationJacobian(rotation), tangent.slice(3))
  };
}

function logarithm(pose: Pose): number[] {
  const firstNonzero = pose.rotation.slice(0, 3).find(component => component !== 0) ?? 0;
  const sign = pose.rotation[3] < 0 || (pose.rotation[3] === 0 && firstNonzero < 0) ? -1 : 1;
  const sine = Math.hypot(...pose.rotation.slice(0, 3));
  const factor = sine === 0 ? 2 : (2 * Math.atan2(sine, sign * pose.rotation[3])) / sine;
  const rotation = pose.rotation.slice(0, 3).map(value => sign * factor * value);
  return [...rotation, ...solve(translationJacobian(rotation), pose.translation)];
}

function getInformation(fixture: PoseGraphFixture, edge: number): number[][] {
  let word = edge * 21;
  const matrix = identity(6);
  for (let row = 0; row < 6; row++) {
    for (let column = 0; column <= row; column++) {
      matrix[row][column] = matrix[column][row] = fixture.information[word++];
    }
  }
  return matrix;
}

function edgeResidual(fixture: PoseGraphFixture, poses: Pose[], edge: number): number[] {
  const [source, destination] = fixture.edgeNodes.subarray(2 * edge, 2 * edge + 2);
  const measurementInverse = inverse(unpackPose(fixture.relativePoses, edge));
  return logarithm(
    compose(measurementInverse, compose(inverse(poses[source]), poses[destination]))
  );
}

function robustLoss(squared: number, parameters: ArrayLike<number>): [number, number] {
  const [code, scale] = [parameters[0], parameters[1]];
  const radius = Math.sqrt(squared);
  if (code === 1 && radius > scale) {
    return [scale * (radius - scale / 2), scale / radius];
  }
  if (code === 2) {
    const ratio = squared / scale ** 2;
    return [(scale ** 2 * Math.log1p(ratio)) / 2, 1 / (1 + ratio)];
  }
  return [squared / 2, 1];
}

function evaluate(fixture: PoseGraphFixture, poses: Pose[], parameters: ArrayLike<number>): number {
  let objective = 0;
  for (let edge = 0; edge < fixture.edgeNodes.length / 2; edge++) {
    const residual = edgeResidual(fixture, poses, edge);
    objective += robustLoss(
      dot(residual, multiply(getInformation(fixture, edge), residual)),
      parameters
    )[0];
  }
  return objective;
}

export function evaluatePoseGraphObjective(
  fixture: PoseGraphFixture,
  poses: ArrayLike<number>,
  parameters: ArrayLike<number>
): number {
  return evaluate(
    fixture,
    Array.from({length: poses.length / 7}, (_, row) => unpackPose(poses, row)),
    parameters
  );
}

/** Central differences + dense pivoted solve. No shared Jacobian, sparse assembly or PCG. */
export function optimizePoseGraphOnCPU(
  fixture: PoseGraphFixture,
  parameters: ArrayLike<number>,
  maximumIterations: number
): {poses: Float64Array; objective: number} {
  const nodeCount = fixture.initialPoses.length / 7;
  let poses = Array.from({length: nodeCount}, (_, row) => unpackPose(fixture.initialPoses, row));
  const dimensions = 6 * (nodeCount - 1);
  let objective = evaluate(fixture, poses, parameters);
  let damping = parameters[2];
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const hessian = Array.from({length: dimensions}, () => Array<number>(dimensions).fill(0));
    const right = Array<number>(dimensions).fill(0);
    for (let edge = 0; edge < fixture.edgeNodes.length / 2; edge++) {
      const residual = edgeResidual(fixture, poses, edge);
      const information = getInformation(fixture, edge);
      const weightedResidual = multiply(information, residual);
      const [, weight] = robustLoss(dot(residual, weightedResidual), parameters);
      const columns = Array.from({length: dimensions}, (_, index) => {
        const row = 1 + Math.floor(index / 6);
        const direction = Array<number>(6).fill(0);
        const step = 2e-6;
        const plus = poses.slice();
        const minus = poses.slice();
        direction[index % 6] = step;
        plus[row] = compose(poses[row], exponential(direction));
        direction[index % 6] = -step;
        minus[row] = compose(poses[row], exponential(direction));
        const upper = edgeResidual(fixture, plus, edge);
        const lower = edgeResidual(fixture, minus, edge);
        return upper.map((value, component) => (value - lower[component]) / (2 * step));
      });
      const weightedColumns = columns.map(column => multiply(information, column));
      for (let row = 0; row < dimensions; row++) {
        right[row] -= weight * dot(columns[row], weightedResidual);
        for (let column = 0; column < dimensions; column++) {
          hessian[row][column] += weight * dot(columns[row], weightedColumns[column]);
        }
      }
    }
    if (Math.hypot(...right) <= parameters[3]) {
      break;
    }
    for (let row = 0; row < dimensions; row++) {
      hessian[row][row] *= 1 + damping;
    }
    const step = solve(hessian, right);
    const trial = poses.map((pose, row) =>
      row === 0 ? pose : compose(pose, exponential(step.slice((row - 1) * 6, row * 6)))
    );
    const candidate = evaluate(fixture, trial, parameters);
    if (candidate < objective) {
      poses = trial;
      objective = candidate;
      if (damping > 0) {
        damping = Math.max(1e-8, damping / 2);
      }
    } else if (damping === 0 || damping >= 1e6) {
      break;
    } else {
      damping = Math.min(1e6, damping * 4);
    }
  }
  const packed = Float64Array.from(poses.flatMap(packPose));
  packed.set(fixture.initialPoses.subarray(0, 7));
  return {poses: packed, objective};
}

export function getPoseGraphIncidences(nodeCount: number, edges: Uint32Array) {
  const rows = Array.from({length: nodeCount}, () => [] as number[]);
  edges.forEach((node, incidence) => rows[node].push(incidence));
  const rowOffsets = new Uint32Array(nodeCount + 1);
  for (let row = 0; row < nodeCount; row++) {
    rowOffsets[row + 1] = rowOffsets[row] + rows[row].length;
  }
  return {rowOffsets, incidences: Uint32Array.from(rows.flat())};
}

function packInformation(matrix: number[][]): number[] {
  return matrix.flatMap((row, index) => row.slice(0, index + 1));
}

export function createTranslationFixture(
  measurements: number[],
  initial: number
): PoseGraphFixture {
  return {
    edgeNodes: Uint32Array.from(measurements.flatMap(() => [0, 1])),
    initialPoses: Float32Array.of(-0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, initial, 0, 0),
    relativePoses: Float32Array.from(measurements.flatMap(value => [0, 0, 0, 1, value, 0, 0])),
    information: Float32Array.from(measurements.flatMap(() => packInformation(identity(6))))
  };
}

export function createSquareLoopFixture(): PoseGraphFixture {
  const truth = [
    {rotation: [0, 0, Math.sin(0.24), Math.cos(0.24)], translation: [4, -3, 0.75]},
    {rotation: [0, Math.sin(0.22), 0, Math.cos(0.22)], translation: [5, -3, 0.75]},
    {rotation: [Math.sin(-0.28), 0, 0, Math.cos(-0.28)], translation: [5, -2, 0.75]},
    {rotation: [0, 0, Math.sin(-0.21), Math.cos(-0.21)], translation: [4, -2, 0.75]}
  ];
  const initialSteps = [
    [0, 0, 0, 0, 0, 0],
    [0.23, -0.13, 0.08, 0.21, 0.03, -0.17],
    [-0.14, 0.21, 0.07, 0.22, -0.18, 0.2],
    [0.12, 0.16, -0.25, 0.08, 0.15, -0.21]
  ];
  const initial = truth.map((pose, row) => compose(pose, exponential(initialSteps[row])));
  const pairs = [
    [0, 1],
    [2, 1],
    [2, 3],
    [3, 0]
  ];
  const measured = pairs.map(([source, destination], edge) => {
    const relative = compose(inverse(truth[source]), truth[destination]);
    return edge === 3
      ? compose(relative, exponential([0.07, -0.04, 0.09, 0.16, -0.12, 0.06]))
      : relative;
  });
  const information = pairs.flatMap((_, edge) => {
    const matrix = identity(6);
    for (let word = 0; word < 6; word++) {
      matrix[word][word] = 1 + word / 3 + edge / 5;
    }
    matrix[0][4] = matrix[4][0] = 0.32;
    matrix[1][5] = matrix[5][1] = -0.41;
    matrix[2][3] = matrix[3][2] = 0.23;
    return packInformation(matrix);
  });
  return {
    initialPoses: Float32Array.from(initial.flatMap(packPose)),
    edgeNodes: Uint32Array.from(pairs.flat()),
    relativePoses: Float32Array.from(measured.flatMap(packPose)),
    information: Float32Array.from(information)
  };
}

/** Closed-form pose pairs with noncommuting absolute rotations and a coupled translation cost. */
export function createSeededPosePairs() {
  let seed = 0x568dd501;
  const coordinate = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (((seed >>> 16) % 25) - 12) / 8;
  };
  return Array.from({length: 24}, (_, index) => {
    const anchor = [coordinate(), coordinate(), coordinate()];
    const measurement = [coordinate(), coordinate(), coordinate()];
    const target = [
      anchor[0] - measurement[1],
      anchor[1] + measurement[0],
      anchor[2] + measurement[2]
    ];
    const error = [0.125 + Math.abs(coordinate()), coordinate(), coordinate()];
    const initial = target.map((value, axis) => value + error[axis]);
    const information = identity(6);
    information[3][3] = 1.5;
    information[4][4] = 4;
    information[5][5] = 2;
    information[3][4] = information[4][3] = 0.25;
    const rotationWord = Math.SQRT1_2;
    const initialPoses = Float32Array.of(
      0,
      0,
      rotationWord,
      rotationWord,
      ...anchor,
      rotationWord,
      0,
      0,
      rotationWord,
      ...initial
    );
    const fixture: PoseGraphFixture = {
      edgeNodes: Uint32Array.of(0, 1),
      initialPoses,
      relativePoses: Float32Array.of(0.5, -0.5, -0.5, 0.5, ...measurement),
      information: Float32Array.from(packInformation(information))
    };
    const initialMatrices = Float32Array.of(
      0,
      1,
      0,
      -anchor[1],
      -1,
      0,
      0,
      anchor[0],
      0,
      0,
      1,
      -anchor[2],
      1,
      0,
      0,
      -initial[0],
      0,
      0,
      1,
      -initial[2],
      0,
      -1,
      0,
      initial[1]
    );
    const destinationToSource = Float32Array.of(
      0,
      0,
      -1,
      measurement[0],
      -1,
      0,
      0,
      measurement[1],
      0,
      1,
      0,
      measurement[2]
    );
    const sourceToDestination = Float32Array.of(
      0,
      -1,
      0,
      measurement[1],
      0,
      0,
      1,
      -measurement[2],
      -1,
      0,
      0,
      measurement[0]
    );
    const wantedMatrices = initialMatrices.slice();
    wantedMatrices[15] = -target[0];
    wantedMatrices[19] = -target[2];
    wantedMatrices[23] = target[1];
    // World-to-destination is Rx(-90), so the translation residual is (ex, ez, -ey).
    const [errorX, errorY, errorZ] = error;
    const squared = 1.5 * errorX ** 2 + 4 * errorZ ** 2 + 2 * errorY ** 2 + 0.5 * errorX * errorZ;
    const loss = (['quadratic', 'huber', 'cauchy'] as const)[index % 3];
    const lossScale = 0.5 + (index % 4) / 4;
    const radius = Math.sqrt(squared);
    const objective =
      loss === 'cauchy'
        ? 0.5 * lossScale ** 2 * Math.log(1 + squared / lossScale ** 2)
        : loss === 'huber' && radius > lossScale
          ? lossScale * radius - 0.5 * lossScale ** 2
          : 0.5 * squared;
    return {
      fixture,
      initialMatrices,
      wantedMatrices,
      destinationToSource,
      sourceToDestination,
      target,
      objective,
      loss,
      lossScale,
      lossCode: index % 3
    };
  });
}
