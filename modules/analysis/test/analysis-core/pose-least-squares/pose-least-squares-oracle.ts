// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Exact axis-angle projection with a row-major rotation matrix, evaluated in float64. */
export function projectPose(
  points: ArrayLike<number>,
  step: ArrayLike<number>,
  minimumDepth = 0
): Float64Array {
  const angle = Math.hypot(step[0], step[1], step[2]);
  const [axisX, axisY, axisZ] =
    angle > 0 ? [step[0] / angle, step[1] / angle, step[2] / angle] : [0, 0, 1];
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  const difference = 1 - cosine;
  const rotation = [
    cosine + axisX ** 2 * difference,
    axisX * axisY * difference - axisZ * sine,
    axisX * axisZ * difference + axisY * sine,
    axisY * axisX * difference + axisZ * sine,
    cosine + axisY ** 2 * difference,
    axisY * axisZ * difference - axisX * sine,
    axisZ * axisX * difference - axisY * sine,
    axisZ * axisY * difference + axisX * sine,
    cosine + axisZ ** 2 * difference
  ];
  const result = new Float64Array((points.length / 3) * 2);
  for (let index = 0; index < points.length; index += 3) {
    const moved = [0, 1, 2].map(
      row =>
        step[3 + row] +
        rotation[3 * row] * points[index] +
        rotation[3 * row + 1] * points[index + 1] +
        rotation[3 * row + 2] * points[index + 2]
    );
    result[(2 * index) / 3] = moved[2] > minimumDepth ? moved[0] / moved[2] : NaN;
    result[(2 * index) / 3 + 1] = moved[2] > minimumDepth ? moved[1] / moved[2] : NaN;
  }
  return result;
}

export function getReprojectionObjective(
  predicted: ArrayLike<number>,
  observed: ArrayLike<number>,
  huberScale: number
): number {
  let objective = 0;
  for (let index = 0; index < observed.length; index += 2) {
    const radius = Math.hypot(
      predicted[index] - observed[index],
      predicted[index + 1] - observed[index + 1]
    );
    const clipped = huberScale > 0 ? Math.min(radius, huberScale) : radius;
    objective += clipped * (radius - clipped / 2);
  }
  return objective;
}

function dotVectors(first: Float64Array, second: Float64Array): number {
  return first.reduce((sum, value, index) => sum + value * second[index], 0);
}

/** Dense modified Gram–Schmidt QR using the squared residual norm as the Gram pivot. */
function solveLeastSquares(
  columns: Float64Array[],
  response: Float64Array,
  minimumSquaredPivotRatio: number
): Float64Array | undefined {
  const orthogonal: Float64Array[] = [];
  const triangular = new Float64Array(36);
  const solution = new Float64Array(6);
  for (let column = 0; column < 6; column++) {
    const working = columns[column].slice();
    for (let previous = 0; previous < column; previous++) {
      const projection = dotVectors(orthogonal[previous], working);
      triangular[previous * 6 + column] = projection;
      for (let row = 0; row < working.length; row++) {
        working[row] -= projection * orthogonal[previous][row];
      }
    }
    const remainderSquared = dotVectors(working, working);
    const originalSquared = dotVectors(columns[column], columns[column]);
    if (!(remainderSquared > 0) || remainderSquared < minimumSquaredPivotRatio * originalSquared) {
      return undefined;
    }
    const norm = Math.sqrt(remainderSquared);
    triangular[column * 6 + column] = norm;
    orthogonal.push(working.map(value => value / norm));
    solution[column] = dotVectors(orthogonal[column], response);
  }
  for (let row = 5; row >= 0; row--) {
    for (let column = row + 1; column < 6; column++) {
      solution[row] -= triangular[row * 6 + column] * solution[column];
    }
    solution[row] /= triangular[row * 6 + row];
  }
  return solution;
}

/** Uses central differences and augmented least squares, without forming any normal equations. */
export function getDensePoseReference(
  points: ArrayLike<number>,
  observed: ArrayLike<number>,
  huberScale: number,
  damping: number
): Float64Array | undefined {
  const zero = new Float64Array(6);
  const projected = projectPose(points, zero);
  const weights = new Float64Array(observed.length);
  for (let index = 0; index < observed.length; index += 2) {
    const radius = Math.hypot(
      projected[index] - observed[index],
      projected[index + 1] - observed[index + 1]
    );
    const rootWeight = huberScale > 0 && radius > huberScale ? Math.sqrt(huberScale / radius) : 1;
    weights[index] = rootWeight;
    weights[index + 1] = rootWeight;
  }
  const differenceStep = 2 ** -16;
  const columns = Array.from({length: 6}, (_, column) => {
    const displacement = new Float64Array(6);
    displacement[column] = differenceStep;
    const upper = projectPose(points, displacement);
    displacement[column] = -differenceStep;
    const lower = projectPose(points, displacement);
    return upper.map((value, row) => (weights[row] * (value - lower[row])) / (2 * differenceStep));
  });
  const response = projected.map((value, row) => weights[row] * (observed[row] - value));
  const undamped = solveLeastSquares(columns, response, 1e-5);
  if (!undamped || damping === 0) return undamped;
  return solveLeastSquares(
    columns.map((column, index) => {
      const augmented = new Float64Array(observed.length + 6);
      augmented.set(column);
      augmented[observed.length + index] = Math.sqrt(damping * dotVectors(column, column));
      return augmented;
    }),
    Float64Array.from([...response, 0, 0, 0, 0, 0, 0]),
    0
  );
}

export function createCoupledPoseScene(): {
  cameraPositions: Float32Array;
  observations: Float32Array;
} {
  const cameraPositions = Float32Array.of(
    -1,
    -0.5,
    2,
    0.5,
    -1,
    2.25,
    1,
    0.5,
    2.75,
    -0.75,
    1,
    3,
    -0.5,
    -0.5,
    4,
    0.75,
    -0.25,
    4.5,
    0.25,
    1,
    3.5,
    -1,
    0.25,
    4.25
  );
  const observations = Float32Array.from(
    projectPose(cameraPositions, [0.03, -0.025, 0.04, 0.12, -0.08, 0.16])
  );
  observations[0] += 0.24;
  observations[1] -= 0.17;
  return {cameraPositions, observations};
}

/** Eight reflection-symmetric points, two projected radii, common camera depth 2. */
export function createRadialPoseScene(factor: number) {
  const cameraPositions = Float32Array.of(
    1,
    0,
    2,
    -1,
    0,
    2,
    0,
    1,
    2,
    0,
    -1,
    2,
    2,
    0,
    2,
    -2,
    0,
    2,
    0,
    2,
    2,
    0,
    -2,
    2
  );
  const observations = Float32Array.from(
    projectPose(cameraPositions, new Float64Array(6)),
    value => value * factor
  );
  return {cameraPositions, observations};
}

/** Accepted, uphill, behind-camera, rank loss, stationary, bad input, overflow and empty rows. */
export function createPoseBatchFixture() {
  const batchCount = 10;
  const observationCount = 9;
  const cameraPositions = new Float32Array(batchCount * observationCount * 3).fill(NaN);
  const observations = new Float32Array(batchCount * observationCount * 2).fill(NaN);
  const mask = new Uint32Array(batchCount * observationCount);
  for (const [batch, factor] of [9 / 8, 7 / 4, 4, 9 / 8, 1, 1, 1, 1, 7 / 4, 1].entries()) {
    const scene = createRadialPoseScene(factor);
    const firstRow = batch * observationCount;
    cameraPositions.set(scene.cameraPositions, firstRow * 3);
    observations.set(scene.observations, firstRow * 2);
    if (batch !== 7) mask.fill(7, firstRow, firstRow + 8);
  }
  const rankStart = 3 * observationCount * 3;
  for (let slot = 0; slot < 8; slot++) cameraPositions.set([1, 0, 2], rankStart + slot * 3);
  mask[5 * observationCount + 8] = 1; // Active NaN after eight usable points.
  observations[6 * observationCount * 2] = 1e25; // Finite residual, quadratic cost exceeds f32.
  // Finite float32 quadratic cost beyond the documented per-observation sum budget.
  observations[9 * observationCount * 2] = 1e19;
  return {
    batchCount,
    observationCount,
    cameraPositions,
    observations,
    mask,
    damping: Float32Array.of(0.25, 0, 0.25, 100, 0.25, 0.25, 0.25, 0.25, 1 / 16, 0.25),
    parameters: Float32Array.of(0, 1e-6, 0, 0.5)
  };
}

/** Large cancelling residuals plus seven copies of a smaller, improving radial residual. */
export function createSmallImprovementScene(change: number, largeLossFirst: boolean) {
  const {cameraPositions: radialPoints, observations: radialObservations} = createRadialPoseScene(
    1 + change
  );
  const observationCount = 58;
  const cameraPositions = new Float32Array(observationCount * 3);
  const observations = new Float32Array(observationCount * 2);
  const firstRadial = largeLossFirst ? 2 : 0;
  const firstLarge = largeLossFirst ? 0 : 56;
  cameraPositions.set([0, 0, 2, 0, 0, 2], firstLarge * 3);
  observations.set([1, 0, -1, 0], firstLarge * 2);
  for (let copy = 0; copy < 7; copy++) {
    cameraPositions.set(radialPoints, (firstRadial + copy * 8) * 3);
    observations.set(radialObservations, (firstRadial + copy * 8) * 2);
  }
  return {cameraPositions, observations, observationCount};
}

/** Four points whose relative rank pivot depends on angle to the optical axis, not depth units. */
export function createRankThresholdScene(radius: number, unitScale: number) {
  const depth = 8192 / unitScale;
  const lateral = radius / unitScale;
  const imageRadius = radius / 8192;
  return {
    cameraPositions: Float32Array.of(
      lateral,
      0,
      depth,
      -lateral,
      0,
      depth,
      0,
      lateral,
      depth,
      0,
      -lateral,
      depth
    ),
    observations: Float32Array.of(imageRadius, 0, -imageRadius, 0, 0, imageRadius, 0, -imageRadius)
  };
}

/** The ninth point has no axial leverage and crosses the camera plane on the radial trial. */
export function createSingleCrossingScene() {
  const scene = createRadialPoseScene(9 / 8);
  const cameraPositions = new Float32Array(27);
  const observations = new Float32Array(18);
  cameraPositions.set(scene.cameraPositions);
  cameraPositions.set([0, 0, 0.1], 24);
  observations.set(scene.observations);
  return {cameraPositions, observations};
}
