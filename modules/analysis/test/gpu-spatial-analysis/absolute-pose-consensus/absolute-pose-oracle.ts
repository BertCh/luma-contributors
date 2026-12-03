// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/index';
import {getSymmetricEigenOnCPU} from '../../../src/analysis-core/kernels/symmetric-eigen';
import type {
  GPUAbsolutePoseConsensusMode,
  GPUAbsolutePoseConsensusParameters
} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-consensus-parameters';

type Point = readonly [number, number, number];
type Pose = {rotation: readonly Point[]; translation: Point; scale: number};

export type OracleInput = {
  mode: GPUAbsolutePoseConsensusMode;
  source: Float32Array;
  target: Float32Array;
  mask?: Uint32Array;
  parameters: GPUAbsolutePoseConsensusParameters;
};

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function subtract(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function scalePoint(point: Point, scale: number): Point {
  return [point[0] * scale, point[1] * scale, point[2] * scale];
}

function cross(first: Point, second: Point): Point {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function transformPoint(rotation: readonly Point[], point: Point): Point {
  return [dot(rotation[0], point), dot(rotation[1], point), dot(rotation[2], point)];
}

function symmetricEigen(matrix: number[][]) {
  const size = matrix.length;
  const {values, vectors} = getSymmetricEigenOnCPU(Float64Array.from(matrix.flat()), size);
  const order = Array.from({length: size}, (_, index) => index).sort(
    (first, second) => values[first] - values[second]
  );
  return {
    values: order.map(index => values[index]),
    vector: (index: number) =>
      Array.from({length: size}, (_, component) => vectors[component * size + order[index]])
  };
}

// Rigi rot3.ts: most positive eigenvector of Horn's quaternion matrix.
function rotationFromCovariance(covariance: number[][]): Point[] | null {
  const [
    [firstFirst, firstSecond, firstThird],
    [secondFirst, secondSecond, secondThird],
    [thirdFirst, thirdSecond, thirdThird]
  ] = covariance;
  const firstSkew = secondThird - thirdSecond;
  const secondSkew = thirdFirst - firstThird;
  const thirdSkew = firstSecond - secondFirst;
  const firstCross = firstSecond + secondFirst;
  const secondCross = thirdFirst + firstThird;
  const thirdCross = secondThird + thirdSecond;
  const eigen = symmetricEigen([
    [firstFirst + secondSecond + thirdThird, firstSkew, secondSkew, thirdSkew],
    [firstSkew, firstFirst - secondSecond - thirdThird, firstCross, secondCross],
    [secondSkew, firstCross, -firstFirst + secondSecond - thirdThird, thirdCross],
    [thirdSkew, secondCross, thirdCross, -firstFirst - secondSecond + thirdThird]
  ]);
  if (!(eigen.values[3] - eigen.values[2] > 1e-12 * Math.abs(eigen.values[3]))) return null;
  const [scalar, axisX, axisY, axisZ] = eigen.vector(3);
  return [
    [
      1 - 2 * (axisY * axisY + axisZ * axisZ),
      2 * (axisX * axisY - scalar * axisZ),
      2 * (axisX * axisZ + scalar * axisY)
    ],
    [
      2 * (axisY * axisX + scalar * axisZ),
      1 - 2 * (axisX * axisX + axisZ * axisZ),
      2 * (axisY * axisZ - scalar * axisX)
    ],
    [
      2 * (axisZ * axisX - scalar * axisY),
      2 * (axisZ * axisY + scalar * axisX),
      1 - 2 * (axisX * axisX + axisY * axisY)
    ]
  ];
}

function centroid(points: readonly Point[]): Point {
  return [0, 1, 2].map(
    component => points.reduce((sum, point) => sum + point[component], 0) / points.length
  ) as unknown as Point;
}

function rigidFit(source: readonly Point[], target: readonly Point[]): Pose | null {
  const sourceCenter = centroid(source);
  const targetCenter = centroid(target);
  const covariance = Array.from({length: 3}, () => [0, 0, 0]);
  for (let index = 0; index < source.length; index++) {
    const centeredSource = subtract(source[index], sourceCenter);
    const centeredTarget = subtract(target[index], targetCenter);
    for (let row = 0; row < 3; row++) {
      for (let column = 0; column < 3; column++) {
        covariance[row][column] += centeredSource[row] * centeredTarget[column];
      }
    }
  }
  const rotation = rotationFromCovariance(covariance);
  return (
    rotation && {
      rotation,
      translation: subtract(targetCenter, transformPoint(rotation, sourceCenter)),
      scale: 1
    }
  );
}

// Rigi linalg: Durand–Kerner complex roots followed by real Newton polishing.
function realPolynomialRoots(coefficients: number[]): number[] {
  const magnitude = Math.max(...coefficients.map(Math.abs));
  while (coefficients.length > 1 && Math.abs(coefficients[0]) < 1e-14 * magnitude) {
    coefficients = coefficients.slice(1);
  }
  const degree = coefficients.length - 1;
  if (degree < 1 || magnitude === 0) return [];
  const monic = coefficients.map(coefficient => coefficient / coefficients[0]);
  if (degree === 1) return [-monic[1]];
  const radius = 1 + Math.max(...monic.slice(1).map(Math.abs));
  let roots = Array.from({length: degree}, (_, index) => {
    const phase = (2 * Math.PI * index) / degree + 0.4;
    return [0.9 * radius * Math.cos(phase), 0.9 * radius * Math.sin(phase)];
  });
  for (let iteration = 0; iteration < 500; iteration++) {
    let change = 0;
    roots = roots.map(([real, imaginary], index) => {
      let polynomialReal = 1;
      let polynomialImaginary = 0;
      for (const coefficient of monic.slice(1)) {
        [polynomialReal, polynomialImaginary] = [
          polynomialReal * real - polynomialImaginary * imaginary + coefficient,
          polynomialReal * imaginary + polynomialImaginary * real
        ];
      }
      let productReal = 1;
      let productImaginary = 0;
      roots.forEach(([otherReal, otherImaginary], other) => {
        if (other === index) return;
        const differenceReal = real - otherReal;
        const differenceImaginary = imaginary - otherImaginary;
        [productReal, productImaginary] = [
          productReal * differenceReal - productImaginary * differenceImaginary,
          productReal * differenceImaginary + productImaginary * differenceReal
        ];
      });
      const denominator = productReal ** 2 + productImaginary ** 2 || 1e-300;
      const deltaReal =
        (polynomialReal * productReal + polynomialImaginary * productImaginary) / denominator;
      const deltaImaginary =
        (polynomialImaginary * productReal - polynomialReal * productImaginary) / denominator;
      change = Math.max(change, Math.hypot(deltaReal, deltaImaginary));
      return [real - deltaReal, imaginary - deltaImaginary];
    });
    if (change < 1e-14 * radius) break;
  }
  return roots
    .filter(([real, imaginary]) => Math.abs(imaginary) <= 1e-6 * Math.max(1, Math.abs(real)))
    .map(([real]) => {
      let root = real;
      for (let iteration = 0; iteration < 5; iteration++) {
        let value = 1;
        let derivative = 0;
        for (const coefficient of monic.slice(1)) {
          derivative = derivative * root + value;
          value = value * root + coefficient;
        }
        if (derivative === 0) break;
        root -= value / derivative;
      }
      return root;
    });
}

function grunert(
  source: readonly Point[],
  rays: readonly Point[],
  pixels: readonly Point[],
  camera: NonNullable<GPUAbsolutePoseConsensusParameters['camera']>
): Pose[] {
  const firstSide = Math.hypot(...subtract(source[1], source[2]));
  const middleSide = Math.hypot(...subtract(source[0], source[2]));
  const lastSide = Math.hypot(...subtract(source[0], source[1]));
  if (Math.min(firstSide, middleSide, lastSide) < 1e-9) return [];
  const firstCosine = dot(rays[1], rays[2]);
  const middleCosine = dot(rays[0], rays[2]);
  const lastCosine = dot(rays[0], rays[1]);
  const firstRatio = (firstSide / middleSide) ** 2;
  const lastRatio = (lastSide / middleSide) ** 2;
  const difference = firstRatio - lastRatio;
  const total = firstRatio + lastRatio;
  const crossTerm = (1 - total) * firstCosine * lastCosine;
  const coefficients = [
    (difference - 1) ** 2 - 4 * lastRatio * firstCosine ** 2,
    4 *
      (difference * (1 - difference) * middleCosine -
        crossTerm +
        2 * lastRatio * firstCosine ** 2 * middleCosine),
    2 *
      (difference ** 2 -
        1 +
        2 * difference ** 2 * middleCosine ** 2 +
        2 * (1 - lastRatio) * firstCosine ** 2 -
        4 * total * firstCosine * middleCosine * lastCosine +
        2 * (1 - firstRatio) * lastCosine ** 2),
    4 *
      (-difference * (1 + difference) * middleCosine +
        2 * firstRatio * lastCosine ** 2 * middleCosine -
        crossTerm),
    (1 + difference) ** 2 - 4 * firstRatio * lastCosine ** 2
  ];
  const models: Pose[] = [];
  const roots = realPolynomialRoots(coefficients);
  // A repeated root at the singular denominator can split numerically in the quartic.
  if (firstCosine !== 0) roots.unshift(lastCosine / firstCosine);
  const focal = [camera.focalLengthX, camera.focalLengthY];
  const principal = [camera.principalPointX, camera.principalPointY];
  const middleChord = subtract(rays[0], rays[2]);
  const middleChordSquared = dot(middleChord, middleChord);
  for (const thirdRatio of roots) {
    if (!(thirdRatio > 0)) continue;
    const denominator = 2 * (lastCosine - thirdRatio * firstCosine);
    const radialScale = (1 - thirdRatio) ** 2 + thirdRatio * middleChordSquared;
    const firstDepth = middleSide / Math.sqrt(radialScale);
    if (!Number.isFinite(firstDepth)) continue;
    const thirdDepth = thirdRatio * firstDepth;
    const discriminant = (lastSide / firstDepth) ** 2 - (1 - lastCosine ** 2);
    if (discriminant < -1e-12) continue;
    const root = Math.sqrt(Math.max(0, discriminant));
    // Solve the remaining cosine-law quadratic for the middle ray. The quotient can
    // provide a more accurate seed when the denominator is safely separated from zero.
    const secondRatios = [lastCosine - root, lastCosine + root];
    if (Math.abs(denominator) > 1e-8) {
      secondRatios.push((difference * radialScale + 1 - thirdRatio ** 2) / denominator);
    }
    for (const secondRatio of secondRatios) {
      if (!(secondRatio > 0)) continue;
      const depths = [firstDepth, secondRatio * firstDepth, thirdDepth];
      const candidate = rigidFit(
        source,
        rays.map((ray, index) => scalePoint(ray, depths[index]))
      );
      if (
        !candidate ||
        !source.every((point, index) => {
          const position = subtract(
            transformPoint(candidate.rotation, point),
            scalePoint(candidate.translation, -1)
          );
          return (
            position[2] > 0 &&
            principal.every((center, axis) => {
              const target = pixels[index][axis] - center;
              const projection = (focal[axis] * position[axis]) / position[2];
              return (
                Math.abs(projection - target) <= 1e-8 * Math.max(focal[axis], Math.abs(target))
              );
            })
          );
        })
      )
        continue;
      const packed = packOraclePose(candidate);
      if (
        !models.some(model =>
          packOraclePose(model).every(
            (value, index) => Math.abs(value - packed[index]) <= 1e-6 * Math.max(1, Math.abs(value))
          )
        )
      )
        models.push(candidate);
    }
  }
  return models;
}

// Rigi absolute.ts: normalized six-point DLT with a common scale on the focal lengths.
function normalizedDlt(
  source: readonly Point[],
  image: readonly Point[],
  range: readonly [number, number]
): Pose | null {
  const center = centroid(source);
  const distance =
    source.reduce((sum, point) => sum + Math.hypot(...subtract(point, center)), 0) / source.length;
  if (!(distance > 0)) return null;
  const imageCenter = centroid(image);
  const imageScale =
    image.reduce(
      (sum, point) => sum + Math.hypot(point[0] - imageCenter[0], point[1] - imageCenter[1]),
      0
    ) /
    (Math.SQRT2 * image.length);
  if (!(imageScale > 0)) return null;
  const normalizedImage = image.map(point =>
    scalePoint(subtract(point, imageCenter), 1 / imageScale)
  );
  const rows = source.flatMap((point, index) => {
    const world = [...scalePoint(subtract(point, center), 1 / distance), 1];
    return [
      [...world, 0, 0, 0, 0, ...world.map(value => -normalizedImage[index][0] * value)],
      [0, 0, 0, 0, ...world, ...world.map(value => -normalizedImage[index][1] * value)]
    ];
  });
  const gram = Array.from({length: 12}, (_, row) =>
    Array.from({length: 12}, (_, column) =>
      rows.reduce((sum, vector) => sum + vector[row] * vector[column], 0)
    )
  );
  const eigen = symmetricEigen(gram);
  if (!(eigen.values[1] > 1e-12 * eigen.values[11])) return null;
  const vector = eigen.vector(0);
  for (let component = 0; component < 4; component++) {
    vector[component] = imageScale * vector[component] + imageCenter[0] * vector[8 + component];
    vector[4 + component] =
      imageScale * vector[4 + component] + imageCenter[1] * vector[8 + component];
  }
  const bottomLength = Math.hypot(...vector.slice(8, 11));
  const estimatedScale =
    (Math.hypot(...vector.slice(0, 3)) + Math.hypot(...vector.slice(4, 7))) / (2 * bottomLength);
  if (!(estimatedScale > 0) || !Number.isFinite(estimatedScale)) return null;
  const scale = Math.max(range[0], Math.min(range[1], estimatedScale));
  const first: Point = [vector[0], vector[1], vector[2]];
  const second: Point = [vector[4], vector[5], vector[6]];
  const third: Point = [vector[8], vector[9], vector[10]];
  const direction = Math.sign(dot(first, cross(second, third)));
  const approximate = [
    scalePoint(first, direction / (scale * bottomLength)),
    scalePoint(second, direction / (scale * bottomLength)),
    scalePoint(third, direction / bottomLength)
  ];
  const rotation = rotationFromCovariance(
    [0, 1, 2].map(column => approximate.map(row => row[column]))
  );
  if (!rotation) return null;
  let localTranslation = scalePoint(
    [vector[3] / scale, vector[7] / scale, vector[11]],
    (direction * distance) / bottomLength
  );
  if (scale === range[0] || scale === range[1]) {
    const rays = image.map(pixel => scalePoint(pixel, 1 / scale));
    const rayCenter = centroid(rays);
    const rightSides = source.map((point, index): Point => {
      const [horizontal, vertical, depth] = transformPoint(rotation, subtract(point, center));
      return [rays[index][0] * depth - horizontal, rays[index][1] * depth - vertical, 0];
    });
    const rightCenter = centroid(rightSides);
    let spread = 0;
    let crossSum = 0;
    for (let index = 0; index < rays.length; index++) {
      const centeredRay = subtract(rays[index], rayCenter);
      spread += dot(centeredRay, centeredRay);
      crossSum += dot(centeredRay, subtract(rightSides[index], rightCenter));
    }
    if (!(spread > 0)) return null;
    const depth = -crossSum / spread;
    localTranslation = [
      rightCenter[0] + rayCenter[0] * depth,
      rightCenter[1] + rayCenter[1] * depth,
      depth
    ];
  }
  return {
    rotation,
    translation: subtract(localTranslation, transformPoint(rotation, center)),
    scale
  };
}

export function packOraclePose(pose: Pose): number[] {
  return [...pose.rotation.flatMap((row, index) => [...row, pose.translation[index]]), pose.scale];
}

export function scoreOraclePose(input: OracleInput, packed: ArrayLike<number>) {
  const {camera, inlierThreshold} = input.parameters;
  const rowCount = input.source.length / 3;
  const inliers = new Uint32Array(rowCount);
  let inlierCount = 0;
  let truncatedCost = 0;
  if (!Number.isFinite(packed[12])) return {inlierCount, truncatedCost: NaN, inliers};
  const thresholdSquared = Math.fround(inlierThreshold) ** 2;
  for (let row = 0; row < rowCount; row++) {
    const source = input.source.subarray(row * 3, row * 3 + 3);
    const targetSize = input.mode === 'rigid' ? 3 : 2;
    const target = input.target.subarray(row * targetSize, row * targetSize + targetSize);
    if (
      (input.mask && !input.mask[row]) ||
      !source.every(Number.isFinite) ||
      !target.every(Number.isFinite)
    )
      continue;
    const project = (offset: number) =>
      packed[offset] * source[0] +
      packed[offset + 1] * source[1] +
      packed[offset + 2] * source[2] +
      packed[offset + 3];
    const depth = project(8);
    let error = Infinity;
    if (input.mode === 'rigid') {
      error =
        (project(0) - target[0]) ** 2 + (project(4) - target[1]) ** 2 + (depth - target[2]) ** 2;
    } else if (depth > 0 && camera) {
      const horizontal =
        (Math.fround(camera.focalLengthX) * packed[12] * project(0)) / depth +
        Math.fround(camera.principalPointX);
      const vertical =
        (Math.fround(camera.focalLengthY) * packed[12] * project(4)) / depth +
        Math.fround(camera.principalPointY);
      error = (horizontal - target[0]) ** 2 + (vertical - target[1]) ** 2;
    }
    if (error < thresholdSquared) {
      inliers[row] = 1;
      inlierCount++;
    }
    truncatedCost += Math.min(error, thresholdSquared);
  }
  return {inlierCount, truncatedCost, inliers};
}

function solveDampedSystem(matrix: number[][], vector: number[]): number[] | null {
  const size = vector.length;
  const augmented = matrix.map((row, index) => [...row, vector[index]]);
  for (let column = 0; column < size; column++) {
    let pivot = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (Math.abs(augmented[pivot][column]) < 1e-300) return null;
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    for (let row = column + 1; row < size; row++) {
      const factor = augmented[row][column] / augmented[column][column];
      for (let field = column; field <= size; field++)
        augmented[row][field] -= factor * augmented[column][field];
    }
  }
  const solution = Array.from({length: size}, () => 0);
  for (let row = size - 1; row >= 0; row--) {
    let value = augmented[row][size];
    for (let column = row + 1; column < size; column++)
      value -= augmented[row][column] * solution[column];
    solution[row] = value / augmented[row][row];
  }
  return solution.every(Number.isFinite) ? solution : null;
}

function perturbPose(pose: Pose, delta: readonly number[]): Pose {
  const axis: Point = [delta[0], delta[1], delta[2]];
  const angle = Math.hypot(...axis);
  const sineFactor = angle > 1e-7 ? Math.sin(angle) / angle : 1;
  const cosineFactor = angle > 1e-5 ? (1 - Math.cos(angle)) / angle ** 2 : 0.5;
  const columns = [0, 1, 2].map(column => {
    const original: Point = [
      pose.rotation[0][column],
      pose.rotation[1][column],
      pose.rotation[2][column]
    ];
    const first = cross(axis, original);
    const second = cross(axis, first);
    return original.map(
      (value, component) => value + sineFactor * first[component] + cosineFactor * second[component]
    );
  });
  return {
    rotation: [
      [columns[0][0], columns[1][0], columns[2][0]],
      [columns[0][1], columns[1][1], columns[2][1]],
      [columns[0][2], columns[1][2], columns[2][2]]
    ],
    translation: [
      pose.translation[0] + delta[3],
      pose.translation[1] + delta[4],
      pose.translation[2] + delta[5]
    ],
    scale: pose.scale * Math.exp(delta[6] ?? 0)
  };
}

export function getOraclePixelCost(
  error: ArrayLike<number>,
  threshold: number,
  cauchy: boolean
): number {
  if (!Number.isFinite(error[0]) || !Number.isFinite(error[1])) {
    return cauchy ? Infinity : 2 * threshold ** 2;
  }
  if (cauchy) {
    const scaleSquared = (threshold / 2) ** 2;
    return (
      scaleSquared *
      (Math.log1p(error[0] ** 2 / scaleSquared) + Math.log1p(error[1] ** 2 / scaleSquared))
    );
  }
  return Math.min(error[0] ** 2, threshold ** 2) + Math.min(error[1] ** 2, threshold ** 2);
}

function refineCamera(
  input: OracleInput,
  original: Pose,
  source: readonly Point[],
  target: readonly Point[],
  eligible: readonly boolean[],
  final: boolean,
  maximumIterations: number,
  onAccept: (pose: Pose) => void
): {pose: Pose; attempts: number} {
  const camera = input.parameters.camera!;
  const threshold = input.parameters.inlierThreshold;
  const thresholdSquared = threshold ** 2;
  const scaleSquared = thresholdSquared / 4;
  const [minimumFocalScale, maximumFocalScale] = input.parameters.focalScaleRange ?? [0.2, 5];
  const parameterCount = input.mode === 'dlt' && minimumFocalScale < maximumFocalScale ? 7 : 6;
  const pixelError = (row: number, pose: Pose): Point => {
    const position = subtract(
      transformPoint(pose.rotation, source[row]),
      scalePoint(pose.translation, -1)
    );
    return position[2] > 0
      ? [
          camera.focalLengthX * pose.scale * (position[0] / position[2]) +
            camera.principalPointX -
            target[row][0],
          camera.focalLengthY * pose.scale * (position[1] / position[2]) +
            camera.principalPointY -
            target[row][1],
          0
        ]
      : [Infinity, Infinity, 0];
  };

  let pose = original;
  const frozen = scoreOraclePose(input, packOraclePose(pose)).inliers;
  const objective = (candidate: Pose) =>
    source.reduce(
      (sum, _, row) =>
        !eligible[row] || (final && !frozen[row])
          ? sum
          : sum + getOraclePixelCost(pixelError(row, candidate), threshold, final),
      0
    );
  let damping = 0.001;
  let cost = objective(pose);
  let attempts = 0;
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    attempts++;
    const normal = Array.from({length: parameterCount}, () =>
      Array<number>(parameterCount).fill(0)
    );
    const negativeGradient = Array<number>(parameterCount).fill(0);
    // Use numerical derivatives to check the analytic rows in the shader independently.
    const perturbations = normal.map((_, component) =>
      perturbPose(
        pose,
        Array.from({length: parameterCount}, (_, index) => (index === component ? 1e-6 : 0))
      )
    );
    for (let row = 0; row < source.length; row++) {
      if (!eligible[row] || (final && !frozen[row])) continue;
      const error = pixelError(row, pose);
      if (!error.every(Number.isFinite)) continue;
      const derivative = perturbations.map(candidate =>
        scalePoint(subtract(pixelError(row, candidate), error), 1e6)
      );
      for (let axis = 0; axis < 2; axis++) {
        const squared = error[axis] ** 2;
        const weight = final
          ? 1 / (1 + squared / scaleSquared)
          : Number(squared <= thresholdSquared);
        if (!weight) continue;
        for (let component = 0; component < parameterCount; component++) {
          negativeGradient[component] -= weight * derivative[component][axis] * error[axis];
          for (let other = 0; other < parameterCount; other++) {
            normal[component][other] +=
              weight * derivative[component][axis] * derivative[other][axis];
          }
        }
      }
    }
    normal.forEach((row, index) => {
      row[index] += damping * Math.max(row[index], 1e-24);
    });
    const delta = solveDampedSystem(normal, negativeGradient);
    if (!delta) break;
    const candidate = perturbPose(pose, delta);
    const nextCost = objective(candidate);
    const enoughSupport =
      !final ||
      scoreOraclePose(input, packOraclePose(candidate)).inlierCount >=
        (input.mode === 'dlt' ? 6 : 3);
    if (
      nextCost < cost &&
      enoughSupport &&
      (input.mode !== 'dlt' ||
        (candidate.scale >= minimumFocalScale && candidate.scale <= maximumFocalScale))
    ) {
      pose = candidate;
      onAccept(pose);
      if (cost - nextCost < 1e-12 * Math.max(1, cost)) break;
      cost = nextCost;
      damping = Math.max(damping / 4, 1e-12);
    } else {
      damping *= 8;
      if (damping > 1e8) break;
    }
  }
  return {pose, attempts};
}

export function drawOraclePoseSample(input: OracleInput, hypothesis: number): number[] {
  const rowCount = input.source.length / 3;
  const sampleSize = input.mode === 'dlt' ? 6 : 3;
  const {seed = 0, scenario = 0} = input.parameters;
  const pool = Array.from({length: rowCount}, (_, row) => row);
  const rows = [];
  for (let draw = 0; draw < sampleSize; draw++) {
    const remaining = rowCount - draw;
    const {uint32} = getCounterRandomSample({seed, scenario, cell: hypothesis, step: 0, draw});
    // A literal pool checks the shader's sparse partial shuffle. BigInt preserves the high word.
    const chosen = Number((BigInt(uint32) * BigInt(remaining)) >> 32n);
    rows.push(pool[chosen]);
    pool[chosen] = pool[remaining - 1];
  }
  return rows;
}

function unpackPoseRows(input: OracleInput) {
  const targetSize = input.mode === 'rigid' ? 3 : 2;
  const rowCount = input.source.length / 3;
  const source = Array.from(
    {length: rowCount},
    (_, row): Point => [input.source[row * 3], input.source[row * 3 + 1], input.source[row * 3 + 2]]
  );
  const target = Array.from(
    {length: rowCount},
    (_, row): Point => [
      input.target[row * targetSize],
      input.target[row * targetSize + 1],
      targetSize === 3 ? input.target[row * targetSize + 2] : 0
    ]
  );
  const eligible = source.map(
    (point, row) =>
      (!input.mask || Boolean(input.mask[row])) &&
      point.every(Number.isFinite) &&
      target[row].every(Number.isFinite)
  );
  return {source, target, eligible};
}

function oracleCandidates(
  input: OracleInput,
  rows: readonly number[],
  data: ReturnType<typeof unpackPoseRows>
): Pose[] {
  if (!rows.every(row => data.eligible[row])) return [];
  const points = rows.map(row => data.source[row]);
  const {camera, focalScaleRange = [0.2, 5]} = input.parameters;
  if (input.mode === 'rigid') {
    const fit = rigidFit(
      points,
      rows.map(row => data.target[row])
    );
    return fit ? [fit] : [];
  }
  const normalized = rows.map(
    (row): Point => [
      (data.target[row][0] - camera!.principalPointX) / camera!.focalLengthX,
      (data.target[row][1] - camera!.principalPointY) / camera!.focalLengthY,
      1
    ]
  );
  if (input.mode === 'p3p') {
    return grunert(
      points,
      normalized.map(ray => scalePoint(ray, 1 / Math.hypot(...ray))),
      rows.map(row => data.target[row]),
      camera!
    );
  }
  const fit = normalizedDlt(points, normalized, focalScaleRange);
  return fit ? [fit] : [];
}

export function getOraclePoseCandidates(input: OracleInput, hypothesis: number): number[][] {
  return oracleCandidates(
    input,
    drawOraclePoseSample(input, hypothesis),
    unpackPoseRows(input)
  ).map(packOraclePose);
}

/** Float64 port of the Rigi minimal solvers, MSAC ordering and local/final refinements. */
export function fitOraclePose(
  input: OracleInput,
  hypothesisCount: number,
  refine = true,
  batchSize = Math.min(hypothesisCount, 256),
  maximumIterations = 24
) {
  const data = unpackPoseRows(input);
  const {source, target, eligible} = data;
  const sampleSize = input.mode === 'dlt' ? 6 : 3;
  const iterations = refine ? maximumIterations : 0;
  const batchCount = Math.ceil(hypothesisCount / batchSize);
  const localBudget = iterations === 1 ? 1 : Math.floor(iterations / 2);
  const localPerBatch = Math.ceil(localBudget / batchCount);
  let remainingLocalBudget = localBudget;
  type Scored = {pose: Pose; score: ReturnType<typeof scoreOraclePose>};
  let incumbent: Scored | undefined;
  const better = (trial: Scored, current?: Scored) =>
    trial.score.inlierCount >= sampleSize &&
    (!current ||
      trial.score.truncatedCost < current.score.truncatedCost ||
      (trial.score.truncatedCost === current.score.truncatedCost &&
        trial.score.inlierCount > current.score.inlierCount));
  const score = (pose: Pose) => ({pose, score: scoreOraclePose(input, packOraclePose(pose))});
  const refineRigid = (initial: Scored, budget: number) => {
    let result = initial;
    let attempts = 0;
    for (let iteration = 0; iteration < budget; iteration++) {
      attempts++;
      const selected = source.map((_, index) => index).filter(index => result.score.inliers[index]);
      const fit = rigidFit(
        selected.map(row => source[row]),
        selected.map(row => target[row])
      );
      if (!fit) break;
      const trial = score(fit);
      if (!better(trial, result)) break;
      result = trial;
    }
    return {result, attempts};
  };
  for (let batch = 0; batch < batchCount; batch++) {
    let winner: Scored | undefined;
    for (
      let hypothesis = batch * batchSize;
      hypothesis < Math.min((batch + 1) * batchSize, hypothesisCount);
      hypothesis++
    ) {
      for (const model of oracleCandidates(input, drawOraclePoseSample(input, hypothesis), data)) {
        const candidate = score(model);
        if (better(candidate, winner)) winner = candidate;
      }
    }
    if (!winner || !better(winner, incumbent)) continue;
    incumbent = winner;
    const budget = Math.min(localPerBatch, remainingLocalBudget);
    if (budget === 0) continue;
    if (input.mode === 'rigid') {
      const refined = refineRigid(winner, budget);
      incumbent = refined.result;
      remainingLocalBudget -= refined.attempts;
    } else {
      const refined = refineCamera(
        input,
        winner.pose,
        source,
        target,
        eligible,
        false,
        budget,
        pose => {
          const trial = score(pose);
          if (better(trial, incumbent)) incumbent = trial;
        }
      );
      remainingLocalBudget -= refined.attempts;
    }
  }
  if (!incumbent) return null;
  const finalBudget = iterations - localBudget + remainingLocalBudget;
  const result =
    finalBudget === 0
      ? incumbent
      : input.mode === 'rigid'
        ? refineRigid(incumbent, finalBudget).result
        : score(
            refineCamera(
              input,
              incumbent.pose,
              source,
              target,
              eligible,
              true,
              finalBudget,
              () => {}
            ).pose
          );
  return {transform: packOraclePose(result.pose), ...result.score};
}
