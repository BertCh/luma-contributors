// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {packGPUPoseRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';
import {getSymmetricEigenOnCPU} from '../../../src/analysis-core/kernels/symmetric-eigen';

export type Triple = [number, number, number];
export type Quaternion = [number, number, number, number];
export type OraclePose = {rotation: Quaternion; translation: Triple};

export const ORACLE_RIG: readonly OraclePose[] = [
  {rotation: [0, 0, 0, 1], translation: [0, 0, 0]},
  {rotation: [0, Math.sin(0.07), 0, Math.cos(0.07)], translation: [0.7, -0.13, 0.18]},
  {rotation: [Math.sin(-0.055), 0, 0, Math.cos(-0.055)], translation: [1.14, 0.41, -0.07]}
];

export const ORACLE_INTRINSICS = [
  [523, 487, 402.25, 261.125],
  [619, 455, 285.375, 233.25],
  [464, 601, 380.125, 305.25]
] as const;

type Lens = readonly [number, number, number, number];

function addVector(first: Triple, second: Triple): Triple {
  return [first[0] + second[0], first[1] + second[1], first[2] + second[2]];
}

function subtractVector(first: Triple, second: Triple): Triple {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function crossVector(first: Triple, second: Triple): Triple {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function scaleVector(vector: Triple, scale: number): Triple {
  return [scale * vector[0], scale * vector[1], scale * vector[2]];
}

export function rotateOracleVector(rotation: Quaternion, vector: Triple): Triple {
  const axis: Triple = [rotation[0], rotation[1], rotation[2]];
  const sineTerm = crossVector(axis, vector);
  return addVector(
    vector,
    scaleVector(addVector(scaleVector(sineTerm, rotation[3]), crossVector(axis, sineTerm)), 2)
  );
}

export function getCameraPoint(pose: OraclePose, world: Triple): Triple {
  const [rotationX, rotationY, rotationZ, scalar] = pose.rotation;
  return rotateOracleVector(
    [-rotationX, -rotationY, -rotationZ, scalar],
    subtractVector(world, pose.translation)
  );
}

export function composeOraclePoses(left: OraclePose, right: OraclePose): OraclePose {
  const [leftX, leftY, leftZ, leftScalar] = left.rotation;
  const [rightX, rightY, rightZ, rightScalar] = right.rotation;
  return {
    rotation: [
      leftScalar * rightX + leftX * rightScalar + leftY * rightZ - leftZ * rightY,
      leftScalar * rightY + leftY * rightScalar + leftZ * rightX - leftX * rightZ,
      leftScalar * rightZ + leftZ * rightScalar + leftX * rightY - leftY * rightX,
      leftScalar * rightScalar - leftX * rightX - leftY * rightY - leftZ * rightZ
    ],
    translation: addVector(left.translation, rotateOracleVector(left.rotation, right.translation))
  };
}

export function getRigScenePoints(phase: number, count = 32): Triple[] {
  return Array.from({length: count}, (_, index) => {
    const sampleIndex = index + 1;
    return [
      2.0 * Math.sin(2.372 * sampleIndex + phase) + 0.3,
      1.55 * Math.cos(1.981 * sampleIndex + 2 * phase),
      3.2 + 2.9 * (0.5 + 0.5 * Math.sin(3.19 * sampleIndex + phase)) + 0.03 * index
    ];
  });
}

export function projectOraclePoint(cameraPoint: Triple, lens: Lens): [number, number] {
  const [focalX, focalY, centerX, centerY] = lens;
  return [
    (focalX * cameraPoint[0]) / cameraPoint[2] + centerX,
    (focalY * cameraPoint[1]) / cameraPoint[2] + centerY
  ];
}

export function getTargetToCameraWords(pose: OraclePose, origin: Triple): Float32Array {
  const first = getCameraPoint(pose, addVector(origin, [1, 0, 0]));
  const second = getCameraPoint(pose, addVector(origin, [0, 1, 0]));
  const third = getCameraPoint(pose, addVector(origin, [0, 0, 1]));
  const position = getCameraPoint(pose, origin);
  const words: number[] = [];
  for (let axis = 0; axis < 3; axis++) {
    words.push(
      first[axis] - position[axis],
      second[axis] - position[axis],
      third[axis] - position[axis],
      position[axis]
    );
  }
  return packGPUPoseRecord(words);
}

/** Float64 Horn fit using paired synthetic 3D points. The GPU sees only left depth or a baseline. */
export function fitOracleRelativePose(
  source: readonly Triple[],
  destination: readonly Triple[]
): OraclePose {
  if (source.length < 3 || destination.length !== source.length) {
    throw new Error('source and destination must have the same length and at least three points');
  }
  const center = (points: readonly Triple[]) =>
    scaleVector(
      points.reduce((sum, point) => addVector(sum, point), [0, 0, 0] as Triple),
      1 / points.length
    );
  const sourceCenter = center(source);
  const destinationCenter = center(destination);
  const moment = new Float64Array(9);
  for (const [index, point] of source.entries()) {
    const sourceOffset = subtractVector(point, sourceCenter);
    const destinationOffset = subtractVector(destination[index], destinationCenter);
    for (let row = 0; row < 3; row++) {
      for (let column = 0; column < 3; column++) {
        moment[3 * row + column] += sourceOffset[row] * destinationOffset[column];
      }
    }
  }
  const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = moment;
  const horn = Float64Array.of(
    xx + yy + zz,
    yz - zy,
    zx - xz,
    xy - yx,
    yz - zy,
    xx - yy - zz,
    xy + yx,
    zx + xz,
    zx - xz,
    xy + yx,
    yy - xx - zz,
    yz + zy,
    xy - yx,
    zx + xz,
    yz + zy,
    zz - xx - yy
  );
  const {values, vectors} = getSymmetricEigenOnCPU(horn, 4);
  const largest = values.indexOf(Math.max(...values));
  const sign = vectors[largest] < 0 ? -1 : 1;
  const rotation: Quaternion = [
    sign * vectors[4 + largest],
    sign * vectors[8 + largest],
    sign * vectors[12 + largest],
    sign * vectors[largest]
  ];
  return {
    rotation,
    translation: subtractVector(destinationCenter, rotateOracleVector(rotation, sourceCenter))
  };
}

export function makeOracleMatches(
  leftCamera: number,
  rightCamera: number,
  phase: number,
  noisy: boolean,
  rig: readonly OraclePose[] = ORACLE_RIG,
  points: readonly Triple[] = getRigScenePoints(phase)
) {
  const leftLens = ORACLE_INTRINSICS[leftCamera];
  const rightLens = ORACLE_INTRINSICS[rightCamera];
  const left = points.map(point => getCameraPoint(rig[leftCamera], point));
  const right = points.map(point => getCameraPoint(rig[rightCamera], point));
  const projected = (rows: readonly Triple[], lens: Lens, phaseShift: number) =>
    rows.map((point, row) => {
      const [pixelX, pixelY] = projectOraclePoint(point, lens);
      const noise = noisy ? 0.007 : 0;
      return [
        pixelX + noise * Math.sin(row * 1.13 + phaseShift),
        pixelY + noise * Math.cos(row * 2.06 + phaseShift)
      ];
    });
  const leftPixels = projected(left, leftLens, phase);
  const rightPixels = projected(right, rightLens, phase + 1);
  const baseline = Math.hypot(
    ...subtractVector(rig[leftCamera].translation, rig[rightCamera].translation)
  );
  const matchCount = points.length;
  const inlierCount = noisy ? matchCount - 4 : matchCount;
  const lift = (pixels: number[][], rows: Triple[], lens: Lens): Triple[] =>
    pixels.slice(0, inlierCount).map(([pixelX, pixelY], row) => {
      const depth = rows[row][2];
      return [
        ((pixelX - lens[2]) * depth) / lens[0],
        ((pixelY - lens[3]) * depth) / lens[1],
        depth
      ];
    });
  const leftBacking = new Float32Array(4 * matchCount).fill(Number.NaN);
  const rightBacking = new Float32Array(4 * matchCount).fill(Number.NaN);
  const depth = new Float32Array(2 * matchCount);
  const leftRowFor = (point: number) => matchCount + ((5 * point + 7) % matchCount);
  const rightRowFor = (point: number) => matchCount + ((11 * point + 3) % matchCount);
  const matches = Array.from({length: matchCount}, (_, point) => {
    const leftRow = leftRowFor(point);
    leftBacking.set(leftPixels[point], 2 * leftRow);
    rightBacking.set(rightPixels[point], 2 * rightRowFor(point));
    depth[leftRow] = left[point][2];
    const match =
      point < inlierCount
        ? point
        : inlierCount + ((point - inlierCount + 2) % (matchCount - inlierCount));
    return {leftRow, rightRow: rightRowFor(match)};
  }).sort((first, second) => first.leftRow - second.leftRow);
  return {
    leftPixels: leftBacking,
    rightPixels: rightBacking,
    leftRows: Uint32Array.from(matches, match => match.leftRow),
    rightRows: Uint32Array.from(matches, match => match.rightRow),
    depth,
    baseline,
    oracle: fitOracleRelativePose(
      lift(rightPixels, right, rightLens),
      lift(leftPixels, left, leftLens)
    )
  };
}

type EpipolarPair = readonly [leftX: number, rightX: number, ordinate: number];

/** Order fixed geometry so the first seeded hypothesis draws the selected eight rows. */
function placeFirstDraw(
  selected: readonly EpipolarPair[],
  remainder: readonly EpipolarPair[],
  cell: number
): EpipolarPair[] {
  const count = selected.length + remainder.length;
  const draws: number[] = [];
  for (let draw = 0; draw < selected.length; draw++) {
    const bound = count - selected.length + draw + 1;
    let chosen = bound;
    for (let retry = 0; retry < 4; retry++) {
      const {uint32} = getCounterRandomSample({
        seed: 17,
        scenario: 0,
        cell,
        step: 0,
        draw: 4 * draw + retry
      });
      const product = BigInt(uint32) * BigInt(bound);
      if (Number(product & 0xffffffffn) >= 2 ** 32 % bound) {
        chosen = Number(product >> 32n);
        break;
      }
    }
    if (chosen === bound) throw new Error('fixture first sample exceeded the retry budget');
    draws.push(draws.includes(chosen) ? bound - 1 : chosen);
  }
  let next = 0;
  return Array.from({length: count}, (_, slot) => {
    const draw = draws.indexOf(slot);
    return draw < 0 ? remainder[next++] : selected[draw];
  });
}

export function makeEpipolarRankFixture(
  kind: 'rank-deficient-support' | 'rank-deficient-draw' | 'full-rank-draw',
  edgeIndex: number
) {
  const line: EpipolarPair[] = [
    -0.5, 0, 0.5, -0.75, -0.625, -0.375, -0.25, -0.125, 0.125, 0.25, 0.375, 0.625
  ].map((left): EpipolarPair => [left, left - 0.25, 0]);
  const offLine: EpipolarPair[] = [
    [-0.5, -0.25, 0.25],
    [0, 0.5, 0.25],
    [0.5, 0.75, 0.25],
    [-0.5, -0.375, -0.25],
    [0.25, 0.75, -0.25]
  ];
  // All rows share the horizontal epipolar equation. Three points on the y=0 line,
  // three non-collinear (leftX, rightX) pairs at y=1/4, and two different disparities
  // at y=-1/4 fix its one-dimensional nullspace. A right X larger than left X triangulates behind.
  const otherRows =
    kind === 'rank-deficient-support'
      ? offLine
      : offLine.map(([left, right, ordinate]): EpipolarPair => [left, 2 * left - right, ordinate]);
  const pairs =
    kind === 'rank-deficient-draw'
      ? placeFirstDraw(line.slice(0, 8), [...line.slice(8), ...otherRows], edgeIndex)
      : placeFirstDraw([...line.slice(0, 3), ...otherRows], line.slice(3), edgeIndex);
  return {
    leftPixels: Float32Array.from(
      pairs.flatMap(([left, , ordinate]) => [128 * left, 128 * ordinate])
    ),
    rightPixels: Float32Array.from(
      pairs.flatMap(([, right, ordinate]) => [128 * right, 128 * ordinate])
    ),
    leftRows: Uint32Array.from(pairs, (_, index) => index),
    rightRows: Uint32Array.from(pairs, (_, index) => index),
    depth: new Float32Array(pairs.length),
    baseline: 1
  };
}

export type TranslationEdge = readonly [leftCamera: number, rightCamera: number, metres: number];

export const ORACLE_HUBER_EDGES: readonly TranslationEdge[] = [
  [0, 1, 1],
  [0, 1, 1.02],
  [0, 1, 3],
  [2, 1, -0.7],
  [0, 2, 1.9]
];

/** Independent float64 coordinate minimization. Each scalar derivative is monotone and bisected. */
export function fitOracleTranslationRig(
  cameraCount: number,
  edges: readonly TranslationEdge[],
  huber: number
): number[] {
  const positions = Array.from({length: cameraCount}, () => 0);
  for (let sweep = 0; sweep < 100; sweep++) {
    for (let camera = 1; camera < cameraCount; camera++) {
      const predictions = edges.flatMap(([left, right, metres]) =>
        camera === left
          ? [positions[right] - metres]
          : camera === right
            ? [positions[left] + metres]
            : []
      );
      if (predictions.length === 0) throw new Error('every free camera must have incident edges');
      let lower = Math.min(...predictions);
      let upper = Math.max(...predictions);
      for (let iteration = 0; iteration < 64; iteration++) {
        const middle = (lower + upper) / 2;
        const derivative = predictions.reduce(
          (sum, expected) => sum + Math.max(-huber, Math.min(huber, middle - expected)),
          0
        );
        if (derivative > 0) upper = middle;
        else lower = middle;
      }
      positions[camera] = (lower + upper) / 2;
    }
  }
  return positions;
}

export function getOracleTranslationResiduals(
  positions: readonly number[],
  edges: readonly TranslationEdge[]
): number[] {
  return positions.map((_, camera) => {
    const errors = edges
      .filter(([left, right]) => left === camera || right === camera)
      .map(([left, right, metres]) => positions[right] - positions[left] - metres);
    return Math.hypot(...errors) / Math.sqrt(errors.length);
  });
}
