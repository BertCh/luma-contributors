// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/index';
import type {GPUAbsolutePoseConsensusMode} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-consensus-parameters';
import type {OracleInput} from './absolute-pose-oracle';

export const IDENTITY_POSE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1];

function makeIdentityCameraFixture(
  mode: 'p3p' | 'dlt',
  points: readonly number[],
  focalLength: number,
  inlierThreshold: number
): OracleInput {
  const source = Float32Array.from(points);
  const target = Float32Array.from({length: (source.length / 3) * 2}, (_, index) => {
    const start = 3 * Math.floor(index / 2);
    return (focalLength * source[start + (index % 2)]) / source[start + 2];
  });
  return {
    mode,
    source,
    target,
    parameters: {
      inlierThreshold,
      camera: {
        focalLengthX: focalLength,
        focalLengthY: focalLength,
        principalPointX: 0,
        principalPointY: 0
      }
    }
  };
}

export const TRIANGLE_DRAW_PERMUTATIONS = [
  [0, 1, 2],
  [0, 2, 1],
  [1, 0, 2],
  [1, 2, 0],
  [2, 0, 1],
  [2, 1, 0]
] as const;

export function makeCloseRayP3PFixture(drawOrder: readonly number[]): OracleInput {
  const points = [
    [13, -1, 39],
    [12, -8, 42],
    [13, 3, 36]
  ];
  const [first, second, third] = drawOrder.map(index => points[index]);
  // The default three-row draw is [2, 0, 1].
  return makeIdentityCameraFixture('p3p', [...second, ...third, ...first], 500, 0.1);
}

export function makeFixedFocalDltFixture(): OracleInput {
  const fixture = makeIdentityCameraFixture(
    'dlt',
    [-1, 0, 4, 0, -1, 2, 1, 1, 4, 2, -1, 8, -2, 1, 8, 1, -1, 4],
    100,
    0.01
  );
  return {...fixture, parameters: {...fixture.parameters, focalScaleRange: [1, 1]}};
}

export function makeSingularP3PFixture(): OracleInput {
  // Seed zero draws rows [2, 0, 1], putting the equal depths at the endpoints.
  return makeIdentityCameraFixture('p3p', [0, 2, 4, -3, 0, 4, 3, 0, 4], 12, 0.01);
}

export function makePoseFixture(
  mode: GPUAbsolutePoseConsensusMode,
  outlierFraction: number,
  rowCount = 137,
  noisy = true
): OracleInput & {transform: number[]; expectedInliers: number[]} {
  const source = new Float32Array(rowCount * 3);
  const targetSize = mode === 'rigid' ? 3 : 2;
  const target = new Float32Array(rowCount * targetSize);
  const sineYaw = Math.sin(0.31);
  const cosineYaw = Math.cos(0.31);
  const sinePitch = Math.sin(-0.27);
  const cosinePitch = Math.cos(-0.27);
  const camera = {focalLengthX: 660, focalLengthY: 720, principalPointX: 317, principalPointY: 191};
  const focalScale = mode === 'dlt' ? 1.37 : 1;
  const transform = [
    cosineYaw,
    -sineYaw * cosinePitch,
    sineYaw * sinePitch,
    0.6,
    sineYaw,
    cosineYaw * cosinePitch,
    -cosineYaw * sinePitch,
    -0.5,
    0,
    sinePitch,
    cosinePitch,
    2,
    focalScale
  ];
  const expectedInliers = Array.from({length: rowCount}, (_, row) =>
    Number(row >= Math.floor(rowCount * outlierFraction))
  );
  for (let row = 0; row < rowCount; row++) {
    const random = (draw: number) =>
      getCounterRandomSample({seed: 204, scenario: 201, cell: row, step: 0, draw}).uniform;
    const sourceX = 7 * random(0) - 3.5;
    const sourceY = 5 * random(1) - 2.5;
    const sourceZ = 1 + 9 * random(2);
    source.set([sourceX, sourceY, sourceZ], row * 3);
    const project = (offset: number) =>
      transform[offset] * source[row * 3] +
      transform[offset + 1] * source[row * 3 + 1] +
      transform[offset + 2] * source[row * 3 + 2] +
      transform[offset + 3];
    const point = [project(0), project(4), project(8)];
    const noise = (draw: number, magnitude: number) =>
      noisy ? magnitude * (2 * random(draw) - 1) : 0;
    const isOutlier = !expectedInliers[row];
    if (mode === 'rigid') {
      target.set(
        [
          point[0] + noise(3, 0.007) + (isOutlier ? 2 + 3 * random(6) : 0),
          point[1] + noise(4, 0.007) - (isOutlier ? 3 + 3 * random(7) : 0),
          point[2] + noise(5, 0.007) + (isOutlier ? 1 + 3 * random(8) : 0)
        ],
        row * 3
      );
    } else {
      target.set(
        [
          (camera.focalLengthX * focalScale * point[0]) / point[2] +
            camera.principalPointX +
            noise(3, 0.2) +
            (isOutlier ? 100 + 200 * random(5) : 0),
          (camera.focalLengthY * focalScale * point[1]) / point[2] +
            camera.principalPointY +
            noise(4, 0.2) -
            (isOutlier ? 100 + 200 * random(6) : 0)
        ],
        row * 2
      );
    }
  }
  return {
    mode,
    source,
    target,
    parameters: {camera, inlierThreshold: mode === 'rigid' ? 0.075 : 3, seed: 416, scenario: 5},
    transform,
    expectedInliers
  };
}

/** The first draw [17, 1, 16] has rough support for +10. The second [9, 5, 11] gives -10 exactly. */
export function makeCompetingRigidConsensuses(): OracleInput {
  const firstDraw = new Set([17, 1, 16]);
  const firstConsensus = new Set([0, 1, 2, 3, 4, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17]);
  const source = new Float32Array(26 * 3);
  const target = new Float32Array(source.length);
  for (let row = 0; row < 26; row++) {
    const point = [(row % 5) - 2, ((row * row) % 7) - 3, ((row * 3) % 11) - 5];
    const translation = firstConsensus.has(row) ? 10 + (firstDraw.has(row) ? 0.7 : 0) : -10;
    source.set(point, row * 3);
    target.set([point[0] + translation, point[1], point[2]], row * 3);
  }
  return {mode: 'rigid', source, target, parameters: {inlierThreshold: 1}};
}

/** All three sampled pairs are remote and incompatible with the winning rigid consensus. */
export function makeRemoteRigidSample(): OracleInput {
  const source = new Float32Array(15 * 3);
  const target = new Float32Array(source.length);
  const sampledRows = [10, 1, 9];
  const sampledTriangle = [
    [0, 6, 0],
    [0, -3, 5],
    [0, -3, -5]
  ];
  const angle = 0.2;
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  let index = 0;
  for (let row = 0; row < 15; row++) {
    const sampled = sampledRows.indexOf(row);
    if (sampled >= 0) {
      const [, sourceY, sourceZ] = sampledTriangle[sampled];
      source.set([2 ** 17, sourceY, sourceZ], row * 3);
      target.set([2 ** 17 + 0.25, 2 * sourceY, 2 * sourceZ], row * 3);
    } else {
      const sourceX = (index % 3) - 1;
      const sourceY = (Math.floor(index / 3) % 2) - 0.5;
      const sourceZ = Math.floor(index / 6) - 0.5;
      source.set([sourceX, sourceY, sourceZ], row * 3);
      target.set(
        [cosine * sourceX + sine * sourceZ, sourceY, -sine * sourceX + cosine * sourceZ],
        row * 3
      );
      index++;
    }
  }
  return {mode: 'rigid', source, target, parameters: {inlierThreshold: 1}};
}

export function makeFourSolutionP3P(): OracleInput {
  const source = Float32Array.of(1.2, 0.1, 3.8, -0.6, 0.9, 4.1, -0.4, -0.9, 4.3);
  const target = Float32Array.from(
    Array.from({length: 3}, (_, row) => {
      const begin = row * 3;
      return [
        (100 * source[begin]) / source[begin + 2],
        (100 * source[begin + 1]) / source[begin + 2]
      ];
    }).flat()
  );
  return {
    mode: 'p3p',
    source,
    target,
    parameters: {
      inlierThreshold: 0.05,
      camera: {focalLengthX: 100, focalLengthY: 100, principalPointX: 0, principalPointY: 0}
    }
  };
}

/** Draw zero selects the first three exact pixels. The last four rows each miss by (8, 8). */
export function makeAnisotropicPoseFixture(): OracleInput {
  const source = Float32Array.of(
    0,
    0,
    4,
    2,
    0,
    5,
    0,
    2,
    6,
    -1,
    1,
    4,
    1,
    -1,
    7,
    -1,
    -1,
    5,
    1,
    0,
    8,
    0,
    -1,
    4,
    0,
    0.5,
    4
  );
  const target = Float32Array.from(
    Array.from({length: 9}, (_, row) => {
      const begin = row * 3;
      const shift = row >= 5 ? 8 : 0;
      return [
        (100 * source[begin]) / source[begin + 2] + shift,
        (100 * source[begin + 1]) / source[begin + 2] + shift
      ];
    }).flat()
  );
  return {
    mode: 'p3p',
    source,
    target,
    parameters: {
      seed: 31,
      inlierThreshold: 10,
      camera: {focalLengthX: 100, focalLengthY: 100, principalPointX: 0, principalPointY: 0}
    }
  };
}

// Original Rigi refinePoseLm, truncated scale 10, identity initialization and one LM attempt.
export const RIGI_ANISOTROPIC_LOCAL_STEP = [
  0.9987039736927372, -0.029627520654754085, 0.04138336562181228, -0.03327287824459462,
  0.028588620282026574, 0.9992665997822014, 0.025474562804642307, 0.05332749971097548,
  -0.04210776318811738, -0.0242584537753272, 0.9988185339188114, 0.3614928752922062, 1
];
