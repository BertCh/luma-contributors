// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSplatPerspectiveCamera} from '../../../../src/splat-analysis/operations/splat-camera';
import type {TrainingReferenceSplat} from '../splat-training-reference';

export type ProjectionReferenceScene = {
  positions: ArrayLike<number>;
  covariances: ArrayLike<number>;
  camera: GPUSplatPerspectiveCamera;
};

const ZERO_CAMERA_DELTA = new Float64Array(10);
const DIFFERENCE_STEP = 1e-5;

// Columns of the world-to-camera rotation. Translation and unequal focals distinguish applying
// the rotation on the wrong side, rotating translation, and exchanging x/y intrinsics.
export const PROJECTION_REFERENCE_SCENE = {
  positions: new Float32Array([-1, 0.4, 3.25, -1.2, -0.5, 4.4]),
  covariances: new Float32Array([
    0.17, 0.036, -0.029, 0.25, 0.04, 0.31, 0.31, -0.045, 0.061, 0.24, -0.033, 0.37
  ]),
  camera: {
    kind: 'perspective',
    viewMatrix: [0.8, 0, -0.6, 0, 0, 1, 0, 0, 0.6, 0, 0.8, 0, -0.3, 0.2, 0.6, 1],
    focalLength: [3.5, 4.25],
    principalPoint: [1.6, 1.1],
    near: 0.5,
    far: 8
  }
} satisfies ProjectionReferenceScene;

function dotVector(first: ArrayLike<number>, second: ArrayLike<number>): number {
  return Array.from(first, (value, index) => value * second[index]).reduce(
    (sum, value) => sum + value,
    0
  );
}

/** Finite rotation of a camera-space vector by a rotation vector, via Rodrigues' formula. */
function rotateReferenceVector(value: number[], rotation: ArrayLike<number>): number[] {
  const angle = Math.hypot(rotation[0], rotation[1], rotation[2]);
  if (angle === 0) return value;
  const [axisX, axisY, axisZ] = Array.from({length: 3}, (_, index) => rotation[index] / angle);
  const [x, y, z] = value;
  const cross = [axisY * z - axisZ * y, axisZ * x - axisX * z, axisX * y - axisY * x];
  const axis = [axisX, axisY, axisZ];
  const alongAxis = dotVector(axis, value);
  return value.map(
    (component, index) =>
      component * Math.cos(angle) +
      cross[index] * Math.sin(angle) +
      axis[index] * alongAxis * (1 - Math.cos(angle))
  );
}

/** Float64 physical projection. Builds the full camera covariance by matrix contraction. */
export function evaluateProjectionReference(
  scene: ProjectionReferenceScene,
  changes?: ArrayLike<number>
): Float64Array {
  const rowCount = scene.positions.length / 3;
  const camera = scene.camera;
  const delta = changes ? Array.from(changes).slice(rowCount * 9) : ZERO_CAMERA_DELTA;
  const columns = [0, 4, 8].map(first =>
    rotateReferenceVector(camera.viewMatrix.slice(first, first + 3), delta)
  );
  const rotationRows = [0, 1, 2].map(axis => columns.map(column => column[axis]));
  const focalX = camera.focalLength[0] + delta[6];
  const focalY = camera.focalLength[1] + delta[7];
  const principalX = camera.principalPoint[0] + delta[8];
  const principalY = camera.principalPoint[1] + delta[9];

  const observations = new Float64Array(rowCount * 6);
  for (let row = 0; row < rowCount; row++) {
    const displacedMean = [0, 1, 2].map(
      component => scene.positions[3 * row + component] + (changes?.[9 * row + component] ?? 0)
    );
    const [x, y, z] = rotationRows.map(
      (axis, index) =>
        dotVector(axis, displacedMean) + camera.viewMatrix[12 + index] + delta[3 + index]
    );
    if (!(z > Math.max(camera.near, 1 / 256) && z < camera.far)) {
      observations.fill(NaN, 6 * row, 6 * (row + 1));
      continue;
    }
    const [varianceX, covarianceXY, covarianceXZ, varianceY, covarianceYZ, varianceZ] = [
      0, 1, 2, 3, 4, 5
    ].map(
      component =>
        scene.covariances[6 * row + component] + (changes?.[9 * row + 3 + component] ?? 0)
    );
    const covariance = [
      [varianceX, covarianceXY, covarianceXZ],
      [covarianceXY, varianceY, covarianceYZ],
      [covarianceXZ, covarianceYZ, varianceZ]
    ];
    const cameraCovariance = rotationRows.map(first =>
      rotationRows.map(second =>
        dotVector(
          first,
          covariance.map(covarianceRow => dotVector(covarianceRow, second))
        )
      )
    );
    const horizontal = [focalX / z, 0, (-focalX * x) / z ** 2];
    const vertical = [0, focalY / z, (-focalY * y) / z ** 2];
    const contract = (first: number[], second: number[]) =>
      dotVector(
        first,
        cameraCovariance.map(covarianceRow => dotVector(covarianceRow, second))
      );
    observations.set(
      [
        (focalX * x) / z + principalX,
        (focalY * y) / z + principalY,
        contract(horizontal, horizontal),
        contract(horizontal, vertical),
        contract(vertical, vertical),
        z
      ],
      row * 6
    );
  }
  return observations;
}

export function differenceProjectionObjective(
  scene: ProjectionReferenceScene,
  objective: (observations: Float64Array) => number
): Float64Array {
  const changes = new Float64Array(scene.positions.length * 3 + 10);
  return Float64Array.from(changes, (_, index) => {
    changes[index] = DIFFERENCE_STEP;
    const upper = objective(evaluateProjectionReference(scene, changes));
    changes[index] = -DIFFERENCE_STEP;
    const lower = objective(evaluateProjectionReference(scene, changes));
    changes[index] = 0;
    return (upper - lower) / (2 * DIFFERENCE_STEP);
  });
}

export function differenceProjectionAdjoint(
  scene: ProjectionReferenceScene,
  probe: ArrayLike<number>
) {
  return differenceProjectionObjective(scene, observations => dotVector(observations, probe));
}

export function differenceProjectionDirection(
  scene: ProjectionReferenceScene,
  direction: ArrayLike<number>
) {
  const upper = evaluateProjectionReference(
    scene,
    Float64Array.from(direction, value => value * DIFFERENCE_STEP)
  );
  const lower = evaluateProjectionReference(
    scene,
    Float64Array.from(direction, value => -value * DIFFERENCE_STEP)
  );
  return upper.map((value, index) => (value - lower[index]) / (2 * DIFFERENCE_STEP));
}

export function buildProjectionReferenceSplats(
  observations: ArrayLike<number>,
  appearance: ArrayLike<number>
): TrainingReferenceSplat[] {
  return Array.from({length: observations.length / 6}, (_, row) => {
    const projected = row * 6;
    const material = row * 4;
    return {
      color: [appearance[material], appearance[material + 1], appearance[material + 2]],
      opacity: 1 / (1 + Math.exp(-appearance[material + 3])),
      mean: [observations[projected], observations[projected + 1]],
      covariance: [
        observations[projected + 2],
        observations[projected + 3],
        observations[projected + 4]
      ],
      depth: observations[projected + 5]
    };
  });
}
