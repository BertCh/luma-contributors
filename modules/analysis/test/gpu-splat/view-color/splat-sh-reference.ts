// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getPhilox4x32,
  getPhiloxUnitFloat,
  PHILOX_PURPOSES
} from '../../../src/analysis-core/kernels/philox-random';

type Vector3 = readonly [number, number, number];

export const MAXIMUM_FLOAT32 = 2 ** 128 - 2 ** 104;

/** Float64 Ferrers associated Legendre recurrence including the Condon–Shortley phase. */
function getAssociatedLegendre(
  band: number,
  order: number,
  height: number,
  radius: number
): number {
  let diagonal = 1;
  for (let step = 1; step <= order; step++) {
    diagonal *= -(2 * step - 1) * radius;
  }
  if (band === order) return diagonal;
  let previous = diagonal;
  let value = (2 * order + 1) * height * diagonal;
  for (let degree = order + 2; degree <= band; degree++) {
    const next =
      ((2 * degree - 1) * height * value - (degree + order - 1) * previous) / (degree - order);
    previous = value;
    value = next;
  }
  return value;
}

/** Independent angular SH evaluation using normalized associated Legendre functions. */
export function evaluateSHReference(
  degree: number,
  coefficients: ArrayLike<number>,
  direction: Vector3
): [number, number, number] {
  const length = Math.hypot(...direction);
  const height = length ? direction[2] / length : 0;
  const radius = length ? Math.hypot(direction[0], direction[1]) / length : 0;
  const azimuth = Math.atan2(direction[1], direction[0]);
  const radiance: [number, number, number] = [0, 0, 0];
  let word = 0;
  for (let band = 0; band <= degree; band++) {
    for (let signedOrder = -band; signedOrder <= band; signedOrder++) {
      const order = Math.abs(signedOrder);
      let factorialRatio = 1;
      for (let factor = band - order + 1; factor <= band + order; factor++) {
        factorialRatio /= factor;
      }
      const realNorm = Math.sqrt(((2 * band + 1) * factorialRatio) / (4 * Math.PI));
      const angularFactor =
        signedOrder < 0
          ? Math.SQRT2 * Math.sin(order * azimuth)
          : signedOrder > 0
            ? Math.SQRT2 * Math.cos(order * azimuth)
            : 1;
      const basis = realNorm * getAssociatedLegendre(band, order, height, radius) * angularFactor;
      for (let channel = 0; channel < 3; channel++) {
        radiance[channel] += basis * coefficients[word++];
      }
    }
  }
  return radiance;
}

/** Float64 camera-relative colour, with a DC-only result allowed at coincidence for degree zero. */
export function evaluateViewColorReference(
  degree: number,
  coefficients: ArrayLike<number>,
  position: Vector3,
  camera: Vector3,
  kept: boolean
): {color: number[]; validity: number; invalidCount: number} {
  const direction: Vector3 = [
    position[0] - camera[0],
    position[1] - camera[1],
    position[2] - camera[2]
  ];
  if (
    !kept ||
    ![...position, ...camera, ...Array.from(coefficients)].every(Number.isFinite) ||
    (degree > 0 && Math.hypot(...direction) === 0)
  ) {
    return {color: [NaN, NaN, NaN, 0], validity: 0, invalidCount: Number(kept)};
  }
  const color = evaluateSHReference(degree, coefficients, direction).map(value =>
    Math.max(0, value + 0.5)
  );
  if (color.some(value => !Number.isFinite(value) || value > MAXIMUM_FLOAT32)) {
    return {color: [NaN, NaN, NaN, 0], validity: 0, invalidCount: 1};
  }
  return {color: [...color, 1], validity: 1, invalidCount: 0};
}

/** Applies an ordinary column-major 3×3 matrix to a direction in float64. */
export function rotateDirectionReference(rotation: ArrayLike<number>, direction: Vector3): Vector3 {
  return [
    rotation[0] * direction[0] + rotation[3] * direction[1] + rotation[6] * direction[2],
    rotation[1] * direction[0] + rotation[4] * direction[1] + rotation[7] * direction[2],
    rotation[2] * direction[0] + rotation[5] * direction[1] + rotation[8] * direction[2]
  ];
}

/** Builds an independent column-major rotation using Rodrigues' vector formula. */
export function makeRotationReference(axis: Vector3, angle: number): number[] {
  const length = Math.hypot(...axis);
  const unit: Vector3 = [axis[0] / length, axis[1] / length, axis[2] / length];
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  const axes = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ] as const;
  return axes.flatMap((direction, column) => {
    const cross = [
      unit[1] * direction[2] - unit[2] * direction[1],
      unit[2] * direction[0] - unit[0] * direction[2],
      unit[0] * direction[1] - unit[1] * direction[0]
    ];
    return direction.map(
      (component, row) =>
        cosine * component + sine * cross[row] + (1 - cosine) * unit[column] * unit[row]
    );
  });
}

/** Samples deterministic unit directions for the rotation equivariance test. */
export function makeSHReferenceDirections(count: number): Vector3[] {
  return Array.from({length: count}, (_, index) => {
    const randomWords = getPhilox4x32(
      [0, index, 0, 0],
      [18203, PHILOX_PURPOSES.splatToPointCloud.id]
    );
    const height = 2 * getPhiloxUnitFloat(randomWords[0]) - 1;
    const azimuth = 2 * Math.PI * getPhiloxUnitFloat(randomWords[1]);
    const radius = Math.sqrt(1 - height * height);
    return [radius * Math.cos(azimuth), radius * Math.sin(azimuth), height];
  });
}
