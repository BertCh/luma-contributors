// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Vector = readonly [number, number];

/** Exact displacement for a spatially uniform, piecewise-linear time series. */
export function integrateUniformVelocity(
  seed: Vector,
  snapshots: readonly number[],
  velocities: readonly Vector[],
  release: number,
  observation: number
): Vector {
  const position = [...seed];
  for (let snapshot = 1; snapshot < snapshots.length; snapshot++) {
    const intervalStart = snapshots[snapshot - 1];
    const intervalEnd = snapshots[snapshot];
    const left = Math.max(intervalStart, release);
    const right = Math.min(intervalEnd, observation);
    if (left >= right) continue;
    const duration = right - left;
    const trapezoidWeight =
      (left - intervalStart + right - intervalStart) / (2 * (intervalEnd - intervalStart));
    for (let component = 0; component < 2; component++) {
      const first = velocities[snapshot - 1][component];
      const second = velocities[snapshot][component];
      position[component] += duration * (first * (1 - trapezoidWeight) + second * trapezoidWeight);
    }
  }
  return [position[0], position[1]];
}

/**
 * In solid rotation about a fixed centre J² = -I. Midpoint stepping gives
 * M = I + hJ + h²J²/2, which is a uniform dilation followed by a rotation.
 * A negative step in this formula gives the result for clockwise angular velocity.
 * Use its polar form, independent of the raster sampler and stage implementation.
 */
export function getRotationReference(centre: Vector, seed: Vector, step: number, advances: number) {
  const dilation = Math.hypot(1 - step ** 2 / 2, step);
  const twist = Math.atan2(step, 1 - step ** 2 / 2);
  const magnitude = dilation ** advances;
  const angle = advances * twist;
  const x = seed[0] - centre[0];
  const y = seed[1] - centre[1];
  return {
    position: [
      centre[0] + magnitude * (x * Math.cos(angle) - y * Math.sin(angle)),
      centre[1] + magnitude * (x * Math.sin(angle) + y * Math.cos(angle))
    ],
    widthScale: magnitude,
    twist: advances ? twist : 0
  };
}
