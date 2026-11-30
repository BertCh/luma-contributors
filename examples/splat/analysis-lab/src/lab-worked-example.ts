// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {LabScene} from './lab-scene';

export const WORKED_DEPTHS = [3, 6, 10] as const;
export const WORKED_OPACITIES = [0.3, 0.75, 0.5] as const;

/** Camera points along north through the centre of all three splats. */
export function makeWorkedScene(): LabScene {
  return {
    kind: 'worked',
    positions: Float32Array.from(WORKED_DEPTHS.flatMap(depth => [0, depth, 0])),
    scales: new Float32Array(9).fill(0.7),
    rotations: Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0),
    opacities: Float32Array.from(WORKED_OPACITIES),
    colors: Float32Array.of(0.9, 0.46, 0.33, 1, 0.27, 0.73, 0.59, 1, 0.43, 0.58, 0.95, 1),
    semanticIds: Uint32Array.of(1, 2, 3),
    extent: {east: 0, north: 6, halfWidth: 6, bottom: -3, top: 4},
    station: [0, 6, 3],
    groundElevation: () => 0
  };
}

/** Independent, float64 front-to-back arithmetic at the exact pixel centre. */
export function getWorkedReference() {
  let remaining = 1;
  let median = 0;
  const weights = WORKED_OPACITIES.map((opacity, index) => {
    const weight = remaining * opacity;
    remaining *= 1 - opacity;
    if (median === 0 && remaining <= 0.5) median = WORKED_DEPTHS[index];
    return weight;
  });
  const opacity = 1 - remaining;
  const expected =
    weights.reduce((sum, weight, index) => sum + weight * WORKED_DEPTHS[index], 0) / opacity;
  const dispersion = Math.sqrt(
    weights.reduce(
      (sum, weight, index) => sum + weight * (WORKED_DEPTHS[index] - expected) ** 2,
      0
    ) / opacity
  );
  return {expected, median, opacity, dispersion};
}
