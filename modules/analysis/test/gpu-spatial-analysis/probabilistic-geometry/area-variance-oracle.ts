// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Float64 triangle-fan area. The supplied coordinate offsets include the final vertex count. */
function fanArea(positions: readonly number[], ringOffsets: readonly number[]): number {
  let signedArea = 0;
  for (let ring = 0; ring + 1 < ringOffsets.length; ring++) {
    const anchor = 2 * ringOffsets[ring];
    for (let word = anchor + 2; word + 3 < 2 * ringOffsets[ring + 1]; word += 2) {
      const firstHorizontal = positions[word] - positions[anchor];
      const firstVertical = positions[word + 1] - positions[anchor + 1];
      const secondHorizontal = positions[word + 2] - positions[anchor];
      const secondVertical = positions[word + 3] - positions[anchor + 1];
      signedArea += (firstHorizontal * secondVertical - secondHorizontal * firstVertical) / 2;
    }
  }
  return signedArea;
}

/** Central differences in the latent coordinates. A diagonal model supplies one direction per axis. */
export function referenceAreaVariance(
  positions: readonly number[],
  ringOffsets: readonly number[],
  uncertainty:
    | {standardDeviation: readonly number[]}
    | {factorCount: number; covarianceFactor: readonly number[]}
): {signedArea: number; variance: number; projections: number[]} {
  // The fixtures are binary-rational and remain well resolved by float64 at this step.
  const step = 2 ** -10;
  const factorCount = 'factorCount' in uncertainty ? uncertainty.factorCount : positions.length;
  const projections: number[] = [];
  for (let factor = 0; factor < factorCount; factor++) {
    const direction = positions.map((_, word) =>
      'covarianceFactor' in uncertainty
        ? uncertainty.covarianceFactor[
            2 * (Math.floor(word / 2) * factorCount + factor) + (word % 2)
          ]
        : word === factor
          ? uncertainty.standardDeviation[word]
          : 0
    );
    const forward = positions.map((position, word) => position + step * direction[word]);
    const backward = positions.map((position, word) => position - step * direction[word]);
    projections.push((fanArea(forward, ringOffsets) - fanArea(backward, ringOffsets)) / (2 * step));
  }
  return {
    signedArea: fanArea(positions, ringOffsets),
    variance: projections.reduce((sum, projection) => sum + projection ** 2, 0),
    projections
  };
}

export const AREA_TRIANGLE = [0, 0, 4, 0, 0, 2];
export const AREA_TRIANGLE_DEVIATIONS = [2, 3, 4, 7, 5, 1];
export const AREA_MIXED_AXIS_LOADINGS = [1, 1, 0, 0, 0, 0];
export const CANCELLING_AREA_TRIANGLE = [8192, 0, 0, 8192, 2 ** -13, 8192];
export const TINY_AREA_TRIANGLE = [0, 0, 2 ** -60, 0, 0, 2 ** -60];
export const ASYMMETRIC_LOADING_TRIANGLE = [0, 0, 0, 8192, 4, 8192];
export const ASYMMETRIC_LOADINGS = [8192, 0, 2 ** -13, 0, 0, 0];
export const CANCELLING_PROJECTION_TRIANGLE = [0, 0, 4, 1, 1, 2];
export const CANCELLING_PROJECTION_LOADINGS = [2 ** 28, 0, 2 ** 27, 0, -1, 0];
export const TRANSLATED_AREA_TRIANGLE = AREA_TRIANGLE.map(
  (value, word) => value + (word % 2 === 0 ? 64 : -128)
);
export const TRANSLATION_LOADINGS = [1, -2, -3, 1, 1, -2, -3, 1, 1, -2, -3, 1];

// CCW shell of area 36 and CW inner ring of area -1, with cross-ring dependence.
export const AREA_WITH_HOLE = [0, 0, 12, 0, 0, 6, 2, 1, 2, 2, 4, 1];
export const HOLE_AREA_LOADINGS = [
  1, -2, 0, 0, 2, -2, 0, 0, 1, -2, 0, 1, 1, -2, 0, 0, 1, -2, 0, 1, 2, -2, 0, 0
];

export function rotateAreaTriangle(positions: readonly number[], firstVertex: number): number[] {
  const coordinate = 2 * firstVertex;
  return [...positions.slice(coordinate), ...positions.slice(0, coordinate)];
}
