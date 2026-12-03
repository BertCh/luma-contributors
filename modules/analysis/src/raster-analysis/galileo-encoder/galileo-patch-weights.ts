// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GALILEO_BASE_PATCH_SIZE} from './galileo-parameters';

/**
 * On each axis, an antialiased bicubic resize of the coordinate basis gives A, a matrix
 * with one row per new coordinate. FlexiViT needs pinv(Aᵀ), not A. The 2-D resize is
 * separable, so its pseudoinverse is the Kronecker product of the two 1-D pseudoinverses.
 */
export function getGalileoPatchResampling(patchSize: number): number[][] {
  const sourceSize = GALILEO_BASE_PATCH_SIZE;
  const scale = sourceSize / patchSize;
  const basis = Array.from({length: patchSize}, (_, coordinate) => {
    const center = scale * (coordinate + 0.5) - 0.5;
    const kernel = Array.from({length: sourceSize}, (_, source) =>
      getAntialiasedBicubicWeight(Math.abs(source - center) / scale)
    );
    const total = kernel.reduce((sum, value) => sum + value, 0);
    return kernel.map(value => value / total);
  });

  // Thin QR of Aᵀ. Each row in basis holds one column of Q after orthogonalization.
  // The fixed 8-to-1 through 8-to-8 interpolation matrices have full column rank.
  const upper = Array.from({length: patchSize}, () => new Float64Array(patchSize));
  for (let column = 0; column < patchSize; column++) {
    const vector = basis[column];
    for (let previous = 0; previous < column; previous++) {
      const other = basis[previous];
      const projection = vector.reduce((sum, value, index) => sum + value * other[index], 0);
      upper[previous][column] = projection;
      for (let index = 0; index < sourceSize; index++) vector[index] -= projection * other[index];
    }
    const length = Math.hypot(...vector);
    upper[column][column] = length;
    for (let index = 0; index < sourceSize; index++) vector[index] /= length;
  }

  // Solve R × result = Qᵀ for the eight basis vectors (columns of the result).
  for (let column = patchSize - 1; column >= 0; column--) {
    for (let source = 0; source < sourceSize; source++) {
      let value = basis[column][source];
      for (let following = column + 1; following < patchSize; following++) {
        value -= upper[column][following] * basis[following][source];
      }
      basis[column][source] = value / upper[column][column];
    }
  }
  return basis;
}

/** Keys cubic with a = -0.5, as used for PyTorch's antialiased bicubic downsampling. */
function getAntialiasedBicubicWeight(distance: number): number {
  if (distance < 1) return (1.5 * distance - 2.5) * distance * distance + 1;
  if (distance < 2) return ((-0.5 * distance + 2.5) * distance - 4) * distance + 2;
  return 0;
}
