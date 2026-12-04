// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Matrix3} from '@math.gl/core/matrix';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

// Reserve a rounding margin for the products and sums in the float64 determinant.
const MINIMUM_SCALED_MESH_DETERMINANT = 16 * Number.EPSILON;

export function captureMeshWorldMatrix(
  id: string,
  name: string,
  source: ArrayLike<number>
): readonly number[] {
  validateRequirement(id, source?.length === 16, name + ' must contain 16 column-major values');
  const worldMatrix = Object.freeze(Array.from(source));
  validateRequirement(
    id,
    worldMatrix.every(Number.isFinite) &&
      worldMatrix[3] === 0 &&
      worldMatrix[7] === 0 &&
      worldMatrix[11] === 0 &&
      worldMatrix[15] === 1,
    name + ' must be a finite affine matrix with last row [0, 0, 0, 1]'
  );
  return worldMatrix;
}

/** A baked placement needs a defined orientation and a usable normal transform. */
export function captureMeshWorldTransform(id: string, name: string, source: ArrayLike<number>) {
  const worldMatrix = captureMeshWorldMatrix(id, name, source);
  const linear = new Matrix3().fromMatrix4(worldMatrix);
  const determinant = linear.determinant();
  const maximumCoefficient = Math.max(...Array.from(linear, Math.abs));
  // Divide in stages so computing the scale itself cannot overflow or underflow.
  const scaledDeterminant =
    Math.abs(determinant) / maximumCoefficient / maximumCoefficient / maximumCoefficient;
  validateRequirement(
    id,
    Number.isFinite(determinant) && scaledDeterminant >= MINIMUM_SCALED_MESH_DETERMINANT,
    name +
      ' linear part must have a finite determinant with ' +
      '|det(A)| / maxAbsCoefficient^3 >= 16 * Number.EPSILON'
  );
  return {worldMatrix, linear, reverseWinding: determinant < 0};
}
