// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-model';
import {validatePositiveParameter} from '../modal-sampling';
import {
  appendTetrahedron,
  createLinearTetrahedralMesh,
  type TetrahedralMesh,
  validateMeshDivisions
} from './tetrahedral-mesh';

/** Meshes an axis-aligned box in metres with six conforming, positively oriented tetrahedra per cell. */
export function createBoxTetrahedralMesh(options: {
  size: Vector3Tuple;
  divisions: readonly [number, number, number];
  /** Minimum xyz corner in metres, default [0, 0, 0]. */
  origin?: Vector3Tuple;
}): TetrahedralMesh {
  const {size, divisions, origin = [0, 0, 0]} = options;
  const [divisionX, divisionY, divisionZ] = divisions;
  for (let axis = 0; axis < 3; axis++) {
    validatePositiveParameter(size[axis], 'box size');
    validateMeshDivisions(divisions[axis], 'box divisions');
    if (!Number.isFinite(origin[axis])) {
      throw new RangeError('Box origin must be finite.');
    }
  }
  const strideY = divisionX + 1;
  const strideZ = strideY * (divisionY + 1);
  const positions = new Float64Array(3 * strideZ * (divisionZ + 1));
  for (let indexZ = 0; indexZ <= divisionZ; indexZ++) {
    for (let indexY = 0; indexY <= divisionY; indexY++) {
      for (let indexX = 0; indexX <= divisionX; indexX++) {
        const offset = 3 * (indexZ * strideZ + indexY * strideY + indexX);
        positions[offset] = origin[0] + size[0] * (indexX / divisionX);
        positions[offset + 1] = origin[1] + size[1] * (indexY / divisionY);
        positions[offset + 2] = origin[2] + size[2] * (indexZ / divisionZ);
      }
    }
  }

  const elements: number[] = [];
  const steps = [1, strideY, strideZ];
  for (let indexZ = 0; indexZ < divisionZ; indexZ++) {
    for (let indexY = 0; indexY < divisionY; indexY++) {
      for (let indexX = 0; indexX < divisionX; indexX++) {
        const start = indexZ * strideZ + indexY * strideY + indexX;
        const end = start + 1 + strideY + strideZ;
        // The six permutations of axial steps follow monotone paths along the main diagonal.
        for (let first = 0; first < 3; first++) {
          for (let second = 0; second < 3; second++) {
            if (first !== second) {
              appendTetrahedron(
                positions,
                elements,
                start,
                start + steps[first],
                start + steps[first] + steps[second],
                end
              );
            }
          }
        }
      }
    }
  }
  return createLinearTetrahedralMesh(positions, elements);
}
