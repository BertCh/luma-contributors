// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeTetrahedralJacobian,
  createLinearTetrahedralMesh,
  type TetrahedralMesh,
  validateMeshDivisions
} from '../mesh/tetrahedral-mesh';
import type {Vector3Tuple} from '../modal-model';

type GridIndex = readonly [number, number, number];

/** Tensor-grid geometry in metres and optional dimensionless cell selection. */
export type StructuredGridMeshOptions = {
  /** Positive cell counts along x, y and z. */
  divisions: GridIndex;
  /** In-place deformation in metres, applied once per used node. Use a deterministic map of the
   * supplied position and indices for meshes that share an interface. The position is scratch. */
  mapPosition?: (position: Float64Array, gridIndex: GridIndex) => void;
  /** Includes a cell by its zero-based x, y and z indices. Defaults to including all cells. */
  includeCell?: (indexX: number, indexY: number, indexZ: number) => boolean;
  /** Nonzero entries include cells in x-fastest order. Supply at most one cell selector. */
  cellMask?: Uint8Array;
} & (
  | {
      /** Strictly increasing coordinates in metres, with divisions[axis] + 1 entries per axis. */
      axisCoordinates: readonly [Float64Array, Float64Array, Float64Array];
      origin?: never;
      size?: never;
    }
  | {
      axisCoordinates?: never;
      /** Minimum x, y and z coordinates in metres, default [0, 0, 0]. */
      origin?: Vector3Tuple;
      /** Positive x, y and z spans in metres. */
      size: Vector3Tuple;
    }
);

/** Transferable T4 mesh with xyz positions in metres and dimensionless grid provenance. */
export interface StructuredGridMesh {
  mesh: TetrahedralMesh;
  /** Original x-fastest grid cell index for each tetrahedron. */
  cellOfElement: Uint32Array;
  /** Packed original xyz grid indices, three per retained node. */
  nodeGridIndices: Uint32Array;
}

// Same monotone paths along the cell's main diagonal as the box mesher, with its positive winding.
// The corner index uses one bit per axis, x first.
const CELL_TETRAHEDRA = [
  [0, 1, 3, 7],
  [0, 5, 1, 7],
  [0, 3, 2, 7],
  [0, 2, 6, 7],
  [0, 4, 5, 7],
  [0, 6, 4, 7]
] as const;

/** Meshes selected tensor-grid cells with six conforming, positively oriented T4 elements per
 * cell. Coordinates are in metres and the boundary triangles are wound outward. */
export function createStructuredGridTetrahedralMesh(
  options: StructuredGridMeshOptions
): StructuredGridMesh {
  const {divisions, includeCell, cellMask, mapPosition} = options;
  const [divisionX, divisionY, divisionZ] = divisions;
  for (const division of divisions) {
    validateMeshDivisions(division, 'Structured grid divisions');
  }
  const cellCount = divisionX * divisionY * divisionZ;
  const strideY = divisionX + 1;
  const strideZ = strideY * (divisionY + 1);
  const gridNodeCount = strideZ * (divisionZ + 1);
  if (cellCount > 2 ** 32 || gridNodeCount > 2 ** 32) {
    throw new RangeError('Structured grid cell and node indices must fit in 32 bits.');
  }
  if (cellMask && (includeCell || cellMask.length !== cellCount)) {
    throw new RangeError(
      'Structured grid cellMask must have one entry per cell and no includeCell.'
    );
  }
  const axes = getAxisCoordinates(options);
  const positions: number[] = [];
  const elements: number[] = [];
  const cellOfElement: number[] = [];
  const nodeGridIndices: number[] = [];
  const nodeForGridIndex = new Map<number, number>();
  const corners = new Uint32Array(8);
  const position = new Float64Array(3);

  function getNode(indexX: number, indexY: number, indexZ: number): number {
    const gridNode = indexX + strideY * indexY + strideZ * indexZ;
    const existing = nodeForGridIndex.get(gridNode);
    if (existing !== undefined) {
      return existing;
    }
    const node = positions.length / 3;
    position[0] = axes[0][indexX];
    position[1] = axes[1][indexY];
    position[2] = axes[2][indexZ];
    mapPosition?.(position, [indexX, indexY, indexZ]);
    if (!position.every(Number.isFinite)) {
      throw new RangeError(
        `Structured grid node (${indexX}, ${indexY}, ${indexZ}) must be finite.`
      );
    }
    positions.push(position[0], position[1], position[2]);
    nodeGridIndices.push(indexX, indexY, indexZ);
    nodeForGridIndex.set(gridNode, node);
    return node;
  }

  for (let indexZ = 0; indexZ < divisionZ; indexZ++) {
    for (let indexY = 0; indexY < divisionY; indexY++) {
      for (let indexX = 0; indexX < divisionX; indexX++) {
        const cell = indexX + divisionX * (indexY + divisionY * indexZ);
        if (cellMask ? !cellMask[cell] : includeCell?.(indexX, indexY, indexZ) === false) {
          continue;
        }
        for (let corner = 0; corner < corners.length; corner++) {
          corners[corner] = getNode(
            indexX + (corner & 1),
            indexY + ((corner >> 1) & 1),
            indexZ + (corner >> 2)
          );
        }
        for (const [first, second, third, fourth] of CELL_TETRAHEDRA) {
          const determinant = computeTetrahedralJacobian(
            positions,
            corners[first],
            corners[second],
            corners[third],
            corners[fourth]
          );
          if (!(determinant > 0) || !Number.isFinite(determinant)) {
            throw new RangeError(
              `Structured grid cell ${cell} has a tetrahedron without a finite positive Jacobian after mapping.`
            );
          }
          elements.push(corners[first], corners[second], corners[third], corners[fourth]);
          cellOfElement.push(cell);
        }
      }
    }
  }

  return {
    mesh: createLinearTetrahedralMesh(Float64Array.from(positions), elements),
    cellOfElement: Uint32Array.from(cellOfElement),
    nodeGridIndices: Uint32Array.from(nodeGridIndices)
  };
}

function getAxisCoordinates(options: StructuredGridMeshOptions): Float64Array[] {
  const {divisions, axisCoordinates, origin = [0, 0, 0], size} = options;
  return divisions.map((division, axis) => {
    let coordinates: Float64Array;
    if (axisCoordinates) {
      coordinates = axisCoordinates[axis];
    } else {
      const span = size[axis];
      if (!(span > 0) || !Number.isFinite(span) || !Number.isFinite(origin[axis])) {
        throw new RangeError(
          `Structured grid axis ${axis} needs a finite origin and positive size.`
        );
      }
      coordinates = Float64Array.from(
        {length: division + 1},
        (_, index) => origin[axis] + span * (index / division)
      );
    }
    if (
      coordinates.length !== division + 1 ||
      coordinates.some(
        (coordinate, index) =>
          !Number.isFinite(coordinate) || (index > 0 && coordinate <= coordinates[index - 1])
      )
    ) {
      throw new RangeError(
        `Structured grid axis ${axis} needs ${division + 1} finite, strictly increasing coordinates.`
      );
    }
    return coordinates;
  });
}
