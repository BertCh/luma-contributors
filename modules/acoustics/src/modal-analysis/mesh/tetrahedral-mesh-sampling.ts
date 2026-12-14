// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {evaluateTetrahedralShapeFunctions} from '../finite-element/tetrahedral-elements';
import {
  computeTetrahedralJacobian,
  TETRAHEDRAL_EDGES,
  type TetrahedralMesh,
  validateTetrahedralMesh
} from './tetrahedral-mesh';

const BARYCENTRIC_TOLERANCE = 64 * Number.EPSILON;

/** Builds vertex-major node indices and dimensionless interpolation weights for xyz samples in
 * metres. Each sample has elementNodeCount entries. Exterior samples project onto the closest
 * tetrahedron; mesh nodes (including unambiguous Float32 copies) receive an exact unit weight. */
export function computeTetrahedralMeshSamples(
  mesh: TetrahedralMesh,
  positions: Float32Array | Float64Array
): {nodeIndices: Uint32Array; weights: Float64Array} {
  const {elementNodeCount, elements, nodePositions, nodeCount, elementCount} = mesh;
  validateTetrahedralMesh(mesh);
  if (positions.length % 3 !== 0 || !positions.every(Number.isFinite)) {
    throw new RangeError('Sampling positions must contain finite xyz triples in metres.');
  }
  const sampleCount = positions.length / 3;
  const nodeIndices = new Uint32Array(sampleCount * elementNodeCount);
  const weights = new Float64Array(nodeIndices.length);
  if (sampleCount === 0) {
    return {nodeIndices, weights};
  }
  if (elementCount === 0) {
    throw new RangeError('Sampling requires at least one tetrahedron.');
  }

  const sampledNodes =
    positions instanceof Float32Array ? Float32Array.from(nodePositions) : nodePositions;
  const sortedNodes = Uint32Array.from({length: nodeCount}, (_, node) => node);
  sortedNodes.sort(
    (first, second) =>
      sampledNodes[3 * first] - sampledNodes[3 * second] ||
      sampledNodes[3 * first + 1] - sampledNodes[3 * second + 1] ||
      sampledNodes[3 * first + 2] - sampledNodes[3 * second + 2]
  );

  const gradients = new Float64Array(elementCount * 12);
  const bounds = new Float64Array(elementCount * 6);
  const minimum = new Float64Array(3).fill(Infinity);
  const maximum = new Float64Array(3).fill(-Infinity);
  const averageSpan = new Float64Array(3);
  for (let element = 0; element < elementCount; element++) {
    const offset = element * elementNodeCount;
    const first = elements[offset];
    const second = elements[offset + 1];
    const third = elements[offset + 2];
    const fourth = elements[offset + 3];
    const determinant = computeTetrahedralJacobian(
      nodePositions,
      first,
      second,
      third,
      fourth,
      gradients,
      12 * element
    );
    if (!(determinant > 0) || !Number.isFinite(determinant)) {
      throw new RangeError(`Tetrahedron ${element} needs a finite positive Jacobian.`);
    }
    for (let axis = 0; axis < 3; axis++) {
      const firstCoordinate = nodePositions[3 * first + axis];
      const secondCoordinate = nodePositions[3 * second + axis];
      const thirdCoordinate = nodePositions[3 * third + axis];
      const fourthCoordinate = nodePositions[3 * fourth + axis];
      const lower = Math.min(firstCoordinate, secondCoordinate, thirdCoordinate, fourthCoordinate);
      const upper = Math.max(firstCoordinate, secondCoordinate, thirdCoordinate, fourthCoordinate);
      bounds[6 * element + axis] = lower;
      bounds[6 * element + 3 + axis] = upper;
      minimum[axis] = Math.min(minimum[axis], lower);
      maximum[axis] = Math.max(maximum[axis], upper);
      averageSpan[axis] += (upper - lower) / elementCount;
    }
  }

  const divisions = new Int32Array(3);
  const cellSizes = new Float64Array(3);
  for (let axis = 0; axis < 3; axis++) {
    const span = maximum[axis] - minimum[axis];
    divisions[axis] = Math.min(64, Math.max(1, Math.round(span / averageSpan[axis])));
    cellSizes[axis] = span / divisions[axis];
  }
  const [countX, countY, countZ] = divisions;
  const rowStride = countX;
  const layerStride = countX * countY;
  const cells: (number[] | undefined)[] = new Array(layerStride * countZ);
  function getCellCoordinate(value: number, axis: number): number {
    return Math.max(
      0,
      Math.min(divisions[axis] - 1, Math.floor((value - minimum[axis]) / cellSizes[axis]))
    );
  }
  for (let element = 0; element < elementCount; element++) {
    const offset = 6 * element;
    const endX = getCellCoordinate(bounds[offset + 3], 0);
    const endY = getCellCoordinate(bounds[offset + 4], 1);
    const endZ = getCellCoordinate(bounds[offset + 5], 2);
    for (let cellZ = getCellCoordinate(bounds[offset + 2], 2); cellZ <= endZ; cellZ++) {
      for (let cellY = getCellCoordinate(bounds[offset + 1], 1); cellY <= endY; cellY++) {
        for (let cellX = getCellCoordinate(bounds[offset], 0); cellX <= endX; cellX++) {
          const cell = cellZ * layerStride + cellY * rowStride + cellX;
          cells[cell] ??= [];
          cells[cell].push(element);
        }
      }
    }
  }

  const visited = new Int32Array(elementCount).fill(-1);
  const barycentric = new Float64Array(4);
  const bestBarycentric = new Float64Array(4);
  const shapeWeights = new Float64Array(elementNodeCount);
  const point = new Float64Array(3);
  const center = new Int32Array(3);
  const lower = new Int32Array(3);
  const upper = new Int32Array(3);
  const maximumRing = Math.max(countX, countY, countZ);
  for (let sample = 0; sample < sampleCount; sample++) {
    const output = sample * elementNodeCount;
    const x = positions[3 * sample];
    const y = positions[3 * sample + 1];
    const z = positions[3 * sample + 2];
    const exactNode = findExactNode(sampledNodes, sortedNodes, x, y, z);
    if (exactNode >= 0) {
      nodeIndices[output] = exactNode;
      weights[output] = 1;
      continue;
    }
    point[0] = x;
    point[1] = y;
    point[2] = z;
    for (let axis = 0; axis < 3; axis++) {
      center[axis] = getCellCoordinate(point[axis], axis);
    }

    let bestDistance = Infinity;
    let bestElement = -1;
    for (let ring = 0; ring < maximumRing; ring++) {
      for (let axis = 0; axis < 3; axis++) {
        lower[axis] = Math.max(0, center[axis] - ring);
        upper[axis] = Math.min(divisions[axis] - 1, center[axis] + ring);
      }
      for (let cellZ = lower[2]; cellZ <= upper[2] && bestDistance > 0; cellZ++) {
        for (let cellY = lower[1]; cellY <= upper[1] && bestDistance > 0; cellY++) {
          for (let cellX = lower[0]; cellX <= upper[0] && bestDistance > 0; cellX++) {
            if (
              Math.max(
                Math.abs(cellX - center[0]),
                Math.abs(cellY - center[1]),
                Math.abs(cellZ - center[2])
              ) !== ring
            ) {
              continue;
            }
            const candidates = cells[cellZ * layerStride + cellY * rowStride + cellX];
            if (!candidates) {
              continue;
            }
            for (const element of candidates) {
              if (visited[element] === sample) {
                continue;
              }
              visited[element] = sample;
              const boxOffset = 6 * element;
              const distanceX = Math.max(0, bounds[boxOffset] - x, x - bounds[boxOffset + 3]);
              const distanceY = Math.max(0, bounds[boxOffset + 1] - y, y - bounds[boxOffset + 4]);
              const distanceZ = Math.max(0, bounds[boxOffset + 2] - z, z - bounds[boxOffset + 5]);
              if (distanceX ** 2 + distanceY ** 2 + distanceZ ** 2 >= bestDistance) {
                continue;
              }
              const offset = element * elementNodeCount;
              const origin = 3 * elements[offset];
              const gradientOffset = 12 * element;
              evaluateBarycentric(
                x - nodePositions[origin],
                y - nodePositions[origin + 1],
                z - nodePositions[origin + 2],
                gradients,
                gradientOffset,
                barycentric
              );
              if (
                Math.min(barycentric[0], barycentric[1], barycentric[2], barycentric[3]) >=
                -BARYCENTRIC_TOLERANCE
              ) {
                bestBarycentric.set(barycentric);
                bestElement = element;
                bestDistance = 0;
                break;
              }
              const distance = projectOntoTetrahedron(
                mesh,
                offset,
                point,
                gradients,
                gradientOffset,
                barycentric,
                bestBarycentric,
                bestDistance
              );
              if (distance < bestDistance) {
                bestDistance = distance;
                bestElement = element;
              }
            }
          }
        }
      }

      let unvisitedDistance = Infinity;
      for (let axis = 0; axis < 3; axis++) {
        if (lower[axis] > 0) {
          unvisitedDistance = Math.min(
            unvisitedDistance,
            point[axis] - (minimum[axis] + lower[axis] * cellSizes[axis])
          );
        }
        if (upper[axis] < divisions[axis] - 1) {
          unvisitedDistance = Math.min(
            unvisitedDistance,
            minimum[axis] + (upper[axis] + 1) * cellSizes[axis] - point[axis]
          );
        }
      }
      if (bestDistance <= Math.max(0, unvisitedDistance) ** 2) {
        break;
      }
    }
    evaluateTetrahedralShapeFunctions(bestBarycentric, shapeWeights, elementNodeCount);
    const elementOffset = bestElement * elementNodeCount;
    for (let node = 0; node < elementNodeCount; node++) {
      weights[output + node] = shapeWeights[node];
      nodeIndices[output + node] = elements[elementOffset + node];
    }
  }
  return {nodeIndices, weights};
}

function findExactNode(
  positions: Float32Array | Float64Array,
  sorted: Uint32Array,
  x: number,
  y: number,
  z: number
): number {
  let start = 0;
  let end = sorted.length;
  while (start < end) {
    const middle = Math.floor((start + end) / 2);
    const offset = 3 * sorted[middle];
    const difference =
      positions[offset] - x || positions[offset + 1] - y || positions[offset + 2] - z;
    if (difference < 0) {
      start = middle + 1;
    } else {
      end = middle;
    }
  }
  const node = sorted[start];
  const next = sorted[start + 1];
  if (
    positions[3 * node] !== x ||
    positions[3 * node + 1] !== y ||
    positions[3 * node + 2] !== z ||
    (positions[3 * next] === x && positions[3 * next + 1] === y && positions[3 * next + 2] === z)
  ) {
    return -1;
  }
  return node;
}

function evaluateBarycentric(
  x: number,
  y: number,
  z: number,
  gradients: Float64Array,
  offset: number,
  result: Float64Array
): void {
  result[0] = 1;
  for (let corner = 1; corner < 4; corner++) {
    const gradient = offset + 3 * corner;
    result[corner] =
      x * gradients[gradient] + y * gradients[gradient + 1] + z * gradients[gradient + 2];
    result[0] -= result[corner];
  }
}

function projectOntoTetrahedron(
  mesh: TetrahedralMesh,
  offset: number,
  point: Float64Array,
  gradients: Float64Array,
  gradientOffset: number,
  barycentric: Float64Array,
  bestBarycentric: Float64Array,
  bestDistance: number
): number {
  // Closest point is either the orthogonal projection inside a face or on an edge.
  for (let face = 0; face < 4; face++) {
    if (barycentric[face] >= 0) {
      continue;
    }
    const gradient = gradientOffset + 3 * face;
    const normalX = gradients[gradient];
    const normalY = gradients[gradient + 1];
    const normalZ = gradients[gradient + 2];
    const normalSquared = normalX ** 2 + normalY ** 2 + normalZ ** 2;
    const distance = barycentric[face] ** 2 / normalSquared;
    if (distance >= bestDistance) {
      continue;
    }
    const scale = barycentric[face] / normalSquared;
    let inside = true;
    for (let corner = 0; corner < 4; corner++) {
      const component = gradientOffset + 3 * corner;
      const projected =
        barycentric[corner] -
        scale *
          (normalX * gradients[component] +
            normalY * gradients[component + 1] +
            normalZ * gradients[component + 2]);
      inside &&= corner === face || projected >= -BARYCENTRIC_TOLERANCE;
    }
    if (inside) {
      for (let corner = 0; corner < 4; corner++) {
        const component = gradientOffset + 3 * corner;
        bestBarycentric[corner] =
          corner === face
            ? 0
            : barycentric[corner] -
              scale *
                (normalX * gradients[component] +
                  normalY * gradients[component + 1] +
                  normalZ * gradients[component + 2]);
      }
      bestDistance = distance;
    }
  }

  const {elements, nodePositions} = mesh;
  for (const [first, second] of TETRAHEDRAL_EDGES) {
    const start = 3 * elements[offset + first];
    const end = 3 * elements[offset + second];
    const edgeX = nodePositions[end] - nodePositions[start];
    const edgeY = nodePositions[end + 1] - nodePositions[start + 1];
    const edgeZ = nodePositions[end + 2] - nodePositions[start + 2];
    const x = point[0] - nodePositions[start];
    const y = point[1] - nodePositions[start + 1];
    const z = point[2] - nodePositions[start + 2];
    const fraction = Math.max(
      0,
      Math.min(1, (x * edgeX + y * edgeY + z * edgeZ) / (edgeX ** 2 + edgeY ** 2 + edgeZ ** 2))
    );
    const distance =
      (x - fraction * edgeX) ** 2 + (y - fraction * edgeY) ** 2 + (z - fraction * edgeZ) ** 2;
    if (distance < bestDistance) {
      bestBarycentric.fill(0);
      bestBarycentric[first] = 1 - fraction;
      bestBarycentric[second] = fraction;
      bestDistance = distance;
    }
  }
  return bestDistance;
}
