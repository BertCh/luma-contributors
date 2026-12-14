// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Conforming straight-sided tetrahedral mesh, with positively oriented corner order. */
export interface TetrahedralMesh {
  /** Packed xyz coordinates in metres. */
  nodePositions: Float64Array;
  nodeCount: number;
  elementNodeCount: 4 | 10;
  /** Corners 0–3 followed, for T10, by midpoint nodes on edges 01, 12, 02, 03, 13, 23. */
  elements: Uint32Array;
  elementCount: number;
  /** Outward-oriented boundary triangles, three corner-node indices per triangle. */
  boundaryTriangles: Uint32Array;
}

/** Local corner indices for the six quadratic edge nodes, in connectivity order. @internal */
export const TETRAHEDRAL_EDGES = [
  [0, 1],
  [1, 2],
  [0, 2],
  [0, 3],
  [1, 3],
  [2, 3]
] as const;

const OUTWARD_FACES = [
  [1, 2, 3],
  [0, 3, 2],
  [0, 1, 3],
  [0, 2, 1]
] as const;

/** Returns the signed Jacobian determinant in m³ and optionally writes four ∇λ vectors in m⁻¹. @internal */
export function computeTetrahedralJacobian(
  positions: ArrayLike<number>,
  first: number,
  second: number,
  third: number,
  fourth: number,
  gradients?: Float64Array,
  offset = 0
): number {
  const origin = 3 * first;
  const secondOffset = 3 * second;
  const thirdOffset = 3 * third;
  const fourthOffset = 3 * fourth;
  const edgeXx = positions[secondOffset] - positions[origin];
  const edgeXy = positions[secondOffset + 1] - positions[origin + 1];
  const edgeXz = positions[secondOffset + 2] - positions[origin + 2];
  const edgeYx = positions[thirdOffset] - positions[origin];
  const edgeYy = positions[thirdOffset + 1] - positions[origin + 1];
  const edgeYz = positions[thirdOffset + 2] - positions[origin + 2];
  const edgeZx = positions[fourthOffset] - positions[origin];
  const edgeZy = positions[fourthOffset + 1] - positions[origin + 1];
  const edgeZz = positions[fourthOffset + 2] - positions[origin + 2];
  const cofactorX = edgeYy * edgeZz - edgeYz * edgeZy;
  const cofactorY = edgeYz * edgeZx - edgeYx * edgeZz;
  const cofactorZ = edgeYx * edgeZy - edgeYy * edgeZx;
  const determinant = edgeXx * cofactorX + edgeXy * cofactorY + edgeXz * cofactorZ;
  if (gradients) {
    gradients[offset + 3] = cofactorX / determinant;
    gradients[offset + 4] = cofactorY / determinant;
    gradients[offset + 5] = cofactorZ / determinant;
    gradients[offset + 6] = (edgeZy * edgeXz - edgeZz * edgeXy) / determinant;
    gradients[offset + 7] = (edgeZz * edgeXx - edgeZx * edgeXz) / determinant;
    gradients[offset + 8] = (edgeZx * edgeXy - edgeZy * edgeXx) / determinant;
    gradients[offset + 9] = (edgeXy * edgeYz - edgeXz * edgeYy) / determinant;
    gradients[offset + 10] = (edgeXz * edgeYx - edgeXx * edgeYz) / determinant;
    gradients[offset + 11] = (edgeXx * edgeYy - edgeXy * edgeYx) / determinant;
    for (let component = 0; component < 3; component++) {
      gradients[offset + component] =
        -gradients[offset + 3 + component] -
        gradients[offset + 6 + component] -
        gradients[offset + 9 + component];
    }
  }
  return determinant;
}

/** Validates packed mesh dimensions and in-range connectivity for positions in metres. @internal */
export function validateTetrahedralMesh(mesh: TetrahedralMesh): void {
  const {nodeCount, nodePositions, elementCount, elementNodeCount, elements} = mesh;
  if (
    !Number.isSafeInteger(nodeCount) ||
    nodeCount < 0 ||
    nodePositions.length !== 3 * nodeCount ||
    !Number.isSafeInteger(elementCount) ||
    elementCount < 0 ||
    (elementNodeCount !== 4 && elementNodeCount !== 10) ||
    elements.length !== elementCount * elementNodeCount ||
    !nodePositions.every(Number.isFinite)
  ) {
    throw new RangeError(
      'Tetrahedral mesh needs finite xyz positions and matching element counts.'
    );
  }
  for (const node of elements) {
    if (node >= nodeCount) {
      throw new RangeError('Tetrahedral element node index is out of range.');
    }
  }
  if (elementNodeCount === 10) {
    for (let offset = 0; offset < elements.length; offset += elementNodeCount) {
      for (let edgeIndex = 0; edgeIndex < TETRAHEDRAL_EDGES.length; edgeIndex++) {
        const [first, second] = TETRAHEDRAL_EDGES[edgeIndex];
        for (let component = 0; component < 3; component++) {
          const start = nodePositions[3 * elements[offset + first] + component];
          const end = nodePositions[3 * elements[offset + second] + component];
          const middle = nodePositions[3 * elements[offset + 4 + edgeIndex] + component];
          const tolerance = 16 * Number.EPSILON * Math.max(Math.abs(start), Math.abs(end));
          if (Math.abs(middle - (start / 2 + end / 2)) > tolerance) {
            throw new RangeError(
              'T10 nodes must lie at the edge midpoints of straight-sided elements.'
            );
          }
        }
      }
    }
  }
}

/** Returns an orientation-independent key for two zero-based node indices. @internal */
export function getTetrahedralEdgeKey(first: number, second: number): string {
  return first < second ? `${first}:${second}` : `${second}:${first}`;
}

/** Adds one positively oriented T4 using packed positions in metres. @internal */
export function appendTetrahedron(
  positions: ArrayLike<number>,
  elements: number[],
  first: number,
  second: number,
  third: number,
  fourth: number
): void {
  const determinant = computeTetrahedralJacobian(positions, first, second, third, fourth);
  if (determinant === 0 || !Number.isFinite(determinant)) {
    throw new RangeError('Mesh generator encountered a degenerate tetrahedron.');
  }
  if (determinant > 0) {
    elements.push(first, second, third, fourth);
  } else {
    elements.push(first, third, second, fourth);
  }
}

/** Splits a triangular prism in metres, with corresponding vertices in the same global base order.
 * Each side diagonal runs from the smaller base index to the larger index on the other layer.
 * An edge of the extrusion may collapse at the axis of revolution. @internal */
export function appendTetrahedralPrism(
  positions: ArrayLike<number>,
  elements: number[],
  first: number,
  second: number,
  third: number,
  nextFirst: number,
  nextSecond: number,
  nextThird: number
): void {
  if (third !== nextThird) {
    appendTetrahedron(positions, elements, first, second, third, nextThird);
  }
  if (second !== nextSecond) {
    appendTetrahedron(positions, elements, first, second, nextSecond, nextThird);
  }
  if (first !== nextFirst) {
    appendTetrahedron(positions, elements, first, nextFirst, nextSecond, nextThird);
  }
}

/** Checks an integer subdivision count against the supplied minimum. @internal */
export function validateMeshDivisions(count: number, name: string, minimum = 1): void {
  if (!Number.isSafeInteger(count) || count < minimum) {
    throw new RangeError(`${name} must be an integer at least ${minimum}.`);
  }
}

/** Packs generated T4 connectivity and extracts the outward boundary for xyz positions in metres. @internal */
export function createLinearTetrahedralMesh(
  nodePositions: Float64Array,
  elementNodes: number[]
): TetrahedralMesh {
  const mesh: TetrahedralMesh = {
    nodePositions,
    nodeCount: nodePositions.length / 3,
    elementNodeCount: 4,
    elements: Uint32Array.from(elementNodes),
    elementCount: elementNodes.length / 4,
    boundaryTriangles: new Uint32Array(0)
  };
  mesh.boundaryTriangles = extractBoundarySurface(mesh);
  return mesh;
}

/** Computes total straight-sided volume in cubic metres. */
export function computeTetrahedralMeshVolume(mesh: TetrahedralMesh): number {
  const {nodePositions, elements, elementNodeCount} = mesh;
  let volume = 0;
  for (let offset = 0; offset < elements.length; offset += elementNodeCount) {
    volume +=
      Math.abs(
        computeTetrahedralJacobian(
          nodePositions,
          elements[offset],
          elements[offset + 1],
          elements[offset + 2],
          elements[offset + 3]
        )
      ) / 6;
  }
  return volume;
}

/** Extracts the corner indices of faces owned by one tetrahedron, wound outward. */
export function extractBoundarySurface(mesh: TetrahedralMesh): Uint32Array {
  const {elements, elementNodeCount, nodePositions} = mesh;
  const faces = new Map<string, readonly [number, number, number] | null>();
  for (let offset = 0; offset < elements.length; offset += elementNodeCount) {
    const flipped =
      computeTetrahedralJacobian(
        nodePositions,
        elements[offset],
        elements[offset + 1],
        elements[offset + 2],
        elements[offset + 3]
      ) < 0;
    for (const [first, second, third] of OUTWARD_FACES) {
      const start = elements[offset + first];
      const middle = elements[offset + second];
      const end = elements[offset + third];
      const least = Math.min(start, middle, end);
      const greatest = Math.max(start, middle, end);
      const median = Math.max(Math.min(start, middle), Math.min(Math.max(start, middle), end));
      const key = `${least}:${median}:${greatest}`;
      const previous = faces.get(key);
      if (previous === null) {
        throw new RangeError('A tetrahedral face is shared by more than two elements.');
      }
      faces.set(key, previous ? null : flipped ? [start, end, middle] : [start, middle, end]);
    }
  }
  const boundary: number[] = [];
  for (const face of faces.values()) {
    if (face) {
      boundary.push(...face);
    }
  }
  return Uint32Array.from(boundary);
}

/** Adds a shared node at each unique edge midpoint, preserving original indices and metres. */
export function convertToQuadraticTetrahedralMesh(mesh: TetrahedralMesh): TetrahedralMesh {
  if (mesh.elementNodeCount === 10) {
    return mesh;
  }
  validateTetrahedralMesh(mesh);
  const positions = Array.from(mesh.nodePositions);
  const elements = new Uint32Array(10 * mesh.elementCount);
  const edgeNodes = new Map<string, number>();
  for (let elementIndex = 0; elementIndex < mesh.elementCount; elementIndex++) {
    const source = 4 * elementIndex;
    const target = 10 * elementIndex;
    for (let corner = 0; corner < 4; corner++) {
      elements[target + corner] = mesh.elements[source + corner];
    }
    for (let edgeIndex = 0; edgeIndex < TETRAHEDRAL_EDGES.length; edgeIndex++) {
      const [first, second] = TETRAHEDRAL_EDGES[edgeIndex];
      const start = elements[target + first];
      const end = elements[target + second];
      const key = getTetrahedralEdgeKey(start, end);
      let midpoint = edgeNodes.get(key);
      if (midpoint === undefined) {
        midpoint = positions.length / 3;
        edgeNodes.set(key, midpoint);
        for (let component = 0; component < 3; component++) {
          positions.push(positions[3 * start + component] / 2 + positions[3 * end + component] / 2);
        }
      }
      elements[target + 4 + edgeIndex] = midpoint;
    }
  }
  return {
    ...mesh,
    nodeCount: positions.length / 3,
    nodePositions: Float64Array.from(positions),
    elementNodeCount: 10,
    elements
  };
}

/** Writes corner and, for T10, edge node indices per outward boundary face. @internal */
export function getTetrahedralBoundaryFaceNodes(mesh: TetrahedralMesh): Uint32Array {
  const {boundaryTriangles, elements, elementNodeCount, nodeCount} = mesh;
  if (boundaryTriangles.length % 3 !== 0 || boundaryTriangles.some(node => node >= nodeCount)) {
    throw new RangeError('Boundary triangles must contain triples of valid corner indices.');
  }
  if (elementNodeCount === 4) {
    return boundaryTriangles;
  }
  const edgeNodes = new Map<string, number>();
  for (let offset = 0; offset < elements.length; offset += elementNodeCount) {
    for (let edgeIndex = 0; edgeIndex < TETRAHEDRAL_EDGES.length; edgeIndex++) {
      const [first, second] = TETRAHEDRAL_EDGES[edgeIndex];
      const key = getTetrahedralEdgeKey(elements[offset + first], elements[offset + second]);
      edgeNodes.set(key, elements[offset + 4 + edgeIndex]);
    }
  }
  const faceNodes = new Uint32Array(2 * boundaryTriangles.length);
  for (let offset = 0; offset < boundaryTriangles.length; offset += 3) {
    const first = boundaryTriangles[offset];
    const second = boundaryTriangles[offset + 1];
    const third = boundaryTriangles[offset + 2];
    faceNodes[2 * offset] = first;
    faceNodes[2 * offset + 1] = second;
    faceNodes[2 * offset + 2] = third;
    faceNodes[2 * offset + 3] = getBoundaryEdgeNode(edgeNodes, first, second);
    faceNodes[2 * offset + 4] = getBoundaryEdgeNode(edgeNodes, second, third);
    faceNodes[2 * offset + 5] = getBoundaryEdgeNode(edgeNodes, first, third);
  }
  return faceNodes;
}

function getBoundaryEdgeNode(
  edgeNodes: Map<string, number>,
  first: number,
  second: number
): number {
  const node = edgeNodes.get(getTetrahedralEdgeKey(first, second));
  if (node === undefined) {
    throw new RangeError('Boundary triangle edge is absent from the tetrahedral elements.');
  }
  return node;
}

/** Writes the oriented triangle cross product (twice area, in m²) to xyz scratch. @internal */
export function computeBoundaryTriangleCrossProduct(
  positions: Float64Array,
  start: number,
  middle: number,
  end: number,
  cross: Float64Array
): void {
  const edgeX = positions[3 * middle] - positions[3 * start];
  const edgeY = positions[3 * middle + 1] - positions[3 * start + 1];
  const edgeZ = positions[3 * middle + 2] - positions[3 * start + 2];
  const otherX = positions[3 * end] - positions[3 * start];
  const otherY = positions[3 * end + 1] - positions[3 * start + 1];
  const otherZ = positions[3 * end + 2] - positions[3 * start + 2];
  cross[0] = edgeY * otherZ - edgeZ * otherY;
  cross[1] = edgeZ * otherX - edgeX * otherZ;
  cross[2] = edgeX * otherY - edgeY * otherX;
}

/** Returns packed xyz unit normals weighted by incident boundary face area, with zero for interior nodes. */
export function computeBoundaryNodeNormals(mesh: TetrahedralMesh): Float32Array {
  const faceNodes = getTetrahedralBoundaryFaceNodes(mesh);
  const faceNodeCount = mesh.elementNodeCount === 4 ? 3 : 6;
  const sums = new Float64Array(3 * mesh.nodeCount);
  const cross = new Float64Array(3);
  for (let offset = 0; offset < faceNodes.length; offset += faceNodeCount) {
    computeBoundaryTriangleCrossProduct(
      mesh.nodePositions,
      faceNodes[offset],
      faceNodes[offset + 1],
      faceNodes[offset + 2],
      cross
    );
    for (let corner = 0; corner < faceNodeCount; corner++) {
      const node = 3 * faceNodes[offset + corner];
      sums[node] += cross[0];
      sums[node + 1] += cross[1];
      sums[node + 2] += cross[2];
    }
  }
  const normals = new Float32Array(sums.length);
  for (let offset = 0; offset < sums.length; offset += 3) {
    const length = Math.hypot(sums[offset], sums[offset + 1], sums[offset + 2]);
    if (length > 0) {
      normals[offset] = sums[offset] / length;
      normals[offset + 1] = sums[offset + 1] / length;
      normals[offset + 2] = sums[offset + 2] / length;
    }
  }
  return normals;
}
