// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {WAVE_CELL_SOLID, type WaveSpatialGrid3D} from './wave-equation-3d-types';

/** Indexed triangle mesh in model space, with positions in metres. */
export interface TriangleMesh3D {
  /** Packed xyz vertex positions in metres. */
  positions: Float32Array | Float64Array | readonly number[];
  /** Three vertex indices per triangle. Voxelization requires a watertight surface. */
  indices: Uint32Array | Uint16Array | readonly number[];
  /** Optional affine model-to-world matrix, column major (Matrix4 layout). */
  transform?: readonly number[];
}

/** Centre-sampled occupancy and surface geometry on a cubic grid. */
export interface VoxelizedSolid3D {
  /** Copy of the grid, including its origin in metres. */
  grid: WaveSpatialGrid3D;
  /** One byte per cell (1 for solid, 0 for air), including any existing target occupancy. */
  solid: Uint8Array;
  /** Number of occupied cells in the combined mask. */
  solidCellCount: number;
  /** Combined occupied cell count times the cell volume, in m³. */
  solidVolume: number;
  /** Absolute signed volume of the complete transformed input mesh, in m³. */
  meshVolume: number;
  /** Air-side surface of the combined mask. */
  surface: VoxelSurfaceCells3D;
}

/** In-grid air cells that share at least one face with a solid cell. */
export interface VoxelSurfaceCells3D {
  /** Cell indices in ascending order. */
  cellIndices: Uint32Array;
  /** Packed xyz unit normals pointing from solid to air. Zero if opposing faces cancel. */
  normals: Float32Array;
  /** Number of solid face neighbours per listed cell (1 to 6). */
  exposedFaceCounts: Uint8Array;
  /**
   * Staircase area in m². Each exposed face contributes h². The staircase overestimates
   * smooth curved area, by about 1.5× on average for a sphere, from the local area
   * multiplier |normalX| + |normalY| + |normalZ|.
   */
  exposedArea: number;
}

/**
 * Voxelizes a watertight triangle mesh using centre samples and +z ray parity. Non-manifold
 * meshes can give parity errors. Use consistent winding for the signed mesh volume.
 * The projected top-left rule assigns shared edges and vertices half-open ownership.
 * Along z, only crossings strictly below a cell centre contribute to parity.
 * Supply `options.target` to OR into an existing mask with the same grid layout.
 *
 * After transforming vertices, the work is O(T + T·c̄ + Nx·Ny·k log k + N), where c̄ is the
 * mean number of columns per triangle bounding box, k describes crossings per column,
 * and N is the number of cells. One reusable crossing buffer is sized to the largest bin.
 */
export function voxelizeTriangleMesh(
  mesh: TriangleMesh3D,
  grid: WaveSpatialGrid3D,
  options?: {target?: Uint8Array}
): VoxelizedSolid3D {
  const cellCount = getGridCellCount(grid, 'voxelizeTriangleMesh');
  const {cellCountX, cellCountY, cellCountZ, cellSize, origin} = grid;
  const solid = options?.target ?? new Uint8Array(cellCount);
  if (solid.length !== cellCount) {
    throw new RangeError('voxelizeTriangleMesh target length must equal the grid cell count');
  }
  const positions = transformMeshPositions(mesh);
  const meshVolume = computeMeshVolume(positions, mesh.indices);
  // Work in grid coordinates so the ray origin in each column is an integer (x, y).
  for (let offset = 0; offset < positions.length; offset += 3) {
    positions[offset] = (positions[offset] - origin[0]) / cellSize;
    positions[offset + 1] = (positions[offset + 1] - origin[1]) / cellSize;
    positions[offset + 2] = (positions[offset + 2] - origin[2]) / cellSize;
  }
  const triangles = Uint32Array.from(mesh.indices);
  const {columnOffsets, columnTriangles, crossings} = binProjectedTriangles(
    positions,
    triangles,
    cellCountX,
    cellCountY
  );
  const planeSize = cellCountX * cellCountY;
  for (let y = 0; y < cellCountY; y++) {
    for (let x = 0; x < cellCountX; x++) {
      const column = x + cellCountX * y;
      let crossingCount = 0;
      for (let entry = columnOffsets[column]; entry < columnOffsets[column + 1]; entry++) {
        const triangle = columnTriangles[entry];
        const first = 3 * triangles[triangle];
        const second = 3 * triangles[triangle + 1];
        const third = 3 * triangles[triangle + 2];
        const firstWeight = evaluateEdge(positions, second, third, x, y);
        const secondWeight = evaluateEdge(positions, third, first, x, y);
        const thirdWeight = evaluateEdge(positions, first, second, x, y);
        if (
          acceptsEdge(positions, second, third, firstWeight) &&
          acceptsEdge(positions, third, first, secondWeight) &&
          acceptsEdge(positions, first, second, thirdWeight)
        ) {
          // The signed subtriangle areas are the unnormalized barycentric coordinates.
          crossings[crossingCount++] =
            (firstWeight * positions[first + 2] +
              secondWeight * positions[second + 2] +
              thirdWeight * positions[third + 2]) /
            (firstWeight + secondWeight + thirdWeight);
        }
      }
      if (crossingCount === 0) continue;
      sortCrossings(crossings, crossingCount);
      let crossingIndex = 0;
      for (let z = 0; z < cellCountZ; z++) {
        while (crossingIndex < crossingCount && crossings[crossingIndex] < z) crossingIndex++;
        if (crossingIndex % 2 !== 0) solid[column + planeSize * z] |= 1;
      }
    }
  }
  const {solidCellCount, surface} = collectSurfaceCells(solid, grid);
  return {
    grid: {cellCountX, cellCountY, cellCountZ, cellSize, origin: [origin[0], origin[1], origin[2]]},
    solid,
    solidCellCount,
    solidVolume: solidCellCount * cellSize ** 3,
    meshVolume,
    surface
  };
}

/** Sets the solid material ID in each occupied cell of the same grid. */
export function applySolidToCellMaterials(cellMaterials: Uint32Array, solid: Uint8Array): void {
  if (cellMaterials.length !== solid.length) {
    throw new RangeError('applySolidToCellMaterials cellMaterials and solid lengths must match');
  }
  for (let cellIndex = 0; cellIndex < solid.length; cellIndex++) {
    if (solid[cellIndex]) cellMaterials[cellIndex] = WAVE_CELL_SOLID;
  }
}

/** Creates one material ID per grid cell, using air material 1 by default. */
export function createCellMaterials3D(grid: WaveSpatialGrid3D, material = 1): Uint32Array {
  return new Uint32Array(getGridCellCount(grid, 'createCellMaterials3D')).fill(material);
}

/** Sets the material ID on the air side, where the solver reads the obstacle's face impedance. */
export function assignSurfaceMaterial3D(
  cellMaterials: Uint32Array,
  surface: VoxelSurfaceCells3D,
  material: number
): void {
  const {cellIndices} = surface;
  if (cellIndices.length > 0 && cellIndices[cellIndices.length - 1] >= cellMaterials.length) {
    throw new RangeError('assignSurfaceMaterial3D surface indices must fit within cellMaterials');
  }
  for (let slot = 0; slot < cellIndices.length; slot++) {
    cellMaterials[cellIndices[slot]] = material;
  }
}

/**
 * Samples each world-space triangle at its centroid (m), with its area (m²) and unit normal.
 * Counter-clockwise winding as viewed from outside gives outward normals. Degenerate triangles
 * have zero area and a zero normal.
 */
export function createTriangleSurfaceSamples(mesh: TriangleMesh3D): {
  positions: Float32Array;
  normals: Float32Array;
  areas: Float32Array;
  sampleCount: number;
} {
  const vertices = transformMeshPositions(mesh);
  const {indices, transform} = mesh;
  const sampleCount = indices.length / 3;
  const positions = new Float32Array(indices.length);
  const normals = new Float32Array(indices.length);
  const areas = new Float32Array(sampleCount);
  // cross(Lu, Lv) = det(L) L⁻ᵀ cross(u, v). Correct the sign for a reflection so the
  // normal follows the inverse-transpose rule, while the cross magnitude gives world area.
  const orientation = transform && computeTransformDeterminant(transform) < 0 ? -1 : 1;
  for (let offset = 0; offset < indices.length; offset += 3) {
    const first = 3 * indices[offset];
    const second = 3 * indices[offset + 1];
    const third = 3 * indices[offset + 2];
    const firstEdgeX = vertices[second] - vertices[first];
    const firstEdgeY = vertices[second + 1] - vertices[first + 1];
    const firstEdgeZ = vertices[second + 2] - vertices[first + 2];
    const secondEdgeX = vertices[third] - vertices[first];
    const secondEdgeY = vertices[third + 1] - vertices[first + 1];
    const secondEdgeZ = vertices[third + 2] - vertices[first + 2];
    const normalX = firstEdgeY * secondEdgeZ - firstEdgeZ * secondEdgeY;
    const normalY = firstEdgeZ * secondEdgeX - firstEdgeX * secondEdgeZ;
    const normalZ = firstEdgeX * secondEdgeY - firstEdgeY * secondEdgeX;
    const doubleArea = Math.hypot(normalX, normalY, normalZ);
    positions[offset] = vertices[first] + (firstEdgeX + secondEdgeX) / 3;
    positions[offset + 1] = vertices[first + 1] + (firstEdgeY + secondEdgeY) / 3;
    positions[offset + 2] = vertices[first + 2] + (firstEdgeZ + secondEdgeZ) / 3;
    areas[offset / 3] = doubleArea / 2;
    if (doubleArea > 0) {
      const normalScale = orientation / doubleArea;
      normals[offset] = normalX * normalScale;
      normals[offset + 1] = normalY * normalScale;
      normals[offset + 2] = normalZ * normalScale;
    }
  }
  return {positions, normals, areas, sampleCount};
}

function getGridCellCount(grid: WaveSpatialGrid3D, operation: string): number {
  const {cellCountX, cellCountY, cellCountZ, cellSize, origin} = grid;
  const cellCount = cellCountX * cellCountY * cellCountZ;
  if (
    !Number.isInteger(cellCountX) ||
    cellCountX < 1 ||
    !Number.isInteger(cellCountY) ||
    cellCountY < 1 ||
    !Number.isInteger(cellCountZ) ||
    cellCountZ < 1 ||
    cellCount > 0xffffffff
  ) {
    throw new RangeError(
      `${operation} grid dimensions must be positive integers with at most 0xffffffff cells`
    );
  }
  if (!Number.isFinite(cellSize) || cellSize <= 0 || !origin.every(Number.isFinite)) {
    throw new RangeError(`${operation} grid origin and positive cellSize must be finite in metres`);
  }
  return cellCount;
}

function computeTransformDeterminant(transform: readonly number[]): number {
  return (
    transform[0] * (transform[5] * transform[10] - transform[6] * transform[9]) +
    transform[1] * (transform[6] * transform[8] - transform[4] * transform[10]) +
    transform[2] * (transform[4] * transform[9] - transform[5] * transform[8])
  );
}

function transformMeshPositions(mesh: TriangleMesh3D): Float64Array {
  const {positions, indices, transform} = mesh;
  if (positions.length % 3 !== 0 || indices.length % 3 !== 0) {
    throw new RangeError('TriangleMesh3D positions and indices must be packed in triples');
  }
  if (
    transform &&
    (transform.length !== 16 ||
      !transform.every(Number.isFinite) ||
      transform[3] !== 0 ||
      transform[7] !== 0 ||
      transform[11] !== 0 ||
      transform[15] !== 1)
  ) {
    throw new RangeError('TriangleMesh3D transform must be a finite affine 4×4 matrix');
  }
  const vertexCount = positions.length / 3;
  for (let offset = 0; offset < indices.length; offset++) {
    const vertexIndex = indices[offset];
    if (!Number.isInteger(vertexIndex) || vertexIndex < 0 || vertexIndex >= vertexCount) {
      throw new RangeError('TriangleMesh3D indices must reference existing vertices');
    }
  }
  const world = new Float64Array(positions.length);
  for (let offset = 0; offset < positions.length; offset += 3) {
    const x = positions[offset];
    const y = positions[offset + 1];
    const z = positions[offset + 2];
    world[offset] = transform
      ? transform[0] * x + transform[4] * y + transform[8] * z + transform[12]
      : x;
    world[offset + 1] = transform
      ? transform[1] * x + transform[5] * y + transform[9] * z + transform[13]
      : y;
    world[offset + 2] = transform
      ? transform[2] * x + transform[6] * y + transform[10] * z + transform[14]
      : z;
    if (
      !Number.isFinite(world[offset]) ||
      !Number.isFinite(world[offset + 1]) ||
      !Number.isFinite(world[offset + 2])
    ) {
      throw new RangeError('TriangleMesh3D transformed positions must be finite in metres');
    }
  }
  return world;
}

function computeMeshVolume(positions: Float64Array, indices: TriangleMesh3D['indices']): number {
  // Divergence theorem with vector field (x − reference)/3. Each face contributes the
  // signed volume of a tetrahedron with the reference vertex as its fourth point.
  let sixTimesVolume = 0;
  for (let offset = 0; offset < indices.length; offset += 3) {
    const first = 3 * indices[offset];
    const second = 3 * indices[offset + 1];
    const third = 3 * indices[offset + 2];
    const firstEdgeX = positions[second] - positions[first];
    const firstEdgeY = positions[second + 1] - positions[first + 1];
    const firstEdgeZ = positions[second + 2] - positions[first + 2];
    const secondEdgeX = positions[third] - positions[first];
    const secondEdgeY = positions[third + 1] - positions[first + 1];
    const secondEdgeZ = positions[third + 2] - positions[first + 2];
    sixTimesVolume +=
      (positions[first] - positions[0]) * (firstEdgeY * secondEdgeZ - firstEdgeZ * secondEdgeY) +
      (positions[first + 1] - positions[1]) *
        (firstEdgeZ * secondEdgeX - firstEdgeX * secondEdgeZ) +
      (positions[first + 2] - positions[2]) * (firstEdgeX * secondEdgeY - firstEdgeY * secondEdgeX);
  }
  return Math.abs(sixTimesVolume) / 6;
}

function evaluateEdge(
  positions: Float64Array,
  first: number,
  second: number,
  x: number,
  y: number
): number {
  // Same products in reverse order for the reversed edge, even at floating-point precision.
  return (
    (positions[first] - x) * (positions[second + 1] - y) -
    (positions[first + 1] - y) * (positions[second] - x)
  );
}

function acceptsEdge(
  positions: Float64Array,
  first: number,
  second: number,
  value: number
): boolean {
  // Projected counter-clockwise triangles include ascending and leftward horizontal edges.
  return (
    value > 0 ||
    (value === 0 &&
      (positions[first + 1] < positions[second + 1] ||
        (positions[first + 1] === positions[second + 1] && positions[first] > positions[second])))
  );
}

function binProjectedTriangles(
  positions: Float64Array,
  triangles: Uint32Array,
  width: number,
  height: number
) {
  const ranges = new Uint32Array((triangles.length / 3) * 4);
  const nextEntries = new Uint32Array(width * height);
  for (let triangle = 0, range = 0; triangle < triangles.length; triangle += 3, range += 4) {
    const first = 3 * triangles[triangle];
    const second = 3 * triangles[triangle + 1];
    const third = 3 * triangles[triangle + 2];
    const area = evaluateEdge(positions, first, second, positions[third], positions[third + 1]);
    if (area === 0) continue; // The ray is parallel to this face.
    if (area < 0) {
      triangles[triangle + 1] = third / 3;
      triangles[triangle + 2] = second / 3;
    }
    const left = Math.max(
      0,
      Math.ceil(Math.min(positions[first], positions[second], positions[third]))
    );
    const right = Math.min(
      width,
      1 + Math.floor(Math.max(positions[first], positions[second], positions[third]))
    );
    const bottom = Math.max(
      0,
      Math.ceil(Math.min(positions[first + 1], positions[second + 1], positions[third + 1]))
    );
    const top = Math.min(
      height,
      1 + Math.floor(Math.max(positions[first + 1], positions[second + 1], positions[third + 1]))
    );
    if (left >= right || bottom >= top) continue;
    ranges[range] = left;
    ranges[range + 1] = right;
    ranges[range + 2] = bottom;
    ranges[range + 3] = top;
    for (let y = bottom; y < top; y++) {
      for (let x = left; x < right; x++) nextEntries[x + width * y]++;
    }
  }
  const columnOffsets = new Float64Array(nextEntries.length + 1);
  let maximumBinSize = 0;
  for (let column = 0; column < nextEntries.length; column++) {
    maximumBinSize = Math.max(maximumBinSize, nextEntries[column]);
    columnOffsets[column + 1] = columnOffsets[column] + nextEntries[column];
  }
  const columnTriangles = new Uint32Array(columnOffsets[nextEntries.length]);
  nextEntries.fill(0);
  for (let triangle = 0, range = 0; triangle < triangles.length; triangle += 3, range += 4) {
    for (let y = ranges[range + 2]; y < ranges[range + 3]; y++) {
      for (let x = ranges[range]; x < ranges[range + 1]; x++) {
        const column = x + width * y;
        columnTriangles[columnOffsets[column] + nextEntries[column]++] = triangle;
      }
    }
  }
  return {columnOffsets, columnTriangles, crossings: new Float64Array(maximumBinSize)};
}

function sortCrossings(crossings: Float64Array, count: number): void {
  // Heapsort the live prefix in place, with no views or sorting scratch per column.
  for (let root = Math.floor(count / 2) - 1; root >= 0; root--) {
    siftCrossingDown(crossings, root, count);
  }
  for (let end = count - 1; end > 0; end--) {
    const maximum = crossings[0];
    crossings[0] = crossings[end];
    crossings[end] = maximum;
    siftCrossingDown(crossings, 0, end);
  }
}

function siftCrossingDown(crossings: Float64Array, root: number, count: number): void {
  const value = crossings[root];
  for (let child = 2 * root + 1; child < count; child = 2 * root + 1) {
    if (child + 1 < count && crossings[child + 1] > crossings[child]) child++;
    if (crossings[child] <= value) break;
    crossings[root] = crossings[child];
    root = child;
  }
  crossings[root] = value;
}

function collectSurfaceCells(solid: Uint8Array, grid: WaveSpatialGrid3D) {
  const {cellCountX, cellCountY, cellCountZ, cellSize} = grid;
  const planeSize = cellCountX * cellCountY;
  let solidCellCount = 0;
  let surfaceCount = 0;
  // Cache the six face flags for each cell so output buffers can be sized exactly.
  const faces = new Uint8Array(solid.length);
  let cellIndex = 0;
  for (let z = 0; z < cellCountZ; z++) {
    for (let y = 0; y < cellCountY; y++) {
      for (let x = 0; x < cellCountX; x++, cellIndex++) {
        if (solid[cellIndex]) {
          solidCellCount++;
          continue;
        }
        const faceMask =
          Number(x > 0 && Boolean(solid[cellIndex - 1])) |
          (Number(x + 1 < cellCountX && Boolean(solid[cellIndex + 1])) << 1) |
          (Number(y > 0 && Boolean(solid[cellIndex - cellCountX])) << 2) |
          (Number(y + 1 < cellCountY && Boolean(solid[cellIndex + cellCountX])) << 3) |
          (Number(z > 0 && Boolean(solid[cellIndex - planeSize])) << 4) |
          (Number(z + 1 < cellCountZ && Boolean(solid[cellIndex + planeSize])) << 5);
        faces[cellIndex] = faceMask;
        if (faceMask !== 0) surfaceCount++;
      }
    }
  }
  const cellIndices = new Uint32Array(surfaceCount);
  const normals = new Float32Array(3 * surfaceCount);
  const exposedFaceCounts = new Uint8Array(surfaceCount);
  let slot = 0;
  let totalFaces = 0;
  for (cellIndex = 0; cellIndex < solid.length; cellIndex++) {
    const faceMask = faces[cellIndex];
    if (faceMask === 0) continue;
    const negativeX = faceMask & 1;
    const positiveX = (faceMask >> 1) & 1;
    const negativeY = (faceMask >> 2) & 1;
    const positiveY = (faceMask >> 3) & 1;
    const negativeZ = (faceMask >> 4) & 1;
    const positiveZ = (faceMask >> 5) & 1;
    const normalX = negativeX - positiveX;
    const normalY = negativeY - positiveY;
    const normalZ = negativeZ - positiveZ;
    const length = Math.sqrt(normalX ** 2 + normalY ** 2 + normalZ ** 2);
    if (length > 0) {
      normals[3 * slot] = normalX / length;
      normals[3 * slot + 1] = normalY / length;
      normals[3 * slot + 2] = normalZ / length;
    }
    const faceCount = negativeX + positiveX + negativeY + positiveY + negativeZ + positiveZ;
    totalFaces += faceCount;
    exposedFaceCounts[slot] = faceCount;
    cellIndices[slot++] = cellIndex;
  }
  const surface: VoxelSurfaceCells3D = {
    cellIndices,
    normals,
    exposedFaceCounts,
    exposedArea: totalFaces * cellSize ** 2
  };
  return {solidCellCount, surface};
}
