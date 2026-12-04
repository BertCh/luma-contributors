// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Position = [number, number, number];

function positionAt(positions: Float32Array, row: number): Position {
  return [positions[row * 3], positions[row * 3 + 1], positions[row * 3 + 2]];
}

// Independent double-precision division and grouping by tuple. The test ranges have enough
// binary64 precision to separate distinct float32 quotients from half-integer boundaries.
function roundToEven(value: number): number {
  const below = Math.floor(value);
  const fraction = value - below;
  return fraction === 0.5 ? below + Math.abs(below % 2) : Math.round(value);
}

export function weldMeshOnCPU(
  soup: Float32Array,
  liveTriangles: number,
  weldTolerance: number,
  vertexCapacity: number,
  triangleCapacity: number
) {
  const spacing = Math.fround(weldTolerance);
  const validSpacing = Number.isFinite(spacing) && spacing >= 2 ** -126;
  const groups = new Map<string, {key: Position; sourceRow: number}>();
  const acceptedFaces: {keys: string[]; sourceRow: number}[] = [];
  for (let face = 0; face < liveTriangles; face++) {
    const rows = [3 * face, 3 * face + 1, 3 * face + 2];
    const keys = rows.map(
      row => positionAt(soup, row).map(value => roundToEven(value / spacing)) as Position
    );
    if (!validSpacing || keys.some(key => key.some(value => !(Math.abs(value) <= 8_388_607)))) {
      continue;
    }
    const names = keys.map(key => key.join(','));
    keys.forEach((key, corner) => {
      const name = names[corner];
      if (!groups.has(name)) groups.set(name, {key, sourceRow: rows[corner]});
    });
    acceptedFaces.push({keys: names, sourceRow: face});
  }
  const ordered = [...groups.entries()].sort(
    ([, first], [, second]) =>
      first.key[0] - second.key[0] || first.key[1] - second.key[1] || first.key[2] - second.key[2]
  );
  const vertexRows = new Map(ordered.map(([name], row) => [name, row]));
  const vertexSourceRows = ordered.slice(0, vertexCapacity).map(([, group]) => group.sourceRow);
  const retained = acceptedFaces
    .map(({keys, sourceRow}) => ({
      indices: keys.map(key => vertexRows.get(key)!),
      sourceRow
    }))
    .filter(({indices}) => indices.every(row => row < vertexCapacity))
    .slice(0, triangleCapacity);
  return {
    positions: vertexSourceRows.flatMap(row => positionAt(soup, row)),
    triangles: retained.flatMap(({indices}) => indices),
    vertexSourceRows,
    triangleSourceRows: retained.map(({sourceRow}) => sourceRow),
    requiredVertexCount: ordered.length,
    requiredCount: acceptedFaces.length,
    invalidCount: liveTriangles - acceptedFaces.length,
    overflow: Number(ordered.length > vertexCapacity || retained.length < acceptedFaces.length)
  };
}

export function expandMeshOnCPU(
  positions: Float32Array,
  triangles: Uint32Array,
  liveVertices: number,
  liveTriangles: number,
  triangleCapacity: number
) {
  const vertexCount = Math.min(liveVertices, Math.floor(positions.length / 3));
  const triangleCount = Math.min(liveTriangles, Math.floor(triangles.length / 3));
  const validFaces = Array.from({length: triangleCount}, (_, row) => row).filter(row =>
    triangles.subarray(3 * row, 3 * row + 3).every(vertex => vertex < vertexCount)
  );
  const triangleSourceRows = validFaces.slice(0, triangleCapacity);
  return {
    positions: triangleSourceRows.flatMap(row =>
      Array.from(triangles.subarray(3 * row, 3 * row + 3)).flatMap(vertex =>
        positionAt(positions, vertex)
      )
    ),
    triangleSourceRows,
    requiredCount: validFaces.length,
    invalidCount: triangleCount - validFaces.length,
    overflow: Number(validFaces.length > triangleCapacity)
  };
}

export const WELD_SOUP = Float32Array.of(
  -1.5,
  0,
  0,
  0.5,
  -0,
  0,
  0.5,
  1,
  0,
  -2.49,
  0,
  0,
  0.49999997,
  1.25,
  0,
  1.5,
  0,
  0,
  -0.5,
  0,
  0,
  0.25,
  0,
  0,
  0,
  0,
  0.51,
  -0.50000006,
  0,
  0,
  0.50000006,
  0,
  0,
  2.5,
  0,
  0,
  8_388_607.5,
  0,
  0,
  -5,
  0,
  0,
  0,
  4,
  0,
  4,
  4,
  4,
  4,
  0,
  4,
  4,
  4,
  0
);

// At float32 spacing 0.1, 0.75 belongs to key 7 with 0.7. Rounding the quotient
// to float32 first yields 7.5, incorrectly joining 0.75 to key 8 with 0.8.
export const EXACT_QUOTIENT_SOUP = Float32Array.of(0.75, 0, 0, 0.7, 0, 0, 0.8, 0, 0);
