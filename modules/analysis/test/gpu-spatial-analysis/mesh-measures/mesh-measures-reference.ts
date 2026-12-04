// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUIndexedMeshStatusValues} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPURepresentationFrame} from '../../../src/analysis-core/representation-contract/representation-descriptor';

type Triple = readonly [number, number, number];
export type MeshScene = {
  positions: readonly Triple[];
  triangles: readonly Triple[];
  status?: Partial<GPUIndexedMeshStatusValues>;
};

export const MESH_FRAME = {
  id: 'mesh-measures-scene',
  axes: ['x', 'y', 'z'],
  units: ['meters', 'meters', 'meters']
} as const satisfies GPURepresentationFrame;

export const TETRAHEDRON: MeshScene = {
  positions: [
    [0, 0, 0],
    [2, 0, 0],
    [0, 3, 0],
    [0, 0, 4]
  ],
  triangles: [
    [0, 2, 1],
    [0, 1, 3],
    [0, 3, 2],
    [1, 2, 3]
  ]
};
export const REVERSED_TETRAHEDRON: MeshScene = {
  ...TETRAHEDRON,
  triangles: TETRAHEDRON.triangles.map(([first, second, third]) => [first, third, second])
};
export const MIXED_WINDING_TETRAHEDRON: MeshScene = {
  ...TETRAHEDRON,
  triangles: [...TETRAHEDRON.triangles.slice(0, 3), [1, 3, 2]]
};
export const OPEN_SHEET: MeshScene = {
  positions: [
    [5, 1, 7],
    [8, 1, 7],
    [8, 3, 7],
    [5, 3, 7]
  ],
  triangles: [
    [0, 1, 2],
    [0, 2, 3]
  ]
};
export const UNWELDED_SHEET: MeshScene = {
  positions: [...OPEN_SHEET.positions, [5, 1, 7], [8, 3, 7]],
  triangles: [
    [0, 1, 2],
    [4, 5, 3]
  ]
};
export const TINY_TRIANGLE: MeshScene = {
  positions: [
    [0, 0, 0],
    [2 ** -50, 0, 0],
    [0, 2 ** -50, 0]
  ],
  triangles: [[0, 1, 2]]
};
export const THREE_FACE_EDGE: MeshScene = {
  positions: [
    [0, 0, 0],
    [2, 0, 0],
    [0, 2, 0],
    [0, 0, 3],
    [0, -4, 0]
  ],
  triangles: [
    [0, 1, 2],
    [1, 0, 3],
    [0, 1, 4]
  ]
};
export const PADDED_TETRAHEDRON: MeshScene = {
  positions: [...TETRAHEDRON.positions, [-100, 100, 100], [10, 10, 10], [12, 10, 10], [10, 12, 10]],
  triangles: [...TETRAHEDRON.triangles, [0, 1, 2], [5, 6, 7]],
  // Row 4 is live and unreferenced. The first padded face would be valid if accidentally read.
  status: {vertexCount: 5, count: 4}
};
export const DAMAGED_TETRAHEDRON: MeshScene = {
  positions: [...TETRAHEDRON.positions, [1, 0, 0], [NaN, 0, 0], [0, 2 ** 31, 1], [9, 8, 7]],
  triangles: [...TETRAHEDRON.triangles, [0, 1, 7], [0, 1, 1], [0, 1, 4], [0, 1, 5], [0, 1, 6]],
  status: {vertexCount: 7}
};
export const TRANSLATED_TETRAHEDRON: MeshScene = {
  ...TETRAHEDRON,
  positions: TETRAHEDRON.positions.map(([first, second, third]) => [
    first + 5_000_000,
    second - 6_000_000,
    third + 4_000_000
  ])
};

export const TETRAHEDRON_WITH_Y_VOLUME_TERM: MeshScene = {
  ...TETRAHEDRON,
  triangles: [...TETRAHEDRON.triangles.slice(0, 3), [2, 3, 1]]
};

export const TETRAHEDRON_WITH_Z_VOLUME_TERM: MeshScene = {
  ...TETRAHEDRON,
  triangles: [...TETRAHEDRON.triangles.slice(0, 3), [3, 1, 2]]
};

const CYCLIC_TRIANGLE_ORDERS = [
  [0, 1, 2],
  [1, 2, 0],
  [2, 0, 1]
] as const;

export const NEEDLE_TRIANGLE_ROTATIONS = CYCLIC_TRIANGLE_ORDERS.map(
  (corners): MeshScene => ({
    positions: [
      [1024, 1024, 0],
      [0, 0, 0],
      [0, 2 ** -16, 0]
    ],
    triangles: [corners]
  })
);

const COLLINEAR_COORDINATE = 9 * 2 ** -28;
const COLLINEAR_POSITIONS: readonly Triple[] = [
  [COLLINEAR_COORDINATE, 3 * COLLINEAR_COORDINATE, 0],
  [1, 3, 0],
  [2, 6, 0]
];

// All coordinates are exactly representable in float32 and all three points lie on y = 3x.
export const COLLINEAR_TRIANGLE_ROTATIONS = CYCLIC_TRIANGLE_ORDERS.map(
  (corners): MeshScene => ({positions: COLLINEAR_POSITIONS, triangles: [corners]})
);

// Raise the first Y coordinate by one float32 ULP. The exact doubled area is that increment.
export const NEAR_COLLINEAR_TRIANGLE: MeshScene = {
  positions: [
    [COLLINEAR_COORDINATE, 3 * COLLINEAR_COORDINATE + 2 ** -47, 0],
    ...COLLINEAR_POSITIONS.slice(1)
  ],
  triangles: [[0, 1, 2]]
};

/** Each shell has the same original outward face order and exact stored coordinates. */
export const WIDELY_SEPARATED_UNIT_TETRAHEDRA: MeshScene = {
  positions: [
    [-(2 ** 24), 0, 0],
    [-(2 ** 24) + 1, 0, 0],
    [-(2 ** 24), 1, 0],
    [-(2 ** 24), 0, 1],
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ],
  triangles: [
    ...TETRAHEDRON.triangles,
    ...TETRAHEDRON.triangles.map(
      ([first, second, third]): Triple => [first + 4, second + 4, third + 4]
    )
  ]
};

/** The analytic volume is normal in float32 even though the nonzero divided face terms are not. */
export function makeUnderflowVolumeShells(): MeshScene {
  const length = 2 ** -42;
  const positions: Triple[] = [];
  const triangles: Triple[] = [];
  for (let shell = 0; shell < 384; shell++) {
    const firstVertex = positions.length;
    positions.push([0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]);
    for (const [first, second, third] of TETRAHEDRON.triangles) {
      triangles.push([first + firstVertex, second + firstVertex, third + firstVertex]);
    }
  }
  return {positions, triangles};
}

/** Interleaved shells and overlapping low key bits exercise cross-workgroup stable radix ordering. */
export function makeWideIndexShells(): MeshScene {
  const shellCount = 24;
  const highIndex = 65_536;
  const positions: Triple[] = new Array<Triple>(highIndex + 4 * (shellCount - 1)).fill([0, 0, 0]);
  const triangles: Triple[] = [];
  for (const [face, corners] of TETRAHEDRON.triangles.entries()) {
    for (let shell = 0; shell < shellCount; shell++) {
      const start = shell === 0 ? 0 : highIndex + 4 * (shell - 1);
      const [first, second, third] = corners;
      triangles.push([start + first, start + second, start + third]);
      if (face === 0) {
        TETRAHEDRON.positions.forEach(([x, y, z], vertex) => {
          positions[start + vertex] = [x + 8 * shell, y, z];
        });
      }
    }
  }
  return {positions, triangles};
}

export function getMeshStatus(scene: MeshScene): GPUIndexedMeshStatusValues {
  const vertexCount = scene.status?.vertexCount ?? scene.positions.length;
  const count = scene.status?.count ?? scene.triangles.length;
  return {
    vertexCount,
    count,
    requiredVertexCount: vertexCount,
    requiredCount: count,
    overflow: 0,
    complete: 1,
    ...scene.status
  };
}

export function measureMeshReference(scene: MeshScene) {
  const status = getMeshStatus(scene);
  const vertexCount = Math.min(status.vertexCount, scene.positions.length);
  const faceCount = Math.min(status.count, scene.triangles.length);
  const inputIncomplete = Number(
    status.vertexCount !== vertexCount ||
      status.count !== faceCount ||
      (status.count > 0 && status.vertexCount === 0) ||
      status.vertexCount !== status.requiredVertexCount ||
      status.count !== status.requiredCount ||
      status.complete !== 1 ||
      status.overflow !== 0 ||
      (status.iterationLimitReached ?? 0) !== 0
  );
  let invalidCount = 0;
  let area = 0;
  let signedVolume = 0;
  const minimum = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];
  const incidences = new Map<string, number[]>();
  for (const corners of scene.triangles.slice(0, faceCount)) {
    if (new Set(corners).size !== 3 || corners.some(corner => corner >= vertexCount)) {
      invalidCount++;
      continue;
    }
    const [first, second, third] = corners.map(corner => scene.positions[corner]);
    if (
      [...first, ...second, ...third].some(
        value => !Number.isFinite(value) || Math.abs(value) > 2 ** 30
      )
    ) {
      invalidCount++;
      continue;
    }
    const [firstX, firstY, firstZ] = second.map((coordinate, axis) => coordinate - first[axis]);
    const [secondX, secondY, secondZ] = third.map((coordinate, axis) => coordinate - first[axis]);
    const normal = [
      firstY * secondZ - firstZ * secondY,
      firstZ * secondX - firstX * secondZ,
      firstX * secondY - firstY * secondX
    ];
    if (Math.max(...normal.map(Math.abs)) < 2 ** -120) {
      invalidCount++;
      continue;
    }
    area += Math.hypot(...normal) / 2;
    for (const point of [first, second, third]) {
      point.forEach((coordinate, axis) => {
        minimum[axis] = Math.min(minimum[axis], coordinate);
        maximum[axis] = Math.max(maximum[axis], coordinate);
      });
    }
    // Flux of (x, 0, 0): mean x times signed projected YZ area. The GPU uses relative tetrahedra.
    signedVolume += ((first[0] + second[0] + third[0]) / 3) * (normal[0] / 2);
    corners.forEach((start, index) => {
      const end = corners[(index + 1) % 3];
      const key = start < end ? `${start},${end}` : `${end},${start}`;
      const directions = incidences.get(key) ?? [];
      directions.push(start < end ? 1 : -1);
      incidences.set(key, directions);
    });
  }
  const edges = [...incidences.values()];
  const boundaryEdgeCount = edges.filter(directions => directions.length === 1).length;
  const nonManifoldEdgeCount = edges.filter(directions => directions.length > 2).length;
  const inconsistentWindingEdgeCount = edges.filter(
    directions => directions.length === 2 && directions[0] === directions[1]
  ).length;
  const complete = Number(!inputIncomplete && invalidCount === 0);
  const validity = Number(
    Boolean(complete) &&
      area > 0 &&
      boundaryEdgeCount === 0 &&
      nonManifoldEdgeCount === 0 &&
      inconsistentWindingEdgeCount === 0
  );
  return {
    area,
    minimum: area ? minimum : [NaN, NaN, NaN],
    maximum: area ? maximum : [NaN, NaN, NaN],
    signedVolume: validity ? signedVolume : NaN,
    boundaryEdgeCount,
    nonManifoldEdgeCount,
    inconsistentWindingEdgeCount,
    validity,
    complete,
    inputIncomplete,
    invalidCount
  };
}
