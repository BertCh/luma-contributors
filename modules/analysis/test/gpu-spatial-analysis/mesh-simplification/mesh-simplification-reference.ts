// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURepresentationFrame} from '../../../src/analysis-core/representation-contract/representation-descriptor';

export type Point = readonly [number, number, number];
type Triangle = readonly [number, number, number];
export type Mesh = {positions: readonly Point[]; triangles: readonly Triangle[]};

export const MESH_FRAME: GPURepresentationFrame = {
  id: 'collapse-fixture',
  axes: ['x', 'y', 'z'],
  units: ['native', 'native', 'native']
};

export const PLANAR_PATCH: Mesh = {
  positions: [
    [0, 0, 0],
    [2, 0, 0],
    [0, 2, 0],
    [2, 2, 0]
  ],
  triangles: [
    [0, 1, 2],
    [1, 3, 2]
  ]
};

export const FOLDED_PATCH: Mesh = {
  positions: [
    [2, 0, 0],
    [0, 0, 0],
    [0, 2, 0],
    [0, 0, 2],
    [0, 2, 2]
  ],
  triangles: [
    [0, 1, 2],
    [1, 3, 2],
    [3, 4, 2]
  ]
};

// Rotated flat and folded planes. The shorter far rim remains in its two incident planes
// but has positive diagonal-only cost because its XY displacement has two nonzero components.
export const TILTED_FOLD: Mesh = {
  positions: [
    [6, 8, 0],
    [0, 0, 0],
    [-8, 6, 0],
    [0, 0, 10],
    [-7, 5.25, 10]
  ],
  triangles: FOLDED_PATCH.triangles
};

export const CONDITIONING_PATCH: Mesh = {
  positions: [
    [-1, 0, 0],
    [1, 0, 0],
    [0, Math.fround(0.0003), 0],
    [0, Math.fround(-0.00006), Math.fround(0.00002)]
  ],
  triangles: [
    [3, 2, 0],
    [0, 2, 1]
  ]
};

export const ROTATED_CONDITIONING_PATCH: Mesh = {
  ...CONDITIONING_PATCH,
  triangles: [
    [2, 0, 3],
    [2, 1, 0]
  ]
};

export const INVERSION_PATCH: Mesh = {
  positions: [
    [0, 0, 0],
    [2, 0, 0],
    [0, 4, 0],
    [-0.5, 7, 0]
  ],
  triangles: [
    [0, 1, 2],
    [0, 2, 3]
  ]
};

export const TETRAHEDRON: Mesh = {
  positions: [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ],
  triangles: [
    [0, 2, 1],
    [0, 1, 3],
    [1, 2, 3],
    [2, 0, 3]
  ]
};

type Choice = {
  edge: readonly [number, number];
  rank: number;
  placement: Point;
  cost: number;
  displacement: number;
  neighborhood: ReadonlySet<number>;
};

function difference(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function cross(first: Point, second: Point): Point {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function length(point: Point): number {
  return Math.hypot(...point);
}

function normal(mesh: Mesh, triangle: Triangle): Point {
  const [first, second, third] = triangle.map(vertex => mesh.positions[vertex]);
  return cross(difference(second, first), difference(third, first));
}

function edgeKey(first: number, second: number): string {
  return [Math.min(first, second), Math.max(first, second)].join(',');
}

function edgeUses(triangles: readonly Triangle[]) {
  const result = new Map<
    string,
    {edge: readonly [number, number]; rank: number; directions: number[]}
  >();
  for (const [row, triangle] of triangles.entries()) {
    for (let corner = 0; corner < 3; corner++) {
      const first = triangle[corner];
      const second = triangle[(corner + 1) % 3];
      const key = edgeKey(first, second);
      const direction = Math.sign(second - first);
      const existing = result.get(key);
      if (existing) {
        existing.directions.push(direction);
      } else {
        result.set(key, {
          edge: [Math.min(first, second), Math.max(first, second)],
          rank: row * 3 + corner,
          directions: [direction]
        });
      }
    }
  }
  return result;
}

export function isOrientedManifold(mesh: Mesh): boolean {
  const edges = edgeUses(mesh.triangles);
  if (
    [...edges.values()].some(
      ({directions}) =>
        directions.length > 2 || (directions.length === 2 && directions[0] === directions[1])
    )
  )
    return false;
  const triangleKeys = mesh.triangles.map(face =>
    [...face].sort((left, right) => left - right).join(',')
  );
  if (new Set(triangleKeys).size !== triangleKeys.length) return false;
  for (const [vertex] of mesh.positions.entries()) {
    const link = new Map<number, number[]>();
    for (const face of mesh.triangles.filter(candidate => candidate.includes(vertex))) {
      const [first, second] = face.filter(other => other !== vertex);
      link.set(first, [...(link.get(first) ?? []), second]);
      link.set(second, [...(link.get(second) ?? []), first]);
    }
    if (link.size === 0) continue;
    if ([...link.values()].some(neighbors => neighbors.length > 2)) return false;
    const pending = [[...link.keys()][0]];
    const visited = new Set<number>();
    while (pending.length !== 0) {
      const current = pending.pop()!;
      if (visited.has(current)) continue;
      visited.add(current);
      pending.push(...link.get(current)!);
    }
    if (visited.size !== link.size) return false;
  }
  return true;
}

function replaceVertex(face: Triangle, removed: number, representative: number): Triangle {
  return [
    face[0] === removed ? representative : face[0],
    face[1] === removed ? representative : face[1],
    face[2] === removed ? representative : face[2]
  ];
}

type ChoiceOptions = {
  /** Exact geometry or the contributor's conservative numerical admission margins. */
  admission?: 'exact' | 'contributor';
  /** Drop the mixed products only when checking the diagonal-only regression. */
  quadric?: 'full' | 'diagonal';
};

function meetsConditioningFloor(mesh: Mesh, triangle: Triangle, area: number): boolean {
  const [first, second, third] = triangle.map(vertex => mesh.positions[vertex]);
  const edgeScale = Math.max(
    ...difference(first, second).map(Math.abs),
    ...difference(second, third).map(Math.abs),
    ...difference(third, first).map(Math.abs)
  );
  return edgeScale >= 2 ** -30 && area >= 0.0001 * edgeScale * edgeScale;
}

function contractDisplacement(before: Point, placement: Point): number {
  const offset = difference(placement, before);
  const scale = Math.max(...offset.map(Math.abs));
  if (scale === 0) return 0;
  return scale < 2 ** -30 ? 2 ** -28 : length(offset) * 1.00001;
}

/**
 * Exhaustive choices on a manifold mesh. Contributor admission applies the stated margins
 * to independent float64 geometry rather than emulating WGSL rounding near a threshold.
 */
export function enumerateLegalChoices(
  mesh: Mesh,
  maximumError: number,
  options: ChoiceOptions = {}
): Choice[] {
  const contributorAdmission = options.admission !== 'exact';
  if (
    contributorAdmission &&
    mesh.triangles.some(face => !meetsConditioningFloor(mesh, face, length(normal(mesh, face))))
  ) {
    return [];
  }
  const edges = edgeUses(mesh.triangles);
  const boundary = new Set(
    [...edges.values()].filter(edge => edge.directions.length === 1).flatMap(edge => edge.edge)
  );
  const choices: Choice[] = [];
  for (const {edge, rank, directions} of edges.values()) {
    const [first, second] = edge;
    const firstBoundary = boundary.has(first);
    const secondBoundary = boundary.has(second);
    if (firstBoundary && secondBoundary && directions.length === 2) continue;
    const surviving = mesh.triangles.filter(
      face => !(face.includes(first) && face.includes(second))
    );
    const removed = mesh.triangles.filter(face => face.includes(first) && face.includes(second));
    const projected = surviving.map(face => replaceVertex(face, second, first));
    if (!isOrientedManifold({...mesh, triangles: projected})) continue;
    if (
      removed.some(face => {
        const opposite = face.find(vertex => vertex !== first && vertex !== second)!;
        return !projected.some(
          remaining => remaining.includes(first) && remaining.includes(opposite)
        );
      })
    )
      continue;

    const firstPoint = mesh.positions[first];
    const secondPoint = mesh.positions[second];
    const midpointCoordinate = (axis: number) => {
      const coordinate = (firstPoint[axis] + secondPoint[axis]) / 2;
      return contributorAdmission ? Math.fround(coordinate) : coordinate;
    };
    const midpoint: Point = [midpointCoordinate(0), midpointCoordinate(1), midpointCoordinate(2)];
    const placements =
      firstBoundary === secondBoundary
        ? [midpoint, firstPoint, secondPoint]
        : [firstBoundary ? firstPoint : secondPoint];
    const neighborhood = new Set(
      mesh.triangles.filter(face => face.includes(first) || face.includes(second)).flat()
    );
    for (const placement of placements) {
      const displacement = Math.max(
        length(difference(placement, firstPoint)),
        length(difference(placement, secondPoint))
      );
      const admittedDisplacement = contributorAdmission
        ? Math.max(
            contractDisplacement(firstPoint, placement),
            contractDisplacement(secondPoint, placement)
          )
        : displacement;
      if (admittedDisplacement > maximumError) continue;
      const positions = [...mesh.positions];
      positions[first] = placement;
      const trial: Mesh = {positions, triangles: projected};
      if (
        projected.some((face, row) => {
          const before = normal(mesh, surviving[row]);
          const after = normal(trial, face);
          const area = length(after);
          return (
            area === 0 ||
            (contributorAdmission && !meetsConditioningFloor(trial, face, area)) ||
            dot(before, after) <= (contributorAdmission ? 0.05 : 0) * length(before) * area
          );
        })
      )
        continue;
      // Direct plane residuals in float64, with no matrix products or accumulated GPU state.
      let cost = 0;
      for (const endpoint of edge) {
        for (const face of mesh.triangles.filter(triangle => triangle.includes(endpoint))) {
          const planeNormal = normal(mesh, face);
          const magnitude = length(planeNormal);
          if (options.quadric === 'diagonal') {
            const displacementFromEndpoint = difference(placement, mesh.positions[endpoint]);
            cost += planeNormal.reduce(
              (sum, component, axis) =>
                sum + ((component * displacementFromEndpoint[axis]) / magnitude) ** 2,
              0
            );
          } else {
            const residual =
              dot(planeNormal, difference(placement, mesh.positions[face[0]])) / magnitude;
            cost += residual * residual;
          }
        }
      }
      choices.push({edge, rank, placement, cost, displacement, neighborhood});
    }
  }
  return choices.sort(
    (left, right) =>
      left.cost - right.cost || left.rank - right.rank || left.displacement - right.displacement
  );
}

export function referenceRound(mesh: Mesh, maximumError: number, options?: ChoiceOptions) {
  const choices = enumerateLegalChoices(mesh, maximumError, options);
  const bestByEdge = new Map<number, Choice>();
  for (const choice of choices) {
    if (!bestByEdge.has(choice.rank)) bestByEdge.set(choice.rank, choice);
  }
  const distinct = [...bestByEdge.values()];
  const selected = distinct.filter(
    (choice, order) =>
      !distinct
        .slice(0, order)
        .some(better => [...better.neighborhood].some(vertex => choice.neighborhood.has(vertex)))
  );
  const representatives = mesh.positions.map((_, index) => index);
  const points = [...mesh.positions];
  for (const choice of selected) {
    const [keep, remove] = choice.edge;
    representatives[remove] = keep;
    points[keep] = choice.placement;
  }
  const vertexSourceRows = representatives.filter((representative, row) => representative === row);
  const remap = representatives.map(representative => vertexSourceRows.indexOf(representative));
  const triangleSourceRows: number[] = [];
  const triangles: Triangle[] = [];
  for (const [row, face] of mesh.triangles.entries()) {
    const remapped: Triangle = [remap[face[0]], remap[face[1]], remap[face[2]]];
    if (new Set(remapped).size !== 3) continue;
    triangles.push(remapped);
    triangleSourceRows.push(row);
  }
  return {
    selected,
    remap,
    vertexSourceRows,
    triangleSourceRows,
    triangles,
    positions: vertexSourceRows.map(row => points[row]),
    displacement: Math.max(0, ...selected.map(choice => choice.displacement))
  };
}

function pointOnPlane(
  first: Point,
  second: Point,
  third: Point,
  alongSecond: number,
  alongThird: number
): Point {
  const alongFirst = 1 - alongSecond - alongThird;
  return [
    first[0] * alongFirst + second[0] * alongSecond + third[0] * alongThird,
    first[1] * alongFirst + second[1] * alongSecond + third[1] * alongThird,
    first[2] * alongFirst + second[2] * alongSecond + third[2] * alongThird
  ];
}

function pointToSegmentDistance(point: Point, first: Point, second: Point): number {
  const edge = difference(second, first);
  const offset = difference(point, first);
  const squaredLength = dot(edge, edge);
  if (squaredLength === 0) return length(offset);
  const fraction = Math.min(1, Math.max(0, dot(offset, edge) / squaredLength));
  return Math.hypot(
    offset[0] - fraction * edge[0],
    offset[1] - fraction * edge[1],
    offset[2] - fraction * edge[2]
  );
}

export function pointToTriangleDistance(
  point: Point,
  first: Point,
  second: Point,
  third: Point
): number {
  const alongSecond = difference(second, first);
  const alongThird = difference(third, first);
  const offset = difference(point, first);
  // Signed subtriangle areas locate the projection without subtracting nearly equal dot
  // products on thin faces. For an interior projection, measure along the normal directly.
  const normal = cross(alongSecond, alongThird);
  if (
    dot(normal, normal) > 0 &&
    dot(cross(alongSecond, offset), normal) >= 0 &&
    dot(cross(offset, alongThird), normal) >= 0 &&
    dot(cross(difference(third, second), difference(point, second)), normal) >= 0
  ) {
    return Math.abs(dot(offset, normal)) / length(normal);
  }
  return Math.min(
    pointToSegmentDistance(point, first, second),
    pointToSegmentDistance(point, second, third),
    pointToSegmentDistance(point, third, first)
  );
}

export function sampledSurfaceDeviation(first: Mesh, second: Mesh): number {
  let maximum = 0;
  const denominator = 8;
  for (const [origin, destination] of [
    [first, second],
    [second, first]
  ] as const) {
    for (const [firstRow, secondRow, thirdRow] of origin.triangles) {
      for (let secondStep = 0; secondStep <= denominator; secondStep++) {
        for (let thirdStep = 0; thirdStep <= denominator - secondStep; thirdStep++) {
          const point = pointOnPlane(
            origin.positions[firstRow],
            origin.positions[secondRow],
            origin.positions[thirdRow],
            secondStep / denominator,
            thirdStep / denominator
          );
          const distances = destination.triangles.map(([start, middle, end]) =>
            pointToTriangleDistance(
              point,
              destination.positions[start],
              destination.positions[middle],
              destination.positions[end]
            )
          );
          maximum = Math.max(maximum, Math.min(...distances));
        }
      }
    }
  }
  return maximum;
}

export const PLANAR_FAN: Mesh = {
  positions: [...PLANAR_PATCH.positions, [1, 1, 0]],
  triangles: [
    [4, 0, 1],
    [1, 3, 4],
    [3, 2, 4],
    [2, 0, 4]
  ]
};

function joinMeshes(first: Mesh, second: Mesh): Mesh {
  const offset = first.positions.length;
  return {
    positions: [...first.positions, ...second.positions],
    triangles: [
      ...first.triangles,
      ...second.triangles.map(
        ([left, middle, right]): Triangle => [left + offset, middle + offset, right + offset]
      )
    ]
  };
}

const LARGE_PATCH: Mesh = {
  positions: [
    [8, 0, 0],
    [12, 0, 0],
    [8, 4, 0],
    [12, 4, 0]
  ],
  triangles: PLANAR_PATCH.triangles
};

export const DOUBLE_PATCH = joinMeshes(PLANAR_PATCH, LARGE_PATCH);
export const REVERSED_DOUBLE_PATCH = joinMeshes(LARGE_PATCH, PLANAR_PATCH);

export const NON_MANIFOLD_EDGE: Mesh = {
  positions: [...PLANAR_PATCH.positions, [0, 0, 2]],
  triangles: [...PLANAR_PATCH.triangles, [1, 2, 4]]
};

export const BOW_TIE: Mesh = {
  positions: [...PLANAR_PATCH.positions, [-2, 0, 0], [0, -2, 0]],
  triangles: [
    [0, 1, 2],
    [0, 4, 5]
  ]
};

export const PATCH_WITH_BOW_TIE = joinMeshes(PLANAR_PATCH, {
  positions: BOW_TIE.positions.map(([east, north, height]): Point => [east + 12, north, height]),
  triangles: BOW_TIE.triangles
});

// Edge (0,1) has two manifold endpoints. Its opposite vertex 2 has a disconnected link,
// which exercises the footprint check beyond the endpoints of the candidate.
export const PATCH_AT_INVALID_NEIGHBOR: Mesh = {
  positions: [...PLANAR_PATCH.positions, [-2, 2, 0], [0, 4, 0]],
  triangles: [...PLANAR_PATCH.triangles, [2, 4, 5]]
};
