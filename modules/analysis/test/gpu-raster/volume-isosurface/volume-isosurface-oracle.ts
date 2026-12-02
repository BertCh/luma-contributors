// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUVolumeIsosurfaceGrid} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-parameters';

type XYZ = [number, number, number];
type Edge = {slot: number; point: XYZ; lower: XYZ; axis: number; fraction: number};
type Triangle = [number, number, number];
type VolumeFixture = {
  grid: GPUVolumeIsosurfaceGrid;
  values: Float32Array;
  isovalue: number;
  validity?: Uint32Array;
};

export function sampleVolume(
  grid: GPUVolumeIsosurfaceGrid,
  evaluate: (horizontal: number, vertical: number, depth: number) => number,
  isovalue = 0
): VolumeFixture {
  const {nx, ny, nz, origin, spacing} = grid;
  const values = new Float32Array(nx * ny * nz);
  for (let depth = 0; depth < nz; depth++) {
    for (let vertical = 0; vertical < ny; vertical++) {
      for (let horizontal = 0; horizontal < nx; horizontal++) {
        values[horizontal + nx * (vertical + ny * depth)] = evaluate(
          origin[0] + horizontal * spacing[0],
          origin[1] + vertical * spacing[1],
          origin[2] + depth * spacing[2]
        );
      }
    }
  }
  return {grid, values, isovalue};
}

export function makeSphereVolume() {
  return sampleVolume(
    {nx: 9, ny: 9, nz: 9, origin: [-4, -4, -4], spacing: [1, 1, 1]},
    (horizontal, vertical, depth) => horizontal ** 2 + vertical ** 2 + depth ** 2 - 7.3
  );
}

export function makeTorusVolume() {
  return sampleVolume(
    {nx: 13, ny: 13, nz: 9, origin: [-3, -3, -2], spacing: [0.5, 0.5, 0.5]},
    (horizontal, vertical, depth) =>
      (Math.hypot(horizontal, vertical) - 1.65) ** 2 + depth ** 2 - 0.62 ** 2
  );
}

export function makeSaddleVolume(corners: readonly [number, number, number, number]) {
  const fixture = sampleVolume(
    {nx: 3, ny: 2, nz: 2, origin: [0, 0, 0], spacing: [1, 1, 1]},
    () => 4
  );
  // Canonical cyclic order on x=1: (y,z) = (0,0), (1,0), (1,1), (0,1).
  for (const [corner, sampleRow] of [1, 4, 10, 7].entries()) {
    fixture.values[sampleRow] = corners[corner];
  }
  return fixture;
}

const FLOAT32_WORD = new DataView(new ArrayBuffer(4));

function getFloat32Units(value: number): bigint {
  FLOAT32_WORD.setFloat32(0, value);
  const word = FLOAT32_WORD.getUint32(0);
  const exponent = (word >>> 23) & 255;
  const significand = (word & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
  const unsigned = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
  return word >>> 31 === 0 ? unsigned : -unsigned;
}

function getCrossingCoordinate(
  origin: number,
  spacing: number,
  index: number,
  first: number,
  second: number,
  level: number
): number {
  const originUnits = getFloat32Units(origin);
  const spacingUnits = getFloat32Units(spacing);
  const firstCoordinate = originUnits + BigInt(index) * spacingUnits;
  const secondCoordinate = firstCoordinate + spacingUnits;
  const firstValue = getFloat32Units(first);
  const secondValue = getFloat32Units(second);
  const target = getFloat32Units(level);
  const weighted =
    firstCoordinate * (secondValue - target) + secondCoordinate * (target - firstValue);
  return (Number(weighted) * 2 ** -149) / Number(secondValue - firstValue);
}

export function evaluateTrilinear(samples: ArrayLike<number>, point: XYZ): number {
  let sum = 0;
  for (let corner = 0; corner < samples.length; corner++) {
    const weight = point.reduce(
      (product, coordinate, axis) => product * (corner & (1 << axis) ? coordinate : 1 - coordinate),
      1
    );
    sum += samples[corner] * weight;
  }
  return sum;
}

export function evaluateTrilinearGradient(
  samples: Float32Array,
  point: XYZ,
  spacing: GPUVolumeIsosurfaceGrid['spacing']
): XYZ {
  // Differentiate each tensor-product corner weight independently.
  return point.map((_, axis) => {
    const partial = samples.reduce((sum, value, corner) => {
      const weight = point.reduce((product, coordinate, dimension) => {
        const upper = (corner & (1 << dimension)) !== 0;
        const factor = dimension === axis ? (upper ? 1 : -1) : upper ? coordinate : 1 - coordinate;
        return product * factor;
      }, 1);
      return sum + value * weight;
    }, 0);
    return partial / spacing[axis];
  }) as XYZ;
}

/** Independent implicit residual for [-1,-1,1,-1,1,-1,-1,1] on the unit cube. */
export function getNineEdgeLevelResidual([horizontal, vertical, depth]: readonly number[]): number {
  return (
    2 *
      ((1 - horizontal) * vertical * (1 - depth) +
        (1 - horizontal) * (1 - vertical) * depth +
        horizontal * vertical * depth) -
    1
  );
}

/**
 * Reference built from world-coordinate face intersections and a directed edge map.
 * Exact BigInt coordinates/field units resolve edge interpolation and the direct bilinear
 * determinant. Trilinear fan roots use float64. The reference imports only the public grid type.
 */
export function traceVolumeIsosurface({grid, values, isovalue, validity}: VolumeFixture) {
  const {nx, ny, nz, origin, spacing} = grid;
  const gridShape = [nx, ny, nz];
  const sampleIndex = ([horizontal, vertical, depth]: XYZ) =>
    horizontal + nx * (vertical + ny * depth);
  const level = Math.fround(isovalue);
  const coordinate = (location: XYZ) =>
    location.map((word, axis) => origin[axis] + spacing[axis] * word) as XYZ;
  const samples = new Map<number, Edge>();
  const hubs: XYZ[] = [];
  const triangles: Triangle[] = [];
  const sourceCellRows: number[] = [];
  const edgeSlotCount = 3 * values.length;

  function findCrossing(first: XYZ, second: XYZ): Edge | undefined {
    const firstValue = values[sampleIndex(first)];
    const secondValue = values[sampleIndex(second)];
    if (firstValue < level === secondValue < level) return undefined;
    const axis = first.findIndex((word, index) => word !== second[index]);
    const lower = first[axis] < second[axis] ? first : second;
    const upper = lower === first ? second : first;
    const slot = sampleIndex(lower) * 3 + axis;
    const existing = samples.get(slot);
    if (existing) return existing;
    const lowerValue = values[sampleIndex(lower)];
    const upperValue = values[sampleIndex(upper)];
    const fraction = (level - lowerValue) / (upperValue - lowerValue);
    const point = coordinate(lower);
    point[axis] = getCrossingCoordinate(
      origin[axis],
      spacing[axis],
      lower[axis],
      lowerValue,
      upperValue,
      level
    );
    const edge = {slot, point, lower, axis, fraction};
    samples.set(slot, edge);
    return edge;
  }

  function crossesCommonCellFace(first: Edge, second: Edge, cell: XYZ): boolean {
    return gridShape.some(
      (_, axis) =>
        first.axis !== axis &&
        second.axis !== axis &&
        first.lower[axis] === second.lower[axis] &&
        (first.lower[axis] === cell[axis] || first.lower[axis] === cell[axis] + 1)
    );
  }

  function findHub(cell: XYZ, cycle: Edge[]): XYZ {
    const cellSamples: number[] = [];
    for (const depth of [0, 1]) {
      for (const vertical of [0, 1]) {
        for (const horizontal of [0, 1]) {
          cellSamples.push(
            values[sampleIndex([cell[0] + horizontal, cell[1] + vertical, cell[2] + depth])] - level
          );
        }
      }
    }
    const centre: XYZ = [0, 0, 0];
    for (const {lower, axis, fraction} of cycle) {
      for (const [index, word] of lower.entries()) {
        centre[index] += (word - cell[index] + (index === axis ? fraction : 0)) / cycle.length;
      }
    }
    const centreValue = evaluateTrilinear(cellSamples, centre);
    const base = coordinate(cell);
    const world = (point: XYZ) =>
      point.map((value, axis) => base[axis] + spacing[axis] * value) as XYZ;
    if (centreValue === 0) return world(centre);
    let opposite: XYZ | undefined;
    let equal: XYZ | undefined;
    for (const {lower, axis} of cycle) {
      const first = lower.map((value, index) => value - cell[index]) as XYZ;
      const second: XYZ = [...first];
      second[axis]++;
      for (const point of [first, second]) {
        const value = cellSamples[point[0] + 2 * point[1] + 4 * point[2]];
        if (value === 0) equal = point;
        else if (value < 0 !== centreValue < 0) {
          opposite = point;
          break;
        }
      }
      if (opposite) break;
    }
    let root = equal ?? centre;
    if (opposite) {
      // Measure the ray parameter from the corner to preserve significant bits near it.
      const corner = opposite;
      let lower = 0;
      let upper = 1;
      let lowerValue = evaluateTrilinear(cellSamples, corner);
      let upperValue = centreValue;
      const position = (amount: number) =>
        centre.map((value, axis) => corner[axis] * (1 - amount) + value * amount) as XYZ;
      while (true) {
        const midpoint = (lower + upper) / 2;
        if (midpoint === lower || midpoint === upper) break;
        const value = evaluateTrilinear(cellSamples, position(midpoint));
        if (value === 0) return world(position(midpoint));
        if (value < 0 === lowerValue < 0) {
          lower = midpoint;
          lowerValue = value;
        } else {
          upper = midpoint;
          upperValue = value;
        }
      }
      root = position(Math.abs(lowerValue) < Math.abs(upperValue) ? lower : upper);
    }
    return world(root);
  }

  function traceCell(cell: XYZ, cellRow: number) {
    for (const depth of [0, 1]) {
      for (const vertical of [0, 1]) {
        for (const horizontal of [0, 1]) {
          const row = sampleIndex([cell[0] + horizontal, cell[1] + vertical, cell[2] + depth]);
          if (!Number.isFinite(values[row]) || validity?.[row] === 0) return;
        }
      }
    }
    const links = new Map<number, number>();
    for (const fixedAxis of [0, 1, 2]) {
      const [firstAxis, secondAxis] = [0, 1, 2].filter(axis => axis !== fixedAxis);
      for (const side of [0, 1]) {
        const corners = [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 1]
        ].map(([first, second]) => {
          const point: XYZ = [...cell];
          point[fixedAxis] += side;
          point[firstAxis] += first;
          point[secondAxis] += second;
          return point;
        });
        const distances = corners.map(point => values[sampleIndex(point)] - level);
        const crossings = corners.flatMap((point, corner) => {
          const edge = findCrossing(point, corners[(corner + 1) % 4]);
          return edge ? [{edge, startsBelow: distances[corner] < 0}] : [];
        });
        if (crossings.length === 0) continue;
        const exactDistances = corners.map(
          point => getFloat32Units(values[sampleIndex(point)]) - getFloat32Units(level)
        );
        const determinant =
          exactDistances[0] * exactDistances[2] - exactDistances[1] * exactDistances[3];
        const pairs =
          crossings.length === 2
            ? [[0, 1]]
            : determinant >= 0
              ? [
                  [0, 1],
                  [2, 3]
                ]
              : [
                  [0, 3],
                  [1, 2]
                ];
        // Viewed from outside, order the pair from the falling to the rising crossing.
        const canonicalOutward = (fixedAxis === 1 ? 0 : 1) === side;
        for (const [first, second] of pairs) {
          const start = crossings[first].startsBelow !== canonicalOutward ? first : second;
          const end = start === first ? second : first;
          links.set(crossings[start].edge.slot, crossings[end].edge.slot);
        }
      }
    }

    function appendTriangle(first: number, second: number, third: number) {
      triangles.push([first, second, third]);
      sourceCellRows.push(cellRow);
    }

    for (const start of [...links.keys()].sort((first, second) => first - second)) {
      if (!links.has(start)) continue;
      const cycle: Edge[] = [];
      for (let slot = start; links.has(slot); ) {
        cycle.push(samples.get(slot)!);
        const next = links.get(slot)!;
        links.delete(slot);
        slot = next;
        if (slot === start) break;
        if (!links.has(slot)) throw new Error('reference contour must form a closed cycle');
      }
      const fan = cycle.findIndex((root, rootIndex) =>
        cycle.every((point, pointIndex) => {
          const separation = (cycle.length + pointIndex - rootIndex) % cycle.length;
          return (
            separation < 2 ||
            separation === cycle.length - 1 ||
            !crossesCommonCellFace(root, point, cell)
          );
        })
      );
      if (fan >= 0) {
        const rotated = cycle.slice(fan).concat(cycle.slice(0, fan));
        for (let triangle = 1; triangle < rotated.length - 1; triangle++) {
          appendTriangle(rotated[0].slot, rotated[triangle].slot, rotated[triangle + 1].slot);
        }
      } else {
        const hub = edgeSlotCount + hubs.length;
        hubs.push(findHub(cell, cycle));
        for (const [index, edge] of cycle.entries()) {
          appendTriangle(hub, edge.slot, cycle[(index + 1) % cycle.length].slot);
        }
      }
    }
  }

  let cellRow = 0;
  for (let depth = 0; depth < nz - 1; depth++) {
    for (let vertical = 0; vertical < ny - 1; vertical++) {
      for (let horizontal = 0; horizontal < nx - 1; horizontal++) {
        traceCell([horizontal, vertical, depth], cellRow++);
      }
    }
  }
  const edgeVertices = [...samples.values()].sort((first, second) => first.slot - second.slot);
  const vertexIds = new Map(edgeVertices.map(({slot}, index) => [slot, index]));
  const positions = [...edgeVertices.map(({point}) => point), ...hubs];
  return {
    positions,
    triangles: triangles.map(
      triangle =>
        triangle.map(slot =>
          slot < edgeSlotCount ? vertexIds.get(slot)! : edgeVertices.length + slot - edgeSlotCount
        ) as Triangle
    ),
    sourceCellRows,
    edgeVertices
  };
}

/** Counts undirected edge uses and balances their orientations. */
export function countVolumeMeshEdges(triangles: readonly Triangle[]) {
  const edges = new Map<string, {vertices: [number, number]; count: number; direction: number}>();
  for (const triangle of triangles) {
    for (let corner = 0; corner < 3; corner++) {
      const first = triangle[corner];
      const second = triangle[(corner + 1) % 3];
      const lower = Math.min(first, second);
      const upper = Math.max(first, second);
      const key = `${lower}/${upper}`;
      const edge = edges.get(key) ?? {vertices: [lower, upper], count: 0, direction: 0};
      edge.count++;
      edge.direction += first < second ? 1 : -1;
      edges.set(key, edge);
    }
  }
  return [...edges.values()];
}
