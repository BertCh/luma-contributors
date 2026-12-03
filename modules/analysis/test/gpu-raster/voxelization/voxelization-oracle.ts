// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Position = readonly [number, number, number];
export type Triangle = readonly [Position, Position, Position];
type FootprintPosition = readonly [number, number];
export type Extrusion = {
  rings: readonly (readonly FootprintPosition[])[];
  heights: readonly [number, number];
};

type IntegerPosition = readonly [bigint, bigint, bigint];

// Convert binary64 coordinates to integer multiples of a common power of two.
function scaleToIntegers(values: readonly number[]) {
  const buffer = new DataView(new ArrayBuffer(8));
  const dyadics = values.map(value => {
    buffer.setFloat64(0, value);
    const bits = buffer.getBigUint64(0);
    const exponent = Number((bits >> 52n) & 0x7ffn);
    const mantissa = (bits & ((1n << 52n) - 1n)) | (exponent ? 1n << 52n : 0n);
    return {
      mantissa: bits >> 63n ? -mantissa : mantissa,
      exponent: Math.max(exponent, 1) - 1075
    };
  });
  const scaleExponent = Math.min(
    ...dyadics.filter(({mantissa}) => mantissa !== 0n).map(({exponent}) => exponent)
  );
  return dyadics.map(({mantissa, exponent}) => mantissa << BigInt(exponent - scaleExponent));
}

function subtract(first: IntegerPosition, second: IntegerPosition): IntegerPosition {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function cross(first: IntegerPosition, second: IntegerPosition): IntegerPosition {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function dot(first: IntegerPosition, second: IntegerPosition): bigint {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

/** Closed triangle/AABB intersection via independent, exact integer interval projections. */
export function overlapsVoxelOnCPU(triangle: Triangle, minimum: Position): boolean {
  const [firstX, firstY, firstZ, secondX, secondY, secondZ, thirdX, thirdY, thirdZ, x, y, z, unit] =
    scaleToIntegers([...triangle.flat(), ...minimum, 1]);
  const corner: IntegerPosition = [x, y, z];
  const first = subtract([firstX, firstY, firstZ], corner);
  const second = subtract([secondX, secondY, secondZ], corner);
  const third = subtract([thirdX, thirdY, thirdZ], corner);
  const edges = [subtract(second, first), subtract(third, second), subtract(first, third)];
  const coordinateAxes: IntegerPosition[] = [
    [1n, 0n, 0n],
    [0n, 1n, 0n],
    [0n, 0n, 1n]
  ];
  const axes = [
    ...coordinateAxes,
    cross(edges[0], edges[1]),
    ...edges.flatMap(edge => coordinateAxes.map(axis => cross(edge, axis)))
  ];
  return axes.every(axis => {
    const low = unit * axis.reduce((sum, value) => sum + (value < 0n ? value : 0n), 0n);
    const high = unit * axis.reduce((sum, value) => sum + (value > 0n ? value : 0n), 0n);
    const projected = [dot(first, axis), dot(second, axis), dot(third, axis)];
    return projected.some(value => value >= low) && projected.some(value => value <= high);
  });
}

// Evaluate the sign of constant + linear * epsilon + quadratic * epsilon^2 for epsilon -> 0+.
function isPositiveUnderPerturbation(constant: number, linear: number, quadratic: number): boolean {
  if (constant !== 0) return constant > 0;
  if (linear !== 0) return linear > 0;
  return quadratic > 0;
}

/** Independent barycentric ray oracle using symbolic displacement (-epsilon, -epsilon^2). */
export function isInsideMeshOnCPU(triangles: readonly Triangle[], center: Position): boolean {
  let crossings = 0;
  for (const [first, second, third] of triangles) {
    const secondX = second[0] - first[0];
    const secondY = second[1] - first[1];
    const thirdX = third[0] - first[0];
    const thirdY = third[1] - first[1];
    const determinant = secondX * thirdY - secondY * thirdX;
    if (determinant === 0) continue;
    const direction = Math.sign(determinant);
    const centerX = center[0] - first[0];
    const centerY = center[1] - first[1];
    const secondWeight = (centerX * thirdY - centerY * thirdX) * direction;
    const thirdWeight = (secondX * centerY - secondY * centerX) * direction;
    const firstWeight = Math.abs(determinant) - secondWeight - thirdWeight;
    if (
      !isPositiveUnderPerturbation(
        firstWeight,
        (thirdY - secondY) * direction,
        (secondX - thirdX) * direction
      ) ||
      !isPositiveUnderPerturbation(secondWeight, -thirdY * direction, thirdX * direction) ||
      !isPositiveUnderPerturbation(thirdWeight, secondY * direction, -secondX * direction)
    )
      continue;
    // The query compares with the unperturbed height, including at a projected edge.
    const heightDifference =
      (first[2] - center[2]) * firstWeight +
      (second[2] - center[2]) * secondWeight +
      (third[2] - center[2]) * thirdWeight;
    if (heightDifference > 0) crossings++;
  }
  return crossings % 2 === 1;
}

export function isInsideExtrusionsOnCPU(
  extrusions: readonly Extrusion[],
  center: Position
): boolean {
  return extrusions.some(({rings, heights}) => {
    if (center[2] < heights[0] || center[2] >= heights[1]) return false;
    let covered = false;
    for (const ring of rings) {
      for (let vertex = 0; vertex < ring.length; vertex++) {
        const [firstX, firstY] = ring[vertex];
        const [secondX, secondY] = ring[(vertex + 1) % ring.length];
        if (firstY > center[1] !== secondY > center[1]) {
          const crossing =
            firstX + ((center[1] - firstY) * (secondX - firstX)) / (secondY - firstY);
          if (center[0] < crossing) covered = !covered;
        }
      }
    }
    return covered;
  });
}

export function mapVolumeOnCPU(
  dimensions: Position,
  getValue: (minimum: Position, center: Position) => number
): number[] {
  const [width, height, depth] = dimensions;
  const volume: number[] = [];
  for (let z = 0; z < depth; z++) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        volume.push(getValue([x, y, z], [x + 0.5, y + 0.5, z + 0.5]));
      }
    }
  }
  return volume;
}

export function countPointsOnCPU(
  points: readonly Position[],
  dimensions: Position,
  origin: Position,
  size: number
): number[] {
  return mapVolumeOnCPU(
    dimensions,
    minimum =>
      points.filter(point =>
        point.every(
          (coordinate, axis) =>
            coordinate >= origin[axis] + minimum[axis] * size &&
            coordinate < origin[axis] + (minimum[axis] + 1) * size
        )
      ).length
  );
}

export function packOccupancyOnCPU(density: readonly number[]): number[] {
  const words = new Uint32Array(Math.ceil(density.length / 32));
  density.forEach((count, voxel) => {
    if (count !== 0) words[Math.floor(voxel / 32)] |= 1 << (voxel % 32);
  });
  return [...words];
}

export function createBoxMesh(minimum: number, maximum: number) {
  const positions: readonly Position[] = [
    [minimum, minimum, minimum],
    [maximum, minimum, minimum],
    [maximum, maximum, minimum],
    [minimum, maximum, minimum],
    [minimum, minimum, maximum],
    [maximum, minimum, maximum],
    [maximum, maximum, maximum],
    [minimum, maximum, maximum]
  ];
  const quads = [
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [1, 2, 6, 5],
    [2, 3, 7, 6],
    [3, 0, 4, 7]
  ];
  const indices = quads.flatMap(([first, second, third, fourth]) => [
    first,
    second,
    third,
    first,
    third,
    fourth
  ]);
  const triangles: Triangle[] = [];
  for (let index = 0; index < indices.length; index += 3) {
    triangles.push([
      positions[indices[index]],
      positions[indices[index + 1]],
      positions[indices[index + 2]]
    ]);
  }
  return {positions, indices, triangles};
}

export const FACE_TRIANGLE: Triangle = [
  [1, 0.25, 0.25],
  [1, 2.75, 0.25],
  [1, 0.25, 2.75]
];

export const CORNER_TRIANGLE: Triangle = [
  [-5, 2, 3],
  [2, -3, 1],
  [-1, 3, -2]
];

const NORMALIZATION_GAP = 2 ** -26;
export const NARROW_SURFACE_TRIANGLE: Triangle = [
  [-NORMALIZATION_GAP, 0.25, 0.5],
  [NORMALIZATION_GAP, 0.25, 0.5],
  [0, 0.75, 0.5]
];

export const NARROW_FOOTPRINT = [
  [-NORMALIZATION_GAP, 0],
  [NORMALIZATION_GAP, 0],
  [NORMALIZATION_GAP, 1],
  [-NORMALIZATION_GAP, 1]
] as const;

export const EXTRUSIONS: readonly Extrusion[] = [
  {
    rings: [
      [
        [1, 1],
        [5, 1],
        [5, 5],
        [1, 5]
      ],
      [
        [2, 2],
        [4, 2],
        [4, 4],
        [2, 4]
      ]
    ],
    heights: [0.5, 2.5]
  },
  {
    rings: [
      [
        [1, 1],
        [2, 1],
        [2, 2],
        [1, 2]
      ]
    ],
    heights: [1.5, 4.5]
  }
];

export const BOUNDARY_POINTS: readonly Position[] = [
  [10, -2, 4],
  [10.75, -1.5, 4.5],
  [11, -2, 4],
  [11, -2, 4],
  [13, -2, 4],
  [9.75, -2, 4],
  [12, 0, 5],
  [12, 0, 6],
  [NaN, -2, 4]
];

export const THIN_TRIANGLE: Triangle = [
  [-8191.75, -8191.75, 0.75],
  [0.25, 0.25, 0.75],
  [0.25 + 2 ** -12, 0.25, 0.75]
];

export const SEPARATED_TRIANGLE: Triangle = [
  [-1_000_000, -999_997, 0],
  [1_000_000, 1_000_003, 0],
  [0, 3, 1]
];

function makeTetrahedron(
  first: Position,
  second: Position,
  third: Position,
  fourth: Position
): Triangle[] {
  return [
    [first, second, third],
    [first, second, fourth],
    [second, third, fourth],
    [third, first, fourth]
  ];
}

export const SLOPED_TETRAHEDRON = makeTetrahedron(
  [0, 0, 0.5],
  [2, 0, 0.5],
  [0, 2, 0.5 + 2 ** -24],
  [0, 0, -1]
);

export const TANGENT_TETRAHEDRON = makeTetrahedron(
  [0.5, 0.5, 2],
  [1.5, 0, 1],
  [2, 1, 1],
  [1.5, 2, 1]
);

export const MAXIMUM_FINITE_F32 = 3.4028234663852886e38;
export const WRAPPING_FOOTPRINT_POLYGONS = 262_145;
