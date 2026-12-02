// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Mesh = {kind: 'triangle-mesh'; positions: Float32Array; triangles: Uint32Array};
type Rings = {kind: 'polygon-rings'; positions: Float32Array; ringOffsets: Uint32Array};
type Geometry = Mesh | Rings;
type Point<Value = number> = [Value, Value, Value];

function subtract(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

// Float32 inputs are exact integer multiples of 2^-149. BigInt predicates preserve the
// differences even when a mesh spans more than 53 bits. The angle formula remains float64.
function toExactPoint(point: Point): Point<bigint> {
  return [BigInt(point[0] * 2 ** 149), BigInt(point[1] * 2 ** 149), BigInt(point[2] * 2 ** 149)];
}

function subtractExact(first: Point<bigint>, second: Point<bigint>): Point<bigint> {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function crossExact(first: Point<bigint>, second: Point<bigint>): Point<bigint> {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function dotExact(first: Point<bigint>, second: Point<bigint>): bigint {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function opposedPairDenominator(
  first: Point<bigint>,
  second: Point<bigint>,
  third: Point<bigint>,
  firstLength: number,
  secondLength: number,
  thirdLength: number
): number {
  const sum: Point<bigint> = [first[0] + second[0], first[1] + second[1], first[2] + second[2]];
  const product = crossExact(first, second).map(value => Number(value) * 2 ** -298);
  const pairDot = Number(dotExact(first, second)) * 2 ** -298;
  const complement = Math.hypot(...product) ** 2 / (firstLength * secondLength - pairDot);
  const lengthDifference =
    (Number(dotExact(second, second) - dotExact(first, first)) * 2 ** -298) /
    (firstLength + secondLength);
  return (
    thirdLength * complement +
    (secondLength * Number(dotExact(third, sum)) -
      lengthDifference * Number(dotExact(third, second))) *
      2 ** -298
  );
}

function solidAngle(
  firstPoint: Point,
  secondPoint: Point,
  thirdPoint: Point,
  query: Point
): number {
  if (![...firstPoint, ...secondPoint, ...thirdPoint].every(Number.isFinite)) {
    return NaN;
  }
  const exactQuery = toExactPoint(query);
  const firstExact = subtractExact(toExactPoint(firstPoint), exactQuery);
  const secondExact = subtractExact(toExactPoint(secondPoint), exactQuery);
  const thirdExact = subtractExact(toExactPoint(thirdPoint), exactQuery);
  const normal = crossExact(
    subtractExact(secondExact, firstExact),
    subtractExact(thirdExact, firstExact)
  );
  if (normal.every(component => component === 0n)) {
    return 0;
  }
  const exactDeterminant = dotExact(firstExact, normal);
  if (exactDeterminant === 0n) {
    const edgeSigns = [
      crossExact(firstExact, secondExact),
      crossExact(secondExact, thirdExact),
      crossExact(thirdExact, firstExact)
    ];
    return edgeSigns.every(edge => dotExact(edge, normal) >= 0n) ? NaN : 0;
  }
  const first = subtract(firstPoint, query);
  const second = subtract(secondPoint, query);
  const third = subtract(thirdPoint, query);
  const firstLength = Math.hypot(...first);
  const secondLength = Math.hypot(...second);
  const thirdLength = Math.hypot(...third);
  const determinant = Number(exactDeterminant) * 2 ** -447;
  const lengthProduct = firstLength * secondLength * thirdLength;
  const firstSecond = dot(first, second) * thirdLength;
  const secondThird = dot(second, third) * firstLength;
  const thirdFirst = dot(third, first) * secondLength;
  let denominator = lengthProduct + firstSecond + secondThird + thirdFirst;
  if (Math.abs(denominator) <= 1e-4 * lengthProduct) {
    if (firstSecond <= Math.min(secondThird, thirdFirst)) {
      denominator = opposedPairDenominator(
        firstExact,
        secondExact,
        thirdExact,
        firstLength,
        secondLength,
        thirdLength
      );
    } else if (secondThird <= thirdFirst) {
      denominator = opposedPairDenominator(
        secondExact,
        thirdExact,
        firstExact,
        secondLength,
        thirdLength,
        firstLength
      );
    } else {
      denominator = opposedPairDenominator(
        thirdExact,
        firstExact,
        secondExact,
        thirdLength,
        firstLength,
        secondLength
      );
    }
  }
  return 2 * Math.atan2(determinant, denominator);
}

function signedAngle(firstPoint: Point, secondPoint: Point, query: Point): number {
  if (![...firstPoint, ...secondPoint].every(Number.isFinite)) {
    return NaN;
  }
  if (firstPoint[0] === secondPoint[0] && firstPoint[1] === secondPoint[1]) {
    return 0;
  }
  const exactQuery = toExactPoint(query);
  const exactFirst = subtractExact(toExactPoint(firstPoint), exactQuery);
  const exactSecond = subtractExact(toExactPoint(secondPoint), exactQuery);
  const orientation = crossExact(exactFirst, exactSecond)[2];
  if (orientation === 0n) {
    return dotExact(exactFirst, exactSecond) <= 0n ? NaN : 0;
  }
  const first = subtract(firstPoint, query);
  const second = subtract(secondPoint, query);
  const headings = Math.abs(Math.atan2(second[1], second[0]) - Math.atan2(first[1], first[0]));
  return (orientation > 0n ? 1 : -1) * Math.min(headings, 2 * Math.PI - headings);
}

/** Unscaled float64 solid angles and differences of planar headings, with exact BigInt predicates. */
export function computeWindingReference(
  geometry: Geometry,
  queries: Float32Array,
  threshold: number = 0.5,
  maximumPrimitives: number = Infinity
): {windingNumber: number[]; inside: number[]; validity: number[]} {
  const dimension = geometry.kind === 'triangle-mesh' ? 3 : 2;
  const positionCount = geometry.positions.length / dimension;
  const getPoint = (rows: Float32Array, row: number): Point => [
    rows[dimension * row],
    rows[dimension * row + 1],
    dimension === 2 ? 0 : rows[dimension * row + 2]
  ];
  const triangleCount = geometry.kind === 'triangle-mesh' ? geometry.triangles.length / 3 : 0;
  const edges: number[] = [];
  let validOffsets = true;
  if (geometry.kind === 'polygon-rings') {
    const offsets = geometry.ringOffsets;
    validOffsets = offsets[0] === 0 && offsets[offsets.length - 1] === positionCount;
    for (let ring = 1; validOffsets && ring < offsets.length; ring++) {
      const start = offsets[ring - 1];
      const end = offsets[ring];
      if (end - start < 3 || end > positionCount) {
        validOffsets = false;
        break;
      }
      for (let vertex = start; vertex < Math.min(end, maximumPrimitives); vertex++) {
        edges.push(vertex + 1 === end ? start : vertex + 1);
      }
    }
  }
  const windingNumber = Array.from({length: queries.length / dimension}, (_, row) => {
    const query = getPoint(queries, row);
    if (!query.every(Number.isFinite) || !validOffsets || !Number.isFinite(threshold)) {
      return NaN;
    }
    const position = (vertex: number) => getPoint(geometry.positions, vertex);
    let sum = 0;
    if (geometry.kind === 'triangle-mesh') {
      for (let triangle = 0; triangle < Math.min(triangleCount, maximumPrimitives); triangle++) {
        const offset = triangle * 3;
        sum += solidAngle(
          position(geometry.triangles[offset]),
          position(geometry.triangles[offset + 1]),
          position(geometry.triangles[offset + 2]),
          query
        );
      }
      return sum / (4 * Math.PI);
    }
    for (const [vertex, successor] of edges.entries()) {
      sum += signedAngle(position(vertex), position(successor), query);
    }
    return sum / (2 * Math.PI);
  });
  return {
    windingNumber,
    inside: windingNumber.map(value => Number(Number.isFinite(value) && value >= threshold)),
    validity: windingNumber.map(value => Number(Number.isFinite(value)))
  };
}

export function makeCube(scale = 1, omitTop = false): Mesh {
  return {
    kind: 'triangle-mesh',
    positions: new Float32Array(
      [-1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1].map(
        coordinate => coordinate * scale
      )
    ),
    triangles: new Uint32Array([
      0,
      2,
      1,
      0,
      3,
      2,
      0,
      1,
      5,
      0,
      5,
      4,
      1,
      2,
      6,
      1,
      6,
      5,
      2,
      3,
      7,
      2,
      7,
      6,
      3,
      0,
      4,
      3,
      4,
      7,
      ...(omitTop ? [] : [4, 5, 6, 4, 6, 7])
    ])
  };
}

export function combineCubes(invertInner: boolean): Mesh {
  const outer = makeCube();
  const inner = makeCube(0.5);
  const innerTriangles = inner.triangles.map((_, index, values) => {
    const corner = index % 3;
    const flippedIndex = invertInner && corner !== 0 ? index + (corner === 1 ? 1 : -1) : index;
    return values[flippedIndex] + outer.positions.length / 3;
  });
  return {
    kind: 'triangle-mesh',
    positions: new Float32Array([...outer.positions, ...inner.positions]),
    triangles: new Uint32Array([...outer.triangles, ...innerTriangles])
  };
}

export function makeBudgetMesh(): Mesh {
  const cube = makeCube();
  const reversed = cube.triangles.map((_, index, values) => {
    const corner = index % 3;
    return values[index + (corner === 0 ? 0 : corner === 1 ? 1 : -1)];
  });
  return {
    ...cube,
    triangles: new Uint32Array([...new Uint32Array(52 * 3), ...cube.triangles, ...reversed])
  };
}

export function makeNestedRings(): Rings {
  return {
    kind: 'polygon-rings',
    positions: new Float32Array([
      -2, -2, 2, -2, 2, 2, -2, 2, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5
    ]),
    ringOffsets: new Uint32Array([0, 4, 9])
  };
}

/** The outer ring's closing edge is the first edge of the second tile. */
export function makeBudgetRings(): Rings {
  const rings = makeNestedRings();
  return {
    ...rings,
    positions: new Float32Array([...Array.from({length: 122}, () => -2), ...rings.positions]),
    ringOffsets: new Uint32Array([0, 65, 70])
  };
}

export function makeBowTie(): Rings {
  return {
    kind: 'polygon-rings',
    positions: new Float32Array([-2, -2, 2, 2, -2, 2, 2, -2]),
    ringOffsets: new Uint32Array([0, 4])
  };
}

export function makeSlenderFace(length: number, rotation: number): Mesh {
  return {
    kind: 'triangle-mesh',
    positions: new Float32Array([length, length, 0, 1, -1, 0, -1, 1, 0]),
    triangles: new Uint32Array([rotation, (rotation + 1) % 3, (rotation + 2) % 3])
  };
}

/** Substitute the slender face and query (0,0,1) into the closed-form half-angle. */
export function getSlenderFaceWinding(length: number): number {
  return (
    Math.atan2(4 * length, 2 * Math.hypot(length, length, 1) + 2 * Math.sqrt(3)) / (2 * Math.PI)
  );
}

export function makeCancellingFace(scale: number, rotation = 0): Mesh {
  return {
    kind: 'triangle-mesh',
    positions: new Float32Array([-1, 0, 0, 1, -scale, 0, 1, scale, 0]),
    triangles: new Uint32Array([rotation, (rotation + 1) % 3, (rotation + 2) % 3])
  };
}

/** Half angle for makeCancellingFace and query (0, 0, scale), after rationalizing the denominator. */
export function getCancellingFaceWinding(scale: number): number {
  const square = scale ** 2;
  const length = Math.sqrt(1 + 2 * square);
  const denominator =
    2 * (length + (1 + 3 * square + square ** 2) / ((1 + square) ** 1.5 + length));
  return Math.atan2(-4, denominator) / (2 * Math.PI);
}

export function makeWideRing(): Rings {
  const length = 2 ** 26;
  return {
    kind: 'polygon-rings',
    positions: new Float32Array([-length, -length, length, length, 0, 8]),
    ringOffsets: new Uint32Array([0, 3])
  };
}

export function makeTiltedFace(): Mesh {
  return {
    kind: 'triangle-mesh',
    positions: new Float32Array([0, 0, 0, 3, 1, 0, 0, 0, 1]),
    triangles: new Uint32Array([0, 1, 2])
  };
}

export function getTiltedFaceQueries(): Float32Array {
  const offset = 2 ** -24;
  return new Float32Array([
    3 / 8,
    1 / 8,
    5 / 8,
    3 / 8 - offset,
    1 / 8,
    5 / 8,
    3 / 8 + offset,
    1 / 8,
    5 / 8,
    3,
    1,
    1
  ]);
}
