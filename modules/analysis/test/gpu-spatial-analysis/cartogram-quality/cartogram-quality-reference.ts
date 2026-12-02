// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number];
type Ring = readonly Point[];
type Polygon = readonly Ring[];
type Region = readonly Polygon[];
type Geometry = readonly Region[];
type Matrix = readonly [number, number, number, number];

export type CartogramQualityFixture = {
  before: Geometry;
  after: Geometry;
  values: readonly number[];
  positionScale: number;
  shapeGridSize?: number;
  maximumShapeShiftCells?: number;
  maximumCrossingPairs: number;
  gradients?: readonly Matrix[];
};

function cross(first: Point, second: Point, third: Point): number {
  return (
    (second[0] - first[0]) * (third[1] - first[1]) - (second[1] - first[1]) * (third[0] - first[0])
  );
}

const packedWord = new DataView(new ArrayBuffer(4));

function float32Units(value: number): bigint {
  packedWord.setFloat32(0, value);
  const word = packedWord.getUint32(0);
  const exponent = (word >>> 23) & 0xff;
  const significand = (word & 0x7fffff) | (exponent === 0 ? 0 : 0x800000);
  const units = BigInt(significand) << BigInt(Math.max(exponent, 1) - 1);
  return word >>> 31 === 0 ? units : -units;
}

function exactDirection(first: Point, second: Point) {
  return [
    float32Units(second[0]) - float32Units(first[0]),
    float32Units(second[1]) - float32Units(first[1])
  ] as const;
}

function exactCross(first: readonly [bigint, bigint], second: readonly [bigint, bigint]): bigint {
  return first[0] * second[1] - first[1] * second[0];
}

export function exactCartogramOrientation(first: Point, second: Point, third: Point): bigint {
  return exactCross(exactDirection(first, second), exactDirection(first, third));
}

function invalidRegion(region: Region): boolean {
  const points = region.flat(2);
  return (
    points.length > 1024 ||
    region.length === 0 ||
    region.some(polygon => polygon.length === 0 || polygon.some(ring => ring.length < 3)) ||
    points.some(point =>
      point.some(
        value =>
          !Number.isFinite(value) ||
          Math.abs(value) > 1e9 ||
          (value !== 0 && Math.abs(value) < 2 ** -126)
      )
    )
  );
}

function getMoments(region: Region) {
  let area = 0;
  let momentX = 0;
  let momentY = 0;
  for (const polygon of region) {
    for (const [ringIndex, ring] of polygon.entries()) {
      // Triangulate into signed fan triangles, then weight each triangle centroid by its area.
      const first = ring[0];
      const triangles = ring.slice(1, -1).map((second, index) => {
        const third = ring[index + 2];
        return {
          area: Number(exactCartogramOrientation(first, second, third)) * 2 ** -299,
          centerX: (first[0] + second[0] + third[0]) / 3,
          centerY: (first[1] + second[1] + third[1]) / 3
        };
      });
      const ringArea = triangles.reduce((total, triangle) => total + triangle.area, 0);
      const orientation = (ringArea < 0 ? -1 : 1) * (ringIndex === 0 ? 1 : -1);
      area += orientation * ringArea;
      for (const triangle of triangles) {
        momentX += orientation * triangle.area * triangle.centerX;
        momentY += orientation * triangle.area * triangle.centerY;
      }
    }
  }
  return {area: area >= 0 ? area : NaN, centroid: [momentX / area, momentY / area] as const};
}

function contains(polygon: Polygon, point: Point): boolean {
  // Determine parity from signed oriented triangles, independent of the GPU ray intercept division.
  let winding = 0;
  for (const ring of polygon) {
    for (const [index, first] of ring.entries()) {
      const second = ring[(index + 1) % ring.length];
      if (first[1] <= point[1] && point[1] < second[1] && cross(first, second, point) > 0)
        winding++;
      if (second[1] <= point[1] && point[1] < first[1] && cross(first, second, point) < 0)
        winding--;
    }
  }
  return Math.abs(winding) % 2 === 1;
}

function alignRegion(region: Region, centroid: Point, area: number): Region {
  return region.map(polygon =>
    polygon.map(ring =>
      ring.map(([x, y]) => [
        (x - centroid[0]) / Math.sqrt(area),
        (y - centroid[1]) / Math.sqrt(area)
      ])
    )
  );
}

function sampleHamming(first: Region, second: Region, side: number, radius = 0) {
  const points = [...first.flat(2), ...second.flat(2)];
  const x = points.map(point => point[0]);
  const y = points.map(point => point[1]);
  const minX = Math.min(...x);
  const minY = Math.min(...y);
  const width = Math.max(...x) - minX;
  const height = Math.max(...y) - minY;
  const firstCells: Point[] = [];
  const secondCells = new Set<string>();
  for (let row = 0; row < side; row++) {
    for (let column = 0; column < side; column++) {
      const cell = [
        minX + width * ((column + 0.5) / side),
        minY + height * ((row + 0.5) / side)
      ] as const;
      if (first.some(polygon => contains(polygon, cell))) firstCells.push([column, row]);
      if (second.some(polygon => contains(polygon, cell))) secondCells.add(`${column},${row}`);
    }
  }
  const occupancy = firstCells.length + secondCells.size;
  const score = (x: number, y: number) => {
    const overlap = firstCells.filter(([column, row]) =>
      secondCells.has(`${column - x},${row - y}`)
    ).length;
    return (occupancy - 2 * overlap) / occupancy;
  };
  const centered = score(0, 0);
  let minimum = centered;
  for (let row = -radius; row <= radius; row++) {
    for (let column = -radius; column <= radius; column++) {
      minimum = Math.min(minimum, score(column, row));
    }
  }
  return {centered, minimum};
}

function equalPoint(first: Point, second: Point): boolean {
  return first[0] === second[0] && first[1] === second[1];
}

type OracleEdge = {
  id: number;
  successor: number;
  region: number;
  start: Point;
  end: Point;
  following: Point;
};

function exactStrandsCross(first: OracleEdge, second: OracleEdge): boolean {
  const disjoint = [0, 1].some(
    axis =>
      Math.max(first.start[axis], first.end[axis]) <
        Math.min(second.start[axis], second.end[axis]) ||
      Math.max(second.start[axis], second.end[axis]) < Math.min(first.start[axis], first.end[axis])
  );
  if (disjoint) return false;
  const direction = (edge: OracleEdge, point: Point): readonly [Point, Point] => [
    edge.start,
    equalPoint(edge.end, point) ? edge.following : edge.end
  ];
  const insideBounds = (edge: OracleEdge, point: Point) =>
    point.every(
      (value, axis) =>
        value >= Math.min(edge.start[axis], edge.end[axis]) &&
        value <= Math.max(edge.start[axis], edge.end[axis])
    );
  const firstSign = exactCartogramOrientation(first.start, first.end, second.start);
  const secondSign = exactCartogramOrientation(first.start, first.end, second.end);
  const thirdSign = exactCartogramOrientation(second.start, second.end, first.start);
  const fourthSign = exactCartogramOrientation(second.start, second.end, first.end);
  if (firstSign * secondSign < 0n && thirdSign * fourthSign < 0n) return true;

  // Incoming edges own endpoint contacts. Sort the four exact rays by angle; a crossing
  // alternates owners around the contact. This also rejects coincident rays and tangencies.
  const meeting =
    secondSign === 0n && insideBounds(first, second.end)
      ? second.end
      : fourthSign === 0n && insideBounds(second, first.end)
        ? first.end
        : undefined;
  if (!meeting || equalPoint(meeting, first.start) || equalPoint(meeting, second.start))
    return false;
  const rays = [first, second].flatMap((edge, owner) =>
    direction(edge, meeting).map(endpoint => {
      const vector = exactDirection(meeting, endpoint);
      const half = vector[1] > 0n || (vector[1] === 0n && vector[0] > 0n) ? 0 : 1;
      return {owner, vector, half};
    })
  );
  const compare = (first: (typeof rays)[number], second: (typeof rays)[number]) => {
    const cross = exactCross(first.vector, second.vector);
    return first.half - second.half || (cross > 0n ? -1 : cross < 0n ? 1 : 0);
  };
  rays.sort(compare);
  return rays.every((ray, index) => {
    const next = rays[(index + 1) % rays.length];
    return ray.owner !== next.owner && compare(ray, next) !== 0;
  });
}

function collinearOverlap(first: OracleEdge, second: OracleEdge): boolean {
  if (
    exactCartogramOrientation(first.start, first.end, second.start) !== 0n ||
    exactCartogramOrientation(first.start, first.end, second.end) !== 0n
  )
    return false;
  const axis = first.start[0] !== first.end[0] ? 0 : 1;
  return (
    Math.max(
      Math.min(first.start[axis], first.end[axis]),
      Math.min(second.start[axis], second.end[axis])
    ) <
    Math.min(
      Math.max(first.start[axis], first.end[axis]),
      Math.max(second.start[axis], second.end[axis])
    )
  );
}

function findCrossings(geometry: Geometry, invalid: boolean[]) {
  let row = 0;
  const edges: OracleEdge[] = [];
  for (const [region, polygons] of geometry.entries()) {
    for (const ring of polygons.flat()) {
      for (const [index, start] of ring.entries()) {
        const end = ring[(index + 1) % ring.length];
        if (invalid[region] || equalPoint(start, end)) continue;
        let followingIndex = (index + 2) % ring.length;
        while (equalPoint(end, ring[followingIndex]))
          followingIndex = (followingIndex + 1) % ring.length;
        const successor = row + ((followingIndex + ring.length - 1) % ring.length);
        edges.push({
          id: row + index,
          successor,
          region,
          start,
          end,
          following: ring[followingIndex]
        });
      }
      row += ring.length;
    }
  }
  const crossings: [number, number][] = [];
  const selfCrossingRegions = new Set<number>();
  for (const [left, first] of edges.entries()) {
    for (const second of edges.slice(left + 1)) {
      if (first.successor === second.id || second.successor === first.id) continue;
      const crosses = exactStrandsCross(first, second);
      if (crosses) crossings.push([first.id, second.id]);
      if (first.region === second.region && (crosses || collinearOverlap(first, second))) {
        selfCrossingRegions.add(first.region);
      }
    }
  }
  return {crossings, selfCrossingRegions};
}

function getTissot(gradients: readonly Matrix[]) {
  const inverseRatios = gradients.flatMap(gradient => {
    const [first, second, third, fourth] = gradient.map(Math.fround);
    if (![first, second, third, fourth].every(Number.isFinite)) return [];
    // Use the exact determinant of the packed matrix and an independent formula for sigmaMax.
    const determinant =
      Math.abs(
        Number(
          exactCross(
            [float32Units(first), float32Units(third)],
            [float32Units(second), float32Units(fourth)]
          )
        )
      ) *
      2 ** -298;
    if (determinant === 0) return [];
    const positive = Math.hypot(first + fourth, second - third);
    const negative = Math.hypot(first - fourth, second + third);
    const major = (positive + negative) / 2;
    return [Math.min(1, determinant / major ** 2)];
  });
  const logs = inverseRatios.map(ratio => -Math.log(ratio));
  const angles = inverseRatios.map(ratio => 2 * Math.asin((1 - ratio) / (1 + ratio)));
  return {
    meanLogAxisRatio: average(logs),
    maximumLogAxisRatio: maximum(logs),
    meanAngularDistortion: average(angles),
    maximumAngularDistortion: maximum(angles),
    validCount: logs.length,
    unresolvedCount: gradients.length - logs.length,
    complete: Number(gradients.length === logs.length)
  };
}

function average(numbers: number[]): number {
  return numbers.reduce((sum, number) => sum + number, 0) / numbers.length;
}

function maximum(numbers: number[]): number {
  return numbers.length > 0 ? Math.max(...numbers) : NaN;
}

/** Float64 fan triangulation, winding parity and an exhaustive segment-pair oracle. */
export function computeCartogramQualityReference(fixture: CartogramQualityFixture) {
  const {
    before: originalGeometry,
    after: movedGeometry,
    values,
    positionScale,
    shapeGridSize = 32,
    maximumCrossingPairs,
    maximumShapeShiftCells,
    gradients
  } = fixture;
  const packCoordinates = (geometry: Geometry): Geometry =>
    geometry.map(region =>
      region.map(polygon =>
        polygon.map(ring => ring.map(([x, y]) => [Math.fround(x), Math.fround(y)]))
      )
    );
  const before = packCoordinates(originalGeometry);
  const after = packCoordinates(movedGeometry);
  const invalidBefore = before.map(invalidRegion);
  const invalidAfter = after.map(invalidRegion);
  const sourceTopology = findCrossings(before, invalidBefore);
  const movedTopology = findCrossings(after, invalidAfter);
  const unmeasurable = {area: NaN, centroid: [NaN, NaN] as const};
  const sourceMoments = before.map((region, row) =>
    invalidBefore[row] || sourceTopology.selfCrossingRegions.has(row)
      ? unmeasurable
      : getMoments(region)
  );
  const movedMoments = after.map((region, row) =>
    invalidAfter[row] || movedTopology.selfCrossingRegions.has(row)
      ? unmeasurable
      : getMoments(region)
  );
  const weights = values.map((value, row) =>
    sourceMoments[row].area >= 1e-16 && value >= 1e-12 && value <= 1e12 ? value : 0
  );
  const weightSum = weights.reduce((total, weight) => total + weight, 0);
  const sourceArea = sourceMoments.reduce(
    (total, {area}, row) => total + (weights[row] > 0 ? area : 0),
    0
  );
  const relativeAreaError = weights.map((weight, row) =>
    weight > 0 ? Math.abs(movedMoments[row].area / ((sourceArea * weight) / weightSum) - 1) : NaN
  );
  const enoughArea = (row: number) =>
    Math.min(sourceMoments[row].area, movedMoments[row].area) >= 1e-16;
  const shapeError = before.map((region, row) =>
    enoughArea(row)
      ? sampleHamming(
          alignRegion(region, sourceMoments[row].centroid, sourceMoments[row].area),
          alignRegion(after[row], movedMoments[row].centroid, movedMoments[row].area),
          shapeGridSize
        ).centered
      : NaN
  );
  const positionError = before.map((_, row) => {
    if (!enoughArea(row) || !(positionScale >= 2 ** -30 && positionScale <= 2e9)) return NaN;
    const {centroid: source} = sourceMoments[row];
    const {centroid: moved} = movedMoments[row];
    return Math.hypot(moved[0] - source[0], moved[1] - source[1]) / positionScale;
  });
  const validity = values.map((_, row) =>
    Number([relativeAreaError[row], shapeError[row], positionError[row]].every(Number.isFinite))
  );
  const usableAreaErrors = relativeAreaError.filter(Number.isFinite);
  const allCrossings = movedTopology.crossings;
  const incompleteRegions = invalidAfter.filter(Boolean).length;
  const paper =
    maximumShapeShiftCells === undefined
      ? undefined
      : (() => {
          if (before.some((region, row) => region.length !== after[row].length)) {
            return {
              totalShapeError: NaN,
              relativePositionError: NaN,
              shapeValidCount: 0,
              positionPairCount: 0
            };
          }
          const pairs = before.flatMap((region, row) => {
            if (
              invalidBefore[row] ||
              invalidAfter[row] ||
              sourceTopology.selfCrossingRegions.has(row) ||
              movedTopology.selfCrossingRegions.has(row)
            ) {
              return [];
            }
            return region.flatMap((polygon, index) => {
              const original = [polygon];
              const projected = [after[row][index]];
              const source = getMoments(original);
              const moved = getMoments(projected);
              return Math.min(source.area, moved.area) >= 1e-16
                ? [{original, projected, source, moved}]
                : [];
            });
          });
          const minima = pairs
            .map(
              ({original, projected, source, moved}) =>
                sampleHamming(
                  alignRegion(original, source.centroid, source.area),
                  alignRegion(projected, moved.centroid, moved.area),
                  shapeGridSize,
                  maximumShapeShiftCells
                ).minimum
            )
            .filter(Number.isFinite);
          const angles: number[] = [];
          for (let left = 0; left < pairs.length; left++) {
            for (let right = left + 1; right < pairs.length; right++) {
              const source = pairs[left].source.centroid.map(
                (value, axis) => value - pairs[right].source.centroid[axis]
              );
              const moved = pairs[left].moved.centroid.map(
                (value, axis) => value - pairs[right].moved.centroid[axis]
              );
              if (Math.hypot(...source) === 0 || Math.hypot(...moved) === 0) continue;
              const rotation = Math.abs(
                Math.atan2(source[1], source[0]) - Math.atan2(moved[1], moved[0])
              );
              angles.push(Math.min(rotation, 2 * Math.PI - rotation) / Math.PI);
            }
          }
          return {
            totalShapeError:
              minima.length > 0 ? minima.reduce((sum, minimum) => sum + minimum, 0) : NaN,
            relativePositionError: average(angles),
            shapeValidCount: minima.length,
            positionPairCount: angles.length
          };
        })();
  const pairs = allCrossings.slice(0, maximumCrossingPairs);
  return {
    relativeAreaError,
    shapeError,
    positionError,
    validity,
    meanAreaError: average(usableAreaErrors),
    maximumAreaError: maximum(usableAreaErrors),
    crossings: {
      leftRows: pairs.map(pair => pair[0]),
      rightRows: pairs.map(pair => pair[1]),
      status: {
        count: pairs.length,
        requiredCount: allCrossings.length,
        overflow: Number(pairs.length < allCrossings.length),
        complete: Number(pairs.length === allCrossings.length && incompleteRegions === 0),
        unresolvedCount: incompleteRegions
      }
    },
    status: {invalidCount: validity.filter(flag => flag === 0).length, approximation: 1},
    tissot: gradients && getTissot(gradients),
    paper
  };
}

export function packCartogramGeometry(regions: Geometry) {
  const positions: number[] = [];
  const featureOffsets = [0];
  const polygonOffsets = [0];
  const ringOffsets = [0];
  for (const region of regions) {
    for (const polygon of region) {
      for (const ring of polygon) {
        positions.push(...ring.flat());
        ringOffsets.push(positions.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
    }
    featureOffsets.push(polygonOffsets.length - 1);
  }
  return {
    positions: Float32Array.from(positions),
    featureOffsets: Uint32Array.from(featureOffsets),
    polygonOffsets: Uint32Array.from(polygonOffsets),
    ringOffsets: Uint32Array.from(ringOffsets)
  };
}

function rectangle(left: number, bottom: number, right: number, top: number): Ring {
  return [
    [left, bottom],
    [right, bottom],
    [right, top],
    [left, top]
  ];
}

const regions: Geometry = [[[rectangle(1, 0, 3, 2)]], [[rectangle(4, 0, 5, 1)]]];

export const IDENTITY_CARTOGRAM: CartogramQualityFixture = {
  before: regions,
  after: regions,
  values: [4, 1],
  positionScale: 10,
  maximumCrossingPairs: 4
};

export const RADIAL_CARTOGRAM: CartogramQualityFixture = {
  ...IDENTITY_CARTOGRAM,
  after: regions.map(region =>
    region.map(polygon => polygon.map(ring => ring.map(([x, y]) => [x * 2, y * 2] as const)))
  ),
  values: [3, 2],
  gradients: [
    [2, 0, 0, 2],
    [2, 0, 0, 1],
    [1, 0, 0, 0],
    [NaN, 0, 0, 1]
  ]
};

export const FOLDED_CARTOGRAM: CartogramQualityFixture = {
  before: [[[rectangle(0, 0, 4, 4)]], [[rectangle(12, 0, 16, 4)]]],
  after: [
    [
      [
        [
          [0, 0],
          [4, 4],
          [0, 4],
          [4, 0]
        ]
      ]
    ],
    [
      [
        [
          [12, 0],
          [16, 4],
          [12, 4],
          [16, 0]
        ]
      ]
    ]
  ],
  values: [1, 1],
  positionScale: 10,
  maximumCrossingPairs: 1
};

export const STRETCHED_CARTOGRAM: CartogramQualityFixture = {
  before: [[[rectangle(-1, -1, 1, 1)]]],
  after: [[[rectangle(-2, -0.5, 2, 0.5)]]],
  values: [1],
  positionScale: 10,
  shapeGridSize: 16,
  maximumCrossingPairs: 0
};

export const MULTIPOLYGON_CARTOGRAM: CartogramQualityFixture = {
  before: [[[rectangle(0, 0, 6, 6), rectangle(1, 1, 3, 3)], [rectangle(8, 0, 10, 2)]]],
  after: [
    [
      [
        [
          [3, 4],
          [3, 10],
          [9, 10],
          [9, 4],
          [6, 4],
          [3, 4]
        ],
        rectangle(4, 5, 6, 7)
      ],
      [rectangle(11, 4, 13, 6)]
    ]
  ],
  values: [36],
  positionScale: 10,
  maximumCrossingPairs: 2
};

export const SHARED_BORDER_CARTOGRAM: CartogramQualityFixture = {
  before: [[[rectangle(0, 0, 4, 4)]], [[rectangle(4, 0, 8, 4)]]],
  after: [[[rectangle(0, 0, 4, 4)]], [[rectangle(4, 0, 8, 4)]]],
  values: [1, 1],
  positionScale: 10,
  maximumCrossingPairs: 2
};

export const OVERLAPPING_CARTOGRAM: CartogramQualityFixture = {
  ...SHARED_BORDER_CARTOGRAM,
  after: [[[rectangle(0, 0, 4, 4)]], [[rectangle(2, -2, 6, 2)]]],
  maximumCrossingPairs: 1
};

// On a 16-side topology grid the four-unit maximum edge span sets an eight-unit minimum
// cell step. Edge 5 has midpoint x=8.5, while its crossing partner 10 has midpoint x=7.5.
export const ADJACENT_CELL_CARTOGRAM: CartogramQualityFixture = {
  before: [
    [[rectangle(0, 32, 1, 33)]],
    [[rectangle(4.5, 0, 8.5, 4)]],
    [[rectangle(5.5, -6, 9.5, -2)]]
  ],
  after: [
    [[rectangle(0, 32, 1, 33)]],
    [[rectangle(4.5, 0, 8.5, 4)]],
    [[rectangle(5.5, -2, 9.5, 2)]]
  ],
  values: [1, 16, 16],
  positionScale: 10,
  maximumCrossingPairs: 2
};

const WIDE_COORDINATE = 2 ** 26;
const WIDE_TRIANGLE: Ring = [
  [0, 0],
  [1, 0],
  [WIDE_COORDINATE, WIDE_COORDINATE]
];
export const CYCLIC_CARTOGRAM: CartogramQualityFixture = {
  before: [[[WIDE_TRIANGLE]]],
  after: [[[[WIDE_TRIANGLE[2], WIDE_TRIANGLE[0], WIDE_TRIANGLE[1]]]]],
  values: [1],
  positionScale: 10,
  maximumCrossingPairs: 2
};

export const UNEQUAL_FOLD_CARTOGRAM: CartogramQualityFixture = {
  before: [[[rectangle(0, 0, 2, 4)]]],
  after: [
    [
      [
        [
          [0, 0],
          [6, 4],
          [0, 4],
          [2, 0]
        ]
      ]
    ]
  ],
  values: [1],
  positionScale: 10,
  maximumCrossingPairs: 2
};

export const SUBDIVIDED_FOLD_CARTOGRAM: CartogramQualityFixture = {
  ...FOLDED_CARTOGRAM,
  after: [
    [
      [
        [
          [0, 0],
          [2, 2],
          [4, 4],
          [0, 4],
          [4, 0]
        ]
      ]
    ],
    FOLDED_CARTOGRAM.after[1]
  ],
  maximumCrossingPairs: 2
};

export const SUBNORMAL_CARTOGRAM: CartogramQualityFixture = {
  ...FOLDED_CARTOGRAM,
  after: FOLDED_CARTOGRAM.after.map(region =>
    region.map(polygon => polygon.map(ring => ring.map(([x, y]) => [x * 2 ** -140, y * 2 ** -140])))
  ),
  maximumCrossingPairs: 2
};

const TINY_SIDE = 2 ** -26;
const TINY_SQUARES: Geometry = [
  [[rectangle(0, 0, TINY_SIDE, TINY_SIDE)]],
  [[rectangle(4 * TINY_SIDE, 0, 5 * TINY_SIDE, TINY_SIDE)]]
];
export const SMALL_TARGET_CARTOGRAM: CartogramQualityFixture = {
  before: TINY_SQUARES,
  after: TINY_SQUARES,
  values: [2 ** -39, 2 ** 39],
  positionScale: 10,
  maximumCrossingPairs: 2
};

export const ANISOTROPIC_CARTOGRAM: CartogramQualityFixture = {
  ...IDENTITY_CARTOGRAM,
  gradients: [
    [1, 0, 0, 1],
    [1, 0, 0, 2 ** -24]
  ]
};

export const SMALL_CARTOGRAM_SHEAR = 2 ** -26;
export const SMALL_SHEAR_CARTOGRAM: CartogramQualityFixture = {
  ...IDENTITY_CARTOGRAM,
  gradients: [[1, SMALL_CARTOGRAM_SHEAR, 0, 1]]
};

const HOLE_UPPER_COORDINATE = 1 - 2 ** -24;
export const THIN_HOLE_CARTOGRAM: CartogramQualityFixture = {
  before: [
    [
      [
        rectangle(0, 0, 1, 1),
        rectangle(2 ** -26, 2 ** -26, HOLE_UPPER_COORDINATE, HOLE_UPPER_COORDINATE)
      ]
    ]
  ],
  after: [
    [
      [
        rectangle(0, 0, 1, 1),
        rectangle(2 ** -27, 2 ** -27, HOLE_UPPER_COORDINATE, HOLE_UPPER_COORDINATE)
      ]
    ]
  ],
  values: [1],
  positionScale: 10,
  maximumCrossingPairs: 0
};

// Factored 1 - holeWidth^2 avoids cancellation in the analytic expectation.
const beforeGap = 2 ** -24 + 2 ** -26;
const afterGap = 2 ** -24 + 2 ** -27;
export const THIN_HOLE_RELATIVE_AREA_ERROR =
  1 - (afterGap * (2 - afterGap)) / (beforeGap * (2 - beforeGap));

export const PAPER_TRANSLATION_CARTOGRAM: CartogramQualityFixture = {
  before: [[[rectangle(-0.5, -0.5, 0.5, 0.5)], [rectangle(3.5, -0.5, 4.5, 0.5)]]],
  after: [[[rectangle(-0.5, -0.5, 0.5, 0.5)], [rectangle(7.5, -0.5, 8.5, 0.5)]]],
  values: [1],
  positionScale: 10,
  maximumCrossingPairs: 2,
  maximumShapeShiftCells: 2,
  shapeGridSize: 9
};

const PAIRED_POLYGONS: Region = [
  [rectangle(0, 0, 2, 2)],
  [rectangle(4, 0, 6, 2)],
  [rectangle(8, 0, 10, 2)]
];
export const PAPER_UNPAIRED_CARTOGRAM: CartogramQualityFixture = {
  ...IDENTITY_CARTOGRAM,
  before: [PAIRED_POLYGONS.slice(0, 2), PAIRED_POLYGONS.slice(2)],
  after: [PAIRED_POLYGONS.slice(0, 1), PAIRED_POLYGONS.slice(1)],
  values: [2, 1],
  maximumShapeShiftCells: 2
};

export const PAPER_MOVEMENT_CARTOGRAM: CartogramQualityFixture = {
  ...IDENTITY_CARTOGRAM,
  after: IDENTITY_CARTOGRAM.after.map(region =>
    region.map(polygon => polygon.map(ring => ring.map(([x, y]) => [x + 3, y + 4])))
  ),
  maximumShapeShiftCells: 2
};

const TINY_CROSSING_SIDE = 2 ** -60;
const LARGE_EDGE_RING: Ring = [
  [1, 1],
  [0, 0],
  [2, 0]
];
const SMALL_EDGE_RING: Ring = [
  [TINY_CROSSING_SIDE, 0],
  [0, TINY_CROSSING_SIDE],
  [-TINY_CROSSING_SIDE, -TINY_CROSSING_SIDE]
];
const MIDDLE_REGIONS: Geometry = Array.from({length: 8}, (_, index) => [
  [rectangle(4 * index + 4, 4, 4 * index + 5, 5)]
]);
const MIXED_SCALE_GEOMETRY: Geometry = [
  [[LARGE_EDGE_RING]],
  ...MIDDLE_REGIONS,
  [[SMALL_EDGE_RING]]
];
export const MIXED_CROSSING_CARTOGRAM: CartogramQualityFixture = {
  before: MIXED_SCALE_GEOMETRY,
  after: MIXED_SCALE_GEOMETRY,
  values: MIXED_SCALE_GEOMETRY.map(() => 1),
  positionScale: 10,
  maximumCrossingPairs: 8,
  shapeGridSize: 8
};

export const UNRESOLVED_CROSSING_CARTOGRAM: CartogramQualityFixture = {
  ...IDENTITY_CARTOGRAM,
  after: [
    [
      [
        [
          [2 ** -120, 1],
          [1, 2 ** -120],
          [0, 0]
        ]
      ]
    ],
    [
      [
        [
          [WIDE_COORDINATE, WIDE_COORDINATE],
          [0, 0],
          [WIDE_COORDINATE, 0]
        ]
      ]
    ]
  ]
};

export const PARTIAL_CARTOGRAM: CartogramQualityFixture = {
  ...IDENTITY_CARTOGRAM,
  after: [
    IDENTITY_CARTOGRAM.after[0],
    [
      [
        [
          [NaN, 0],
          [5, 0],
          [5, 1],
          [4, 1]
        ]
      ]
    ]
  ]
};

export const BOTH_EDGES_SUBDIVIDED_CARTOGRAM: CartogramQualityFixture = {
  ...UNEQUAL_FOLD_CARTOGRAM,
  after: [
    [
      [
        [
          [0, 0],
          [2, 2],
          [4, 4],
          [0, 4],
          [2, 2],
          [4, 0]
        ]
      ]
    ]
  ]
};

const BELOW_AREA_FLOOR: Geometry = [
  [[rectangle(0, 0, 2 ** -70, 2 ** -70)]],
  [[rectangle(2 ** -69, 0, 3 * 2 ** -70, 2 ** -70)]]
];
export const NORMAL_TINY_CARTOGRAM: CartogramQualityFixture = {
  ...IDENTITY_CARTOGRAM,
  before: BELOW_AREA_FLOOR,
  after: BELOW_AREA_FLOOR
};

const OVERLAP_RING: Ring = rectangle(0, 0, 2, 4);
export const OVERLAPPING_RING_CARTOGRAM: CartogramQualityFixture = {
  ...UNEQUAL_FOLD_CARTOGRAM,
  after: [[[[...OVERLAP_RING, ...OVERLAP_RING]]]]
};
