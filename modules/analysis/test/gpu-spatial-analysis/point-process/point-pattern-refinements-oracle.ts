// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number];
type Ring = readonly Point[];
export type PolygonWindow = readonly (readonly Ring[])[];

function rectangle(minimumX: number, minimumY: number, maximumX: number, maximumY: number): Ring {
  return [
    [minimumX, minimumY],
    [maximumX, minimumY],
    [maximumX, maximumY],
    [minimumX, maximumY],
    [minimumX, minimumY]
  ];
}

export const RECTANGLE_WINDOW: PolygonWindow = [[rectangle(0, 0, 10, 10)]];
export const UNIT_SQUARE_WINDOW: PolygonWindow = [[rectangle(0, 0, 1, 1)]];
export const WINDOW_WITH_HOLE: PolygonWindow = [[rectangle(0, 0, 10, 10), rectangle(4, 4, 6, 6)]];
export const DISCONNECTED_WINDOW: PolygonWindow = [
  [rectangle(0, 0, 4, 4)],
  [rectangle(5, 0, 9, 4)]
];

export type IsotropicFixture = {
  window: PolygonWindow;
  positions: readonly Point[];
  intensity: readonly number[];
  radii: readonly number[];
};

export const ROUNDED_DISTANCE_FIXTURE: IsotropicFixture = {
  window: RECTANGLE_WINDOW,
  positions: [
    [3, 5],
    [4, 5 + 2 ** -13]
  ],
  intensity: [1, 1],
  radii: [1, 1 + 2 ** -23]
};

export const ADJACENT_RADII_FIXTURE: IsotropicFixture = {
  window: RECTANGLE_WINDOW,
  positions: [
    [3, 5],
    [4.5, 5]
  ],
  intensity: [1, 1],
  radii: [1.5 - 2 ** -23, 1.5]
};

export const BOUNDARY_CASES: ReadonlyArray<{
  name: string;
  fixture: IsotropicFixture;
  boundaryIncluded: boolean;
  k: number;
}> = [
  {
    name: 'left edge',
    fixture: {
      window: RECTANGLE_WINDOW,
      positions: [
        [0, 5],
        [2, 5]
      ],
      intensity: [1, 1],
      radii: [2]
    },
    boundaryIncluded: false,
    k: 0
  },
  {
    name: 'right edge',
    fixture: {
      window: RECTANGLE_WINDOW,
      positions: [
        [10, 5],
        [9, 6]
      ],
      intensity: [1, 1],
      radii: [1.5]
    },
    boundaryIncluded: true,
    k: (2 + 4 / 3) / 100
  },
  {
    name: 'upper-right vertex',
    fixture: {
      window: RECTANGLE_WINDOW,
      positions: [
        [10, 10],
        [9, 9]
      ],
      intensity: [1, 1],
      radii: [1.5]
    },
    boundaryIncluded: true,
    k: 6 / 100
  },
  {
    name: 'lower-left vertex',
    fixture: {
      window: RECTANGLE_WINDOW,
      positions: [
        [0, 0],
        [2, 0]
      ],
      intensity: [1, 1],
      radii: [2]
    },
    boundaryIncluded: false,
    k: NaN
  }
];

function isInsideWindow([x, y]: Point, window: PolygonWindow): boolean {
  let inside = false;
  for (const polygon of window)
    for (const ring of polygon)
      for (let edge = 0; edge + 1 < ring.length; edge++) {
        const [startX, startY] = ring[edge];
        const [endX, endY] = ring[edge + 1];
        // For the ray from (x - epsilon², y - epsilon), the edge spans that height
        // when its endpoints lie on opposite sides of the >= y test.
        if (startY >= y === endY >= y) continue;
        const rise = endY - startY;
        const run = endX - startX;
        const horizontalDifference = ((startX - x) * rise + (y - startY) * run) * Math.sign(rise);
        // With a zero constant term, the ray gap is -epsilon * run/rise + epsilon².
        if (horizontalDifference > 0 || (horizontalDifference === 0 && run * rise <= 0))
          inside = !inside;
      }
  return inside;
}

function getWindowArea(window: PolygonWindow): number {
  let area = 0;
  for (const polygon of window) {
    for (const [ringIndex, ring] of polygon.entries()) {
      let doubledArea = 0;
      for (let vertex = 0; vertex + 1 < ring.length; vertex++) {
        doubledArea +=
          ring[vertex][0] * ring[vertex + 1][1] - ring[vertex][1] * ring[vertex + 1][0];
      }
      area += ((ringIndex === 0 ? 1 : -1) * Math.abs(doubledArea)) / 2;
    }
  }
  return area;
}

/** Intersect the circle with each segment and classify the midpoint of every intervening arc. */
function getCircleFraction(centre: Point, radius: number, window: PolygonWindow): number {
  if (radius === 0) return 1;
  const fullTurn = 2 * Math.PI;
  const angles = [0, fullTurn];
  for (const polygon of window)
    for (const ring of polygon)
      for (let edge = 0; edge + 1 < ring.length; edge++) {
        const startX = ring[edge][0] - centre[0];
        const startY = ring[edge][1] - centre[1];
        const directionX = ring[edge + 1][0] - ring[edge][0];
        const directionY = ring[edge + 1][1] - ring[edge][1];
        const squaredLength = directionX ** 2 + directionY ** 2;
        const projection = startX * directionX + startY * directionY;
        const constant = startX ** 2 + startY ** 2 - radius ** 2;
        const discriminant = projection ** 2 - squaredLength * constant;
        if (squaredLength === 0 || discriminant < 0) continue;
        const root = Math.sqrt(discriminant);
        for (const parameter of [
          (-projection - root) / squaredLength,
          (-projection + root) / squaredLength
        ]) {
          if (parameter < 0 || parameter > 1) continue;
          const angle = Math.atan2(
            startY + parameter * directionY,
            startX + parameter * directionX
          );
          angles.push(angle < 0 ? angle + fullTurn : angle);
        }
      }
  angles.sort((first, second) => first - second);
  let coveredAngle = 0;
  for (let index = 1; index < angles.length; index++) {
    const midpoint = (angles[index - 1] + angles[index]) / 2;
    if (
      isInsideWindow(
        [centre[0] + radius * Math.cos(midpoint), centre[1] + radius * Math.sin(midpoint)],
        window
      )
    ) {
      coveredAngle += angles[index] - angles[index - 1];
    }
  }
  return coveredAngle / fullTurn;
}

/** Float64 ordered-pair oracle. Geometry is independent of the shader's signed fans. */
export function computeIsotropicPatternOracle(fixture: IsotropicFixture) {
  const {window, positions, intensity, radii} = fixture;
  const area = getWindowArea(window);
  const included = positions.map(position => isInsideWindow(position, window));
  const valid =
    area > 0 &&
    included.some(Boolean) &&
    intensity.every((value, index) => !included[index] || (Number.isFinite(value) && value > 0)) &&
    radii.every((radius, index) => Number.isFinite(radius) && radius > (radii[index - 1] ?? 0));
  const status = radii.map<0 | 2 | 4>(() => (valid ? 0 : 2));
  const k = radii.map((radius, radiusIndex) => {
    if (!valid) return NaN;
    let sum = 0;
    for (const [first, centre] of positions.entries()) {
      if (!included[first]) continue;
      for (const [second, neighbor] of positions.entries()) {
        if (first === second || !included[second]) continue;
        const squaredSeparation = (centre[0] - neighbor[0]) ** 2 + (centre[1] - neighbor[1]) ** 2;
        if (squaredSeparation > radius ** 2) continue;
        const fraction = getCircleFraction(centre, Math.sqrt(squaredSeparation), window);
        if (!(fraction > 0)) {
          status[radiusIndex] = 4;
          return NaN;
        }
        sum += 1 / (area * fraction * intensity[first] * intensity[second]);
      }
    }
    return sum;
  });
  return {
    intensity: intensity.map((value, index) => (included[index] ? value : NaN)),
    k,
    pairCorrelation: k.map(
      (value, index) =>
        (value - (k[index - 1] ?? 0)) /
        (Math.PI *
          (radii[index] - (radii[index - 1] ?? 0)) *
          (radii[index] + (radii[index - 1] ?? 0)))
    ),
    status
  };
}

const CURVES = [
  [0, 1, 1, 2], // Sorted ranks [1, 2, 2, 3].
  [4, 3, 2, 1], // Same sorted ranks, at different ordinate positions.
  [1, 0, 3, 3], // [1, 2, 2, 2]: more extreme at the fourth rank.
  [3, 4, 0, 0], // [1, 1, 1, 2].
  [2, 2, 4, 4] // [1, 1, 3, 3].
];

export function getRankLengthFixture(observedRow: number) {
  return {
    observed: Float32Array.from(CURVES[observedRow]),
    simulations: Float32Array.from(CURVES.filter((_, row) => row !== observedRow).flat())
  };
}

/** Independent rank-count oracle. Compare multiplicities rather than sorting rank vectors. */
export function computeRankLengthOracle(
  observed: Float32Array,
  simulations: Float32Array,
  significanceLevel: number
) {
  const simulationCount = simulations.length / observed.length;
  const curves = Array.from({length: simulationCount}, (_, curve) =>
    simulations.subarray(curve * observed.length, (curve + 1) * observed.length)
  ).concat(observed);
  const statistics = Float32Array.of(NaN, NaN, 1 / curves.length, simulationCount);
  const lower = new Float32Array(observed.length).fill(NaN);
  const upper = lower.slice();
  const pValueInterval = Float32Array.of(NaN, NaN);
  const status = Uint32Array.of(1);
  const result = {statistics, lower, upper, pValueInterval, status};
  if (curves.some(curve => !curve.every(Number.isFinite))) return result;
  const histograms = curves.map(curve => {
    const histogram = new Uint32Array(curves.length + 2);
    for (const [ordinate, value] of curve.entries()) {
      const left = curves.filter(other => other[ordinate] < value).length;
      const right = curves.filter(other => other[ordinate] > value).length;
      const doubledRank = curves.length + 1 - Math.abs(left - right);
      histogram[doubledRank]++;
    }
    return histogram;
  });
  function compare(first: Uint32Array, second: Uint32Array): number {
    for (let rank = 2; rank < first.length; rank++) {
      if (first[rank] !== second[rank]) return second[rank] - first[rank];
    }
    return 0;
  }
  const observedHistogram = histograms[simulationCount];
  const strictCount = histograms.filter(
    histogram => compare(histogram, observedHistogram) < 0
  ).length;
  const inclusiveCount = histograms.filter(
    histogram => compare(histogram, observedHistogram) <= 0
  ).length;
  const retained = curves.filter(
    (_, curve) =>
      histograms.filter(other => compare(other, histograms[curve]) <= 0).length / curves.length >
      significanceLevel
  );
  for (let ordinate = 0; ordinate < observed.length; ordinate++) {
    lower[ordinate] = Math.min(...retained.map(curve => curve[ordinate]));
    upper[ordinate] = Math.max(...retained.map(curve => curve[ordinate]));
  }
  statistics[0] = observedHistogram.findIndex(frequency => frequency > 0) / 2;
  statistics[1] = inclusiveCount / curves.length;
  pValueInterval.set([strictCount / curves.length, inclusiveCount / curves.length]);
  status[0] = 0;
  return result;
}
