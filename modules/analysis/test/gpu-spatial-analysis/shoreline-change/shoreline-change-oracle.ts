// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number];
type Line = readonly Point[];

export type ShorelineScenario = {
  baseline: readonly Line[];
  queryPositions: readonly Point[];
  transectIds: readonly number[];
  shorelines: readonly (readonly Line[])[];
  years: readonly number[];
  positionalUncertainty: readonly number[];
  radius: number;
  landwardDistance: number;
  seawardDistance: number;
  seawardSide: 'left' | 'right';
  confidenceLevel: number;
};

const subtract = (left: Point, right: Point): Point => [left[0] - right[0], left[1] - right[1]];
const dot = (left: Point, right: Point): number => left[0] * right[0] + left[1] * right[1];
const cross = (left: Point, right: Point): number => left[0] * right[1] - left[1] * right[0];
const move = (origin: Point, direction: Point, distance: number): Point => [
  origin[0] + direction[0] * distance,
  origin[1] + direction[1] * distance
];

function findTransect(
  scenario: ShorelineScenario,
  query: Point
): readonly [Point, Point] | undefined {
  if (!query.every(Number.isFinite)) return undefined;
  let closestDistance = Infinity;
  let transect: readonly [Point, Point] | undefined;
  for (const line of scenario.baseline) {
    for (let vertex = 1; vertex < line.length; vertex++) {
      const start = line[vertex - 1];
      if (!start.every(Number.isFinite) || !line[vertex].every(Number.isFinite)) continue;
      const step = subtract(line[vertex], start);
      const length = Math.hypot(...step);
      if (length === 0) continue;
      const tangent: Point = [step[0] / length, step[1] / length];
      const measure = Math.min(length, Math.max(0, dot(subtract(query, start), tangent)));
      const origin = move(start, tangent, measure);
      const separation = Math.hypot(...subtract(query, origin));
      if (separation >= closestDistance || separation > scenario.radius) continue;
      const side = scenario.seawardSide === 'left' ? 1 : -1;
      const normal: Point = [-side * tangent[1], side * tangent[0]];
      closestDistance = separation;
      transect = [
        move(origin, normal, -scenario.landwardDistance),
        move(origin, normal, scenario.seawardDistance)
      ];
    }
  }
  return transect;
}

function highestCrossingFraction(
  transect: readonly [Point, Point],
  lines: readonly Line[]
): number {
  const [land, sea] = transect;
  const direction = subtract(sea, land);
  let fraction = -Infinity;
  for (const line of lines) {
    for (let vertex = 1; vertex < line.length; vertex++) {
      const edge = subtract(line[vertex], line[vertex - 1]);
      if (edge[0] === 0 && edge[1] === 0) continue;
      const fromLand = subtract(line[vertex - 1], land);
      const denominator = cross(direction, edge);
      if (denominator !== 0) {
        const along = cross(fromLand, edge) / denominator;
        const across = cross(fromLand, direction) / denominator;
        if (along >= 0 && along <= 1 && across >= 0 && across <= 1) {
          fraction = Math.max(fraction, along);
        }
      } else if (cross(fromLand, direction) === 0) {
        const first = dot(fromLand, direction) / dot(direction, direction);
        const second = dot(subtract(line[vertex], land), direction) / dot(direction, direction);
        const upper = Math.min(1, Math.max(first, second));
        if (upper >= Math.max(0, Math.min(first, second))) fraction = Math.max(fraction, upper);
      }
    }
  }
  return fraction;
}

function interval(rate: number, halfWidth: number): number[] {
  return [rate, halfWidth, rate - halfWidth, rate + halfWidth];
}

function criticalValue(confidence: number, degreesOfFreedom: number): number {
  // Substitute t = sqrt(df) tan(angle) into the Student density. Confidence is the
  // cos^(df-1) integral over [0, angle] divided by that over [0, pi/2].
  const power = degreesOfFreedom - 1;
  function cosineIntegral(angle: number): number {
    const sine = Math.sin(angle);
    const cosine = Math.cos(angle);
    const odd = power % 2;
    let integral = odd ? sine : angle;
    for (let exponent = 2 + odd; exponent <= power; exponent += 2) {
      integral = (sine * cosine ** (exponent - 1) + (exponent - 1) * integral) / exponent;
    }
    return integral;
  }
  let lower = 0;
  let upper = Math.PI / 2;
  const integralAtConfidence = confidence * cosineIntegral(upper);
  for (let iteration = 0; iteration < 64; iteration++) {
    const midpoint = (lower + upper) / 2;
    if (cosineIntegral(midpoint) < integralAtConfidence) lower = midpoint;
    else upper = midpoint;
  }
  return Math.sqrt(degreesOfFreedom) * Math.tan((lower + upper) / 2);
}

function fitRates(distances: number[], scenario: ShorelineScenario) {
  const observations = distances
    .map((distance, row) => ({distance, row, date: scenario.years[row]}))
    .filter(({distance, date}) => Number.isFinite(distance) && Number.isFinite(date))
    .sort((left, right) => left.date - right.date || left.row - right.row);
  const missing = interval(NaN, NaN);
  const validCount = observations.length;
  if (validCount < 2) return {endpointRate: missing, regressionRate: missing, validCount};
  const earliest = observations[0];
  const newestDate = observations[validCount - 1].date;
  const latest = observations.find(observation => observation.date === newestDate)!;
  const span = latest.date - earliest.date;
  if (span === 0) return {endpointRate: missing, regressionRate: missing, validCount};

  const uncertainty = [
    scenario.positionalUncertainty[earliest.row],
    scenario.positionalUncertainty[latest.row]
  ];
  const endpointRate = interval(
    (latest.distance - earliest.distance) / span,
    uncertainty.every(value => Number.isFinite(value) && value >= 0)
      ? Math.hypot(...uncertainty) / span
      : NaN
  );
  if (validCount < 3) return {endpointRate, regressionRate: missing, validCount};
  // Pairwise OLS identity: the numerator and denominator each equal n times the centred sum.
  let pairTimeSquares = 0;
  let pairCrossProducts = 0;
  for (let first = 0; first < validCount; first++) {
    for (let second = first + 1; second < validCount; second++) {
      const time = observations[second].date - observations[first].date;
      const distance = observations[second].distance - observations[first].distance;
      pairTimeSquares += time ** 2;
      pairCrossProducts += time * distance;
    }
  }
  const slope = pairCrossProducts / pairTimeSquares;
  const intercept =
    observations.reduce(
      (sum, observation) => sum + observation.distance - slope * observation.date,
      0
    ) / validCount;
  const residualSquares = observations.reduce(
    (sum, observation) =>
      sum + (observation.distance - (intercept + slope * observation.date)) ** 2,
    0
  );
  const degreesOfFreedom = validCount - 2;
  const slopeError = Math.sqrt(
    (residualSquares * validCount) / (degreesOfFreedom * pairTimeSquares)
  );
  const halfWidth = criticalValue(scenario.confidenceLevel, degreesOfFreedom) * slopeError;
  return {endpointRate, regressionRate: interval(slope, halfWidth), validCount};
}

/** Binary64 oracle for the fixed-size test cases, independent of the graph and the parameter packer. */
export function referenceShorelineChange(scenario: ShorelineScenario) {
  return scenario.queryPositions.map(query => {
    const transect = findTransect(scenario, query);
    const distances = scenario.shorelines.map(lines => {
      if (!transect) return NaN;
      const fraction = highestCrossingFraction(transect, lines);
      return Number.isFinite(fraction)
        ? fraction * (scenario.landwardDistance + scenario.seawardDistance) -
            scenario.landwardDistance
        : NaN;
    });
    return {
      positions: transect ? [...transect[0], ...transect[1]] : [NaN, NaN, NaN, NaN],
      transectValidity: Number(Boolean(transect)),
      validity: distances.map(distance => Number(Number.isFinite(distance))),
      distances,
      ...fitRates(distances, scenario)
    };
  });
}

export const TRANSLATING_SHORES: ShorelineScenario = {
  baseline: [
    [
      [0, 0],
      [5, 0],
      [10, 0]
    ],
    [
      [30, 0],
      [30, 5],
      [30, 10]
    ]
  ],
  queryPositions: [
    [7, 0.5],
    [29.5, 7],
    [100, 100]
  ],
  transectIds: [4000000000, 21, 803],
  years: [5, 0, 2, 4, 1],
  shorelines: [5, 0, 2, 4, 1].map(year => {
    if (year === 4) return [];
    const height = 2 * year - 5;
    const east = 26 + 2 * year;
    const shoreline: Line[] = [
      [
        [-4, height],
        [7, height],
        [15, height]
      ],
      [
        [year === 2 ? east + 2 : east, 6],
        [year === 2 ? east + 2 : east, 8]
      ],
      // Second, more landward crossing on the first transect, stored after the winner.
      [
        [3, height - 2],
        [10, height - 2]
      ]
    ];
    // The overlap extends from the transverse crossing to the baseline and wins at that end.
    if (year === 2)
      shoreline.push([
        [32, 7],
        [30, 7]
      ]);
    return shoreline;
  }),
  positionalUncertainty: [4, 3, 8, NaN, 5],
  radius: 2,
  landwardDistance: 10,
  seawardDistance: 10,
  seawardSide: 'left',
  confidenceLevel: 0.95
};

/**
 * Original four-survey geometry reproducing Fig. 38's LRR of 1.34 and LCI95 of 0.50.
 * On years [-3,-1,1,3] around the midpoint, the residual pattern [1,-3,3,-1] is orthogonal
 * to both regression columns. Its sum of squares is 20 times the squared amplitude.
 * https://doi.org/10.3133/ofr20211091
 */
// For two degrees of freedom, central coverage is t / sqrt(t^2 + 2).
// Solving at 19/20 coverage gives t = 19 * sqrt(2 / 39). The slope error is amplitude / sqrt(2).
const WORKED_RESIDUAL_AMPLITUDE = Math.sqrt(39) / 38;

export const DSAS_STYLE_SHORES: ShorelineScenario = {
  baseline: [
    [
      [10, 0],
      [0, 0]
    ]
  ],
  queryPositions: [[4, 0]],
  transectIds: [165],
  years: [6, 0, 4, 2],
  shorelines: [6, 0, 4, 2].map(year => {
    const residual = [1, -3, 3, -1][year / 2] * WORKED_RESIDUAL_AMPLITUDE;
    const height = 20 + 1.34 * (year - 3) + residual;
    return [
      [
        [0, height],
        [10, height]
      ]
    ];
  }),
  positionalUncertainty: [4, 3, 10, 7],
  radius: 1,
  landwardDistance: 0,
  seawardDistance: 40,
  seawardSide: 'right',
  confidenceLevel: 0.95
};

export const WORKED_ENDPOINT_RATE = 1.34 - WORKED_RESIDUAL_AMPLITUDE / 3;

// USGS DSAS 4.3 manual, figures 40, 41 and 45. The diagram labels are the inputs.
// https://cmgds.marine.usgs.gov/publications/DSAS/of2008-1278/data/DSASv4_3.pdf#page=49
const PUBLISHED_SURVEYS = [
  [1936, 2, 8, 28.94],
  [1950, 11, 25, 26.16],
  [1963, 2, 21, 18.38],
  [1971, 3, 30, 47.68],
  [1974, 10, 3, 39.33],
  [1977, 1, 26, 39.91],
  [1983, 3, 15, 82.43],
  [1987, 1, 18, 81.94],
  [1989, 4, 13, 89.37],
  [1994, 8, 24, 85.41],
  [2004, 9, 21, 99.95],
  [2005, 12, 6, 104.97]
] as const;

export const PUBLISHED_DSAS_SHORES: ShorelineScenario = {
  ...DSAS_STYLE_SHORES,
  years: PUBLISHED_SURVEYS.map(
    ([year, month, day]) => (Date.UTC(year, month - 1, day) - Date.UTC(1936, 1, 8)) / 31_557_600_000
  ),
  shorelines: PUBLISHED_SURVEYS.map(([, , , distance]) => [
    [
      [0, distance],
      [10, distance]
    ]
  ]),
  positionalUncertainty: PUBLISHED_SURVEYS.map(() => NaN),
  seawardDistance: 120
};

export const TWO_DATE_SHORES: ShorelineScenario = {
  ...DSAS_STYLE_SHORES,
  years: [0, 2, 4],
  shorelines: [1, 5, 9].map(distance => [
    [
      [0, distance],
      [10, distance]
    ]
  ]),
  positionalUncertainty: [3, 4, 5]
};

export const REPEATED_BASELINE_SHORES: ShorelineScenario = {
  ...TWO_DATE_SHORES,
  baseline: [
    [
      [0, 0],
      [0, 0],
      [10, 0],
      [NaN, 0]
    ]
  ],
  queryPositions: [
    [0, 0],
    [NaN, 0]
  ],
  transectIds: [1, 2],
  seawardSide: 'left'
};

export const EAST_FACING_OVERLAP: ShorelineScenario = {
  ...DSAS_STYLE_SHORES,
  baseline: [
    [
      [30, -5],
      [30, 5]
    ]
  ],
  queryPositions: [[30, 0]],
  years: [0],
  shorelines: [
    [
      [
        [30, 0],
        [32, 0]
      ]
    ]
  ],
  positionalUncertainty: [NaN]
};

export const OBLIQUE_CROSSING: ShorelineScenario = {
  ...DSAS_STYLE_SHORES,
  baseline: [
    [
      [0, 0],
      [4, -3]
    ]
  ],
  queryPositions: [[0, 0]],
  seawardSide: 'left',
  seawardDistance: 5,
  years: [0],
  shorelines: [
    [
      [
        [0, 2 ** -23],
        [3, 4 - 2 ** -22]
      ]
    ]
  ],
  positionalUncertainty: [NaN]
};

export const EXTREME_REGRESSION_SHORES: ShorelineScenario = {
  ...TWO_DATE_SHORES,
  years: [0, 1, 2],
  shorelines: [0, 1e20, 0].map(distance => [
    [
      [0, distance],
      [10, distance]
    ]
  ]),
  seawardDistance: 2e20
};
