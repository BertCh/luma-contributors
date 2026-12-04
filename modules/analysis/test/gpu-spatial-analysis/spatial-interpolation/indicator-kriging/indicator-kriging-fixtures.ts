// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {IndicatorKrigingFixture} from './indicator-kriging-reference';

/**
 * Synthetic ordinary indicator fixture for gstat::krige. The first three query rows are also
 * specified in reproduce-gstat-indicator.R. The committed expectations are derived below.
 *
 * The last three input rows exercise mask, missing value, and missing coordinate handling.
 * The last query tests one invalid query in the same dispatch as valid queries.
 */
export const GSTAT_INDICATOR_FIXTURE: IndicatorKrigingFixture = {
  positions: [0, 0, 2, 0, 0.25, 0, 1.75, 0, NaN, 0],
  observations: [0, 2, 2, NaN, 0],
  mask: [2, 1, 0, 1, 1],
  queries: [0.25, 0, 1.75, 0, 0, 0, NaN, 0],
  thresholds: [-1, 0, 1, 1 + 2 ** -25, 2],
  covariance: [
    {model: 'spherical', sill: 1, range: 0.2},
    {model: 'spherical', sill: 1, range: 1},
    {model: 'spherical', sill: 0, range: 1, nugget: 1},
    {model: 'spherical', sill: 1, range: 0.5},
    {model: 'spherical', sill: 1, range: 0.2}
  ],
  neighborCount: 2
};

// The sample correlation is zero for every model. At x=1/4 the first sample's weight
// is (1 + C(1/4) - C(7/4))/2. For range 1, the pure nugget, and range 1/2 the
// weights are 209/256, 1/2 and 21/32. At x=7/4 the weights are their complements.
// At x=0 the first weight is 1.
export const GSTAT_INDICATOR_RAW = [
  0,
  209 / 256,
  1 / 2,
  21 / 32,
  1,
  0,
  47 / 256,
  1 / 2,
  11 / 32,
  1,
  0,
  1,
  1,
  1,
  1,
  NaN,
  NaN,
  NaN,
  NaN,
  NaN
];

// At x=1/4 the tied mean is 37/64 and violates the preceding 209/256, so all three
// lanes pool to 505/768. At x=7/4 the tied mean is 27/64, which is already ordered.
export const GSTAT_INDICATOR_CORRECTED = [
  0,
  505 / 768,
  505 / 768,
  505 / 768,
  1,
  0,
  47 / 256,
  27 / 64,
  27 / 64,
  1,
  0,
  1,
  1,
  1,
  1,
  NaN,
  NaN,
  NaN,
  NaN,
  NaN
];

/** The query is closer to the second row. A short range gives equal weights if both rows enter. */
export const INDICATOR_TWO_SAMPLE_FIXTURE: IndicatorKrigingFixture = {
  positions: [2, 0, 0, 0],
  observations: [2, 0],
  queries: [0.25, 0],
  thresholds: [0],
  covariance: [{model: 'spherical', sill: 1, range: 0.2}],
  neighborCount: 2
};

/** The middle sample has a negative kriging weight with the second model. */
export const INDICATOR_OVERSHOOT_FIXTURE: IndicatorKrigingFixture = {
  positions: [0, 0, 1, 0, 2, 0],
  observations: [2, 0, 2],
  queries: [2.5, 0],
  thresholds: [0, 1, 2],
  covariance: [0.2, 2, 2].map(range => ({model: 'spherical', sill: 1, range})),
  neighborCount: 3
};

// For the range-2 model the adjacent sample correlation is 5/16, and the query's
// covariances with the three samples are 0, 11/128, 81/128. Solving for the middle
// weight gives (1 - 2 * 5/16 + 2 * 11/128 - 81/128) / (3 - 4 * 5/16) = -11/224.
export const INDICATOR_OVERSHOOT_RAW = [1 / 3, -11 / 224, 1];
export const INDICATOR_OVERSHOOT_CORRECTED = [191 / 1344, 191 / 1344, 1];
