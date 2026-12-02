// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const WIDE_COORDINATE = 2 ** 24;
const FLOAT32_UNIT = 2 ** -23;

export const LINE_BOUNDARY_FIXTURES = [
  {
    name: 'exact lower-left corner',
    line: [WIDE_COORDINATE, 1, WIDE_COORDINATE + 20, 1 + 6 * FLOAT32_UNIT],
    bounds: [WIDE_COORDINATE + 10, 1 + 3 * FLOAT32_UNIT, WIDE_COORDINATE + 20, 2],
    clipped: [
      WIDE_COORDINATE + 10,
      1 + 3 * FLOAT32_UNIT,
      WIDE_COORDINATE + 20,
      1 + 6 * FLOAT32_UNIT
    ]
  },
  {
    name: 'exact upper-left corner',
    line: [WIDE_COORDINATE, 1 + 6 * FLOAT32_UNIT, WIDE_COORDINATE + 20, 1],
    bounds: [WIDE_COORDINATE + 10, 0, WIDE_COORDINATE + 20, 1 + 3 * FLOAT32_UNIT],
    clipped: [WIDE_COORDINATE + 10, 1 + 3 * FLOAT32_UNIT, WIDE_COORDINATE + 20, 1]
  },
  {
    name: 'non-corner crossing rounded to the lower bound',
    line: [WIDE_COORDINATE, 1, WIDE_COORDINATE + 18, 1 + 46 * FLOAT32_UNIT],
    bounds: [WIDE_COORDINATE + 2, 1 + 5 * FLOAT32_UNIT, WIDE_COORDINATE + 18, 2],
    clipped: [
      WIDE_COORDINATE + 2,
      1 + 5 * FLOAT32_UNIT,
      WIDE_COORDINATE + 18,
      1 + 46 * FLOAT32_UNIT
    ]
  }
].map(({name, line, bounds, clipped}) => ({
  name,
  bounds,
  // Each fixture includes the same segment in both directions.
  coordinates: [...line, ...line.slice(2), ...line.slice(0, 2)],
  expected: [...clipped, ...clipped.slice(2), ...clipped.slice(0, 2)]
}));
