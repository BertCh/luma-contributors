// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Hand-assigned cell occupants, from the north-west cell across each row. */
export function getPointCloudSurfaceOracle(): Record<string, number[]> {
  const cells = [
    {ground: [4, -2], vegetation: [8]},
    {ground: [], vegetation: [-3]},
    {ground: [], vegetation: []},
    {ground: [5], vegetation: []},
    {ground: [0], vegetation: [7]},
    {ground: [], vegetation: []}
  ];
  // The east-face point at X=16 belongs to no cell. X=12 is in the middle column.
  const terrain = cells.map(({ground}) => (ground.length ? Math.min(...ground) : 0));
  const surface = cells.map(({ground, vegetation}) =>
    ground.length + vegetation.length ? Math.max(...ground, ...vegetation) : 0
  );
  const terrainValidity = cells.map(({ground}) => Number(ground.length > 0));
  const surfaceValidity = cells.map(({ground, vegetation}) =>
    Number(ground.length + vegetation.length > 0)
  );
  return {
    terrain,
    surface,
    canopy: terrain.map((elevation, index) =>
      terrainValidity[index] ? surface[index] - elevation : 0
    ),
    coverage: terrainValidity.map((hasGround, index) => 2 * hasGround + surfaceValidity[index]),
    terrainValidity,
    surfaceValidity,
    canopyValidity: terrainValidity.slice()
  };
}

/** Identical corners reduce bilinear interpolation to translation, including at the upper corner. */
export function getDatumGridTransformOracle(): Record<string, number[]> {
  const coveredPositions = [
    [10, 20, 7],
    [11, 21, 13],
    [12, 24, -2]
  ];
  return {
    transformedPositions: [
      ...coveredPositions.flatMap(([longitude, latitude, height]) => [
        longitude + 1 / 8,
        latitude - 1 / 4,
        height + 6
      ]),
      NaN,
      NaN,
      NaN
    ],
    // Longitude 13 is east of the sample grid, whose last sample is at longitude 12.
    status: [0, 0, 0, 2]
  };
}
