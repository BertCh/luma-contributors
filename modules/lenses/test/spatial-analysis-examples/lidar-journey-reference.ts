// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Closed-form expectations for the original LAS plot. The reference does not call a contributor. */
export function getTinyLidarJourneyReference() {
  // A radius-one erosion followed by dilation needs the full 5×5 support window.
  const supportedCells = Array.from({length: 5}, (_, row) =>
    Array.from({length: 8}, (_, column) => (row + 2) * 12 + column + 2)
  ).flat();
  const tree = {
    // At column 5, row 6, the single positive-height canopy cell is its own smoothed summit.
    cell: 77,
    marker: 78,
    position: [5.5, 6.5, 8],
    pointSourceRows: [108, 109, 110],
    // Ground plus three vegetation hits. The return at exactly 2 m is included in the tree
    // population and is outside the strict cover numerator.
    pointCount: 4,
    canopyCover: 1 / 2,
    pointDensity: 4,
    heightPercentile: [3, 7.4],
    returnRatio: [1 / 2, 1 / 4, 1 / 4, ...Array<number>(12).fill(0)]
  };
  const west = {
    windowId: 'west-roof',
    sourceRows: [114, 115, 116, 117, 118, 119, 120, 121, 122],
    vertexSourceRows: [114, 116, 122, 120],
    ring: [
      [2.25, 2.25],
      [4.25, 2.25],
      [4.25, 4.25],
      [2.25, 4.25],
      [2.25, 2.25]
    ],
    exportRing: [
      [-120 + 9 / 4096, 45 + 9 / 8192],
      [-120 + 17 / 4096, 45 + 9 / 8192],
      [-120 + 17 / 4096, 45 + 17 / 8192],
      [-120 + 9 / 4096, 45 + 17 / 8192],
      [-120 + 9 / 4096, 45 + 9 / 8192]
    ],
    // z = 39/8 + x/2, so (-1, 0, 2) · (x,y,z) = 39/4.
    coefficients: [-1 / Math.sqrt(5), 0, 2 / Math.sqrt(5), -39 / (4 * Math.sqrt(5))],
    areaSquareMetres: 4
  };
  const east = {
    windowId: 'east-roof',
    sourceRows: [124, 125, 126, 127, 128, 129, 130, 131, 132],
    vertexSourceRows: [124, 126, 132, 130],
    ring: [
      [7.25, 2.25],
      [9.25, 2.25],
      [9.25, 4.25],
      [7.25, 4.25],
      [7.25, 2.25]
    ],
    exportRing: [
      [-120 + 29 / 4096, 45 + 9 / 8192],
      [-120 + 37 / 4096, 45 + 9 / 8192],
      [-120 + 37 / 4096, 45 + 17 / 8192],
      [-120 + 29 / 4096, 45 + 17 / 8192],
      [-120 + 29 / 4096, 45 + 9 / 8192]
    ],
    // z = 157/16 - x/4, so (1, 0, 4) · (x,y,z) = 157/4.
    coefficients: [1 / Math.sqrt(17), 0, 4 / Math.sqrt(17), -157 / (4 * Math.sqrt(17))],
    areaSquareMetres: 4
  };
  return {supportedCells, supportedGroundCount: 41, tree, roofs: [west, east]};
}

/** Five adjacent canopy cells span a 1 m step in terrain. The western side of x=0 is critical. */
export function getBoundaryCrownPlot() {
  const width = 52;
  const height = 7;
  const positions: number[] = [];
  const classifications: number[] = [];
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      positions.push(-95 + column * 2, -5 + row * 2, column < 48 ? 0 : 1);
      classifications.push(2);
    }
  }
  // Canopy heights after correct normalization are [10, 6, 3, 4, 8].
  positions.push(-5, 1, 10, -3, 1, 6, -(2 ** -24), 1, 3, 0, 1, 5, 3, 1, 9);
  classifications.push(5, 5, 5, 5, 5);
  // A 3×3 PMF with dh0=0.3 rejects 0.4 m. The prior radius-scaled threshold accepted it.
  positions.push(-3, -1, 0.4);
  classifications.push(1);
  return {
    positions: Float32Array.from(positions),
    classifications: Uint32Array.from(classifications)
  };
}
