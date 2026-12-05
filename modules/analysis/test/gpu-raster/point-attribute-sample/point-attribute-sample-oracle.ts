// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type PointAttributeFixture = {
  width: number;
  height: number;
  pointMap: Float32Array;
  normals: Float32Array;
  validity: Uint32Array;
  points: Float32Array;
  pairIndices: Uint32Array;
  searchRadius: number;
};

// Every float32 pixel coordinate is an integer multiple of 2^-149.
const PIXEL_SCALE = 2 ** 149;

/** Float64 interpolation and metric oracle with exhaustive exact fallback comparisons. */
export function samplePointAttributesOnCPU(scene: PointAttributeFixture, complete = 1) {
  const {width, height, pointMap, normals, validity, points, pairIndices, searchRadius} = scene;
  const pointCount = points.length / 2;
  const pairCount = pairIndices.length / 2;
  const result = {
    positions: new Float32Array(pointCount * 3).fill(NaN),
    normals: new Float32Array(pointCount * 3).fill(NaN),
    depth: new Float32Array(pointCount).fill(NaN),
    range: new Float32Array(pointCount).fill(NaN),
    validity: new Uint32Array(pointCount),
    distance: new Float32Array(pairCount).fill(NaN),
    pairValidity: new Uint32Array(pairCount)
  };
  const pixels = Array.from(validity, (_, row) => row).map(row => {
    const position = Array.from(pointMap.subarray(row * 3, row * 3 + 3));
    const direction = Array.from(normals.subarray(row * 3, row * 3 + 3));
    return {
      column: row % width,
      line: Math.floor(row / width),
      position,
      direction,
      valid:
        Boolean(validity[row]) &&
        position.every(Number.isFinite) &&
        position[2] > 0 &&
        direction.every(Number.isFinite) &&
        Math.hypot(...direction) >= 1e-12
    };
  });
  for (let row = 0; row < pointCount && complete === 1; row++) {
    const [column, line] = points.subarray(row * 2, row * 2 + 2);
    if (!(column >= 0 && column <= width - 1 && line >= 0 && line <= height - 1)) continue;
    const left = Math.floor(column);
    const right = Math.ceil(column);
    const top = Math.floor(line);
    const bottom = Math.ceil(line);
    const horizontalFraction = column - left;
    const verticalFraction = line - top;
    const support = pixels
      .filter(
        pixel =>
          pixel.column >= left && pixel.column <= right && pixel.line >= top && pixel.line <= bottom
      )
      .map(pixel => ({
        ...pixel,
        weight:
          (pixel.column === left ? 1 - horizontalFraction : horizontalFraction) *
          (pixel.line === top ? 1 - verticalFraction : verticalFraction)
      }));
    let position: number[];
    let direction: number[];
    if (support.every(pixel => pixel.valid)) {
      position = [0, 1, 2].map(axis =>
        support.reduce((sum, pixel) => sum + pixel.position[axis] * pixel.weight, 0)
      );
      direction = [0, 1, 2].map(axis =>
        support.reduce((sum, pixel) => sum + pixel.direction[axis] * pixel.weight, 0)
      );
    } else {
      position = [];
      direction = [];
    }
    if (!direction.length || Math.hypot(...direction) < 1e-12) {
      const queryColumn = BigInt(column * PIXEL_SCALE);
      const queryLine = BigInt(line * PIXEL_SCALE);
      let bestSquared = BigInt(searchRadius * PIXEL_SCALE) ** 2n;
      let nearest: (typeof pixels)[number] | undefined;
      for (const pixel of pixels) {
        if (!pixel.valid) continue;
        const horizontal = BigInt(pixel.column * PIXEL_SCALE) - queryColumn;
        const vertical = BigInt(pixel.line * PIXEL_SCALE) - queryLine;
        const squared = horizontal * horizontal + vertical * vertical;
        if (squared < bestSquared || (squared === bestSquared && nearest === undefined)) {
          nearest = pixel;
          bestSquared = squared;
        }
      }
      if (!nearest) continue;
      ({position, direction} = nearest);
    }
    const normalLength = Math.hypot(...direction);
    result.positions.set(position, row * 3);
    result.normals.set(
      direction.map(component => component / normalLength),
      row * 3
    );
    result.depth[row] = result.positions[row * 3 + 2];
    const range = Math.fround(Math.hypot(...result.positions.subarray(row * 3, row * 3 + 3)));
    if (Number.isFinite(range)) result.range[row] = range;
    result.validity[row] = 1;
  }
  for (let row = 0; row < pairCount; row++) {
    const [left, right] = pairIndices.subarray(row * 2, row * 2 + 2);
    if (!result.validity[left] || !result.validity[right]) continue;
    const separation = Math.hypot(
      result.positions[left * 3] - result.positions[right * 3],
      result.positions[left * 3 + 1] - result.positions[right * 3 + 1],
      result.positions[left * 3 + 2] - result.positions[right * 3 + 2]
    );
    if (Number.isFinite(Math.fround(separation))) {
      result.distance[row] = separation;
      result.pairValidity[row] = 1;
    }
  }
  return result;
}

export function createPointAttributeFixture(): PointAttributeFixture {
  const width = 5;
  const height = 4;
  const pointMap = new Float32Array(width * height * 3).fill(123);
  const normals = new Float32Array(pointMap.length).fill(1);
  const validity = new Uint32Array(width * height);
  function setPixel(column: number, line: number, position: number[], direction: number[]) {
    const row = line * width + column;
    pointMap.set(position, row * 3);
    normals.set(direction, row * 3);
    validity[row] = 7;
  }
  setPixel(0, 0, [0, 0, 2], [1, 0, 0]);
  setPixel(1, 0, [4, 0, 4], [0, 1, 0]);
  setPixel(0, 1, [0, 6, 6], [1, 0, 0]);
  setPixel(1, 1, [8, 10, 10], [0, 1, 0]);
  setPixel(2, 1, [22, 33, 44], [0, 0, 1]);
  setPixel(3, 0, [3, 4, 12], [0, 0, -1]);
  setPixel(3, 2, [-3, 5, 7], [0, 0, 1]);
  setPixel(0, 2, [0, 12, 9], [1, 0, 0]);
  setPixel(1, 2, [11, 11, 11], [-1, 0, 0]);
  setPixel(4, 0, [Infinity, 4, 20], [0, 0, 1]);
  setPixel(4, 1, [4, 4, -20], [0, 0, 1]);
  setPixel(4, 2, [4, 4, 20], [0, 0, 0]);
  setPixel(2, 3, [4, 4, 20], [0, NaN, 1]);
  return {
    width,
    height,
    pointMap,
    normals,
    validity,
    searchRadius: 1,
    points: Float32Array.of(
      0.25,
      0.5, // 0: four unequal positive weights
      0,
      0, // 1: on-axis reference for pair distances
      3,
      1, // 2: fallback tie between two rows at exactly radius one
      2.75,
      1.5, // 3: lower valid neighbor wins despite the upper row appearing first
      4,
      3, // 4: a valid diagonal is inside the square but outside the disk
      1,
      0, // 5: exact center with a masked zero-weight neighbor
      0.5,
      2, // 6: canceled normal falls back, with a same-row tie
      4,
      0, // 7: nonfinite XYZ despite the mask, then fallback
      4,
      2, // 8: zero normal despite the mask, then fallback
      4,
      1, // 9: no valid candidate near a negative depth
      -0.25,
      0, // 10: outside
      NaN,
      0, // 11: nonfinite coordinate
      0,
      Infinity, // 12: nonfinite coordinate
      4.25,
      2, // 13: outside even though there is a nearby valid neighbor
      2,
      3, // 14: nonfinite normal with no valid neighbor in the radius
      0,
      0.75 // 15: interpolates vertically on an integer X axis
    ),
    pairIndices: Uint32Array.of(1, 2, 2, 1, 3, 3, 1, 4, 0xffffffff, 0, 3, 8, 0, 16, 0, 1)
  };
}

function sparsePointAttributeFixture(
  width: number,
  height: number,
  searchRadius: number,
  points: Float32Array,
  pixels: readonly (readonly [row: number, depth: number])[]
): PointAttributeFixture {
  const pointMap = new Float32Array(width * height * 3);
  const normals = new Float32Array(pointMap.length);
  const validity = new Uint32Array(width * height);
  for (const [row, depth] of pixels) {
    pointMap.set([0, 0, depth], row * 3);
    normals.set([0, 1, 0], row * 3);
    validity[row] = 1;
  }
  return {
    width,
    height,
    searchRadius,
    points,
    pointMap,
    normals,
    validity,
    pairIndices: new Uint32Array(0)
  };
}

export const FLOAT32_MAXIMUM = Math.fround(2 ** 128 - 2 ** 104);

export const pointAttributePredicateFixtures = [
  {
    name: 'chooses the closer lower pixel when float32 squared distances coincide',
    scene: sparsePointAttributeFixture(5, 2, 5, Float32Array.of(0, 0.5 + 2 ** -24), [
      [4, 3],
      [9, 7]
    ]),
    expected: {positions: [0, 0, 7], depth: [7], normals: [0, 1, 0], validity: [1]}
  },
  {
    name: 'excludes a pixel just outside the radius despite rounded squared distance',
    scene: sparsePointAttributeFixture(2, 2, 1, Float32Array.of(1, 2 ** -13), [[0, 3]]),
    expected: {positions: [NaN, NaN, NaN], depth: [NaN], normals: [NaN, NaN, NaN], validity: [0]}
  },
  {
    name: 'includes the masked upper corner in bilinear support even at a tiny positive fraction',
    scene: sparsePointAttributeFixture(2, 1, 0, Float32Array.of(2 ** -55, 0, 1, 0), [[0, 3]]),
    expected: {
      positions: [NaN, NaN, NaN, NaN, NaN, NaN],
      depth: [NaN, NaN],
      normals: [NaN, NaN, NaN, NaN, NaN, NaN],
      validity: [0, 0]
    }
  }
] as const;

export function createRoundedDistanceFixture(): PointAttributeFixture {
  return {
    width: 5,
    height: 1,
    searchRadius: 0,
    pointMap: Float32Array.of(
      FLOAT32_MAXIMUM,
      0,
      1,
      -(2 ** 102),
      0,
      1,
      3e38,
      3e38,
      1,
      -(2 ** 103),
      0,
      1,
      2 ** 103,
      0,
      1
    ),
    normals: Float32Array.of(0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0),
    validity: Uint32Array.of(1, 1, 1, 1, 1),
    points: Float32Array.of(0, 0, 1, 0, 2, 0, 3, 0, 4, 0),
    // The last two pairs land exactly at the upper and lower rounding midpoints.
    pairIndices: Uint32Array.of(0, 1, 0, 3, 0, 4)
  };
}
