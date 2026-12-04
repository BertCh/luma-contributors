// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

type Rectangle = readonly [left: number, top: number, right: number, bottom: number];

// Rectangles are specified in pixel coordinates with edges away from pixel centers. The interior
// shell and courtyard masks match rasterstats with all_touched=False on these disjoint features.
export const FOOTPRINTS: readonly (readonly Rectangle[])[] = [
  [
    [0.25, 0.25, 7.75, 7.75],
    [4.15, 3.1, 4.85, 3.9]
  ],
  [[8.75, 1.25, 11.75, 4.75]],
  [[8.05, 0.1, 8.25, 0.35]]
];

export const GRID: GPURasterMetadata = {
  width: 12,
  height: 8,
  affine: [2, 0, 100, 0, -3, 224],
  pixelInterpretation: 'area'
};
export const GEOGRAPHIC_GRID: GPURasterMetadata = {
  width: 3,
  height: 3,
  // Use the exact packed value of 0.001 degree on both axes.
  affine: [Math.fround(0.001), 0, 0, 0, Math.fround(0.001), 0],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: 'EPSG:4326'}
};
export const UNPACKABLE_MEMBERSHIP_GRID: GPURasterMetadata = {
  width: 1,
  height: 1,
  affine: [1, 0, 999999.98, 0, 1, 0],
  pixelInterpretation: 'area'
};
export const MEMBERSHIP_RIGHT_EDGE = 1_000_000.5;
export const SURFACE_NO_DATA = -9999;
export const TERRAIN_NO_DATA = -100;
export const SLOPE_CLASS_EDGES = Float32Array.of(0, 5, 30, 90);
export const HEIGHT_PROBABILITIES = Float32Array.of(0, 0.25, 0.5, 0.75, 1);

export function createRoofScene(footprints = FOOTPRINTS) {
  const {width, height} = GRID;
  const surface = new Float32Array(width * height);
  const terrain = new Float32Array(width * height);
  const surfaceValidity = new Uint32Array(width * height).fill(2);
  const terrainValidity = new Uint32Array(width * height).fill(1);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const index = row * width + column;
      surface[index] = 53 + column;
      terrain[index] = 10 + column + row;
      if (column >= 9 && row >= 1 && row <= 4) surfaceValidity[index] = 0;
    }
  }
  surface[0] = SURFACE_NO_DATA;
  surface[7] = Infinity;
  surface[3 * width + 4] = 5000;
  terrain[7 * width + 7] = TERRAIN_NO_DATA;
  return {grid: GRID, surface, surfaceValidity, terrain, terrainValidity, footprints};
}

export function packFootprints(footprints = FOOTPRINTS, grid = GRID) {
  const values: number[] = [];
  const ringOffsets = [0];
  const polygonOffsets = [0];
  const [columnStep, , originX, , rowStep, originY] = grid.affine;
  for (const feature of footprints) {
    for (const [left, top, right, bottom] of feature) {
      for (const [column, row] of [
        [left, top],
        [right, top],
        [right, bottom],
        [left, bottom]
      ]) {
        values.push(originX + columnStep * column, originY + rowStep * row);
      }
      ringOffsets.push(values.length / 2);
    }
    polygonOffsets.push(ringOffsets.length - 1);
  }
  return {
    positions: Float32Array.from(values),
    featureOffsets: Uint32Array.from({length: footprints.length + 1}, (_, index) => index),
    polygonOffsets: Uint32Array.from(polygonOffsets),
    ringOffsets: Uint32Array.from(ringOffsets)
  };
}

export function createGeographicRoofScene(): ReturnType<typeof createRoofScene> {
  return {
    grid: GEOGRAPHIC_GRID,
    footprints: [[[0.125, 0.125, 2.875, 2.875]]],
    // The scale of two gives a one-metre rise per column.
    surface: Float32Array.of(55, 55.5, 56, 55, 55.5, 56, 55, 55.5, 56),
    terrain: new Float32Array(9),
    surfaceValidity: new Uint32Array(9).fill(1),
    terrainValidity: new Uint32Array(9).fill(1)
  };
}

export function createRebasedMembershipScene(): ReturnType<typeof createRoofScene> {
  const worldOrigin = UNPACKABLE_MEMBERSHIP_GRID.affine[2];
  return {
    grid: {...UNPACKABLE_MEMBERSHIP_GRID, affine: [1, 0, 0, 0, 1, 0]},
    footprints: [[[1_000_000 - worldOrigin, 0.125, MEMBERSHIP_RIGHT_EDGE - worldOrigin, 0.875]]],
    surface: Float32Array.of(56),
    terrain: Float32Array.of(0),
    surfaceValidity: Uint32Array.of(1),
    terrainValidity: Uint32Array.of(1)
  };
}

function ownsCenter(rectangle: Rectangle, column: number, row: number): boolean {
  const [left, top, right, bottom] = rectangle;
  return left < column + 0.5 && column + 0.5 < right && top < row + 0.5 && row + 0.5 < bottom;
}

export function createOverlappingRoofScene() {
  const footprint = [[0.25, 0.25, 0.75, 0.75]] as const;
  const scene = createRoofScene([footprint, footprint]);
  scene.surface[0] = 56;
  scene.terrain[0] = 0;
  return scene;
}

export function createRoofWithoutGroundScene() {
  const scene = createRoofScene([[[1.75, 1.75, 4.75, 4.75]]]);
  // After the scale of two, elevation increases three metres per three-metre row step.
  scene.surface.forEach((_, index) => {
    scene.surface[index] = 50 + 1.5 * Math.floor(index / GRID.width);
  });
  scene.terrainValidity.fill(0);
  return scene;
}

export function createMidpointRoofScene() {
  const scene = createRoofScene([[[0.25, 0.25, 1.75, 0.75]]]);
  scene.terrain[0] = scene.terrain[1] = 0;
  scene.surface[0] = -462;
  scene.surface[1] = 562 + 2 ** -14;
  return scene;
}

export function createOverflowingDifferenceScene() {
  const scene = createRoofScene([[[0.25, 0.25, 0.75, 0.75]]]);
  scene.surface[0] = 2 ** 126;
  scene.terrain[0] = -(2 ** 127);
  return scene;
}

/** Equivalent to NumPy's default linear interpolation, used by rasterstats for percentile_<q>. */
export function linearPercentile(sortedValues: readonly number[], probability: number): number {
  if (sortedValues.length === 0 || !(probability >= 0 && probability <= 1)) return NaN;
  const rank = probability * (sortedValues.length - 1);
  const lower = Math.floor(rank);
  const fraction = rank - lower;
  return sortedValues[lower] * (1 - fraction) + sortedValues[Math.ceil(rank)] * fraction;
}

function getOracleCellSize(grid: GPURasterMetadata, row: number): [number, number] {
  const [stepX, , , , stepY, originY] = grid.affine;
  if (grid.coordinateReferenceSystem?.authority !== 'EPSG:4326') return [stepX, Math.abs(stepY)];
  const radiansPerDegree = Math.PI / 180;
  const latitude = (originY + (row + 0.5) * stepY) * radiansPerDegree;
  const eccentricitySquared = 0.00669437999014;
  const curvature = 1 - eccentricitySquared * Math.sin(latitude) ** 2;
  const primeVerticalRadius = 6_378_137 / Math.sqrt(curvature);
  const meridianRadius = (primeVerticalRadius * (1 - eccentricitySquared)) / curvature;
  return [
    stepX * radiansPerDegree * primeVerticalRadius * Math.cos(latitude),
    Math.abs(stepY) * radiansPerDegree * meridianRadius
  ];
}

export function computeRoofStatisticsOnCPU(
  scene: ReturnType<typeof createRoofScene>,
  edges = SLOPE_CLASS_EDGES,
  probabilities = HEIGHT_PROBABILITIES,
  zFactor = 1
) {
  const {width, height} = scene.grid;
  const surface = Array.from(scene.surface, (value, index) =>
    scene.surfaceValidity[index] && value !== SURFACE_NO_DATA && Number.isFinite(value)
      ? Math.fround(2 * value)
      : NaN
  );
  const terrain = Array.from(scene.terrain, (value, index) =>
    scene.terrainValidity[index] && value !== TERRAIN_NO_DATA && Number.isFinite(value)
      ? Math.fround(value + 100)
      : NaN
  );
  const invalidEdges = edges.some(
    (edge, index) => !Number.isFinite(edge) || (index > 0 && !(edge > edges[index - 1]))
  );
  const invalidInput = invalidEdges || probabilities.some(value => !(value >= 0 && value <= 1));
  // Evaluate every feature independently, including overlaps as in rasterstats.
  const rows = scene.footprints.map(([shell, ...holes]) => {
    const membership = surface.map((_, index) => {
      const row = Math.floor(index / width);
      const column = index % width;
      return ownsCenter(shell, column, row) && !holes.some(hole => ownsCenter(hole, column, row));
    });
    const heights: number[] = [];
    const elevations: number[] = [];
    const classCounts = Array.from(edges.subarray(1), () => (invalidEdges ? 0xffffffff : 0));
    let slopeCount = 0;
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const index = row * width + column;
        if (!membership[index]) continue;
        if (Number.isFinite(terrain[index])) elevations.push(terrain[index]);
        const difference = Math.fround(surface[index] - terrain[index]);
        if (Number.isFinite(difference)) heights.push(difference);
        if (row < 1 || row >= height - 1 || column < 1 || column >= width - 1) continue;
        const stencil = [-1, 0, 1].flatMap(rowDelta =>
          [-1, 0, 1].map(columnDelta => index + rowDelta * width + columnDelta)
        );
        if (stencil.some(neighbor => !membership[neighbor] || !Number.isFinite(surface[neighbor])))
          continue;
        // Average three two-cell differences, with twice the weight through the center.
        const [northwest, north, northeast, west, , east, southwest, south, southeast] =
          stencil.map(neighbor => surface[neighbor]);
        const [cellSizeX, cellSizeY] = getOracleCellSize(scene.grid, row);
        const horizontal =
          (northeast - northwest + 2 * (east - west) + (southeast - southwest)) / (8 * cellSizeX);
        const vertical =
          (southwest - northwest + 2 * (south - north) + (southeast - northeast)) / (8 * cellSizeY);
        const slope = Math.atan(zFactor * Math.hypot(horizontal, vertical)) * (180 / Math.PI);
        slopeCount++;
        if (!invalidEdges) {
          const bin = classCounts.findIndex(
            (_, classIndex) =>
              slope >= edges[classIndex] &&
              (slope < edges[classIndex + 1] ||
                (classIndex === classCounts.length - 1 && slope === edges[classIndex + 1]))
          );
          if (bin >= 0) classCounts[bin]++;
        }
      }
    }
    heights.sort((first, second) => first - second);
    elevations.sort((first, second) => first - second);
    return {
      height: {
        median: linearPercentile(heights, 0.5),
        validCount: heights.length,
        validity: Number(heights.length > 0)
      },
      ground: {
        median: linearPercentile(elevations, 0.5),
        validCount: elevations.length,
        validity: Number(elevations.length > 0)
      },
      slope: {classCounts, validCount: slopeCount, validity: Number(slopeCount > 0)},
      quantiles: Array.from(probabilities, probability => linearPercentile(heights, probability))
    };
  });
  return {rows, invalidInput: Number(invalidInput), complete: Number(!invalidInput)};
}
