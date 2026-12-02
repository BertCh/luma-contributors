// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Small-grid float64 oracle. The discrete Neumann solve uses explicit cosine eigenvectors. */
type Point = [number, number];

export type FlowFixture = {
  width: number;
  height: number;
  /** Implicitly closed rings in local raster edge coordinates. */
  rings: Point[][];
  weights: number[];
};

type ReferenceOptions = {
  /** Calibrated density cells, with NaN for no-data. Omit for polygon-derived density. */
  density?: readonly number[];
  minimumDensity?: number;
  smoothing?: number;
  maximumTimeStep?: number;
  maximumIterations?: number;
  edgeSubdivisionCount?: number;
  areaErrorTolerance?: number;
  /** Absolute world length of each raster axis, used in the flux solve. */
  cellSize?: Point;
};

export function ringArea(ring: readonly Point[]): number {
  const origin = ring[0];
  return (
    Math.abs(
      ring.reduce((sum, point, index) => {
        const next = ring[(index + 1) % ring.length];
        return (
          sum +
          (point[0] - origin[0]) * (next[1] - origin[1]) -
          (point[1] - origin[1]) * (next[0] - origin[0])
        );
      }, 0)
    ) / 2
  );
}

export function maxAreaError(rings: readonly Point[][], fixture: FlowFixture): number {
  const originalArea = fixture.rings.reduce((sum, ring) => sum + ringArea(ring), 0);
  const totalWeight = fixture.weights.reduce((sum, weight) => sum + weight, 0);
  return Math.max(
    ...rings.map((ring, feature) =>
      Math.abs(ringArea(ring) / ((originalArea * fixture.weights[feature]) / totalWeight) - 1)
    )
  );
}

function contains(ring: readonly Point[], [column, row]: Point): boolean {
  let inside = false;
  ring.forEach(([startX, startY], index) => {
    const [endX, endY] = ring[(index + 1) % ring.length];
    if (
      startY > row !== endY > row &&
      column < startX + ((row - startY) / (endY - startY)) * (endX - startX)
    ) {
      inside = !inside;
    }
  });
  return inside;
}

export function polygonDensity(fixture: FlowFixture): number[] {
  const {width, height, rings, weights} = fixture;
  const areas = rings.map(ringArea);
  const totalArea = areas.reduce((sum, area) => sum + area, 0);
  const totalWeight = weights.reduce((sum, value) => sum + value, 0);
  return Array.from({length: width * height}, (_, index) => {
    const center: Point = [(index % width) + 0.5, Math.floor(index / width) + 0.5];
    const feature = rings.findIndex(ring => contains(ring, center));
    return feature < 0 ? 1 : (weights[feature] * totalArea) / (areas[feature] * totalWeight);
  });
}

function solveFlux(width: number, height: number, density: Float64Array, cellSize: Point) {
  const potential = new Float64Array(width * height);
  const weights = cellSize.map(side => (Math.min(...cellSize) / side) ** 2);
  // The orthonormal cosine modes on cell centers diagonalize the reflecting finite-volume
  // Laplacian. Project onto each mode directly, then synthesize the potential and difference it.
  const basis = (size: number) =>
    Array.from({length: size}, (_, mode) =>
      Array.from(
        {length: size},
        (_, sample) =>
          Math.sqrt((mode === 0 ? 1 : 2) / size) *
          Math.cos((Math.PI * mode * (sample + 0.5)) / size)
      )
    );
  const horizontalBasis = basis(width);
  const verticalBasis = basis(height);
  for (let verticalMode = 0; verticalMode < height; verticalMode++) {
    for (let horizontalMode = 0; horizontalMode < width; horizontalMode++) {
      if (verticalMode === 0 && horizontalMode === 0) continue;
      const horizontal = horizontalBasis[horizontalMode];
      const vertical = verticalBasis[verticalMode];
      let coefficient = 0;
      density.forEach((value, index) => {
        coefficient += value * horizontal[index % width] * vertical[Math.floor(index / width)];
      });
      const eigenvalue =
        4 *
        (weights[0] * Math.sin((Math.PI * horizontalMode) / (2 * width)) ** 2 +
          weights[1] * Math.sin((Math.PI * verticalMode) / (2 * height)) ** 2);
      for (let index = 0; index < potential.length; index++) {
        potential[index] +=
          (coefficient * horizontal[index % width] * vertical[Math.floor(index / width)]) /
          eigenvalue;
      }
    }
  }
  const horizontalFlux = new Float64Array((width + 1) * height);
  const verticalFlux = new Float64Array(width * (height + 1));
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const index = row * width + column;
      if (column > 0) {
        horizontalFlux[row * (width + 1) + column] =
          weights[0] * (potential[index - 1] - potential[index]);
      }
      if (row > 0) {
        verticalFlux[index] = weights[1] * (potential[index - width] - potential[index]);
      }
    }
  }
  return {horizontalFlux, verticalFlux};
}

function clamp(value: number, limit: number): number {
  return Math.min(Math.max(value, 0), limit);
}

function sampleField(values: Float64Array, width: number, height: number, x: number, y: number) {
  const column = clamp(x, width - 1);
  const row = clamp(y, height - 1);
  const firstColumn = Math.floor(column);
  const firstRow = Math.floor(row);
  let result = 0;
  for (const [rowOffset, rowWeight] of [
    [0, 1 - (row - firstRow)],
    [1, row - firstRow]
  ]) {
    for (const [columnOffset, columnWeight] of [
      [0, 1 - (column - firstColumn)],
      [1, column - firstColumn]
    ]) {
      const index =
        Math.min(firstRow + rowOffset, height - 1) * width +
        Math.min(firstColumn + columnOffset, width - 1);
      result += values[index] * rowWeight * columnWeight;
    }
  }
  return result;
}

export function computeFlowCartogramReference(
  fixture: FlowFixture,
  options: ReferenceOptions = {}
) {
  const {width, height} = fixture;
  const input = options.density ?? polygonDensity(fixture);
  const available = input.filter(Number.isFinite);
  const inputMean = available.reduce((sum, value) => sum + value, 0) / available.length;
  const withFloor = Float64Array.from(input, value =>
    Math.max(
      options.minimumDensity ?? 0.05,
      Number.isFinite(value) ? value / (options.density ? inputMean : 1) : 1
    )
  );
  const smoothing = options.smoothing ?? 0;
  const density = withFloor.map((value, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    let blurred = 0;
    for (const [rowOffset, rowWeight] of [
      [-1, 0.25],
      [0, 0.5],
      [1, 0.25]
    ]) {
      for (const [columnOffset, columnWeight] of [
        [-1, 0.25],
        [0, 0.5],
        [1, 0.25]
      ]) {
        blurred +=
          withFloor[
            clamp(row + rowOffset, height - 1) * width + clamp(column + columnOffset, width - 1)
          ] *
          rowWeight *
          columnWeight;
      }
    }
    return value * (1 - smoothing) + blurred * smoothing;
  });
  const densityMean = density.reduce((sum, value) => sum + value, 0) / density.length;
  const minimumDensity = Math.min(...density);
  const {horizontalFlux, verticalFlux} = solveFlux(
    width,
    height,
    density,
    options.cellSize ?? [1, 1]
  );
  const velocity = ([x, y]: Point, time: number): Point => {
    const denominator =
      (1 - time) * sampleField(density, width, height, x - 0.5, y - 0.5) + time * densityMean;
    return [
      sampleField(horizontalFlux, width + 1, height, x, y - 0.5) / denominator,
      sampleField(verticalFlux, width, height + 1, x - 0.5, y) / denominator
    ];
  };
  const centers: Point[] = Array.from(density, (_, index) => [
    (index % width) + 0.5,
    Math.floor(index / width) + 0.5
  ]);
  const subdivisionCount = options.edgeSubdivisionCount ?? 4;
  const sampledRings = fixture.rings.map(ring =>
    ring.flatMap(([x, y], edge): Point[] => {
      const [nextX, nextY] = ring[(edge + 1) % ring.length];
      return Array.from({length: subdivisionCount}, (_, step) => [
        x + ((nextX - x) * step) / subdivisionCount,
        y + ((nextY - y) * step) / subdivisionCount
      ]);
    })
  );
  const original = [...sampledRings.flat(), ...centers];
  const bounded = ([x, y]: Point): Point => [clamp(x, width), clamp(y, height)];
  const normDifference = (first: Point, second: Point) =>
    Math.max(Math.abs(first[0] - second[0]), Math.abs(first[1] - second[1]));
  const midpoint = (point: Point, time: number, step: number): Point => {
    const start = velocity(point, time);
    const center: Point = [point[0] + (step * start[0]) / 2, point[1] + (step * start[1]) / 2];
    const slope = velocity(bounded(center), time + step / 2);
    return [point[0] + step * slope[0], point[1] + step * slope[1]];
  };
  let moved = original;
  let time = minimumDensity === Math.max(...density) ? 1 : 0;
  let iterationCount = 0;
  const maximumTimeStep = options.maximumTimeStep ?? 0.125;
  let step = maximumTimeStep;
  for (let attempt = 0; time < 1 && attempt < (options.maximumIterations ?? 96); attempt++) {
    const next = Math.min(1, time + step);
    const duration = next - time;
    if (duration <= 0) break;
    iterationCount++;
    let error = 0;
    const proposals = moved.map(point => {
      const full = midpoint(point, time, duration);
      const half = midpoint(point, time, duration / 2);
      const refined = midpoint(bounded(half), time + duration / 2, duration / 2);
      error = Math.max(
        error,
        normDifference(full, refined) / 0.002,
        normDifference(point, refined) / 0.5,
        normDifference(half, bounded(half)) / 0.00001,
        normDifference(refined, bounded(refined)) / 0.00001
      );
      return bounded(refined);
    });
    if (error <= 1) {
      moved = proposals;
      time = next;
    }
    const scale =
      error <= 1
        ? Math.max(0.5, Math.min(2, 0.85 / Math.cbrt(Math.max(error, 1e-6))))
        : Math.max(0.1, Math.min(0.5, 0.8 / error));
    step = Math.min(maximumTimeStep, duration * scale);
  }
  let vertexCount = 0;
  const geometryRings = sampledRings.map(ring => {
    const result = moved.slice(vertexCount, vertexCount + ring.length);
    vertexCount += ring.length;
    return result;
  });
  const rings = geometryRings.map(ring =>
    ring.filter((_, index) => index % subdivisionCount === 0)
  );
  const displacement = moved
    .slice(vertexCount)
    .flatMap((point, cell) => [point[0] - centers[cell][0], point[1] - centers[cell][1]]);
  const error = maxAreaError(geometryRings, fixture);
  const crossingDetected = Number(hasProperCrossings(geometryRings));
  // Independent endpoint check: fixed RK4 with quadratically spaced times to resolve
  // the rapid initial expansion of a highly concentrated density.
  const integrateAtTimeOne = (start: Point): Point => {
    const stepCount = 8192;
    let point = start;
    const offset = (from: Point, direction: Point, scale: number): Point =>
      bounded([from[0] + scale * direction[0], from[1] + scale * direction[1]]);
    for (let index = 0; index < stepCount; index++) {
      const time = (index / stepCount) ** 2;
      const step = ((index + 1) / stepCount) ** 2 - time;
      const first = velocity(point, time);
      const second = velocity(offset(point, first, step / 2), time + step / 2);
      const third = velocity(offset(point, second, step / 2), time + step / 2);
      const fourth = velocity(offset(point, third, step), time + step);
      point = offset(
        point,
        [
          first[0] + 2 * second[0] + 2 * third[0] + fourth[0],
          first[1] + 2 * second[1] + 2 * third[1] + fourth[1]
        ],
        step / 6
      );
    }
    return point;
  };
  return {
    rings,
    geometryRings,
    crossingDetected,
    displacement,
    maxAreaError: error,
    iterationCount,
    iterationLimitReached: Number(time < 1),
    converged: Number(
      time === 1 && crossingDetected === 0 && error <= (options.areaErrorTolerance ?? 0.05)
    ),
    density,
    densityMean,
    horizontalFlux,
    verticalFlux,
    integrateAtTimeOne
  };
}

export function hasProperCrossings(rings: readonly Point[][]): boolean {
  const orientation = (first: Point, second: Point, third: Point) =>
    (second[0] - first[0]) * (third[1] - first[1]) - (second[1] - first[1]) * (third[0] - first[0]);
  const edges = rings.flatMap(ring =>
    ring.map((point, index) => [point, ring[(index + 1) % ring.length]])
  );
  return edges.some(([first, second], index) =>
    edges
      .slice(index + 1)
      .some(
        ([third, fourth]) =>
          orientation(first, second, third) * orientation(first, second, fourth) < 0 &&
          orientation(third, fourth, first) * orientation(third, fourth, second) < 0
      )
  );
}

export function rectangle(
  minimumX: number,
  minimumY: number,
  maximumX: number,
  maximumY: number
): Point[] {
  const points: Point[] = [];
  for (let x = minimumX; x < maximumX; x++) points.push([x, minimumY]);
  for (let y = minimumY; y < maximumY; y++) points.push([maximumX, y]);
  for (let x = maximumX; x > minimumX; x--) points.push([x, maximumY]);
  for (let y = maximumY; y > minimumY; y--) points.push([minimumX, y]);
  return points;
}

export const PADDED_CARTOGRAM_FIXTURE: FlowFixture = {
  width: 16,
  height: 8,
  rings: [rectangle(2, 1, 8, 7), rectangle(8, 1, 14, 7)],
  weights: [3, 1]
};

export const WALL_CARTOGRAM_FIXTURE: FlowFixture = {
  width: 16,
  height: 8,
  rings: [rectangle(0, 0, 8, 8), rectangle(8, 0, 16, 8)],
  weights: [3, 1]
};

export const CROSSING_CARTOGRAM_FIXTURE: FlowFixture = {
  width: 8,
  height: 8,
  rings: [
    [
      [1, 6],
      [5, 6],
      [5, 7],
      [1, 7]
    ],
    [
      [1, 4],
      [3, 4],
      [3, 5],
      [1, 5]
    ]
  ],
  weights: [4, 2]
};

export function concentratedCartogramDensity(): number[] {
  const density = Array<number>(64).fill(1);
  density[3 * 8 + 3] = 64;
  return density;
}

/** Reject zero-length edges and collinear overlap between edges of the same ring. */
export function hasCollapsedOrDoubledEdges(rings: readonly Point[][]): boolean {
  return rings.some(ring => {
    const edges = ring.map((point, index) => [point, ring[(index + 1) % ring.length]]);
    return edges.some(([start, finish], index) => {
      const direction: Point = [finish[0] - start[0], finish[1] - start[1]];
      if (direction[0] === 0 && direction[1] === 0) return true;
      const axis = Math.abs(direction[0]) >= Math.abs(direction[1]) ? 0 : 1;
      const collinear = (point: Point) =>
        direction[0] * (point[1] - start[1]) === direction[1] * (point[0] - start[0]);
      return edges
        .slice(index + 1)
        .some(
          ([otherStart, otherFinish]) =>
            collinear(otherStart) &&
            collinear(otherFinish) &&
            Math.min(
              Math.max(start[axis], finish[axis]),
              Math.max(otherStart[axis], otherFinish[axis])
            ) >
              Math.max(
                Math.min(start[axis], finish[axis]),
                Math.min(otherStart[axis], otherFinish[axis])
              )
        );
    });
  });
}
