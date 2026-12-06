// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Coordinates = readonly [number, number, number];

export type OracleGrid = {
  dimensions: Coordinates;
  origin: Coordinates;
  voxelSize: number;
};

export type OracleCamera = {
  intrinsics: readonly [number, number, number, number];
  cameraToWorld: readonly number[];
};

type OracleFrameMetadata = {
  width: number;
  height: number;
  camera: OracleCamera;
  validity?: Uint32Array;
  color?: Float32Array;
  scale?: number;
  offset?: number;
  noDataValue?: number;
};

type OracleAxialFrame = OracleFrameMetadata & {
  depth: Float32Array;
  range?: never;
};
export type OracleFrame =
  | OracleAxialFrame
  | (OracleFrameMetadata & {range: Float32Array; depth?: never});

export const IDENTITY_POSE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0] as const;
export const SIDE_POSE = [0, 0, -1, 3.125, 0, 1, 0, 0.25, 1, 0, 0, 3.125] as const;
export const BACK_POSE = [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 6] as const;
export const SPHERE_GRID: OracleGrid = {
  dimensions: [5, 4, 7],
  origin: [-1.25, -1.125, 1.125],
  voxelSize: 0.5
};

export function makeSphereCamera(cameraToWorld: readonly number[]): OracleCamera {
  return {intrinsics: [12, 11, 7.25, 5.125], cameraToWorld};
}

/** Ray/sphere intersection in world space. Ray parameter equals Z because the camera ray has z=1. */
export function renderSphereFrame(
  width: number,
  height: number,
  camera: OracleCamera,
  options: {center?: Coordinates; radius?: number} = {}
): OracleAxialFrame {
  const {center = [0, 0, 3], radius = 1} = options;
  const depth = new Float32Array(width * height).fill(NaN);
  const validity = new Uint32Array(width * height);
  const pose = camera.cameraToWorld;
  const [focalColumn, focalRow, principalColumn, principalRow] = camera.intrinsics;
  const originDelta = [pose[3] - center[0], pose[7] - center[1], pose[11] - center[2]];
  const constant = originDelta.reduce((sum, value) => sum + value ** 2, 0) - radius ** 2;
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const rayColumn = (column - principalColumn) / focalColumn;
      const rayRow = (row - principalRow) / focalRow;
      const worldRay = originDelta.map(
        (_, axis) => rayColumn * pose[4 * axis] + rayRow * pose[4 * axis + 1] + pose[4 * axis + 2]
      );
      const squaredLength = worldRay.reduce((sum, value) => sum + value ** 2, 0);
      const halfLinear = originDelta.reduce((sum, value, axis) => sum + value * worldRay[axis], 0);
      const discriminant = halfLinear ** 2 - squaredLength * constant;
      if (discriminant < 0) continue;
      const root = Math.sqrt(discriminant);
      const entry = (-halfLinear - root) / squaredLength;
      const exit = (-halfLinear + root) / squaredLength;
      const hit = entry > 0 ? entry : exit;
      if (hit <= 0) continue;
      const index = row * width + column;
      depth[index] = hit;
      validity[index] = 7;
    }
  }
  return {width, height, camera, depth, validity};
}

function getCellRow(dimensions: Coordinates, column: number, row: number, layer: number): number {
  return (layer * dimensions[1] + row) * dimensions[0] + column;
}

type OracleVolume = {
  distances: Float64Array;
  weights: Float64Array;
  validity: Uint32Array;
  color: Float64Array;
  count: number;
  invalidCount: number;
};

/** Float64 fixture arithmetic with a relative voxel centre and matrix transpose. */
export function fuseDepthOnCPU(
  grid: OracleGrid,
  frame: OracleFrame,
  truncation: number,
  maximumWeight: number,
  previous?: OracleVolume
): OracleVolume {
  const [columns, rows, layers] = grid.dimensions;
  const cellCount = columns * rows * layers;
  const distances = previous?.distances.slice() ?? new Float64Array(cellCount).fill(1);
  const weights = previous?.weights.slice() ?? new Float64Array(cellCount);
  const validity = new Uint32Array(cellCount);
  const color = previous?.color.slice() ?? new Float64Array(cellCount * 4);
  const {intrinsics, cameraToWorld: pose} = frame.camera;
  const [focalColumn, focalRow, principalColumn, principalRow] = intrinsics;
  const samples = frame.range ?? frame.depth!;
  const encodedNoData =
    frame.noDataValue === undefined ? undefined : Math.fround(frame.noDataValue);
  let count = 0;
  let invalidCount = 0;
  for (let layer = 0; layer < layers; layer++) {
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const delta = [column, row, layer].map((coordinate, axis) => {
          const relativeOrigin = grid.origin[axis] - pose[4 * axis + 3];
          return relativeOrigin + grid.voxelSize * (coordinate + 0.5);
        });
        const [cameraColumn, cameraRow, cameraDepth] = [0, 1, 2].map(component =>
          delta.reduce((sum, value, axis) => sum + value * pose[4 * axis + component], 0)
        );
        if (cameraDepth <= 0) continue;
        const imageColumn = Math.floor(
          principalColumn + (focalColumn * cameraColumn) / cameraDepth + 0.5
        );
        const imageRow = Math.floor(principalRow + (focalRow * cameraRow) / cameraDepth + 0.5);
        if (
          imageColumn < 0 ||
          imageColumn >= frame.width ||
          imageRow < 0 ||
          imageRow >= frame.height
        )
          continue;
        const pixel = imageRow * frame.width + imageColumn;
        if (frame.validity?.[pixel] === 0) continue;
        const raw = samples[pixel];
        if (Number.isNaN(raw) || raw === encodedNoData) continue;
        let measuredDepth = raw * (frame.scale ?? 1) + (frame.offset ?? 0);
        if (!Number.isFinite(measuredDepth) || measuredDepth <= 0) {
          invalidCount++;
          continue;
        }
        if (frame.range !== undefined) {
          measuredDepth /= Math.hypot(
            (imageColumn - principalColumn) / focalColumn,
            (imageRow - principalRow) / focalRow,
            1
          );
        }
        const behind = cameraDepth - measuredDepth;
        if (behind > truncation) continue;
        const cell = getCellRow(grid.dimensions, column, row, layer);
        const observation = Math.min(1, (measuredDepth - cameraDepth) / truncation);
        const priorWeight = weights[cell];
        if (priorWeight !== 0 && !isObservedGeometry(distances[cell], priorWeight)) {
          invalidCount++;
          continue;
        }
        distances[cell] =
          priorWeight === 0
            ? observation
            : (distances[cell] * priorWeight + observation) / (priorWeight + 1);
        weights[cell] = Math.min(maximumWeight, weights[cell] + 1);
        count++;
        if (frame.color && Math.abs(behind) <= truncation) {
          const rgb = frame.color.subarray(pixel * 3, pixel * 3 + 3);
          if (rgb.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) {
            const colorWeight = color[cell * 4 + 3];
            for (let channel = 0; channel < 3; channel++) {
              const word = cell * 4 + channel;
              color[word] =
                colorWeight === 0
                  ? rgb[channel]
                  : (colorWeight * color[word] + rgb[channel]) / (colorWeight + 1);
            }
            color[cell * 4 + 3] = Math.min(maximumWeight, colorWeight + 1);
          }
        }
      }
    }
  }
  for (let cell = 0; cell < cellCount; cell++) {
    validity[cell] = Number(isObservedGeometry(distances[cell], weights[cell]));
  }
  return {distances, weights, validity, color, count, invalidCount};
}

function isObservedGeometry(distance: number, weight: number): boolean {
  return Math.abs(distance) <= 1 && weight >= 2 ** -126 && weight <= 2 ** 23;
}

/** Enumerates each edge exactly once and applies an all-seeds minimum in float64. */
export function computeSphereESDFOracle(
  grid: OracleGrid,
  field: {
    readonly distances: ArrayLike<number>;
    readonly validity: ArrayLike<number>;
  },
  radius: number
) {
  const [columns, rows, layers] = grid.dimensions;
  const positions: Coordinates[] = [];
  const seeds: Coordinates[] = [];
  const splitSeeds: {anchor: Coordinates; axis: number; offset: number}[] = [];
  for (let layer = 0; layer < layers; layer++) {
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        positions.push([column, row, layer]);
      }
    }
  }
  const observed = (cell: number) =>
    Boolean(field.validity[cell]) &&
    Number.isFinite(field.distances[cell]) &&
    Math.abs(field.distances[cell]) <= 1;
  for (const [cell, position] of positions.entries()) {
    if (!observed(cell)) continue;
    const value = field.distances[cell];
    if (value === 0) {
      seeds.push(position);
      splitSeeds.push({anchor: position, axis: 0, offset: 0});
    }
    for (let axis = 0; axis < 3; axis++) {
      const next: [number, number, number] = [...position];
      next[axis]++;
      if (next[axis] >= grid.dimensions[axis]) continue;
      const neighborCell = getCellRow(grid.dimensions, ...next);
      const neighbor = field.distances[neighborCell];
      if (observed(neighborCell) && value * neighbor < 0) {
        const crossing: [number, number, number] = [...position];
        crossing[axis] += value / (value - neighbor);
        seeds.push(crossing);
        if (Math.abs(value) <= Math.abs(neighbor)) {
          splitSeeds.push({anchor: position, axis, offset: value / (value - neighbor)});
        } else {
          splitSeeds.push({anchor: next, axis, offset: neighbor / (value - neighbor)});
        }
      }
    }
  }
  const distances = new Float64Array(positions.length).fill(NaN);
  const validity = new Uint32Array(positions.length);
  for (const [cell, position] of positions.entries()) {
    if (!observed(cell)) continue;
    let distance = Infinity;
    for (const {anchor, axis, offset} of splitSeeds) {
      const displacement = anchor.map((coordinate, component) => coordinate - position[component]);
      const integral = displacement.reduce((square, component) => square + component ** 2, 0);
      const correction = (2 * displacement[axis] + offset) * offset;
      // Compare to the remaining integer budget before adding the subvoxel term.
      if (correction <= radius ** 2 - integral) {
        displacement[axis] += offset;
        distance = Math.min(distance, Math.hypot(...displacement));
      }
    }
    if (Number.isFinite(distance)) {
      distances[cell] = Math.sign(field.distances[cell]) * distance * grid.voxelSize;
      validity[cell] = 1;
    }
  }
  return {distances, validity, seeds};
}

/** Two X-neighbour voxels view different image rows through a quarter-turn pose. */
export function createSeededDepthSamples(asRange: boolean) {
  let seed = 0xfaed7d9d;
  const sample = (length: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 16) % length;
  };
  return Array.from({length: 24}, (_, index) => {
    const cameraDepth = (8 + sample(9)) / 8;
    const translation = [(sample(17) - 8) / 8, (sample(17) - 8) / 8, (sample(17) - 8) / 8];
    const grid: OracleGrid = {
      dimensions: [2, 1, 1],
      origin: [translation[0] - 0.75, translation[1] + 0.25, translation[2] + cameraDepth - 0.25],
      voxelSize: 0.5
    };
    const samples = Float32Array.of(Infinity, 0, NaN, 0);
    const validity = Uint32Array.of(1, 1, 1, 1);
    if (index % 6 === 0) validity[1] = 0;
    // Rz(90) maps camera +X to world +Y and camera +Y to world -X.
    // The two centres project exactly to pixels (1,1) and (1,0), at the same Z.
    const observedPixels = [3, 1];
    const rayLengths = [
      Math.sqrt(1 + 2 * (0.5 / cameraDepth) ** 2),
      Math.sqrt(1 + (0.5 / cameraDepth) ** 2)
    ];
    for (const [cell, pixel] of observedPixels.entries()) {
      const offset = (sample(13) - 5) / 8;
      samples[pixel] = (cameraDepth + offset) * (asRange ? rayLengths[cell] : 1);
    }
    if (index % 6 === 1) samples[3] = NaN;
    if (index % 6 === 2) samples[1] = -1;
    if (index % 6 === 3) samples[3] = Infinity;
    if (index % 6 === 4) samples[3] = 0;
    // Stay away from a rounding-sensitive truncation edge. Dedicated regressions test it.
    const truncation = 0.5625;
    const maximumWeight = 1 + sample(4);
    const frame: OracleFrame = {
      width: 2,
      height: 2,
      validity,
      camera: {
        intrinsics: [2 * cameraDepth, 2 * cameraDepth, 0, 0],
        cameraToWorld: [0, -1, 0, translation[0], 1, 0, 0, translation[1], 0, 0, 1, translation[2]]
      },
      ...(asRange ? {range: samples} : {depth: samples})
    };
    const expected = {
      distances: new Float64Array(2).fill(1),
      weights: new Float64Array(2),
      color: new Float64Array(8),
      validity: new Uint32Array(2),
      count: 0,
      invalidCount: 0
    };
    for (const [cell, pixel] of observedPixels.entries()) {
      const raw = samples[pixel];
      if (validity[pixel] === 0 || Number.isNaN(raw)) continue;
      if (!Number.isFinite(raw) || raw <= 0) {
        expected.invalidCount++;
        continue;
      }
      const residual = raw / (asRange ? rayLengths[cell] : 1) - cameraDepth;
      if (residual < -truncation) continue;
      expected.distances[cell] = Math.min(1, residual / truncation);
      expected.weights[cell] = 1;
      expected.validity[cell] = 1;
      expected.count++;
    }
    return {grid, frame, truncation, maximumWeight, expected};
  });
}

/** One crossing in a randomly oriented edge of an asymmetric lattice. */
export function createSeededESDFSamples() {
  let seed = 0x4854097c;
  const sample = (length: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 16) % length;
  };
  const grid: OracleGrid = {
    dimensions: [4, 3, 2],
    origin: [-1, 2, -3],
    voxelSize: 0.375
  };
  const cellCount = 24;
  const radius = 2;
  return Array.from({length: 24}, (_, index) => {
    const axis = index % 3;
    const first = grid.dimensions.map((dimension, component) =>
      sample(dimension - Number(axis === component))
    );
    const stride = [1, 4, 12][axis];
    const lower = first[0] + 4 * first[1] + 12 * first[2];
    const upper = lower + stride;
    const distances = new Float32Array(cellCount).fill(NaN);
    const validity = new Uint32Array(cellCount);
    distances[lower] = (1 + sample(8)) / 8;
    distances[upper] = -(1 + sample(8)) / 8;
    const fraction = distances[lower] / (distances[lower] - distances[upper]);
    const crossing = first.map((value, component) => value + (component === axis ? fraction : 0));
    validity[lower] = validity[upper] = 1;
    const query = (lower + 7 + sample(7)) % cellCount;
    const neighbours = [1, 4, 12].some(
      step => Math.abs(query - lower) === step || Math.abs(query - upper) === step
    );
    if (query !== lower && query !== upper && !neighbours) {
      distances[query] = sample(2) === 0 ? -0.75 : 0.5;
      validity[query] = 1;
    }
    if (index === 0) {
      validity.fill(0);
    } else if (index === 1) {
      validity.fill(0);
      distances[lower] = 0;
      validity[lower] = 1;
    } else if (index % 6 === 2) {
      validity[upper] = 0;
    }
    const expected = {
      distances: new Float64Array(cellCount).fill(NaN),
      validity: new Uint32Array(cellCount)
    };
    for (let cell = 0; cell < cellCount; cell++) {
      if (!validity[cell]) continue;
      if (index === 1) {
        expected.distances[cell] = 0;
        expected.validity[cell] = 1;
      } else if (validity[upper] !== 0) {
        const column = cell % 4;
        const row = Math.floor(cell / 4) % 3;
        const layer = Math.floor(cell / 12);
        const distance = Math.hypot(column - crossing[0], row - crossing[1], layer - crossing[2]);
        if (distance <= radius) {
          expected.distances[cell] = Math.sign(distances[cell]) * distance * grid.voxelSize;
          expected.validity[cell] = 1;
        }
      }
    }
    return {grid, radius, distances, validity, expected};
  });
}
