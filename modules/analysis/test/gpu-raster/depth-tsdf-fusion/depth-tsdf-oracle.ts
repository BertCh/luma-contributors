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

type OracleAxialFrame = OracleFrameMetadata & {depth: Float32Array; range?: never};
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

/** Float64 fixture arithmetic with an explicit world-space centre and matrix transpose. */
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
  const validity = previous?.validity.slice() ?? new Uint32Array(cellCount);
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
        const delta = [column, row, layer].map(
          (coordinate, axis) =>
            grid.origin[axis] + grid.voxelSize * (coordinate + 0.5) - pose[4 * axis + 3]
        );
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
        distances[cell] =
          priorWeight === 0
            ? observation
            : (distances[cell] * priorWeight + observation) / (priorWeight + 1);
        weights[cell] = Math.min(maximumWeight, weights[cell] + 1);
        validity[cell] = 1;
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
  return {distances, weights, validity, color, count, invalidCount};
}

/** Enumerates each edge exactly once and applies an all-seeds minimum in float64. */
export function computeSphereESDFOracle(
  grid: OracleGrid,
  field: {readonly distances: ArrayLike<number>; readonly validity: ArrayLike<number>},
  radius: number
) {
  const [columns, rows, layers] = grid.dimensions;
  const positions: Coordinates[] = [];
  const seeds: Coordinates[] = [];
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
    if (value === 0) seeds.push(position);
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
      }
    }
  }
  const distances = new Float64Array(positions.length).fill(NaN);
  const validity = new Uint32Array(positions.length);
  for (const [cell, position] of positions.entries()) {
    if (!observed(cell)) continue;
    const distance = seeds.reduce(
      (minimum, seed) =>
        Math.min(
          minimum,
          Math.hypot(seed[0] - position[0], seed[1] - position[1], seed[2] - position[2])
        ),
      Infinity
    );
    if (distance <= radius) {
      distances[cell] = Math.sign(field.distances[cell]) * distance * grid.voxelSize;
      validity[cell] = 1;
    }
  }
  return {distances, validity, seeds};
}
