// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  BACKGROUND_LABEL,
  CAMERAS,
  FLOOR_LABEL,
  IMAGE,
  MAP,
  STRUCTURE_LABEL,
  VOLUME,
  getBoxes,
  type Bounds,
  type Camera,
  type Position
} from './src/scene';

export function oracleRay(camera: Camera, column: number, row: number): Position {
  return [0, 1, 2].map(
    axis =>
      camera.forward[axis] +
      (camera.right[axis] * (column - (IMAGE.width - 1) / 2) +
        camera.down[axis] * (row - (IMAGE.height - 1) / 2)) /
        IMAGE.focal
  ) as Position;
}

type Intersection = {depth: number; label: number};

/** Face-by-face plane tests, independent of the GPU interval/slab intersection. */
export function oracleTrace(
  origin: Position,
  direction: Position,
  boxes: readonly Bounds[]
): Intersection {
  let nearest = Infinity;
  let label = BACKGROUND_LABEL;
  if (direction[2] < 0) {
    const depth = -origin[2] / direction[2];
    if (depth > 0 && [0, 1].every(axis => Math.abs(origin[axis] + depth * direction[axis]) <= 6)) {
      nearest = depth;
      label = FLOOR_LABEL;
    }
  }
  for (const box of boxes) {
    for (let normal = 0; normal < 3; normal++) {
      if (direction[normal] === 0) continue;
      for (const plane of [box.minimum, box.maximum]) {
        const depth = (plane[normal] - origin[normal]) / direction[normal];
        if (depth <= 0 || depth >= nearest) continue;
        const inside = [0, 1, 2].every(axis => {
          const at = origin[axis] + depth * direction[axis];
          return axis === normal || (at >= box.minimum[axis] && at <= box.maximum[axis]);
        });
        if (inside) {
          nearest = depth;
          label = box.label;
        }
      }
    }
  }
  return {depth: label === BACKGROUND_LABEL ? 0 : nearest, label};
}

/** Exhaustive Dijkstra over the example's 256 cells, with a flat minimum scan. */
export function oracleCostField(friction: Float32Array, start: number): number[] {
  const distances = Array<number>(friction.length).fill(Infinity);
  if (!Number.isFinite(friction[start])) return distances;
  const settled = new Set<number>();
  distances[start] = 0;
  while (true) {
    let current = -1;
    let best = Infinity;
    for (const [cell, distance] of distances.entries()) {
      if (distance < best && !settled.has(cell)) {
        current = cell;
        best = distance;
      }
    }
    if (current < 0) return distances;
    settled.add(current);
    const row = Math.floor(current / MAP.width);
    const column = current % MAP.width;
    for (let rowOffset = -1; rowOffset <= 1; rowOffset++) {
      for (let columnOffset = -1; columnOffset <= 1; columnOffset++) {
        const nextRow = row + rowOffset;
        const nextColumn = column + columnOffset;
        if (
          !(rowOffset || columnOffset) ||
          nextRow < 0 ||
          nextRow >= MAP.height ||
          nextColumn < 0 ||
          nextColumn >= MAP.width
        )
          continue;
        const next = nextRow * MAP.width + nextColumn;
        if (!Number.isFinite(friction[next])) continue;
        const cost =
          (MAP.cellSize *
            Math.hypot(rowOffset, columnOffset) *
            (friction[current] + friction[next])) /
          2;
        distances[next] = Math.min(distances[next], best + cost);
      }
    }
  }
}

/** Exact per-ray hit/free evidence from face hits and exhaustive ray/cell intersections. */
export function oracleFrameEvidence(
  captures: readonly {camera: Camera; sensorCamera?: Camera; timeMilliseconds: number}[]
) {
  const free = new Uint32Array(MAP.width * MAP.height);
  const occupied = new Uint32Array(free.length);
  const cartCells = [new Set<number>(), new Set<number>()];
  const structureCells = new Set<number>();
  const lowerHeight = 0.1;
  const upperHeight = 2.15;
  for (const {camera, sensorCamera = camera, timeMilliseconds} of captures) {
    const boxes = getBoxes(timeMilliseconds);
    for (let row = 0; row < IMAGE.height; row++) {
      for (let column = 0; column < IMAGE.width; column++) {
        const direction = oracleRay(camera, column, row);
        const surface = oracleTrace(
          sensorCamera.origin,
          oracleRay(sensorCamera, column, row),
          boxes
        );
        if (surface.label === BACKGROUND_LABEL) continue;
        const [endX, endY, endZ] = camera.origin.map(
          (start, axis) => start + surface.depth * direction[axis]
        );
        const hitColumn = Math.floor((endX - MAP.minimum) / MAP.cellSize);
        const hitRow = Math.floor((endY - MAP.minimum) / MAP.cellSize);
        const hit =
          endZ >= lowerHeight &&
          endZ <= upperHeight &&
          hitColumn >= 0 &&
          hitColumn < MAP.width &&
          hitRow >= 0 &&
          hitRow < MAP.height
            ? hitColumn + hitRow * MAP.width
            : -1;
        if (hit >= 0) {
          occupied[hit]++;
          if (surface.label < 2) cartCells[surface.label].add(hit);
          if (surface.label === STRUCTURE_LABEL) structureCells.add(hit);
        }
        for (let cell = 0; cell < MAP.width * MAP.height; cell++) {
          if (cell === hit) continue;
          const west = MAP.minimum + (cell % MAP.width) * MAP.cellSize;
          const south = MAP.minimum + Math.floor(cell / MAP.width) * MAP.cellSize;
          const lows = [west, south, lowerHeight];
          const highs = [west + MAP.cellSize, south + MAP.cellSize, upperHeight];
          let start = 0;
          let end = surface.depth;
          for (let axis = 0; axis < 3 && start < end; axis++) {
            const origin = camera.origin[axis];
            const velocity = direction[axis];
            if (velocity === 0) {
              if (
                origin < lows[axis] ||
                origin > highs[axis] ||
                (axis < 2 && origin === highs[axis])
              )
                end = start;
              continue;
            }
            const crossingLow = (lows[axis] - origin) / velocity;
            const crossingHigh = (highs[axis] - origin) / velocity;
            start = Math.max(start, Math.min(crossingLow, crossingHigh));
            end = Math.min(end, Math.max(crossingLow, crossingHigh));
          }
          if (end > start) free[cell]++;
        }
      }
    }
  }
  return {free, occupied, cartCells, structureCells};
}

export function oracleFrameFriction(
  captures: readonly {camera: Camera; timeMilliseconds: number}[]
): Float32Array {
  const {free, occupied} = oracleFrameEvidence(captures);
  return Float32Array.from(free, (visits, cell) => (visits > 0 && occupied[cell] === 0 ? 1 : NaN));
}

export function oracleCameraCoordinates(camera: Camera, point: Position): Position {
  const relative = point.map((value, axis) => value - camera.origin[axis]);
  return [camera.right, camera.down, camera.forward].map(axis =>
    axis.reduce((total, coefficient, component) => total + coefficient * relative[component], 0)
  ) as Position;
}

export function oracleFrameZeroFriction(): Float32Array {
  return oracleFrameFriction(CAMERAS.map(camera => ({camera, timeMilliseconds: 0})));
}

/** Frame-zero TSDF samples in declaration order, using float64 camera axes and face hits. */
export function oracleReplayVoxel(column: number, row: number, level: number) {
  const voxel: Position = [
    VOLUME.minimum + (column + 0.5) * VOLUME.voxelSize,
    VOLUME.minimum + (row + 0.5) * VOLUME.voxelSize,
    (level - 0.5) * VOLUME.voxelSize
  ];
  const samples = CAMERAS.flatMap(camera => {
    const [across, down, axial] = oracleCameraCoordinates(camera, voxel);
    if (axial <= 0) return [];
    const column = Math.round(IMAGE.column + (IMAGE.focal * across) / axial);
    const row = Math.round(IMAGE.row + (IMAGE.focal * down) / axial);
    if (column < 0 || column >= IMAGE.width || row < 0 || row >= IMAGE.height) return [];
    const surface = oracleTrace(camera.origin, oracleRay(camera, column, row), getBoxes(0));
    if (
      (surface.label !== FLOOR_LABEL && surface.label !== STRUCTURE_LABEL) ||
      surface.depth - axial < -0.65
    )
      return [];
    return [Math.min(1, (surface.depth - axial) / 0.65)];
  });
  const mean = samples.reduce((sum, value) => sum + value, 0) / samples.length;
  return {mean, count: samples.length, samples};
}
