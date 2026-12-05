// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  BACKGROUND_LABEL,
  CAMERAS,
  FLOOR_LABEL,
  IMAGE,
  MAP,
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

/** Friction from each admitted camera's exact ray/face hits and exhaustive ray/cell intersections. */
export function oracleFrameFriction(
  captures: readonly {camera: Camera; timeMilliseconds: number}[]
): Float32Array {
  const free = new Set<number>();
  const occupied = new Set<number>();
  const lowerHeight = 0.1;
  const upperHeight = 2.15;
  for (const {camera, timeMilliseconds} of captures) {
    const boxes = getBoxes(timeMilliseconds);
    for (let row = 0; row < IMAGE.height; row++) {
      for (let column = 0; column < IMAGE.width; column++) {
        const direction = oracleRay(camera, column, row);
        const surface = oracleTrace(camera.origin, direction, boxes);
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
        if (hit >= 0) occupied.add(hit);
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
          if (end > start) free.add(cell);
        }
      }
    }
  }
  return Float32Array.from({length: MAP.width * MAP.height}, (_, cell) =>
    free.has(cell) && !occupied.has(cell) ? 1 : NaN
  );
}

export function oracleFrameZeroFriction(): Float32Array {
  return oracleFrameFriction(CAMERAS.map(camera => ({camera, timeMilliseconds: 0})));
}
