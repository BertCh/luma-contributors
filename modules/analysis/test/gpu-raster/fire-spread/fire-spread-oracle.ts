// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type FireSpreadOracleInput = {
  width: number;
  height: number;
  /** Calibrated head-fire rates in meters per second. */
  headRate: Float32Array;
  ignitionMask: Uint32Array;
  barrierMask?: Uint32Array;
  validity?: Uint32Array;
  lengthToBreadth?: number | Float32Array;
  headDirectionRadians?: number | Float32Array;
  groundCellSize?: (midpointRow: number) => readonly [number, number];
  stencil?: 8 | 16;
};

type Coordinate = readonly [column: number, row: number];
type FireSpreadEdge = {
  origin: number;
  destination: number;
  time: number;
  direction: Coordinate;
};

function intersectCell(origin: Coordinate, step: Coordinate, cell: Coordinate): number | undefined {
  let entry = 0;
  let exit = 1;
  for (const axis of [0, 1] as const) {
    const relative = cell[axis] - origin[axis];
    if (step[axis] === 0) {
      if (relative !== 0) return undefined;
      continue;
    }
    const first = (relative - 0.5) / step[axis];
    const second = (relative + 0.5) / step[axis];
    entry = Math.max(entry, Math.min(first, second));
    exit = Math.min(exit, Math.max(first, second));
  }
  return entry <= exit ? exit - entry : undefined;
}

function getShapeValue(
  value: number | Float32Array | undefined,
  index: number,
  fallback: number
): number {
  return value instanceof Float32Array ? value[index] : Math.fround(value ?? fallback);
}

/** Float64 Dijkstra with a linear queue for tiny fixtures and independent segment/box clipping. */
export function computeFireSpread(input: FireSpreadOracleInput): {
  times: Float64Array;
  incoming: FireSpreadEdge[][];
} {
  const {width, height, headRate, ignitionMask} = input;
  const count = width * height;
  const ratios = headRate.map((_, index) => getShapeValue(input.lengthToBreadth, index, 1));
  const angles = headRate.map((_, index) => getShapeValue(input.headDirectionRadians, index, 0));
  const passable = Array.from(
    headRate,
    (rate, index) =>
      Number.isFinite(rate) &&
      rate > 0 &&
      (input.barrierMask?.[index] ?? 0) === 0 &&
      input.validity?.[index] !== 0 &&
      ratios[index] >= 1 &&
      ratios[index] <= 16 &&
      Math.abs(angles[index]) <= Math.fround(2 * Math.PI)
  );
  const incoming: FireSpreadEdge[][] = Array.from({length: count}, () => []);
  const outgoing: FireSpreadEdge[][] = Array.from({length: count}, () => []);
  const times = new Float64Array(count).fill(Infinity);

  const squaredStepLengths = input.stencil === 8 ? [1, 2] : [1, 2, 5];
  for (let origin = 0; origin < count; origin++) {
    if (!passable[origin]) continue;
    if (ignitionMask[origin] !== 0) times[origin] = 0;
    const originColumn = origin % width;
    const originRow = Math.floor(origin / width);
    for (let rowOffset = -2; rowOffset <= 2; rowOffset++) {
      for (let columnOffset = -2; columnOffset <= 2; columnOffset++) {
        const squaredLength = rowOffset ** 2 + columnOffset ** 2;
        if (!squaredStepLengths.includes(squaredLength)) continue;
        const column = originColumn + columnOffset;
        const row = originRow + rowOffset;
        if (column < 0 || row < 0 || column >= width || row >= height) continue;
        const destination = row * width + column;
        const [groundColumn, groundRow] = input.groundCellSize?.((row + originRow + 1) / 2) ?? [
          1, 1
        ];
        const columnDistance = columnOffset * groundColumn;
        const rowDistance = rowOffset * groundRow;
        const distance = Math.hypot(columnDistance, rowDistance);
        if (!(distance > 0 && Number.isFinite(distance))) continue;
        const bearing = Math.atan2(rowDistance, columnDistance);
        let travelTime = 0;
        for (
          let crossedRow = Math.min(row, originRow);
          crossedRow <= Math.max(row, originRow);
          crossedRow++
        ) {
          for (
            let crossedColumn = Math.min(column, originColumn);
            crossedColumn <= Math.max(column, originColumn);
            crossedColumn++
          ) {
            const fraction = intersectCell(
              [originColumn, originRow],
              [columnOffset, rowOffset],
              [crossedColumn, crossedRow]
            );
            if (fraction === undefined) continue;
            const cell = crossedRow * width + crossedColumn;
            if (!passable[cell]) {
              travelTime = Infinity;
              continue;
            }
            const eccentricity = Math.sqrt(1 - 1 / ratios[cell] ** 2);
            const directionalRate =
              (headRate[cell] * (1 - eccentricity)) /
              (1 - eccentricity * Math.cos(bearing - angles[cell]));
            travelTime += (fraction * distance) / directionalRate;
          }
        }
        if (!Number.isFinite(travelTime) || travelTime <= 0) continue;
        const edge: FireSpreadEdge = {
          origin,
          destination,
          time: travelTime,
          direction: [columnDistance / distance, rowDistance / distance]
        };
        incoming[destination].push(edge);
        outgoing[origin].push(edge);
      }
    }
  }

  const settled = new Uint8Array(count);
  for (;;) {
    let closest = -1;
    let closestTime = Infinity;
    for (let cell = 0; cell < count; cell++) {
      if (!settled[cell] && times[cell] < closestTime) {
        closest = cell;
        closestTime = times[cell];
      }
    }
    if (closest === -1) break;
    settled[closest] = 1;
    for (const edge of outgoing[closest]) {
      const candidate = closestTime + edge.time;
      if (candidate < times[edge.destination]) times[edge.destination] = candidate;
    }
  }
  return {times, incoming};
}
