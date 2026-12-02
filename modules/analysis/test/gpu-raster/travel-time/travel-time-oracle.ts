// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type TravelTimeOracleInput = {
  width: number;
  height: number;
  seeds: ArrayLike<number>;
  slowness: ArrayLike<number>;
  /** Uniform ground spacing or a row-dependent function. Defaults to unit spacing. */
  spacing?: readonly [number, number] | ((row: number) => readonly [number, number]);
};

function getAxisNeighbors(cell: number, width: number, height: number): number[][] {
  const column = cell % width;
  const row = Math.floor(cell / width);
  return [
    [...(column > 0 ? [cell - 1] : []), ...(column + 1 < width ? [cell + 1] : [])],
    [...(row > 0 ? [cell - width] : []), ...(row + 1 < height ? [cell + width] : [])]
  ];
}

/**
 * Float64 fast marching. Finalizes the lowest trial time before relaxing its four neighbors.
 * A linear priority queue keeps the tiny fixtures simple. The upwind equation is solved by
 * bisection, independently of the GPU's quadratic formula and red-black iteration order.
 */
export function marchTravelTimes({
  width,
  height,
  seeds,
  slowness,
  spacing = [1, 1]
}: TravelTimeOracleInput): Float64Array {
  const cellCount = width * height;
  const travelTimes = new Float64Array(cellCount).fill(Infinity);
  const accepted = new Uint8Array(cellCount);
  const steps = Array.from({length: cellCount}, (_, cell) => {
    const [horizontal, vertical] =
      typeof spacing === 'function' ? spacing(Math.floor(cell / width)) : spacing;
    return [horizontal * slowness[cell], vertical * slowness[cell]];
  });
  const passable = steps.map(pair => pair.every(step => Number.isFinite(step) && step > 0));

  for (let cell = 0; cell < cellCount; cell++) {
    if (seeds[cell] === 0 || !passable[cell]) continue;
    travelTimes[cell] = 0;
    if (typeof spacing === 'function') continue;
    const [horizontal, vertical] = getAxisNeighbors(cell, width, height);
    for (const horizontalNeighbor of horizontal) {
      for (const verticalNeighbor of vertical) {
        const diagonal = horizontalNeighbor + verticalNeighbor - cell;
        if (
          [horizontalNeighbor, verticalNeighbor, diagonal].every(
            neighbor => passable[neighbor] && slowness[neighbor] === slowness[cell]
          )
        ) {
          const straightTime = Math.hypot(...spacing) * slowness[cell];
          travelTimes[diagonal] = Math.min(travelTimes[diagonal], straightTime);
        }
      }
    }
  }

  for (;;) {
    let next = -1;
    let earliest = Infinity;
    for (let cell = 0; cell < cellCount; cell++) {
      if (!accepted[cell] && travelTimes[cell] < earliest) {
        earliest = travelTimes[cell];
        next = cell;
      }
    }
    if (next === -1) break;
    accepted[next] = 1;

    for (const neighbor of getAxisNeighbors(next, width, height).flat()) {
      if (accepted[neighbor] || !passable[neighbor]) continue;
      const minima = getAxisNeighbors(neighbor, width, height).map(axis =>
        Math.min(...axis.filter(cell => accepted[cell]).map(cell => travelTimes[cell]))
      );
      const [horizontal, vertical] = minima;
      const [stepX, stepY] = steps[neighbor];
      let lower = Math.min(horizontal, vertical);
      let upper = Math.min(horizontal + stepX, vertical + stepY);
      for (let iteration = 0; iteration < 48; iteration++) {
        const middle = (lower + upper) / 2;
        const norm = Math.hypot(
          Math.max(0, middle - horizontal) / stepX,
          Math.max(0, middle - vertical) / stepY
        );
        if (norm < 1) lower = middle;
        else upper = middle;
      }
      travelTimes[neighbor] = Math.min(travelTimes[neighbor], upper);
    }
  }

  return travelTimes;
}

/** Unit-cost D8 shortest path on a square grid, the constant-medium GPUCostDistance model. */
export function getUnitD8Distance(columns: number, rows: number): number {
  const diagonal = Math.min(Math.abs(columns), Math.abs(rows));
  return Math.max(Math.abs(columns), Math.abs(rows)) + (Math.SQRT2 - 1) * diagonal;
}

/** Independent Snell/Fermat check for a vertical flat interface and two constant speeds. */
export function getTwoSpeedRefraction(
  leftDistance: number,
  rightDistance: number,
  verticalDistance: number,
  leftSpeed: number,
  rightSpeed: number
): {travelTime: number; crossingOffset: number; straightTime: number} {
  const timeAt = (crossing: number) =>
    Math.hypot(leftDistance, crossing) / leftSpeed +
    Math.hypot(rightDistance, verticalDistance - crossing) / rightSpeed;
  let lower = 0;
  let upper = verticalDistance;
  for (let search = 0; search < 48; search++) {
    const crossing = (lower + upper) / 2;
    const remaining = verticalDistance - crossing;
    const leftDerivative = crossing / (leftSpeed * Math.hypot(leftDistance, crossing));
    const rightDerivative = remaining / (rightSpeed * Math.hypot(rightDistance, remaining));
    if (leftDerivative < rightDerivative) lower = crossing;
    else upper = crossing;
  }
  const crossingOffset = (upper + lower) / 2;
  return {
    crossingOffset,
    travelTime: timeAt(crossingOffset),
    straightTime: timeAt((verticalDistance * leftDistance) / (leftDistance + rightDistance))
  };
}

export function makeRefractionFixture() {
  const width = 41;
  const height = 37;
  const sourceColumn = 3;
  const sourceRow = 2;
  const receiverColumn = 36;
  const receiverRow = 33;
  const receiver = receiverRow * width + receiverColumn;
  const interfaceColumn = 19.5;
  const seeds = new Uint32Array(width * height);
  seeds[sourceRow * width + sourceColumn] = 1;
  const encodedSlowness = Uint32Array.from(seeds, (_, cell) =>
    cell % width < interfaceColumn ? 3 : 1
  );
  const slowness = Float64Array.from(encodedSlowness, value => value / 3);
  const fermat = getTwoSpeedRefraction(
    interfaceColumn - sourceColumn,
    receiverColumn - interfaceColumn,
    receiverRow - sourceRow,
    1,
    3
  );
  return {width, height, seeds, encodedSlowness, slowness, receiver, fermat};
}
