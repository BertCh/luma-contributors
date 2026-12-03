// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const UNREACHED = 0xffffffff;

export function compactActiveRowsOnCPU(mask: ArrayLike<number>, capacity: number) {
  const selected = Array.from(mask).flatMap((flag, row) => (flag === 0 ? [] : [row]));
  const ids = selected.slice(0, capacity);
  return {
    ids,
    count: ids.length,
    requiredCount: selected.length,
    overflow: Number(ids.length < selected.length)
  };
}

/** Dense pull oracle. Every round recounts neighbors from the complete previous arrival field. */
export function propagateOnCPU(
  width: number,
  height: number,
  mask: ArrayLike<number>,
  seedMask: ArrayLike<number>,
  maximumIterations: number
) {
  const cellCount = width * height;
  let arrivals: number[] = Array.from({length: cellCount}, (_, cell) =>
    mask[cell] !== 0 && seedMask[cell] !== 0 ? 0 : UNREACHED
  );
  const activeCounts = new Array<number>(maximumIterations).fill(0);
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const frontierCount = arrivals.filter(arrival => arrival === iteration).length;
    if (frontierCount === 0) break;
    activeCounts[iteration] = frontierCount;
    const previousArrivals = arrivals;
    arrivals = previousArrivals.map((arrival, cell) => {
      if (arrival !== UNREACHED || mask[cell] === 0) return arrival;
      const column = cell % width;
      const row = Math.floor(cell / width);
      let occupied = 0;
      for (const [columnOffset, rowOffset] of [
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1]
      ]) {
        const neighborColumn = column + columnOffset;
        const neighborRow = row + rowOffset;
        if (
          neighborColumn < 0 ||
          neighborColumn >= width ||
          neighborRow < 0 ||
          neighborRow >= height
        ) {
          continue;
        }
        if (previousArrivals[neighborRow * width + neighborColumn] <= iteration) occupied++;
      }
      return occupied >= 2 ? iteration + 1 : UNREACHED;
    });
  }
  const iterationCount = activeCounts.filter(Boolean).length;
  const pending = arrivals.includes(iterationCount);
  return {
    arrivals,
    activeCounts,
    status: {
      iterationCount,
      activeCellCount: activeCounts.reduce((sum, count) => sum + count, 0),
      converged: Number(!pending),
      iterationLimitReached: Number(pending)
    }
  };
}

export function getOracleWorkCounts(
  activeCounts: readonly number[],
  cellCount: number,
  dispatchMode: 'active-set' | 'adaptive' | 'whole-grid'
) {
  let processedCellCount = 0;
  let wholeGridIterationCount = 0;
  for (const count of activeCounts) {
    if (count === 0) continue;
    const useWholeGrid =
      dispatchMode === 'whole-grid' || (dispatchMode === 'adaptive' && count / cellCount >= 2 / 3);
    processedCellCount += useWholeGrid ? cellCount : count;
    wholeGridIterationCount += Number(useWholeGrid);
  }
  return {processedCellCount, wholeGridIterationCount};
}
