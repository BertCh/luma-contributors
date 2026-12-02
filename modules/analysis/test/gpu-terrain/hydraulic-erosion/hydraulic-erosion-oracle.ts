// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Float64 reference for small fixtures. It applies water, sediment and thermal transfers as scatters. */
export type ErosionOracleInput = {
  width: number;
  height: number;
  spacing: (rowCoordinate: number) => readonly [number, number];
  elevation: readonly number[];
  waterDepth: readonly number[];
  sediment: readonly number[];
  outflowFlux?: readonly number[];
  velocity?: readonly number[];
  mask?: readonly number[];
  stepCount: number;
  boundary?: 'closed' | 'open';
  thermalErosion?: boolean;
  timeStep: number;
  rainfallRate: number;
  pipeArea: number;
  sedimentCapacity: number;
  dissolutionRate: number;
  depositionRate: number;
  evaporationRate: number;
  dryDepth: number;
  talusAngle: number;
  thermalRate: number;
};

const PIPE_DIRECTIONS = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1]
] as const;
const FORWARD_LINKS = [
  [1, 0],
  [-1, 1],
  [0, 1],
  [1, 1]
] as const;

export function computeHydraulicErosion(input: ErosionOracleInput) {
  const {width, height, spacing, timeStep: step, stepCount} = input;
  const cellCount = width * height;
  const cells = Array.from({length: cellCount}, (_, cell) => cell);
  const getRow = (cell: number) => Math.floor(cell / width);
  const areas = cells.map(cell => {
    const [columnSize, rowSize] = spacing(getRow(cell) + 0.5);
    return columnSize * rowSize;
  });
  const activeCells = cells.filter(
    cell => (input.mask?.[cell] ?? 1) !== 0 && Number.isFinite(input.elevation[cell])
  );
  const active = new Set(activeCells);
  const elevation = [...input.elevation];
  const waterDepth = [...input.waterDepth];
  const sediment = [...input.sediment];
  const outflowFlux = [...(input.outflowFlux ?? Array<number>(4 * cellCount).fill(0))];
  const velocity = [...(input.velocity ?? Array<number>(2 * cellCount).fill(0))];
  let outflow = 0;
  let waterOutflow = 0;
  const storedMaterial = () =>
    activeCells.reduce(
      (total, cell) => total + areas[cell] * (elevation[cell] + sediment[cell]),
      0
    );
  const initialMaterial = storedMaterial();

  function findCell(cell: number, columnShift: number, rowShift: number): number {
    const column = (cell % width) + columnShift;
    const row = getRow(cell) + rowShift;
    return column < 0 || column >= width || row < 0 || row >= height ? -1 : row * width + column;
  }

  function findReachable(cell: number, columnShift: number, rowShift: number): number {
    const destination = findCell(cell, columnShift, rowShift);
    if (!active.has(destination)) return cell;
    if (
      columnShift !== 0 &&
      rowShift !== 0 &&
      !(active.has(findCell(cell, columnShift, 0)) && active.has(findCell(cell, 0, rowShift)))
    ) {
      return cell;
    }
    return destination;
  }

  function getDistance(cell: number, columnShift: number, rowShift: number): number {
    const [columnSize, rowSize] = spacing(getRow(cell) + (rowShift + 1) / 2);
    return Math.hypot(columnShift * columnSize, rowShift * rowSize);
  }

  for (let iteration = 0; iteration < stepCount; iteration++) {
    const rainedDepth = waterDepth.map(value => value + step * input.rainfallRate);
    const waterVolume = rainedDepth.map((value, cell) => value * areas[cell]);
    const [incoming, sent, escaped] = Array.from({length: 3}, () =>
      Array<number>(cellCount).fill(0)
    );
    const momentum = Array.from({length: cellCount}, () => [0, 0]);
    for (const cell of activeCells) {
      const candidates = PIPE_DIRECTIONS.map(([columnShift, rowShift], pipe) => {
        const neighbor = findCell(cell, columnShift, rowShift);
        if (!active.has(neighbor) && !(neighbor === -1 && input.boundary === 'open')) return 0;
        const localHead = elevation[cell] + rainedDepth[cell];
        const externalHead =
          neighbor === -1 ? elevation[cell] : elevation[neighbor] + rainedDepth[neighbor];
        return Math.max(
          0,
          outflowFlux[4 * cell + pipe] +
            (step * 9.81 * input.pipeArea * (localHead - externalHead)) /
              getDistance(cell, columnShift, rowShift)
        );
      });
      const demanded = step * candidates.reduce((total, value) => total + value, 0);
      const fraction = demanded > 0 ? Math.min(1, waterVolume[cell] / demanded) : 1;
      for (const [pipe, [columnShift, rowShift]] of PIPE_DIRECTIONS.entries()) {
        const neighbor = findCell(cell, columnShift, rowShift);
        const rate = candidates[pipe] * fraction;
        const volume = step * rate;
        sent[cell] += volume;
        outflowFlux[4 * cell + pipe] = rate;
        momentum[cell][0] += columnShift * rate;
        momentum[cell][1] += rowShift * rate;
        if (active.has(neighbor)) {
          incoming[neighbor] += volume;
          momentum[neighbor][0] += columnShift * rate;
          momentum[neighbor][1] += rowShift * rate;
        } else {
          escaped[cell] += volume;
        }
      }
    }

    const exchangedBed = [...elevation];
    const suspendedVolume = Array<number>(cellCount).fill(0);
    const transported = Array<number>(cellCount).fill(0);
    for (const cell of activeCells) {
      const retainedWater = Math.max(0, waterVolume[cell] - sent[cell]);
      const wetDepth = (retainedWater + incoming[cell]) / areas[cell];
      const meanDepth = (rainedDepth[cell] + wetDepth) / 2;
      const [columnSize, rowSize] = spacing(getRow(cell) + 0.5);
      const columnSpeed =
        meanDepth > input.dryDepth ? momentum[cell][0] / (2 * meanDepth * rowSize) : 0;
      const rowSpeed =
        meanDepth > input.dryDepth ? momentum[cell][1] / (2 * meanDepth * columnSize) : 0;
      velocity[2 * cell] = columnSpeed;
      velocity[2 * cell + 1] = rowSpeed;
      const gradient = [
        [1, 0],
        [0, 1]
      ].map(([columnShift, rowShift]) => {
        const first = findCell(cell, -columnShift, -rowShift);
        const second = findCell(cell, columnShift, rowShift);
        if (!active.has(first) && !active.has(second)) return 0;
        const rise =
          elevation[active.has(second) ? second : cell] -
          elevation[active.has(first) ? first : cell];
        const run =
          (active.has(second) ? getDistance(cell, columnShift, rowShift) : 0) +
          (active.has(first) ? getDistance(cell, -columnShift, -rowShift) : 0);
        return rise / run;
      });
      const slope = Math.hypot(...gradient);
      const capacity =
        input.sedimentCapacity * Math.hypot(columnSpeed, rowSpeed) * (slope / Math.hypot(1, slope));
      const rate = capacity > sediment[cell] ? input.dissolutionRate : input.depositionRate;
      const relaxation = Math.min(1, rate * step);
      const suspension = (1 - relaxation) * sediment[cell] + relaxation * capacity;
      exchangedBed[cell] += (sediment[cell] - capacity) * relaxation;
      const material = suspension * areas[cell];
      waterOutflow += escaped[cell];
      const available = waterVolume[cell];
      const faceBlend = available > 0 ? Math.max(0, 1 - (2 * retainedWater) / available) : 0;
      const lostVolume = available > 0 ? material * Math.min(1, escaped[cell] / available) : 0;
      outflow += lostVolume;
      let bilinearVolume = material - lostVolume;
      if (faceBlend > 0) {
        for (const [pipe, [columnShift, rowShift]] of PIPE_DIRECTIONS.entries()) {
          const destination = findCell(cell, columnShift, rowShift);
          if (active.has(destination)) {
            const share =
              material * faceBlend * ((outflowFlux[4 * cell + pipe] * step) / available);
            transported[destination] += share;
            bilinearVolume -= share;
          }
        }
      }
      suspendedVolume[cell] = Math.max(0, bilinearVolume);
      waterDepth[cell] = wetDepth * Math.max(0, 1 - step * input.evaporationRate);
    }

    // Follow each donor forward, scattering to the up-to-four cells around the endpoint.
    for (const cell of activeCells) {
      const [columnSize, rowSize] = spacing(getRow(cell) + 0.5);
      const columnShift = Math.max(-1, Math.min(1, (step * velocity[2 * cell]) / columnSize));
      const rowShift = Math.max(-1, Math.min(1, (step * velocity[2 * cell + 1]) / rowSize));
      for (const [column, columnWeight] of [
        [0, 1 - Math.abs(columnShift)],
        [Math.sign(columnShift), Math.abs(columnShift)]
      ]) {
        for (const [row, rowWeight] of [
          [0, 1 - Math.abs(rowShift)],
          [Math.sign(rowShift), Math.abs(rowShift)]
        ]) {
          const destination = findReachable(cell, column, row);
          transported[destination] += suspendedVolume[cell] * columnWeight * rowWeight;
        }
      }
    }

    // Visit each undirected thermal edge once and pass signed volume to its two endpoints.
    const thermalChange = Array<number>(cellCount).fill(0);
    if (input.thermalErosion) {
      const talus = Math.tan((input.talusAngle * Math.PI) / 180);
      for (const cell of activeCells) {
        for (const [columnShift, rowShift] of FORWARD_LINKS) {
          const neighbor = findReachable(cell, columnShift, rowShift);
          if (neighbor === cell) continue;
          const drop = exchangedBed[cell] - exchangedBed[neighbor];
          const excess = Math.max(
            0,
            Math.abs(drop) - getDistance(cell, columnShift, rowShift) * talus
          );
          const volume =
            (Math.sign(drop) *
              excess *
              Math.min(1, step * input.thermalRate) *
              Math.min(areas[cell], areas[neighbor])) /
            16;
          thermalChange[cell] -= volume;
          thermalChange[neighbor] += volume;
        }
      }
    }
    for (const cell of activeCells) {
      elevation[cell] = exchangedBed[cell] + thermalChange[cell] / areas[cell];
      sediment[cell] = transported[cell] / areas[cell];
    }
  }

  const residual = activeCells.reduce(
    (total, cell) =>
      total +
      areas[cell] *
        (elevation[cell] - input.elevation[cell] + (sediment[cell] - input.sediment[cell])),
    outflow
  );
  return {
    elevation,
    waterDepth,
    sediment,
    outflowFlux,
    velocity,
    waterOutflow,
    massBalance: {initialMaterial, storedMaterial: storedMaterial(), outflow, residual}
  };
}

export const EROSION_TEST_SETTINGS = {
  timeStep: 0.5,
  rainfallRate: 0,
  pipeArea: 1,
  sedimentCapacity: 0,
  dissolutionRate: 0,
  depositionRate: 0,
  evaporationRate: 0,
  dryDepth: 1e-5,
  talusAngle: 45,
  thermalRate: 2,
  stepCount: 1
} as const;

/** Pre-existing increasing-column and increasing-row pipes move one eighth of a cell per axis. */
export const DIAGONAL_REMAP_INPUT: ErosionOracleInput = {
  ...EROSION_TEST_SETTINGS,
  width: 2,
  height: 2,
  spacing: () => [1, 1],
  elevation: [0, 0, 0, 0],
  waterDepth: [1, 1, 1, 1],
  sediment: [1, 0, 0, 0],
  outflowFlux: [0.4, 0.4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  pipeArea: 0
};

export const SYMMETRIC_DRAIN_INPUT = {
  ...EROSION_TEST_SETTINGS,
  width: 3,
  height: 3,
  spacing: () => [1, 1],
  elevation: Array<number>(9).fill(0),
  waterDepth: [0, 0, 0, 0, 1, 0, 0, 0, 0],
  sediment: [0, 0, 0, 0, 1, 0, 0, 0, 0],
  outflowFlux: [...Array<number>(16).fill(0), 0.25, 0.25, 0.25, 0.25, ...Array<number>(16).fill(0)],
  pipeArea: 0,
  timeStep: 1
} satisfies ErosionOracleInput;

export const SMALL_INFLOW_INPUT: ErosionOracleInput = {
  ...EROSION_TEST_SETTINGS,
  width: 3,
  height: 1,
  spacing: () => [1, 1],
  elevation: [0, 0, 0],
  waterDepth: [2 ** -26, 1, 0],
  sediment: [0, 0, 0],
  outflowFlux: [2 ** -26, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
  pipeArea: 0,
  timeStep: 1
};

export const SMALL_CAPACITY_INPUT: ErosionOracleInput = {
  ...EROSION_TEST_SETTINGS,
  width: 2,
  height: 1,
  spacing: () => [1, 1],
  elevation: [1, 0],
  waterDepth: [0.1, 0],
  sediment: [1, 0],
  sedimentCapacity: 2 ** -26,
  depositionRate: 2
};
