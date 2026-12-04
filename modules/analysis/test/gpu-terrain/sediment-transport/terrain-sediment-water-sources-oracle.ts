// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const WATER_SOURCE_TIME_STEP = 1 / 16;

type WaterSourceCell = {
  bed: number;
  depth: number;
  depthRemainder?: number;
  suspended: number;
  rainfall?: number;
  infiltration?: number;
  rainfallConcentration?: number;
};

export type SedimentWaterSourceCase = {
  cells: readonly WaterSourceCell[];
  cellSize?: number;
  /** Signed volume crossing the sole interior face in the accepted step. */
  waterTransfer?: number;
  /** Discharge before runoff limiting. Flat water makes this the candidate discharge. */
  initialDischarge?: number;
  deposition?: number;
};

export const CLEAN_RAIN: SedimentWaterSourceCase = {
  cells: [{bed: 3, depth: 1, suspended: 1, rainfall: 8}]
};
export const RAIN_AND_DEPOSITION: SedimentWaterSourceCase = {
  cells: [{bed: 3, depth: 0, suspended: 0, rainfall: 8, rainfallConcentration: 0.5}],
  deposition: 0.125
};
export const INFILTRATION: SedimentWaterSourceCase = {
  cells: [{bed: 3, depth: 1, suspended: 1, infiltration: 4}]
};
export const FULL_INFILTRATION: SedimentWaterSourceCase = {
  cells: [
    {bed: 3, depth: 1, suspended: 0.5, rainfall: 8, infiltration: 32, rainfallConcentration: 3}
  ]
};
export const REMAINDER_INFILTRATION: SedimentWaterSourceCase = {
  cells: [{bed: 3, depth: 1, depthRemainder: 2 ** -25, suspended: 1, infiltration: 16}]
};
export const ROUNDED_RAIN_INPUT: SedimentWaterSourceCase = {
  cellSize: 128,
  cells: [{bed: 0, depth: 1, suspended: 1, rainfall: 16, rainfallConcentration: 2 ** -25}]
};
export const REMAINDER_FACE_TRANSFER: SedimentWaterSourceCase = {
  cells: [
    {bed: 0, depth: 1, suspended: 1, rainfall: 2 ** -21},
    {bed: 0, depth: 1, suspended: 0}
  ],
  initialDischarge: 64,
  waterTransfer: 4
};
export const BELOW_SEDIMENT_DRY_DEPTH: SedimentWaterSourceCase = {
  cells: [
    {bed: 4, depth: 0.125, suspended: 0.125},
    {bed: 3.875, depth: 0.25, suspended: 0}
  ],
  initialDischarge: 4,
  waterTransfer: 0.25
};
export const TWO_CELL_WATER_TRANSFER: SedimentWaterSourceCase = {
  cells: [
    {bed: 3, depth: 1, suspended: 1, rainfall: 16, infiltration: 8},
    {bed: 3, depth: 1, suspended: 0.25}
  ],
  initialDischarge: 16,
  waterTransfer: 1
};
export const LIMITED_REVERSE_TRANSFER: SedimentWaterSourceCase = {
  cells: [
    {bed: 3, depth: 1, suspended: 0},
    {bed: 3, depth: 1, suspended: 1, infiltration: 12}
  ],
  initialDischarge: -32,
  waterTransfer: -1
};

/** Hand-sized mass balance in float64 volumes. Face volumes and bed changes are given. */
export function computeSedimentWaterSourceReference(input: SedimentWaterSourceCase) {
  const area = (input.cellSize ?? 2) ** 2;
  const cells = input.cells.map(cell => {
    const initialWater = (cell.depth + (cell.depthRemainder ?? 0)) * area;
    const initialSuspended = cell.suspended * area;
    const rainWater = (cell.rainfall ?? 0) * WATER_SOURCE_TIME_STEP * area;
    const suppliedWater = initialWater + rainWater;
    const rainIn = rainWater * (cell.rainfallConcentration ?? 0);
    const suppliedSediment = initialSuspended + rainIn;
    const concentration = suppliedWater ? suppliedSediment / suppliedWater : 0;
    const infiltration = Math.min(
      suppliedWater,
      (cell.infiltration ?? 0) * WATER_SOURCE_TIME_STEP * area
    );
    return {
      water: suppliedWater - infiltration,
      concentration,
      suspended: suppliedSediment - infiltration * concentration,
      rainIn,
      infiltrationLoss: infiltration * concentration,
      bed: cell.bed * area,
      initialMaterial: cell.bed * area + initialSuspended
    };
  });
  const waterTransfer = input.waterTransfer ?? 0;
  if (waterTransfer !== 0) {
    const donor = cells[waterTransfer > 0 ? 0 : 1];
    const receiver = cells[waterTransfer > 0 ? 1 : 0];
    const water = Math.abs(waterTransfer);
    const sediment = water * donor.concentration;
    donor.water -= water;
    receiver.water += water;
    donor.suspended -= sediment;
    receiver.suspended += sediment;
  }
  const deposited = (input.deposition ?? 0) * area;
  cells[0].bed += deposited;
  cells[0].suspended -= deposited;
  const initialMaterial = cells.reduce((total, cell) => total + cell.initialMaterial, 0);
  const storedMaterial = cells.reduce((total, cell) => total + cell.bed + cell.suspended, 0);
  const rainIn = cells.reduce((total, cell) => total + cell.rainIn, 0);
  const infiltrationLoss = cells.reduce((total, cell) => total + cell.infiltrationLoss, 0);
  return {
    depth: cells.map(cell => cell.water / area),
    elevation: cells.map(cell => cell.bed / area),
    sediment: cells.map(cell => cell.suspended / area),
    initialMaterial,
    storedMaterial,
    rainIn,
    infiltrationLoss,
    bedExchange: 0 - deposited,
    residual: storedMaterial - initialMaterial - rainIn + infiltrationLoss
  };
}
