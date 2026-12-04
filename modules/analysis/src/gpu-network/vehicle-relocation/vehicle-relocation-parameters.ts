// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  STOP_TOUR_REDUCTION_FAN_IN,
  STOP_TOUR_SUM_WORD_COUNT
} from '../stop-tour/stop-tour-parameters';

export {
  GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT,
  GPU_VEHICLE_RELOCATION_MAXIMUM_VEHICLE_COUNT
} from '../../analysis-core/contracts/vehicle-relocation-limits';

/** Status code for preparing one capacity-feasible relocation pass. */
export const GPUVehicleRelocationCode = Object.freeze({
  Success: 0,
  MatrixIncomplete: 1,
  InvalidMatrixAxes: 2,
  InvalidTours: 3,
  CapacityExceeded: 4,
  UnreachableTour: 5
} as const);

export const RELOCATION_OPERATION = 'GPUVehicleRelocation';
export const RELOCATION_DEFAULT_ID = 'vehicle-relocation';
export const RELOCATION_STATUS_FIELDS = ['complete', 'code'] as const;
export const RELOCATION_SEED_LOAD_WORD = 1 + STOP_TOUR_SUM_WORD_COUNT;
export const RELOCATION_SCORING_BINDING_COUNT = 8;

export function getRelocationShape(stopCount: number, vehicleCount: number) {
  const customerCount = stopCount - 1;
  const gapCount = customerCount + vehicleCount;
  const levels = [customerCount * gapCount];
  while (levels[levels.length - 1] > 1) {
    levels.push(Math.ceil(levels[levels.length - 1] / STOP_TOUR_REDUCTION_FAN_IN));
  }
  const sourceVehicleWord = RELOCATION_SEED_LOAD_WORD + vehicleCount;
  const sourceDemandWord = sourceVehicleWord + customerCount;
  const gapVehicleWord = sourceDemandWord + customerCount;
  return {
    customerCount,
    gapCount,
    levels,
    recordCount: levels.reduce((total, count) => total + count, 0),
    sourceVehicleWord,
    sourceDemandWord,
    gapVehicleWord,
    seedWordCount: gapVehicleWord + gapCount,
    estimatedCommandNodeCount: levels.length + 5
  };
}
