// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../kernels/philox-random';

// A separate range under the registered fitting purpose. Keep clear of fitting/permutation
// addresses (0–256) and the sensitivity design and bootstrap addresses (65536 and above).
export const ENSEMBLE_SEARCH_DRAWS = {
  covarianceSample: 32768,
  swarmInitialization: 32769,
  swarmMotion: 32770,
  forwardModelSeed: 32771
} as const;

export function getEnsembleSearchRandomWords(
  seed: number,
  iterationIndex: number,
  index: number,
  draw: (typeof ENSEMBLE_SEARCH_DRAWS)[keyof typeof ENSEMBLE_SEARCH_DRAWS]
): [number, number, number, number] {
  return getPhilox4x32(
    [index, iterationIndex, draw, PHILOX_PURPOSES.fittingMinibatchOrder.id],
    [seed, 0]
  );
}
