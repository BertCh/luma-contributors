// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getReferenceSample} from '../counter-random-stream/counter-random-stream-oracle';

/** Independent integer-valued forward model using the wide-product Philox test reference. */
export function computeScenarioFixtureOnCPU(
  globalScenario: number,
  seed: number,
  terrain: readonly number[],
  initial: readonly number[],
  delta: number,
  excludedCell: number
) {
  return {
    values: Float32Array.from(initial, (value, cell) => {
      const address = {seed, scenario: globalScenario, cell, draw: 0};
      const low = getReferenceSample({...address, step: 0}).uint32 % 4;
      const laterStep = getReferenceSample({...address, step: 1}).uint32;
      const laterDraw = getReferenceSample({...address, step: 0, draw: 1}).uint32;
      const high = ((laterStep ^ laterDraw) >>> 0) % 4;
      return value + terrain[cell] + delta + low + 4 * high;
    }),
    mask: Uint32Array.from(initial, (_, cell) => Number(cell !== excludedCell && cell !== 2))
  };
}
