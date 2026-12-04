// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const SLOT_COUNT = 6;
export const SURVEY_SHAPE = {
  waves: 2,
  capacity: SLOT_COUNT,
  stratumCount: 2,
  outputCapacity: SLOT_COUNT
};
export const MISSING_ROW = 0xffffffff;

/**
 * A finite discretization of a length-six line with unit spacing and two equiprobable phases
 * at 1/4 and 3/4. Each of the four independent (primary, reserve) phase pairs has mass 1/4.
 * Units 0–5 occur at phase A, units 6–11 at phase B. Stratum 0 has four slots per phase,
 * stratum 1 has two. A2 and A4 never respond; every other unit always responds.
 *
 * Each case gives the result by inspection, in draw order. In AB, B0 fills the sole hole
 * in the first stratum, and B4 independently fills the hole in the second. In AA neither
 * stratum gains any responding units from the reserve wave.
 */
export const PHASE_DRAWS = [
  {name: 'AA', phases: [0, 0], units: [0, 1, 3, 5], sourceRows: [0, 1, 3, 5], shortfall: 2},
  {
    name: 'AB',
    phases: [0, 1],
    units: [0, 1, 3, 5, 6, 10],
    sourceRows: [0, 1, 3, 5, 6, 10],
    shortfall: 0
  },
  {
    name: 'BA',
    phases: [1, 0],
    units: [6, 7, 8, 9, 10, 11],
    sourceRows: [0, 1, 2, 3, 4, 5],
    shortfall: 0
  },
  {
    name: 'BB',
    phases: [1, 1],
    units: [6, 7, 8, 9, 10, 11],
    sourceRows: [0, 1, 2, 3, 4, 5],
    shortfall: 0
  }
] as const;

/** Fix slot zero as a legacy site in each phase. units lists random units only. */
export const LEGACY_PHASE_DRAWS = [
  {name: 'AA', phases: [0, 0], units: [1, 3, 5], sourceRows: [0, 1, 3, 5], shortfall: 2},
  {
    name: 'AB',
    phases: [0, 1],
    units: [1, 3, 5, 7, 10],
    sourceRows: [0, 1, 3, 5, 7, 10],
    shortfall: 0
  },
  {
    name: 'BA',
    phases: [1, 0],
    units: [7, 8, 9, 10, 11],
    sourceRows: [0, 1, 2, 3, 4, 5],
    shortfall: 0
  },
  {
    name: 'BB',
    phases: [1, 1],
    units: [7, 8, 9, 10, 11],
    sourceRows: [0, 1, 2, 3, 4, 5],
    shortfall: 0
  }
] as const;

export function enumerateSurveyInclusionProbabilities(
  draws: readonly {units: readonly number[]}[] = PHASE_DRAWS
): Float32Array {
  const counts = new Float32Array(2 * SLOT_COUNT);
  for (const draw of draws) {
    for (const unit of draw.units) counts[unit]++;
  }
  return counts.map(count => count / draws.length);
}

export function getSurveyPhaseDraw(phases: readonly [number, number], withLegacySites = false) {
  const frameIds = Uint32Array.from(
    {length: 2 * SLOT_COUNT},
    (_, row) => phases[Math.floor(row / SLOT_COUNT)] * SLOT_COUNT + (row % SLOT_COUNT)
  );
  const marginal = enumerateSurveyInclusionProbabilities(
    withLegacySites ? LEGACY_PHASE_DRAWS : PHASE_DRAWS
  );
  const draw = {
    waveStatus: Uint32Array.of(6, 6, 6, 0, 6, 6, 6, 0),
    provenance: Uint32Array.from({length: 4 * frameIds.length}, (_, word) => {
      const wave = Math.floor(word / (4 * SLOT_COUNT));
      // A single line segment, replicate 10 or 11, candidate ordinal, primary/reserve role.
      return [0, 10 + wave, Math.floor(word / 4) % SLOT_COUNT, wave][word % 4];
    }),
    strata: frameIds.map(unit => getUnitStratum(unit)),
    frameIds,
    mask: frameIds.map(unit => (unit === 2 || unit === 4 ? 0 : 7)),
    inclusionProbabilities: Float32Array.from(frameIds, unit => marginal[unit])
  };
  if (withLegacySites) {
    for (let wave = 0; wave < 2; wave++) {
      const row = wave * SLOT_COUNT;
      draw.provenance[4 * row + 3] = 2;
      draw.waveStatus[4 * wave + 2]--;
      draw.frameIds[row] = MISSING_ROW;
      draw.strata[row] = MISSING_ROW;
      draw.mask[row] = 0;
      draw.inclusionProbabilities[row] = NaN;
    }
  }
  return draw;
}

export const RESERVE_TRAVERSAL_CASES = [
  {
    name: 'unused overflowing reserve',
    waveStatus: [2, 2, 2, 0, 2, 3, 3, 2],
    frameIds: [1, 2, 3, 4],
    mask: [1, 1, 1, 1],
    inputProbabilities: [1, 1, NaN, NaN],
    sourceRows: [0, 1],
    outputStrata: [0, 0],
    probabilities: [1, 1],
    status: [2, 2, 0, 0, 0, 1]
  },
  {
    name: 'distinct units across two reserve waves',
    waveStatus: [2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 2, 0],
    frameIds: [1, 2, 3, 3, 3, 4],
    mask: [0, 0, 1, 1, 1, 1],
    inputProbabilities: [0, 0, 1, 1, 1, 1],
    sourceRows: [2, 5],
    outputStrata: [0, 0],
    probabilities: [1, 1],
    status: [2, 2, 0, 1, 0, 0]
  },
  {
    name: 'later reserve after an incomplete wave',
    waveStatus: [2, 2, 2, 0, 2, 3, 3, 2, 2, 2, 2, 0],
    frameIds: [1, 2, 3, 3, 3, 4],
    mask: [1, 0, 1, 1, 1, 1],
    inputProbabilities: [1, 0, NaN, NaN, NaN, NaN],
    sourceRows: [0, MISSING_ROW],
    outputStrata: [0, MISSING_ROW],
    probabilities: [NaN, NaN],
    status: [1, 1, 0, 0, 1, 1]
  }
] as const;

export function getReserveTraversalDraw(fixture: (typeof RESERVE_TRAVERSAL_CASES)[number]) {
  const {frameIds, mask, waveStatus} = fixture;
  const shape = {waves: waveStatus.length / 4, capacity: 2, outputCapacity: 2, stratumCount: 1};
  const input = {
    waveStatus: Uint32Array.from(waveStatus),
    frameIds: Uint32Array.from(frameIds),
    mask: Uint32Array.from(mask),
    strata: new Uint32Array(frameIds.length),
    inclusionProbabilities: Float32Array.from(fixture.inputProbabilities),
    provenance: new Uint32Array(4 * frameIds.length)
  };
  for (let row = 0; row < frameIds.length; row++) {
    input.provenance.set([0, Math.floor(row / 2), row % 2, Number(row >= 2)], 4 * row);
  }
  return {input, shape};
}

export function getUnitStratum(unit: number): number {
  return unit % SLOT_COUNT < 4 ? 0 : 1;
}

export function getVarianceFixture(units: readonly number[]) {
  return {
    positions: Float32Array.from(
      units.flatMap(unit => [(unit % SLOT_COUNT) + (unit < SLOT_COUNT ? 0.25 : 0.75), 0])
    ),
    // An impulse at the first B site. Equal probability or replacing the wrong site changes
    // the variance on AB because this site's inclusion probability is 3/4.
    values: Float32Array.from(units, unit => (unit === 6 ? 1 : 0))
  };
}

/** Set each eligible stratum-0 response to its inclusion probability. */
export function getConstantWeightedVarianceDraws() {
  const marginal = enumerateSurveyInclusionProbabilities();
  const draws = PHASE_DRAWS.map(draw => {
    const units = draw.units.filter(unit => getUnitStratum(unit) === 0);
    const probabilities = Float32Array.from(units, unit => marginal[unit]);
    const values = Float32Array.from(units, unit => marginal[unit]);
    const total = values.reduce((sum, value, row) => sum + value / probabilities[row], 0);
    return {positions: getVarianceFixture(units).positions, probabilities, values, total};
  });
  const mean = draws.reduce((sum, draw) => sum + draw.total, 0) / draws.length;
  const designVariance =
    draws.reduce((sum, draw) => sum + (draw.total - mean) ** 2, 0) / draws.length;
  return {draws, designVariance};
}
