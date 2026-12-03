// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_ZONE_ID = 0xffffffff;
export const ZONE_DICTIONARY = [7, 4000000000, 4000000001, 0xfffffffe];
export const ZONE_IDS = [
  4000000000, 7, 4000000001, 4000000000, 0xfffffffe, 4000000001, 7, 0xfffffffe, 0xfffffffe,
  4000000001, 9
];
export const ACTIVE_COUNT = 10;
export const CELL_IDS = [1, 0, 3, 0, 2, 2, 1, 0, 1, 0, 99];
export const FRACTIONS = [0.5, 0.75, 0.25, 0.5, 1, 0.5, 0.25, 0.5, 0.5, 0.25, NaN];
export const CELL_CATEGORIES = [0, 1, 0, 1];
export const CELL_VALIDITY = [1, 1, 0, 1];
export const CELL_AREA = 2;
export const CATEGORY_CAPACITY = 2;

/** Linear ID lookup and zone-by-zone float64 arithmetic for the fixed planar scene. */
export function referenceFractionalZoneStatistics(
  dictionary: readonly number[],
  zoneIds: readonly number[],
  activeCount: number,
  zoneValidity: readonly number[],
  coverageComplete = true
) {
  const invalidDictionaryEntries = dictionary.filter(
    (zoneId, row) => zoneId === MISSING_ZONE_ID || (row > 0 && zoneId <= dictionary[row - 1])
  ).length;
  const activeZoneIds = zoneIds.slice(0, activeCount);
  const invalidCount =
    invalidDictionaryEntries || activeZoneIds.filter(zoneId => !dictionary.includes(zoneId)).length;
  const result = {
    sourceZoneIds: [...dictionary],
    denseZoneRows: dictionary.map((_, row) => (invalidDictionaryEntries ? MISSING_ZONE_ID : row)),
    invalidCount: [invalidCount],
    coverageSums: [] as number[],
    classAreas: [] as number[],
    proportions: [] as number[],
    coveredArea: [] as number[],
    validArea: [] as number[],
    missingArea: [] as number[],
    majority: [] as number[],
    minority: [] as number[],
    validity: [] as number[]
  };

  for (const [row, sourceZoneId] of dictionary.entries()) {
    const support = [0, 0];
    let missing = 0;
    const complete = coverageComplete && invalidCount === 0 && zoneValidity[row] !== 0;
    if (complete) {
      for (const [tuple, zoneId] of activeZoneIds.entries()) {
        if (zoneId !== sourceZoneId) continue;
        const cell = CELL_IDS[tuple];
        if (CELL_VALIDITY[cell]) support[CELL_CATEGORIES[cell]] += FRACTIONS[tuple];
        else missing += FRACTIONS[tuple];
      }
    }
    const observed = support[0] + support[1];
    const valid = complete && observed > 0;
    result.coverageSums.push(...support.map(value => (complete ? value : NaN)));
    result.classAreas.push(...support.map(value => (complete ? value * CELL_AREA : NaN)));
    result.proportions.push(...support.map(value => (valid ? value / observed : NaN)));
    result.coveredArea.push(complete ? (observed + missing) * CELL_AREA : NaN);
    result.validArea.push(complete ? observed * CELL_AREA : NaN);
    result.missingArea.push(complete ? missing * CELL_AREA : NaN);
    result.majority.push(valid ? Number(support[1] >= support[0]) : MISSING_ZONE_ID);
    result.minority.push(
      valid
        ? Number(support[0] === 0 || (support[1] > 0 && support[1] < support[0]))
        : MISSING_ZONE_ID
    );
    result.validity.push(Number(valid));
  }
  return result;
}
