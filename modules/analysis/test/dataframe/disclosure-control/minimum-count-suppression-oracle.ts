// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';

/** Original grouped Arrow fixture. A person can appear in multiple groups and in multiple rows. */
export function createDisclosureFixture() {
  const contributions = arrow.tableFromArrays({
    groupRow: Uint32Array.of(1, 0, 2, 1, 0, 3, 1, 4, 2, 0, 5, 3, 4, 5, 0, 1, 0xffffffff, 1),
    personId: Uint32Array.of(
      7,
      42,
      3,
      42,
      42,
      9,
      7,
      11,
      4,
      42,
      20,
      12,
      12,
      21,
      91,
      42,
      0xffffffff,
      55
    ),
    include: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 0, 1)
  });
  const groups = arrow.tableFromArrays({
    // Below threshold, above threshold, genuine zero at equality, nonfinite, missing geometry, invalid by
    // mask, empty-but-present group, and a compact tail containing stale bytes.
    value: Float32Array.of(6, 3, 0, Number.NaN, 9, 10, 12, 99),
    aggregateValidity: Uint32Array.of(1, 9, 1, 1, 1, 0, 1, 1),
    geometryMask: Uint32Array.of(1, 2, 1, 1, 0, 1, 1, 1)
  });
  return {contributions, groups, liveGroupCount: 7};
}

type Fixture = ReturnType<typeof createDisclosureFixture>;

/** Independent oracle: form sets of people from the Arrow rows and classify each group. */
export function countAndMaskFixture(
  {contributions, groups, liveGroupCount}: Fixture,
  minimumPersonCount: number,
  sourceComplete = true
) {
  const peopleByGroup = new Map<number, Set<number>>();
  let invalidCount = 0;
  const liveCount = Math.min(liveGroupCount, groups.numRows);
  for (const {groupRow, personId, include} of contributions) {
    if (include === 0) continue;
    if (groupRow == null || groupRow >= liveCount || personId == null || personId === 0xffffffff) {
      invalidCount++;
      continue;
    }
    if (!peopleByGroup.has(groupRow)) peopleByGroup.set(groupRow, new Set());
    peopleByGroup.get(groupRow)!.add(personId);
  }
  const complete =
    sourceComplete &&
    invalidCount === 0 &&
    minimumPersonCount > 0 &&
    liveGroupCount <= groups.numRows;
  const values: number[] = [];
  const states: string[] = [];
  const distinctCount: number[] = [];
  let groupRow = 0;
  for (const {value, aggregateValidity, geometryMask} of groups) {
    const count = peopleByGroup.get(groupRow)?.size ?? 0;
    distinctCount.push(count);
    let state = 'absent';
    if (groupRow < liveCount && geometryMask !== 0) {
      if (!complete || value === null || !Number.isFinite(value) || aggregateValidity === 0) {
        state = 'invalid';
      } else {
        state = count >= minimumPersonCount ? 'published' : 'suppressed';
      }
    }
    states.push(state);
    values.push(state === 'published' ? Number(value) : 0);
    groupRow++;
  }
  return {values, states, distinctCount, invalidCount, complete};
}
