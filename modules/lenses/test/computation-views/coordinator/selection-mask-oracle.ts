// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SelectionResolution} from '../../../src/computation-views/types';

/** Independent oracle. For each destination, find source witnesses separately for every clause. */
export function referenceSelectionMask(
  targetCount: number,
  resolution: SelectionResolution,
  clauses: readonly {
    values: readonly number[];
    range?: readonly [number, number];
    targets: readonly (readonly number[])[];
  }[]
): number[] {
  const selected = resolution === 'single' ? clauses.slice(-1) : clauses;
  return Array.from({length: targetCount}, (_, targetKey) => {
    const witnesses = selected.map(({values, range, targets}) =>
      values.some(
        (value, sourceKey) =>
          (!range || (range[0] <= value && value <= range[1])) &&
          targets[sourceKey].includes(targetKey)
      )
    );
    return Number(
      witnesses.length > 0 &&
        (resolution === 'intersect' ? witnesses.every(Boolean) : witnesses.some(Boolean))
    );
  });
}
