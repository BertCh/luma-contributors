// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const LABEL_PLACEMENT_STATUS_FIELDS = [
  'count',
  'unplacedCount',
  'unresolvedCount',
  'invalidCount',
  'validity',
  'candidateOverflow',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'approximation'
] as const;

export function mapPlacementStatus<Value>(
  getValue: (name: (typeof LABEL_PLACEMENT_STATUS_FIELDS)[number]) => Value
): Record<(typeof LABEL_PLACEMENT_STATUS_FIELDS)[number], Value> {
  return Object.fromEntries(
    LABEL_PLACEMENT_STATUS_FIELDS.map(name => [name, getValue(name)])
  ) as Record<(typeof LABEL_PLACEMENT_STATUS_FIELDS)[number], Value>;
}
