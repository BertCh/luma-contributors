// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** A shortest round-trip number keeps both endpoint ordering and class membership. */
export function formatChicagoBoundary(field: string, value: number) {
  if (!Number.isFinite(value)) return 'No data';
  if (field === 'medianHouseholdIncome') return '$' + String(value);
  return String(value) + (field !== 'population' ? '%' : '');
}
