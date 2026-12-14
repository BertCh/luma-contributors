// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ChartContributor, ContributorView} from './contributor-plan';

export type ContributorSeries = {
  label: string;
  /** Optional series identifier, unique within a chart and stable across refreshes. */
  id?: string;
  /** Optional output path from getContributorChartOptions, independent of display label. */
  field?: string;
  /** Set only on series with identical row identities and ordering. Enables comparisons. */
  rowGroup?: string | symbol;
  /** One scalar per row. Represent invalid rows with NaN. */
  values: ArrayLike<number>;
  unit?: string;
  /** Original row names for ranked and paired views. */
  labels?: readonly string[];
  categories?: Readonly<Record<number, string>>;
  /** Set when the values contain only a prefix of a larger output. */
  totalCount?: number;
  /** Logical output rows, excluding capacity padding. Use the producer's status for GPU bands. */
  validCount?: number;
} & (
  | {view?: ContributorView; xValues?: never; columns?: number}
  | {view: 'scatter'; xValues: ArrayLike<number>; xLabel: string; columns?: never}
  | {view: 'matrix'; columns: number; xValues?: never}
);

export function getContributorSeriesIssue(
  operator: ChartContributor,
  series: readonly ContributorSeries[]
): string | undefined {
  const hasCountedBands =
    operator.exportName === 'GPUNetworkIsochrones' || operator.exportName === 'GPUIsobands';
  for (const {validCount, field, label, values} of series) {
    const requiresCount =
      hasCountedBands &&
      (field?.split('.').at(-1) === 'triangleBands' || label === 'triangle-bands');
    if (validCount === undefined && !requiresCount) continue;
    if (
      validCount === undefined ||
      !Number.isSafeInteger(validCount) ||
      validCount < values.length
    ) {
      return `${label}: the chart needs a valid row count from the contributor status.`;
    }
  }
  return undefined;
}

export function getCategoryShares({
  values,
  categories
}: Pick<ContributorSeries, 'values' | 'categories'>) {
  const frequencies = new Map<number, number>();
  let total = 0;
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (!Number.isFinite(value)) continue;
    total++;
    frequencies.set(value, (frequencies.get(value) ?? 0) + 1);
  }
  const groups = [...frequencies].sort(
    ([first, left], [second, right]) => right - left || first - second
  );
  const rows = groups.slice(0, 8).map(([value, count]) => ({
    label: categories?.[value] ?? String(value),
    count
  }));
  if (groups.length > rows.length) {
    rows.push({
      label: `Other (${groups.length - rows.length})`,
      count: total - rows.reduce((sum, row) => sum + row.count, 0)
    });
  }
  return {rows, distinct: groups.length, total};
}

/** Keep original indices, even past gaps. Bound temporary storage for long columns. */
export function getLargestMagnitudes(values: ArrayLike<number>) {
  const rows: {index: number; value: number}[] = [];
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (!Number.isFinite(value)) continue;
    let position = rows.length;
    while (position && Math.abs(rows[position - 1].value) < Math.abs(value)) position--;
    if (position < 10) {
      rows.splice(position, 0, {index, value});
      if (rows.length > 10) rows.pop();
    }
  }
  return rows;
}
