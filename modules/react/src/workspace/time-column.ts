// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapLayer} from './session';

export function getTimeColumn(layer: MapLayer, field: string | undefined) {
  return (
    layer.dates.find(column => column.key === field) ??
    layer.columns.find(column => column.key === field)
  );
}

type TimeBounds = readonly [number, number];

/** Calendar timestamps use exact comparisons even when a field also has numeric values. */
export function resolveTimeRange(
  layer: MapLayer,
  field: string,
  window: TimeBounds,
  exact = false
) {
  const column = getTimeColumn(layer, field);
  if (!column) return undefined;
  return {values: column.values, bounds: window, exact: exact || layer.dates.includes(column)};
}
