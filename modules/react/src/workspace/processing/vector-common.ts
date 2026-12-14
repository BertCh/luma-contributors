// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../map/features';
import type {MapDataset, MapLayer} from '../session';
import {getFloat32Summary, getPreservedFieldSummary} from './gpu/gv-7-precision';
import type {ToolInput, ToolRun, ToolValues} from './types';

type SummaryEntry = NonNullable<MapDataset['summary']>[number];

function clearGridFieldPrecision(entry: SummaryEntry, computedFields: readonly string[]) {
  if (!computedFields.length || typeof entry.value !== 'string') return entry;
  let grid: {float32Bands?: unknown; float32Cells?: unknown} | null;
  try {
    grid = JSON.parse(entry.value);
  } catch {
    return entry;
  }
  if (!grid || typeof grid !== 'object') return entry;
  const {float32Bands, float32Cells} = grid;
  const bands = Array.isArray(float32Bands) ? float32Bands : [];
  const cells =
    float32Cells && typeof float32Cells === 'object' && !Array.isArray(float32Cells)
      ? Object.entries(float32Cells)
      : [];
  const retainedBands = bands.filter(field => !computedFields.includes(field));
  const retainedCells = cells.filter(([field]) => !computedFields.includes(field));
  const changedBands = bands.length !== retainedBands.length;
  const changedCells = cells.length !== retainedCells.length;
  if (!changedBands && !changedCells) return entry;
  return {
    ...entry,
    value: JSON.stringify({
      ...grid,
      ...(changedBands && {float32Bands: retainedBands}),
      ...(changedCells && {float32Cells: Object.fromEntries(retainedCells)})
    })
  };
}

/** Keep the original lattice for operations that retain the selected features' geometry. */
export function preserveVectorSummary(
  layer: MapLayer,
  dataset: MapDataset,
  computedFields: readonly string[] = []
): MapDataset {
  const inherited = getPreservedFieldSummary(
    computedFields.length
      ? {
          ...layer,
          keys: layer.keys.filter(field => !computedFields.includes(field)),
          summary: layer.summary?.map(entry =>
            entry.label === 'grid' ? clearGridFieldPrecision(entry, computedFields) : entry
          )
        }
      : layer
  );
  if (!inherited) return dataset;
  const retained = dataset.summary?.filter(
    item => !inherited.some(next => next.label === item.label)
  );
  return {...dataset, summary: [...(retained ?? []), ...inherited]};
}

export function getVectorFloat32Fields(layer: MapLayer): string[] {
  const entry = getFloat32Summary(layer)?.[0];
  return typeof entry?.value === 'string' ? JSON.parse(entry.value) : [];
}

/** Translate whole-field precision from a lookup layer to the join's published property names. */
export function getAttributeJoinSummary(
  layer: MapLayer,
  target: MapLayer | undefined,
  prefix: string,
  preserveLattice: boolean
) {
  const lookupFields = target ? getVectorFloat32Fields(target).map(field => prefix + field) : [];
  return preserveLattice
    ? getPreservedFieldSummary(layer, lookupFields)
    : getFloat32Summary(layer, lookupFields);
}

/** Keep target column names consistent, even when some source rows lack a field. */
export function getPrefix(keys: readonly string[], label: string) {
  const segment = label + '.';
  let depth = 0;
  for (const key of keys) {
    let count = 0;
    while (key.startsWith(segment, count * segment.length)) count++;
    depth = Math.max(depth, count);
  }
  return segment.repeat(depth + 1);
}

export function getTarget({layer, layers}: ToolInput, values: ToolValues, key = 'target') {
  if (values[key] === layer.id) return layer;
  const target = layers.find(candidate => candidate.id === values[key]);
  if (!target) throw new Error('Choose an available target layer.');
  return target;
}

export function getPointPositions({geometry}: MapFeature) {
  if (geometry.type === 'Point') return [geometry.coordinates];
  if (geometry.type === 'MultiPoint') return geometry.coordinates;
  throw new Error('Choose only points or multipoints.');
}

export function getOutputFieldConflict(layer: MapLayer, fields: readonly string[]) {
  const field = fields.find(key => layer.keys.includes(key));
  if (field !== undefined)
    return `Layer "${layer.name}" already has a "${field}" field. Rename it or choose another layer.`;
  return undefined;
}

export function requireOutputFields(layer: MapLayer, fields: readonly string[]) {
  const conflict = getOutputFieldConflict(layer, fields);
  if (conflict) throw new Error(conflict);
}

export function createCandidateBudget(limit: number, message: string) {
  let remaining = limit;
  return (count: number) => {
    remaining -= count;
    if (remaining < 0) throw new RangeError(message);
  };
}

/** Yield to the event loop in hosts that run tools on the main thread. */
export function createCheckpoint({signal, progress}: ToolRun, label: string) {
  let previous = performance.now();
  signal.throwIfAborted();
  return async (index: number, count: number) => {
    signal.throwIfAborted();
    if (performance.now() - previous < 20) return;
    progress?.(index / count, label);
    await new Promise(resolve => setTimeout(resolve, 0));
    previous = performance.now();
    signal.throwIfAborted();
  };
}
