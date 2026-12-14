// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readNumericAttribute, type MapFeature} from '../../../map/features';
import type {MapDataset, MapLayer} from '../../session';
import {thresholdForValue} from '../../threshold';

export {roundFloat32Threshold} from '../../threshold';
import {getGrid, getRasterBandPrecision} from '../raster-grid';

const FLOAT32_FIELDS = 'float32Fields';

function readSummaryValue(layer: MapLayer, label: string): unknown {
  const value = layer.summary?.find(entry => entry.label === label)?.value;
  if (typeof value !== 'string') return undefined;
  try {
    return JSON.parse(value);
  } catch {
    return undefined;
  }
}

function readFieldNames(value: unknown): string[] {
  return Array.isArray(value) ? value.filter(name => typeof name === 'string') : [];
}

function getFloat32Fields(layer: MapLayer) {
  const grid = readSummaryValue(layer, 'grid');
  const bands =
    grid && typeof grid === 'object' && 'float32Bands' in grid
      ? readFieldNames(grid.float32Bands)
      : [];
  const declared = readFieldNames(readSummaryValue(layer, FLOAT32_FIELDS));
  return [...new Set([...declared, ...bands])].filter(field => layer.keys.includes(field));
}

/** With no observation, return the original bound. */
export function getFieldThreshold(
  _layer: MapLayer,
  _field: string,
  threshold: number,
  value = NaN
) {
  return thresholdForValue(value, threshold);
}

function getRasterFootprintKey({geometry}: MapFeature) {
  if (geometry.type === 'Point') {
    const [longitude, latitude] = geometry.coordinates;
    return `Point:${longitude},${latitude}`;
  }
  if (
    geometry.type === 'Polygon' &&
    geometry.coordinates.length === 1 &&
    geometry.coordinates[0].length === 5
  ) {
    // The undirected edges identify the same rectangle across winding and start-corner changes.
    const vertices = geometry.coordinates[0].map(
      ([longitude, latitude]) => `${longitude},${latitude}`
    );
    const edges = vertices
      .slice(0, -1)
      .map((vertex, index) => [vertex, vertices[index + 1]].sort().join('/'));
    return 'Polygon:' + edges.sort().join(';');
  }
  return geometry.type + ':' + JSON.stringify(geometry.coordinates);
}

/** Read descriptive row precision, remapping any saved lattice cells to source rows. */
export function getMixedFloat32Rows(
  layer: MapLayer,
  field: string,
  rows?: readonly number[]
): ReadonlySet<number> | undefined {
  const declarations = readSummaryValue(layer, 'float32Rows');
  const declared =
    declarations && typeof declarations === 'object' && Object.hasOwn(declarations, field)
      ? (declarations as Record<string, unknown>)[field]
      : undefined;
  const selected = rows && Array.isArray(declared) ? new Set(rows) : undefined;
  const result = new Set<number>();
  if (Array.isArray(declared)) {
    for (const row of declared) {
      if (
        Number.isSafeInteger(row) &&
        row >= 0 &&
        row < layer.count &&
        (!selected || selected.has(row))
      ) {
        result.add(row);
      }
    }
  }

  const layout = readSummaryValue(layer, 'grid');
  if (!layout || typeof layout !== 'object' || !('float32Cells' in layout))
    return result.size ? result : undefined;
  const cells = layout.float32Cells;
  if (!cells || typeof cells !== 'object' || !Object.hasOwn(cells, field))
    return result.size ? result : undefined;
  // Projected CPU worker layers may have holes at off-selection source indices.
  const candidates = rows ?? layer.features.flatMap((feature, row) => (feature ? row : []));
  if (!candidates.length) return result.size ? result : undefined;
  // Validate one copy of each footprint with the raster reader. Attribute rules
  // also apply to the other copies, while raster operations still require unique cells.
  const representativeByFootprint = new Map<string, number>();
  const copiesByRepresentative = new Map<number, number[]>();
  for (const row of new Set(candidates)) {
    const feature = layer.features[row];
    if (!feature) throw new Error(`Unknown row: ${row}`);
    const key = getRasterFootprintKey(feature);
    const representative = representativeByFootprint.get(key);
    if (representative === undefined) {
      representativeByFootprint.set(key, row);
    } else {
      const copies = copiesByRepresentative.get(representative);
      if (copies) copies.push(row);
      else copiesByRepresentative.set(representative, [row]);
    }
  }
  const grid = getGrid({
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [...representativeByFootprint.values()]
  });
  const precision = getRasterBandPrecision(grid, field);
  if (!precision || precision === true) return result.size ? result : undefined;
  for (const pixel of precision) {
    const row = grid.rows[pixel];
    if (row < 0) continue;
    result.add(row);
    for (const copy of copiesByRepresentative.get(row) ?? []) result.add(copy);
  }
  return result.size ? result : undefined;
}

/** Resolve an attribute comparison once, before testing its input rows. */
export function createFieldThreshold(
  layer: MapLayer,
  field: string,
  threshold: number,
  _rows?: readonly number[]
) {
  return (row: number) => {
    const properties = layer.features[row]?.properties;
    const value = properties && Object.hasOwn(properties, field) ? properties[field] : undefined;
    return getFieldThreshold(layer, field, threshold, readNumericAttribute(value));
  };
}

export function getFloat32Summary(
  layer: MapLayer,
  fields: readonly string[] = []
): MapDataset['summary'] {
  const names = [...new Set([...getFloat32Fields(layer), ...fields])];
  return names.length ? [{label: FLOAT32_FIELDS, value: JSON.stringify(names)}] : undefined;
}

/** Preserve the lattice and mixed-cell masks when output features keep their geometry. */
export function getPreservedFieldSummary(
  layer: MapLayer,
  fields: readonly string[] = []
): MapDataset['summary'] {
  const precision = getFloat32Summary(layer, fields);
  const grid = layer.summary?.find(item => item.label === 'grid');
  return grid ? [grid, ...(precision ?? [])] : precision;
}
