// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  aggregateGrid,
  getFeatureCenter,
  joinPointCounts,
  joinPointStatistics,
  measureFeature,
  type MapFeature
} from '../map/features';
import {calculateField, type FieldExpression} from './attributes';
import {rankValues, standardizeValues} from '../statistics/descriptive';
import {getFraction} from '../statistics/numeric';
import {getSpatialLag} from '../statistics/spatial-lag';
import {createDistanceBandWeights} from './neighborhood';
import {getMixedFloat32Rows, getPreservedFieldSummary} from './processing/gpu/gv-7-precision';
import {preserveVectorSummary} from './processing/vector-common';
import {runProximity, type ProximityOperation, type ProximityOptions} from './proximity';
import {getInputKind} from './input-kind';
import type {MapDataset, MapLayer} from './session';

type FieldOperation =
  | {type: 'rank' | 'standardize'; field: string}
  | {type: 'lag'; field: string; meters: number};

export type SuitabilityOperation = {
  type: 'suitability';
  first: string;
  second: string;
  firstWeight: number;
  invertFirst?: boolean;
  invertSecond?: boolean;
};

export type MapOperation =
  | {type: 'extract' | 'centers' | 'measure'}
  | {type: 'buffer' | 'grid'; meters: number}
  | {type: 'join'; target: MapLayer; field?: string}
  | FieldOperation
  | ProximityOperation
  | SuitabilityOperation
  | {type: 'calculate'; field: string; expression: FieldExpression};

const POINT_STATISTIC_FIELDS = ['validCount', 'sum', 'mean', 'min', 'max'];
const POINT_JOIN_FIELDS = [...POINT_STATISTIC_FIELDS, 'count'];
type PointSummaryFeature = MapFeature & {
  lumaPointJoinFields?: ReadonlySet<string>;
  lumaPointJoinCount?: ReadonlySet<string>;
};

/** Count-only joins can be refreshed without carrying numeric summary ownership. */
export function ownsPointJoinCount(feature: PointSummaryFeature) {
  const generated = getGeneratedPointFields(feature);
  const count = feature.lumaPointJoinCount;
  return (
    generated?.has('validCount') ||
    generated?.has('count') ||
    (count instanceof Set && count.has('count'))
  );
}

function getGeneratedPointFields({lumaPointJoinFields}: PointSummaryFeature) {
  // A Set survives worker transport. JSON input cannot supply this provenance.
  return lumaPointJoinFields instanceof Set ? lumaPointJoinFields : undefined;
}

export function getPointJoinConflict(
  areas: readonly MapFeature[],
  rows?: readonly number[]
): string | undefined {
  for (const row of rows ?? areas.keys()) {
    const area = areas[row];
    const generated = getGeneratedPointFields(area);
    const conflict = POINT_JOIN_FIELDS.find(
      field =>
        Object.hasOwn(area.properties, field) &&
        !(field === 'count' ? ownsPointJoinCount(area) : generated?.has(field))
    );
    if (conflict !== undefined)
      return `Area already has a "${conflict}" summary field. Rename or remove it before joining points.`;
  }
  return undefined;
}

export function getPointJoinLayerConflict(layer: MapLayer, rows?: readonly number[]) {
  if (POINT_JOIN_FIELDS.some(field => layer.keys.includes(field)))
    return getPointJoinConflict(layer.features, rows);
  return undefined;
}

/** Share summary field ownership between host and GPU joins on the same map. */
export function preparePointJoinAreas(areas: readonly MapFeature[]) {
  const conflict = getPointJoinConflict(areas);
  if (conflict) throw new Error(conflict);
  return areas.map((area: PointSummaryFeature) => {
    if (!getGeneratedPointFields(area) && !ownsPointJoinCount(area)) return area;
    const {lumaPointJoinFields: generated, lumaPointJoinCount: _count, ...feature} = area;
    const properties = {...feature.properties};
    for (const statistic of POINT_STATISTIC_FIELDS)
      if (generated?.has(statistic)) delete properties[statistic];
    if (ownsPointJoinCount(area)) delete properties['count'];
    return {...feature, properties};
  });
}

export function pointJoinResult(
  source: string,
  target: MapLayer,
  joined: MapFeature[],
  field?: string
): MapDataset {
  const lumaPointJoinFields = new Set(field === undefined ? ['count'] : POINT_JOIN_FIELDS);
  return {
    name: field === undefined ? 'Point count' : `Point statistics · ${field}`,
    source: `${source} × ${target.name}`,
    features: joined.map(feature => ({...feature, lumaPointJoinFields})),
    style: {
      field:
        field !== undefined && joined.some(feature => Number.isFinite(feature.properties['mean']))
          ? 'mean'
          : 'count',
      palette: 'Ocean'
    }
  };
}

export function getResultField(operation: FieldOperation): string {
  const label =
    operation.type === 'lag'
      ? `Neighbor mean (${operation.meters} m)`
      : operation.type === 'rank'
        ? 'Rank'
        : 'Z-score';
  return `${label} · ${operation.field}`;
}

/** Publish column precision when output geometries no longer identify raster cells. */
export function getGeometryChangedFieldSummary(
  layer: MapLayer,
  rows?: readonly number[]
): MapDataset['summary'] {
  const wholeFields = getPreservedFieldSummary(layer)?.filter(
    entry => entry.label === 'float32Fields'
  );
  if (!layer.summary?.some(entry => entry.label === 'grid' || entry.label === 'float32Rows'))
    return wholeFields?.length ? wholeFields : undefined;

  const outputRows = rows ?? layer.features.map((_, row) => row);
  const sourceRows = [...new Set(outputRows)];
  const mixedFields = new Map<string, number[]>();
  for (const field of layer.keys) {
    const mixed = getMixedFloat32Rows(layer, field, sourceRows);
    if (!mixed) continue;
    const selected: number[] = [];
    for (const [outputRow, sourceRow] of outputRows.entries()) {
      if (mixed.has(sourceRow)) selected.push(outputRow);
    }
    if (selected.length) mixedFields.set(field, selected);
  }
  if (!mixedFields.size) return wholeFields?.length ? wholeFields : undefined;
  return [
    ...(wholeFields ?? []),
    {label: 'float32Rows', value: JSON.stringify(Object.fromEntries(mixedFields))}
  ];
}

/** Both the preview and published layer use the same complete pairs and extrema. */
export function getSuitabilityScores(
  layer: MapLayer,
  {first, second, firstWeight, invertFirst, invertSecond}: SuitabilityOperation,
  rows: readonly number[]
) {
  if (first === second) throw new Error('Choose two different criteria.');
  if (!Number.isFinite(firstWeight) || firstWeight < 0 || firstWeight > 100)
    throw new Error('First criterion weight must be between 0 and 100%.');
  if (layer.keys.includes('suitabilityScore'))
    throw new Error('This layer already has a suitabilityScore field. Select the original layer.');
  const firstValues = layer.columns.find(column => column.key === first)?.values;
  const secondValues = layer.columns.find(column => column.key === second)?.values;
  if (!firstValues || !secondValues) throw new Error('Choose two numeric criteria.');
  const complete = rows.filter(
    row => Number.isFinite(firstValues[row]) && Number.isFinite(secondValues[row])
  );
  if (!complete.length) throw new Error('No rows have values for both criteria.');
  function scale(field: string, values: readonly number[], weight: number, invert = false) {
    if (weight === 0) return () => 0;
    let minimum = Infinity;
    let maximum = -Infinity;
    for (const row of complete) {
      minimum = Math.min(minimum, values[row]);
      maximum = Math.max(maximum, values[row]);
    }
    if (minimum === maximum) throw new Error(`${field} has no variation in complete rows.`);
    return (row: number) => {
      const fraction = getFraction(values[row], minimum, maximum);
      return (invert ? 1 - fraction : fraction) * weight;
    };
  }
  const firstScore = scale(first, firstValues, firstWeight, invertFirst);
  const secondScore = scale(second, secondValues, 100 - firstWeight, invertSecond);
  return {
    complete,
    score: (row: number) =>
      Number.isFinite(firstValues[row]) && Number.isFinite(secondValues[row])
        ? firstScore(row) + secondScore(row)
        : null
  };
}

export async function runMapAnalysis(
  layer: MapLayer,
  operation: MapOperation,
  rows?: readonly number[],
  options: ProximityOptions = {}
): Promise<MapDataset> {
  options.signal?.throwIfAborted();
  if (!layer.count || rows?.length === 0) throw new Error('Select at least one feature.');
  if (operation.type === 'calculate')
    return calculateField(layer, operation.field, operation.expression, rows);
  const features = rows
    ? rows.map(row => {
        if (!layer.features[row]) throw new Error(`Unknown row: ${row}`);
        return layer.features[row];
      })
    : layer.features;
  const source = `${layer.name} · ${features.length.toLocaleString()} features`;
  switch (operation.type) {
    case 'nearest':
    case 'catchment':
      return runProximity(layer, operation, features, rows, options);
    case 'suitability': {
      const indices = rows ?? features.map((_, index) => index);
      const {score, complete} = getSuitabilityScores(layer, operation, indices);
      const {first, second, firstWeight, invertFirst, invertSecond} = operation;
      const criteria = `${firstWeight}% ${first} ${invertFirst ? '↓' : '↑'} + ${100 - firstWeight}% ${second} ${invertSecond ? '↓' : '↑'}`;
      return preserveVectorSummary(
        layer,
        {
          name: `Suitability · ${layer.name}`,
          source: `${source} · ${complete.length.toLocaleString()} complete pairs · ${criteria} · min–max`,
          style: {
            ...layer.style,
            field: 'suitabilityScore',
            palette: 'Viridis',
            reversed: false,
            method: 'equal'
          },
          features: features.map((feature, index) => ({
            ...feature,
            properties: {...feature.properties, suitabilityScore: score(indices[index])}
          }))
        },
        ['suitabilityScore']
      );
    }
    case 'lag':
    case 'rank':
    case 'standardize': {
      const column = layer.columns.find(item => item.key === operation.field);
      if (!column) throw new Error(`Unknown numeric field: ${operation.field}`);
      const values = rows ? rows.map(row => column.values[row]) : column.values;
      const spatialWeights =
        operation.type === 'lag'
          ? createDistanceBandWeights(features, operation.meters)
          : undefined;
      const output = spatialWeights
        ? getSpatialLag(values, spatialWeights)
        : operation.type === 'rank'
          ? rankValues(values)
          : standardizeValues(values);
      if (!output.some(Number.isFinite))
        throw new Error(
          spatialWeights
            ? 'No finite neighbor pairs. Increase the radius or change the filter.'
            : 'No defined results. Check missing values and variation.'
        );
      const field = getResultField(operation);
      if (layer.keys.includes(field)) throw new Error(`Field already exists: ${field}`);
      return preserveVectorSummary(
        layer,
        {
          name: field,
          source,
          spatialWeights,
          style: {
            ...layer.style,
            field,
            ...(operation.type === 'standardize' && {method: 'symmetric', palette: 'Diverging'})
          },
          features: features.map((feature, row) => ({
            ...feature,
            properties: {
              ...feature.properties,
              [field]: Number.isFinite(output[row]) ? output[row] : null
            }
          }))
        },
        [field]
      );
    }
    case 'extract':
      return preserveVectorSummary(layer, {
        name: `Extract · ${layer.name}`,
        source,
        features,
        style: layer.style
      });
    case 'centers':
      return preserveVectorSummary(layer, {
        name: `Centers · ${layer.name}`,
        source,
        style: {...layer.style, size: 3},
        features: features.map(
          (feature): MapFeature => ({
            ...feature,
            bbox: undefined,
            geometry: {type: 'Point', coordinates: getFeatureCenter(feature)}
          })
        )
      });
    case 'measure': {
      if (!features.some(feature => !feature.geometry.type.endsWith('Point')))
        throw new Error('Measurement requires lines or polygons.');
      const field = getInputKind(layer, rows) === 'polygon' ? 'areaSquareMeters' : 'lengthMeters';
      return preserveVectorSummary(
        layer,
        {
          name: `Measurements · ${layer.name}`,
          source,
          style: {...layer.style, field},
          features: features.map(feature => ({
            ...feature,
            properties: {...feature.properties, ...measureFeature(feature)}
          }))
        },
        ['lengthMeters', 'areaSquareMeters']
      );
    }
    case 'buffer': {
      const {bufferFeatures} = await import('../map/buffer');
      options.signal?.throwIfAborted();
      const summary = getGeometryChangedFieldSummary(layer, rows);
      return {
        name: `Buffer · ${operation.meters} m`,
        source,
        features: bufferFeatures(features, operation.meters),
        ...(summary && {summary}),
        style: {field: '', opacity: 0.45, color: '#8659bf'}
      };
    }
    case 'grid':
      return {
        name: `Grid · ${operation.meters} m`,
        source,
        features: aggregateGrid(features, operation.meters),
        style: {field: 'count', palette: 'Ocean', opacity: 0.88}
      };
    case 'join': {
      const {target, field} = operation;
      const sourceIsPoints = getInputKind(layer, rows) === 'point';
      const [points, areas] = sourceIsPoints
        ? [features, target.features]
        : [target.features, features];
      const pointLayer = sourceIsPoints ? layer : target;
      if (field !== undefined && !pointLayer.columns.some(column => column.key === field))
        throw new Error(`Unknown numeric point field: ${field}`);
      const joinAreas = preparePointJoinAreas(areas);
      const joined =
        field === undefined
          ? joinPointCounts(joinAreas, points)
          : joinPointStatistics(joinAreas, points, field);
      return preserveVectorSummary(
        sourceIsPoints ? target : layer,
        pointJoinResult(source, target, joined, field),
        POINT_JOIN_FIELDS
      );
    }
    default:
      throw new Error('Unknown map operation.');
  }
}
