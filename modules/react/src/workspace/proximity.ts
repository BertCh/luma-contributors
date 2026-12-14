// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold, roundFloat32Threshold} from './threshold';
import KDBush from 'kdbush';
import {getFeatureCenter, type MapFeature} from '../map/features';
import {EARTH_CIRCUMFERENCE_METERS, measureDistance, type Coordinate} from '../map/projection';
import {createSum} from '../statistics/numeric';
import {preserveVectorSummary} from './processing/vector-common';
import type {MapDataset, MapLayer} from './session';

export type ProximityOperation =
  | {type: 'nearest'; target: MapLayer}
  | {type: 'catchment'; target: MapLayer; meters: number; field?: string};

export type ProximityOptions = {
  signal?: AbortSignal;
  /** Proximity queries report processed origin features, including a final total. */
  onProgress?: (completed: number, total: number) => void;
};

const HALF_CIRCUMFERENCE = EARTH_CIRCUMFERENCE_METERS / 2;
const MAXIMUM_CANDIDATES = 5_000_000;
const RADIANS = Math.PI / 180;

function getProximityFields(type: ProximityOperation['type'], summarize: boolean) {
  return type === 'nearest'
    ? ['nearestIndex', 'nearestLabel', 'nearestMeters']
    : [
        'nearbyCount',
        ...(summarize ? ['nearbyValid', 'nearbySum', 'nearbyMean', 'nearbyMin', 'nearbyMax'] : [])
      ];
}

export function getProximityConflict(
  layer: MapLayer,
  type: ProximityOperation['type'],
  summarize = false
) {
  const outputs = getProximityFields(type, summarize);
  const conflict = outputs.find(key => layer.keys.includes(key));
  if (conflict) return `Field already exists: ${conflict}. Select the original layer.`;
  return undefined;
}

// Dropping the third coordinate never increases chord distance. The index can
// return false positives (including the reflected latitude), checked on the sphere.
function projectCenter([longitude, latitude]: Coordinate): Coordinate {
  const parallel = Math.cos(latitude * RADIANS);
  return [parallel * Math.cos(longitude * RADIANS), parallel * Math.sin(longitude * RADIANS)];
}

export function measureCenterDistance(first: Coordinate, second: Coordinate): number {
  const [longitude, latitude] = first;
  if (
    latitude === second[1] &&
    (Math.abs(latitude) === 90 || (Math.abs(longitude) === 180 && Math.abs(second[0]) === 180))
  )
    return 0;
  return measureDistance([first, second]);
}

export function createSphereSearch(centers: readonly Coordinate[]) {
  const index = new KDBush(centers.length);
  for (const center of centers) index.add(...projectCenter(center));
  index.finish();
  let remaining = MAXIMUM_CANDIDATES;
  return (origin: Coordinate, radius: number, candidates: number[]) => {
    const [horizontal, vertical] = projectCenter(origin);
    const chord = 2 * Math.sin(Math.PI * Math.min(0.5, radius / EARTH_CIRCUMFERENCE_METERS));
    const count = index.withinInto(horizontal, vertical, chord + 1e-14, candidates);
    remaining -= count;
    if (remaining < 0)
      throw new RangeError(
        'Search exceeds 5 million index candidates. Filter the source, reduce the radius or use a smaller target.'
      );
    return count;
  };
}

export async function runProximity(
  layer: MapLayer,
  operation: ProximityOperation,
  features: readonly MapFeature[],
  rows: readonly number[] | undefined,
  {signal, onProgress}: ProximityOptions
): Promise<MapDataset> {
  const {target} = operation;
  const sameLayer = target.id === layer.id && target.features === layer.features;
  const field = operation.type === 'catchment' ? operation.field : undefined;
  const values = target.columns.find(column => column.key === field)?.values;
  if (field !== undefined && !values) throw new Error(`Unknown numeric target field: ${field}`);
  if (
    operation.type === 'catchment' &&
    (!Number.isFinite(operation.meters) || operation.meters <= 0)
  )
    throw new RangeError('Enter a positive catchment radius in meters.');
  const conflict = getProximityConflict(layer, operation.type, Boolean(values));
  if (conflict) throw new Error(conflict);

  const targets = sameLayer ? features : target.features;
  if (sameLayer && rows && new Set(rows).size !== rows.length)
    throw new Error('Use unique source rows for a same-layer proximity query.');
  if (operation.type === 'nearest' && targets.length <= Number(sameLayer))
    throw new Error('No other target. Include more features or choose a different layer.');

  const centers = targets.map(getFeatureCenter);
  const search = createSphereSearch(centers);
  const candidates: number[] = [];
  const catchmentRadius = operation.type === 'catchment' ? operation.meters : undefined;
  const catchmentSearchRadius =
    catchmentRadius === undefined
      ? undefined
      : Math.max(catchmentRadius, roundFloat32Threshold(catchmentRadius));

  function summarize(origin: Coordinate, sourceIndex: number) {
    let nearestIndex = -1;
    let nearestMeters = Infinity;
    let nearbyCount = 0;
    let nearbyValid = 0;
    const total = createSum();
    let minimum = Infinity;
    let maximum = -Infinity;
    // A nearest search is complete once an exact match falls inside the
    // expanding radius. All closer matches and ties are in this query too.
    let radius = catchmentSearchRadius ?? 100;
    for (;;) {
      const count = search(origin, radius, candidates);
      for (let position = 0; position < count; position++) {
        const candidate = candidates[position];
        if (sameLayer && sourceIndex === candidate) continue;
        const meters = measureCenterDistance(origin, centers[candidate]);
        if (
          catchmentRadius === undefined
            ? meters > radius
            : compareWithThreshold(meters, '>', catchmentRadius)
        )
          continue;
        const row = sameLayer && rows ? rows[candidate] : candidate;
        if (operation.type === 'nearest') {
          if (meters < nearestMeters || (meters === nearestMeters && row < nearestIndex)) {
            nearestMeters = meters;
            nearestIndex = row;
          }
        } else {
          nearbyCount++;
          if (!values || !Number.isFinite(values[row])) continue;
          nearbyValid++;
          total.add(values[row]);
          minimum = Math.min(minimum, values[row]);
          maximum = Math.max(maximum, values[row]);
        }
      }
      if (operation.type === 'catchment') {
        const sum = total.value();
        if (!Number.isFinite(sum))
          throw new RangeError('Nearby sum overflow. Choose a smaller radius.');
        return {
          nearbyCount,
          ...(values && {
            nearbyValid,
            nearbySum: nearbyValid ? sum : null,
            nearbyMean: nearbyValid ? sum / nearbyValid : null,
            nearbyMin: nearbyValid ? minimum : null,
            nearbyMax: nearbyValid ? maximum : null
          })
        };
      }
      if (nearestIndex >= 0)
        return {nearestIndex, nearestLabel: target.labels[nearestIndex], nearestMeters};
      if (radius >= HALF_CIRCUMFERENCE) throw new Error('No matching target found.');
      radius = Math.min(HALF_CIRCUMFERENCE, radius * 4);
    }
  }

  const results: MapFeature[] = [];
  let lastYield = performance.now();
  for (const [position, feature] of features.entries()) {
    const summary = summarize(sameLayer ? centers[position] : getFeatureCenter(feature), position);
    results.push({...feature, properties: {...feature.properties, ...summary}});
    if (position + 1 < features.length && performance.now() - lastYield >= 16) {
      onProgress?.(position + 1, features.length);
      await new Promise(resolve => setTimeout(resolve, 0));
      signal?.throwIfAborted();
      lastYield = performance.now();
    }
  }
  onProgress?.(features.length, features.length);
  signal?.throwIfAborted();
  const description =
    operation.type === 'nearest'
      ? 'Nearest'
      : `Within ${operation.meters} m${field ? ' · ' + field : ''}`;
  const scope = sameLayer
    ? 'other filtered rows'
    : `all ${targets.length.toLocaleString()} targets`;
  return preserveVectorSummary(
    layer,
    {
      name: `${description} · ${target.name}`,
      source: `${layer.name} · ${features.length.toLocaleString()} features × ${target.name} · ${scope} · spherical distance between bounding-box centers`,
      features: results,
      style: {
        ...layer.style,
        field:
          operation.type === 'nearest'
            ? 'nearestMeters'
            : values && results.some(feature => Number.isFinite(feature.properties['nearbyMean']))
              ? 'nearbyMean'
              : 'nearbyCount',
        palette: 'Ocean',
        reversed: false,
        method: 'quantile'
      }
    },
    getProximityFields(operation.type, Boolean(values))
  );
}
