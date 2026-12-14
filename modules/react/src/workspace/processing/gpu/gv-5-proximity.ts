// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getFeatureCenter, type MapFeature} from '../../../map/features';
import {EARTH_CIRCUMFERENCE_METERS} from '../../../map/projection';
import {getProximityConflict} from '../../proximity';
import type {MapDataset} from '../../session';
import type {ToolImplementation, ToolRun} from '../types';
import {getTarget} from '../vector-common';
import {checkSpatialOutputBudget, getSpatialRowIssue, supportsSpatialLimits} from './gv-5-graph';
import {getPreservedFieldSummary} from './gv-7-precision';

export const CENTER_DISTANCE_CONTEXT = {
  coordinateSpace: 'longitude-latitude',
  metric: 'great-circle',
  sphereRadius: EARTH_CIRCUMFERENCE_METERS / (2 * Math.PI)
} as const;

type ProximityMode = 'nearest' | 'catchment';
type ProximityInput = Parameters<NonNullable<ToolImplementation['supports']>>[0];
const MAXIMUM_POSSIBLE_PAIRS = 25_000_000;
type NearbyValues = {
  count: number;
  validCount?: number;
  sum?: number | null;
  mean?: number | null;
  min?: number | null;
  max?: number | null;
};

export function getRadiusLimit(meters: number) {
  if (!Number.isFinite(meters) || meters <= 0)
    throw new RangeError('Enter a positive catchment radius in meters.');
  // Twice the maximum spherical distance still includes every pair on Earth.
  const limit = Math.fround(Math.min(meters, EARTH_CIRCUMFERENCE_METERS));
  if (limit < 2 ** -126)
    throw new RangeError('Catchment radius is below the WebGPU float32 limit. Choose CPU.');
  return limit;
}

export function packFeatureCenters(features: readonly MapFeature[], rows?: readonly number[]) {
  const result = new Float32Array((rows?.length ?? features.length) * 2);
  let offset = 0;
  for (const row of rows ?? features.keys()) {
    const [longitude, latitude] = getFeatureCenter(features[row]);
    if (!(Math.abs(longitude) <= 180 && Math.abs(latitude) <= 90))
      throw new RangeError('Choose finite centers within ±180° longitude and ±90° latitude.');
    result[offset++] = Math.abs(latitude) === 90 ? 0 : longitude === 180 ? -180 : longitude;
    result[offset++] = latitude;
  }
  return result;
}

function getProximityLimits(
  {layer, rows}: ProximityInput,
  target: ToolRun['layer'],
  mode: ProximityMode
) {
  const sameLayer = target === layer;
  const targetCount = sameLayer ? rows.length : target.features.length;
  const possiblePairs = rows.length * (targetCount - Number(sameLayer));
  const issue =
    getSpatialRowIssue('WebGPU proximity', rows.length, targetCount) ??
    (mode === 'catchment' && possiblePairs > MAXIMUM_POSSIBLE_PAIRS
      ? 'Radius catchment exceeds 25 million possible center pairs. Filter the input or choose CPU.'
      : undefined);
  return {sameLayer, targetCount, possiblePairs, issue};
}

export function supportsProximity(
  input: ProximityInput & Pick<ToolRun, 'engine'>,
  mode: ProximityMode
) {
  const target =
    input.values['target'] === input.layer.id
      ? input.layer
      : input.layers.find(layer => layer.id === input.values['target']);
  return Boolean(
    target && supportsSpatialLimits(input, getProximityLimits(input, target, mode).issue)
  );
}

export function prepareProximity(input: ToolRun, mode: ProximityMode) {
  const {layer, rows, values} = input;
  if (!rows.length) throw new Error('Select at least one feature.');
  const target = getTarget(input, values);
  const {sameLayer, targetCount, possiblePairs, issue} = getProximityLimits(input, target, mode);
  if (issue) throw new RangeError(issue);
  const field = mode === 'catchment' && values['field'] ? String(values['field']) : undefined;
  const column = target.columns.find(item => item.key === field)?.values;
  if (field !== undefined && !column) throw new Error(`Unknown numeric target field: ${field}`);
  const conflict = getProximityConflict(layer, mode, Boolean(column));
  if (conflict) throw new Error(conflict);
  if (sameLayer && new Set(rows).size !== rows.length)
    throw new Error('Use unique source rows for a same-layer proximity query.');
  if (mode === 'nearest' && targetCount <= Number(sameLayer))
    throw new Error('No other target. Include more features or choose a different layer.');
  checkSpatialOutputBudget(
    input.outputLimits,
    layer,
    rows.length,
    mode === 'nearest' ? 3 : field === undefined ? 1 : 6,
    () => rows.map(row => layer.features[row])
  );
  return {target, targetCount, sameLayer, possiblePairs, field};
}

export function assembleNearest(
  target: ReturnType<typeof prepareProximity>['target'],
  id: number,
  distance: number
) {
  const label = target.labels[id];
  if (label === undefined || !Number.isFinite(distance) || distance < 0)
    throw new Error('No matching target found in the WebGPU readback. Choose CPU.');
  return {nearestIndex: id, nearestLabel: label, nearestMeters: distance};
}

export function assembleCatchment({count, validCount, sum, mean, min, max}: NearbyValues) {
  return {
    nearbyCount: count,
    ...(validCount !== undefined && {
      nearbyValid: validCount,
      nearbySum: sum,
      nearbyMean: mean,
      nearbyMin: min,
      nearbyMax: max
    })
  };
}

export function proximityResult(
  {layer, rows, values}: ToolRun,
  mode: ProximityMode,
  {target, sameLayer, targetCount, field}: ReturnType<typeof prepareProximity>,
  summaries: readonly Record<string, unknown>[],
  contributors: readonly string[]
): MapDataset {
  const features = rows.map((row, index) => {
    const feature = layer.features[row];
    return {...feature, properties: {...feature.properties, ...summaries[index]}};
  });
  const description =
    mode === 'nearest'
      ? 'Nearest'
      : `Within ${Number(values['meters'])} m${field ? ' · ' + field : ''}`;
  const scope = sameLayer ? 'other filtered rows' : `all ${targetCount.toLocaleString()} targets`;
  return {
    name: `${description} · ${target.name}`,
    source: `${layer.name} · ${features.length.toLocaleString()} features × ${target.name} · ${scope} · spherical distance between bounding-box centers · WebGPU (${contributors.join(', ')})`,
    summary: getPreservedFieldSummary(
      layer,
      mode === 'nearest'
        ? ['nearestMeters']
        : field
          ? ['nearbySum', 'nearbyMean', 'nearbyMin', 'nearbyMax']
          : []
    ),
    features,
    style: {
      ...layer.style,
      field:
        mode === 'nearest'
          ? 'nearestMeters'
          : field && features.some(feature => Number.isFinite(feature.properties['nearbyMean']))
            ? 'nearbyMean'
            : 'nearbyCount',
      palette: 'Ocean',
      reversed: false,
      method: 'quantile'
    }
  };
}
