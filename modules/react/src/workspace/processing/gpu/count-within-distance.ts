// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapLayer} from '../../session';
import type {ToolImplementation, ToolInput, ToolRun, ToolValues} from '../types';
import {getPointPositions, getTarget} from '../vector-common';

const MAXIMUM_LOCATIONS = 100_000;
const MAXIMUM_POSSIBLE_PAIRS = 25_000_000;
const MAXIMUM_MULTIPART_PAIRS = 1_000_000;
type CountInput = ToolInput & {values: ToolValues};

function countLocations(layer: MapLayer, rows: Iterable<number>) {
  let count = 0;
  let multipartPositions = 0;
  let largestOrigin = 0;
  for (const row of rows) {
    const locations = getPointPositions(layer.features[row]).length;
    count += locations;
    if (locations > 1) multipartPositions += locations;
    largestOrigin = Math.max(largestOrigin, locations);
    if (count > MAXIMUM_LOCATIONS) break;
  }
  return {count, multipartPositions, largestOrigin};
}

const plans = new WeakMap<readonly number[], ReturnType<typeof planDistanceCount>>();

function planDistanceCount({layer, rows}: CountInput, target: MapLayer) {
  const query = countLocations(layer, rows);
  const targetCount =
    target === layer ? query.count : countLocations(target, target.features.keys()).count;
  const possiblePairs = query.count * targetCount;
  const issue =
    Math.max(query.count, targetCount) > MAXIMUM_LOCATIONS
      ? 'Point count exceeds 100,000 locations. Filter the input or choose CPU.'
      : possiblePairs > MAXIMUM_POSSIBLE_PAIRS
        ? 'Point count exceeds 25 million possible location pairs. Filter the input or choose CPU.'
        : query.largestOrigin > 1 && query.largestOrigin * targetCount > MAXIMUM_MULTIPART_PAIRS
          ? 'One multipart origin exceeds one million possible target matches. Filter the input or choose CPU.'
          : undefined;
  return {
    layer,
    target,
    queryCount: query.count,
    targetCount,
    multipart: query.multipartPositions > 0,
    largestOrigin: query.largestOrigin,
    possiblePairs,
    issue
  };
}

export function getDistanceCountPlan(input: CountInput) {
  const {layer, rows, values} = input;
  const target = values['target'] ? getTarget(input, values) : layer;
  const cached = plans.get(rows);
  if (cached?.layer === layer && cached.target === target) return cached;
  const plan = planDistanceCount(input, target);
  plans.set(rows, plan);
  return plan;
}

const countWithinDistance: ToolImplementation = {
  contributors: ['GPUNeighborSearch', 'GPUOffsetExpansion', 'GPUGroupStatistics'],
  difference:
    'Float32 coordinates and an inclusive float32 radius can change membership near the radius. WebGPU supports up to 100,000 locations per input and 25 million possible pairs, with a separate stored-match limit for multipart origins.',
  supports(input: CountInput & Pick<ToolRun, 'engine'>) {
    const {issue} = getDistanceCountPlan(input);
    if (issue && input.engine === 'WebGPU') throw new RangeError(issue);
    const meters = Number(input.values['meters']);
    return !issue && Number.isFinite(meters) && Math.fround(meters) >= 2 ** -126;
  },
  async run(input) {
    const {runDistanceCount} = await import('./count-within-distance-graph');
    return runDistanceCount(input);
  }
};

export default countWithinDistance;
