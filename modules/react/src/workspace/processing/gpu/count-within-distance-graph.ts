// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {GPUGroupStatistics} from '@luma-contributors/analysis/dataframe-analysis';
import {
  getGPUGridIndexMaximumCellCount,
  getGPUNeighborSearchParameterValues,
  GPUNeighborSearch,
  GPUOffsetExpansion
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {destroyResources} from '../../../core/resources';
import type {MapFeature} from '../../../map/features';
import {allocate, bind} from '../../../statistics/commands';
import type {ToolRun} from '../types';
import {getPointPositions, preserveVectorSummary, requireOutputFields} from '../vector-common';
import {getDistanceCountPlan} from './count-within-distance';
import {
  checkSpatialOutputBudget,
  createSpatialGraph,
  getSpatialPairLimit,
  requireSpatialDevice
} from './gv-5-graph';
import {CENTER_DISTANCE_CONTEXT, getRadiusLimit} from './gv-5-proximity';
import {checkStatusWord} from './pack';

const WORLD_BOUNDS = [-180, -90, 180, 90] as const;
const GRID_SIZE = [64, 32] as const;

function packLocations(features: readonly MapFeature[], count: number) {
  const positions = new Float32Array(count * 2);
  const offsets = new Uint32Array(features.length + 1);
  let location = 0;
  for (const [index, feature] of features.entries()) {
    for (const [longitude, latitude] of getPointPositions(feature)) {
      if (!(Math.abs(longitude) <= 180 && Math.abs(latitude) <= 90))
        throw new RangeError('Choose finite coordinates within ±180° longitude and ±90° latitude.');
      positions[location * 2] =
        Math.abs(latitude) === 90 ? 0 : longitude === 180 ? -180 : longitude;
      positions[location * 2 + 1] = latitude;
      location++;
    }
    offsets[index + 1] = location;
  }
  if (location !== count)
    throw new Error('Point locations changed after distance-count admission.');
  return {positions, offsets};
}

type QueryBatch = {
  rows: readonly number[];
  positions: Float32Array;
  owners?: Uint32Array;
};

/** A multipart origin stays in one batch so its entire set of matches is deduplicated once. */
function* splitQueries(
  {positions, offsets}: ReturnType<typeof packLocations>,
  multipartLocationLimit: number
): Generator<QueryBatch> {
  const singles: number[] = [];
  let multipartRows: number[] = [];
  let multipartLocations = 0;

  function pack(rows: number[], count: number, multipart = false): QueryBatch {
    const packed = new Float32Array(count * 2);
    const owners = multipart ? new Uint32Array(count) : undefined;
    let start = 0;
    for (const [index, row] of rows.entries()) {
      const length = offsets[row + 1] - offsets[row];
      packed.set(positions.subarray(offsets[row] * 2, offsets[row + 1] * 2), start * 2);
      owners?.fill(index, start, start + length);
      start += length;
    }
    return {rows, positions: packed, owners};
  }

  for (let row = 0; row + 1 < offsets.length; row++) {
    const length = offsets[row + 1] - offsets[row];
    if (length === 1) singles.push(row);
    if (length < 2) continue;
    if (multipartLocations + length > multipartLocationLimit) {
      yield pack(multipartRows, multipartLocations, true);
      multipartRows = [];
      multipartLocations = 0;
    }
    multipartRows.push(row);
    multipartLocations += length;
  }
  if (singles.length) yield pack(singles, singles.length);
  if (multipartRows.length) yield pack(multipartRows, multipartLocations, true);
}

export async function runDistanceCount(input: ToolRun) {
  const {layer, rows, values, signal, progress} = input;
  signal.throwIfAborted();
  const device = requireSpatialDevice(input.device, 'Point count');
  requireOutputFields(layer, ['count']);
  const meters = Number(values['meters']);
  const radius = getRadiusLimit(meters);
  const {target, queryCount, targetCount, multipart, largestOrigin, possiblePairs, issue} =
    getDistanceCountPlan(input);
  if (issue) throw new RangeError(issue);
  checkSpatialOutputBudget(input.outputLimits, layer, rows.length, 1, () =>
    rows.map(row => layer.features[row])
  );
  const origins = rows.map(row => layer.features[row]);
  const contributors = multipart
    ? 'GPUNeighborSearch, GPUOffsetExpansion, GPUGroupStatistics'
    : 'GPUNeighborSearch';

  function publish(counts: readonly number[]) {
    progress?.(1, 'Counting nearby positions');
    return preserveVectorSummary(
      layer,
      {
        name: `Point count within ${meters} m`,
        source: `${layer.name} × ${target.name} · inclusive great-circle radius · WebGPU (${contributors})`,
        features: origins.map((origin, index) => ({
          ...origin,
          properties: {...origin.properties, count: counts[index]}
        })),
        style: {field: 'count', palette: 'Ocean'}
      },
      ['count']
    );
  }

  if (!possiblePairs) return publish(origins.map(() => 0));
  if (GRID_SIZE[0] * GRID_SIZE[1] > getGPUGridIndexMaximumCellCount(device))
    throw new RangeError('Point count exceeds the WebGPU grid cell limit. Choose CPU.');
  const maximum = multipart
    ? Math.min(possiblePairs, getSpatialPairLimit(device.limits, 160 * (queryCount + targetCount)))
    : 1;
  const multipartLocationLimit = Math.floor(maximum / targetCount);
  if (multipart && largestOrigin > multipartLocationLimit)
    throw new RangeError(
      'One multipart origin exceeds this device’s WebGPU pair limit. Choose CPU.'
    );

  progress?.(0, 'Packing point locations');
  const queries = packLocations(origins, queryCount);
  const targets = target === layer ? queries : packLocations(target.features, targetCount);
  // All target ordinals are integers below 100,000 and therefore exact float32 group values.
  const targetOrdinals = multipart
    ? Float32Array.from({length: targetCount}, (_, row) => row)
    : undefined;
  const parameters = getGPUNeighborSearchParameterValues({
    mode: 'radius',
    searchRadius: radius,
    bounds: WORLD_BOUNDS,
    spatialContext: CENTER_DISTANCE_CONTEXT
  });

  async function search(
    batch: QueryBatch,
    targetBuffer: Buffer,
    capacity: number
  ): Promise<{required: number; counts?: Uint32Array}> {
    const batchCount = batch.positions.length / 2;
    const multipartBatch = batch.owners !== undefined;
    signal.throwIfAborted();
    const spatial = createSpatialGraph(device, signal, 'atlas-distance-count');
    const {graph, upload, output, scratch} = spatial;
    try {
      const packedTargets = bind(graph, targetBuffer, 'float32x2');
      const packedQueries = upload('queries', 'float32x2', batch.positions);
      const counts = output('counts', 'uint32', batch.rows.length);
      const offsets = scratch('offsets', batchCount + 1);
      const neighbors = scratch('neighbors', capacity);
      const overflow = output('overflow', 'uint32');
      const candidateOverflow = output('candidate-overflow', 'uint32');
      const invalid = output('invalid', 'uint32');
      const required = output('required', 'uint32');
      graph.add(
        new GPUNeighborSearch({
          mode: 'radius',
          spatialContext: CENTER_DISTANCE_CONTEXT,
          gridSize: GRID_SIZE,
          positions: packedTargets,
          // Explicit query positions retain coincident positions and the origin itself.
          queryPositions: packedQueries,
          parameters: upload('settings', 'float32', parameters),
          output: {
            offsets,
            neighbors,
            weights: createTransientView(graph, 'weights', 'float32', capacity),
            neighborCounts: multipartBatch ? undefined : counts.view,
            status: {
              overflow: overflow.view,
              candidateOverflow: candidateOverflow.view,
              invalidCount: invalid.view,
              requiredCount: required.view
            }
          }
        })
      );

      let expansionLoss: number | undefined;
      let groupLoss: number | undefined;
      if (batch.owners && targetOrdinals) {
        const owners = scratch('origin-rows', capacity);
        const expanded = output('expansion-overflow', 'uint32');
        expansionLoss = expanded.offset;
        graph.add(
          new GPUOffsetExpansion({
            offsets,
            ownerMap: upload('query-origins', 'uint32', batch.owners),
            output: {owners, status: {count: scratch('expanded-count'), overflow: expanded.view}}
          })
        );
        const gathered = createTransientView(graph, 'matched-ordinals', 'float32', capacity);
        graph.add(
          new GPUGather({
            source: upload('target-ordinals', 'float32', targetOrdinals),
            indices: neighbors,
            output: gathered
          })
        );
        const grouped = output('group-overflow', 'uint32');
        groupLoss = grouped.offset;
        graph.add(
          new GPUGroupStatistics({
            keys: owners,
            keyCount: batch.rows.length,
            columns: [
              {values: gathered, statistics: ['uniqueCount'], output: {uniqueCount: counts.view}}
            ],
            output: {
              keys: scratch('origin-groups', batch.rows.length),
              rowCount: scratch('group-rows', batch.rows.length),
              status: {count: scratch('group-count'), overflow: grouped.view}
            }
          })
        );
      }

      const {integers} = await spatial.submit();
      checkStatusWord(integers[invalid.offset], 'GPUNeighborSearch invalid locations');
      checkStatusWord(integers[candidateOverflow.offset], 'GPUNeighborSearch candidate capacity');
      const needed = integers[required.offset];
      if (integers[overflow.offset] !== Number(needed > capacity))
        throw new Error('GPUNeighborSearch returned inconsistent storage status.');
      if (multipartBatch && needed > capacity) return {required: needed};
      if (expansionLoss !== undefined && groupLoss !== undefined) {
        checkStatusWord(integers[expansionLoss], 'GPUOffsetExpansion');
        checkStatusWord(integers[groupLoss], 'GPUGroupStatistics');
      }
      // The count port is complete even when the unused CSR fills its single slot.
      return {
        required: needed,
        counts: integers.subarray(counts.offset, counts.offset + batch.rows.length)
      };
    } finally {
      spatial.destroy();
    }
  }

  const counts = new Array<number>(origins.length).fill(0);
  const owned: Buffer[] = [];
  try {
    const targetBuffer = allocate(device, owned, 'distance-targets', targets.positions);
    let completed = 0;
    for (const batch of splitQueries(queries, multipartLocationLimit)) {
      signal.throwIfAborted();
      const fraction = 0.35 + (0.6 * completed) / origins.length;
      const batchMaximum = batch.owners ? (batch.positions.length / 2) * targetCount : 1;
      progress?.(fraction, 'Searching the radius on WebGPU');
      let result = await search(
        batch,
        targetBuffer,
        Math.min(batchMaximum, batch.positions.length * 4)
      );
      if (!result.counts && result.required <= batchMaximum) {
        progress?.(fraction, 'Reserving slots for all nearby locations');
        result = await search(batch, targetBuffer, result.required);
      }
      if (!result.counts) throw new Error('Point count returned incomplete WebGPU results.');
      for (const [index, row] of batch.rows.entries()) counts[row] = result.counts[index];
      completed += batch.rows.length;
    }
    signal.throwIfAborted();
    return publish(counts);
  } finally {
    destroyResources('Distance-count targets', owned);
  }
}
