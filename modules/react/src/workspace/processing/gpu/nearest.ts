// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUNearestFeatureJoinMaximumLeafCapacity,
  getGPUNearestFeatureJoinMaximumNodeTableWordCount,
  GPUNearestFeatureJoin
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {ToolImplementation, ToolRun} from '../types';
import {createSpatialGraph, requireSpatialDevice} from './gv-5-graph';
import {
  assembleNearest,
  CENTER_DISTANCE_CONTEXT,
  packFeatureCenters,
  prepareProximity,
  proximityResult,
  supportsProximity
} from './gv-5-proximity';
import {checkStatusWord} from './pack';

const CONTRIBUTORS = ['GPUNearestFeatureJoin'] as const;

async function runNearest(input: ToolRun) {
  const {layer, rows, signal, progress} = input;
  signal.throwIfAborted();
  const device = requireSpatialDevice(input.device, 'Nearest feature');
  const selection = prepareProximity(input, 'nearest');
  const {target, sameLayer, targetCount} = selection;
  progress?.(0, 'Packing feature centers');

  const leafCapacity = 2 ** Math.ceil(Math.log2(targetCount));
  const nodeWords =
    5 * (2 * leafCapacity - 1) + 2 * rows.length + (sameLayer ? 2 * targetCount : 0);
  if (
    leafCapacity > getGPUNearestFeatureJoinMaximumLeafCapacity(device) ||
    nodeWords > getGPUNearestFeatureJoinMaximumNodeTableWordCount(device)
  )
    throw new RangeError('Nearest feature exceeds the WebGPU BVH node table limit. Choose CPU.');

  // The contributor breaks ties by packed target row. Sort only the target side to keep
  // the CPU's lowest original row rule regardless of selection order.
  const targetRows = sameLayer ? [...rows].sort((left, right) => left - right) : undefined;
  const queryCenters = packFeatureCenters(layer.features, rows);
  const targetCenters = packFeatureCenters(target.features, targetRows);
  signal.throwIfAborted();
  const spatial = createSpatialGraph(device, signal, 'atlas-nearest-feature');
  const {graph, output, upload} = spatial;
  try {
    const ids = output('neighbor-ids', 'uint32', rows.length);
    const distances = output('neighbor-meters', 'float32', rows.length);
    const counts = output('neighbor-counts', 'uint32', rows.length);
    const loss = output('nearest-loss', 'uint32');
    graph.add(
      new GPUNearestFeatureJoin({
        spatialContext: CENTER_DISTANCE_CONTEXT,
        queries: {kind: 'points', positions: upload('queries', 'float32x2', queryCenters)},
        features: {
          kind: 'points',
          positions: upload('targets', 'float32x2', targetCenters),
          sourceIds: targetRows && upload('target-ids', 'uint32', Uint32Array.from(targetRows))
        },
        exclusive: sameLayer,
        queryIds: sameLayer ? upload('query-ids', 'uint32', Uint32Array.from(rows)) : undefined,
        leafCapacity,
        neighborCount: 1,
        ties: 'lowest-row',
        output: {
          neighborIds: ids.view,
          neighborCounts: counts.view,
          neighborDistances: distances.view,
          status: {overflow: loss.view}
        }
      })
    );
    progress?.(0.35, 'Finding nearest features on WebGPU');
    const {integers, floats} = await spatial.submit();
    checkStatusWord(integers[loss.offset], 'GPUNearestFeatureJoin BVH capacity');
    const summaries = rows.map((_, index) => {
      if (integers[counts.offset + index] !== 1)
        throw new Error('No matching target found in the WebGPU readback. Choose CPU.');
      return assembleNearest(
        target,
        integers[ids.offset + index],
        floats[distances.offset + index]
      );
    });
    progress?.(1, 'Nearest feature');
    return proximityResult(input, 'nearest', selection, summaries, CONTRIBUTORS);
  } finally {
    spatial.destroy();
  }
}

const nearest: ToolImplementation = {
  supports: input => supportsProximity(input, 'nearest'),
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU rounds feature centers and distances to float32, so nearly tied targets may switch order and nearby distances may differ from CPU results.',
  run: runNearest
};

export default nearest;
