// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK,
  GPUSpatialPredicateJoin
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {ToolImplementation} from '../types';
import {getTarget, preserveVectorSummary} from '../vector-common';
import {
  packTopologyGeometry,
  planSelection,
  planValidity,
  POLYGON_VALIDITY_LIMITS,
  readGeometryIssues,
  readTopologyStatus,
  requireTopologyDevice,
  runTopologyGraph,
  SPATIAL_SELECTION_PAIR_LIMIT,
  splitGeometryRows,
  supportsTopology,
  type TopologyAdmissionInput,
  topologyResult,
  uploadTopologyGeometry
} from './gv-3-geometry';
import {checkStatusWord, readUint32Buffer} from './pack';

const CONTRIBUTORS = ['GPUGeometryValidity', 'GPUSpatialPredicateJoin'] as const;

export function recordIntersectingRows(
  hits: Uint8Array,
  outputRows: readonly number[],
  unmatched: Uint32Array
) {
  let missing = 0;
  for (const [row, outputRow] of outputRows.entries()) {
    if (unmatched[missing] === row) missing++;
    else hits[outputRow] = 1;
  }
  if (missing !== unmatched.length)
    throw new Error('GPUSpatialPredicateJoin returned invalid unmatched rows.');
}

function planIntersectingSelection(input: TopologyAdmissionInput) {
  const {device, layers} = input;
  const target = getTarget(input, input.values);
  const sourceData = splitGeometryRows(input);
  const targetData = splitGeometryRows({layer: target, layers, kind: target.kind, rows: []}, 'all');
  const sourceBatches = sourceData.batches;
  const pairs = sourceBatches.flatMap((left, leftIndex) =>
    targetData.batches.map((right, rightIndex) => ({
      leftIndex,
      rightIndex,
      capacity: planSelection(device, left, right)
    }))
  );
  const batches = [...sourceBatches, ...targetData.batches];
  const capacities = batches.map(batch => planValidity(device, batch));
  return {
    target,
    batches,
    sourceBatches,
    pairs,
    capacities,
    sharedOrigin: targetData.origin ?? sourceData.origin
  };
}

export default {
  contributors: CONTRIBUTORS,
  difference:
    'A feature very close to a boundary can change membership when coordinates round to float32. ' +
    POLYGON_VALIDITY_LIMITS,
  supports(input: TopologyAdmissionInput) {
    return supportsTopology(input, () => planIntersectingSelection(input));
  },
  async run(input) {
    const device = requireTopologyDevice(input);
    const {layer, rows, signal, progress} = input;
    progress?.(0, 'Packing source and target geometry');
    const {target, batches, sourceBatches, pairs, capacities, sharedOrigin} =
      planIntersectingSelection(input);
    const hits = new Uint8Array(rows.length);
    const sourceCount = sourceBatches.length;
    const originals = new Map<string, readonly number[]>();
    const packed = batches.map(batch => packTopologyGeometry(batch, sharedOrigin, originals));
    for (const [index, batch] of batches.entries()) {
      signal.throwIfAborted();
      progress?.((0.3 * index) / batches.length, 'Checking join geometry on WebGPU');
      const issueCodes = await readGeometryIssues(device, signal, packed[index], capacities[index]);
      const invalid = issueCodes.findIndex(
        code => (code & GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK) !== 0
      );
      if (invalid >= 0)
        throw new Error(
          `Invalid or uncertain geometry in ${batch.input.layer.name} at row ${batch.input.rows[invalid] + 1}. Run Check validity and repair the layer first, or choose CPU.`
        );
    }

    let candidateTotal = 0;
    for (const [index, {leftIndex, rightIndex, capacity}] of pairs.entries()) {
      signal.throwIfAborted();
      progress?.(0.3 + (0.65 * index) / pairs.length, 'Testing intersections on WebGPU');
      const {outputRows} = sourceBatches[leftIndex];
      const {unmatched, candidates} = await runTopologyGraph(
        device,
        signal,
        'atlas-select-intersecting',
        storage => {
          const {graph, output} = storage;
          const ids = output('unmatched', 'uint32', outputRows.length);
          const count = output('count', 'uint32');
          const overflow = output('overflow', 'uint32');
          const candidateOverflow = output('candidate-overflow', 'uint32');
          const uncertainCount = output('uncertain-count', 'uint32');
          const candidateCount = output('candidate-count', 'uint32');
          graph.add(
            new GPUSpatialPredicateJoin({
              left: uploadTopologyGeometry(storage, 'left', packed[leftIndex]),
              right: uploadTopologyGeometry(storage, 'right', packed[sourceCount + rightIndex]),
              predicate: 'intersects',
              how: 'anti',
              ...capacity,
              output: {
                unmatched: {
                  ids: ids.view,
                  status: {
                    count: count.view,
                    overflow: overflow.view,
                    candidateOverflow: candidateOverflow.view
                  }
                },
                status: {uncertainCount: uncertainCount.view, candidateCount: candidateCount.view}
              }
            })
          );
          return {
            ids,
            statusBuffers: [
              count.buffer,
              overflow.buffer,
              candidateOverflow.buffer,
              uncertainCount.buffer,
              candidateCount.buffer
            ]
          };
        },
        async ({ids, statusBuffers}) => {
          const status = await readTopologyStatus(device, signal, statusBuffers);
          const count = status.getUint32(0, true);
          checkStatusWord(
            status.getUint32(4, true),
            'GPUSpatialPredicateJoin unmatched row capacity'
          );
          checkStatusWord(
            status.getUint32(8, true),
            `GPUSpatialPredicateJoin candidate pair capacity (${capacity.candidateCapacity.toLocaleString()} pairs, filter or choose CPU)`
          );
          checkStatusWord(
            status.getUint32(12, true),
            'GPUSpatialPredicateJoin uncertain predicates (choose CPU)'
          );
          if (count > outputRows.length)
            throw new Error('GPUSpatialPredicateJoin returned too many unmatched rows.');
          return {
            unmatched: await readUint32Buffer(ids.buffer, signal, count),
            candidates: status.getUint32(16, true)
          };
        }
      );
      candidateTotal += candidates;
      if (candidateTotal > SPATIAL_SELECTION_PAIR_LIMIT)
        throw new RangeError(
          'Select by location exceeds the 500,000 candidate pair limit. Filter or choose a smaller target.'
        );
      recordIntersectingRows(hits, outputRows, unmatched);
    }
    const features = rows.filter((_, index) => hits[index]).map(row => layer.features[row]);
    progress?.(1, 'Selected intersecting features');
    return preserveVectorSummary(
      layer,
      topologyResult(
        input,
        'Select by location',
        CONTRIBUTORS,
        features,
        layer.style.field,
        'Select by location × ' + target.name
      )
    );
  }
} satisfies ToolImplementation;
