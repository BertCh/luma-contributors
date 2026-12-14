// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {
  GPUPairGather,
  GPUPointInPolygonJoin,
  GPUSpatialPredicateJoin
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  addSpatialGroups,
  checkSpatialBuffer,
  createSpatialGraph,
  getPolygonWorkIssue,
  getSpatialPairLimit
} from './gv-5-graph';
import {checkStatusWord, type packPolygonRings} from './pack';

type Input = {
  device: Device;
  signal: AbortSignal;
  data: ReturnType<typeof packPolygonRings>;
  positions: Float32Array;
  values?: Float32Array;
  probabilities?: Float32Array;
  byPoint: boolean;
  progress?: (fraction: number, message: string) => void;
};

/** Keep membership, pair expansion and summaries on one GPU submission. */
async function runMembership(
  {device, signal, data, positions, values, probabilities, byPoint}: Input,
  candidateCapacity: number
) {
  signal.throwIfAborted();
  const spatial = createSpatialGraph(device, signal, 'atlas-polygon-membership');
  const {graph, upload, output, scratch} = spatial;
  try {
    const pointCount = positions.length / 2;
    const size = byPoint ? pointCount : data.count;
    const points = {kind: 'points' as const, positions: upload('points', 'float32x2', positions)};
    const polygons = {
      kind: 'polygons' as const,
      positions: upload('vertices', 'float32x2', data.vertices),
      ringOffsets: upload('rings', 'uint32', data.ringOffsets),
      polygonOffsets: upload('polygons', 'uint32', data.polygonOffsets),
      featureOffsets: upload('features', 'uint32', data.featureOffsets)
    };
    const candidates = output('candidate-count', 'uint32');
    const uncertain = output('uncertain', 'uint32');
    const overflow = output('join-loss', 'uint32');
    const status = {
      overflow: overflow.view,
      candidateCount: candidates.view,
      uncertainCount: uncertain.view
    };
    const counts = values ? undefined : output('counts', 'uint32', size);
    let gatherLoss: number | undefined;
    let candidateLoss: number | undefined;
    let readGroups: ReturnType<typeof addSpatialGroups> | undefined;
    if (counts) {
      graph.add(
        new GPUPointInPolygonJoin({
          points,
          polygons,
          candidateCapacity,
          boundaryRule: 'closed',
          output: {
            pointFeatureRows: scratch('assignments', pointCount),
            ...(byPoint ? {pointMatchCounts: counts.view} : {polygonMembershipCounts: counts.view}),
            status
          }
        })
      );
    } else {
      const pairs = {
        leftRows: scratch('matched-points', candidateCapacity),
        rightRows: scratch('matched-areas', candidateCapacity),
        status: {
          count: scratch('matched-count'),
          overflow: scratch('matched-overflow'),
          candidateOverflow: scratch('candidate-overflow')
        }
      };
      graph.add(
        new GPUSpatialPredicateJoin({
          left: {
            ...points,
            // One expanded observation per feature. Explicit offsets use the exact predicate
            // kernel even on sloped edges, while retaining the observation row on each pair.
            featureOffsets: upload(
              'point-features',
              'uint32',
              Uint32Array.from({length: pointCount + 1}, (_, index) => index)
            )
          },
          right: polygons,
          predicate: 'intersects',
          candidateCapacity,
          output: {pairs, status}
        })
      );
      // Dense grouping ignores the unused-row sentinel published by GPUPairGather.
      const areaRows = scratch('gather-area-rows', candidateCapacity);
      const pointRows = scratch('gather-point-rows', candidateCapacity);
      const gathered = createTransientView(graph, 'point-values', 'float32', candidateCapacity);
      const pairOverflow = output('gather-loss', 'uint32');
      const candidateOverflow = output('gather-candidate-loss', 'uint32');
      gatherLoss = pairOverflow.offset;
      candidateLoss = candidateOverflow.offset;
      graph.add(
        new GPUPairGather({
          pairs,
          leftColumns: [{source: upload('values', 'float32', values!), output: gathered}],
          output: {
            leftRows: pointRows,
            rightRows: areaRows,
            status: {
              count: scratch('gather-count'),
              overflow: pairOverflow.view,
              candidateOverflow: candidateOverflow.view
            }
          }
        })
      );
      readGroups = addSpatialGroups(
        spatial,
        byPoint ? pointRows : areaRows,
        gathered,
        size,
        probabilities
      );
    }
    const readback = await spatial.submit();
    const {integers} = readback;
    if (integers[candidates.offset] > candidateCapacity)
      return {required: integers[candidates.offset]} as const;
    checkStatusWord(integers[overflow.offset], 'Polygon join pair capacity');
    checkStatusWord(integers[uncertain.offset], 'Polygon join uncertain membership');
    if (gatherLoss !== undefined && candidateLoss !== undefined) {
      checkStatusWord(integers[gatherLoss], 'GPUPairGather pair capacity');
      checkStatusWord(integers[candidateLoss], 'GPUPairGather candidate capacity');
    }
    return {
      summaries: readGroups
        ? readGroups(readback)
        : Array.from({length: size}, (_, row) => ({count: integers[counts!.offset + row]}))
    } as const;
  } finally {
    spatial.destroy();
  }
}

export async function getPolygonMembership(input: Input) {
  const {data, device, positions, values, progress, signal} = input;
  signal.throwIfAborted();
  const pointCount = positions.length / 2;
  const issue = getPolygonWorkIssue(pointCount, data.count);
  if (issue) throw new RangeError(issue);
  const buffers = [
    positions,
    data.vertices,
    data.ringOffsets,
    data.polygonOffsets,
    data.featureOffsets
  ];
  let bytes = 160 * (pointCount + data.count);
  if (values) {
    buffers.push(values);
    const offsetBytes = (pointCount + 1) * Uint32Array.BYTES_PER_ELEMENT;
    checkSpatialBuffer(device.limits, offsetBytes, 'Polygon join point feature offsets');
    bytes += offsetBytes;
  }
  for (const buffer of buffers) {
    checkSpatialBuffer(device.limits, buffer.byteLength, 'Polygon join upload');
    bytes += buffer.byteLength;
  }
  const maximum = getSpatialPairLimit(device.limits, bytes);
  const capacity = Math.min(maximum, pointCount * Math.min(data.count, 8));
  let result = await runMembership(input, capacity);
  if (result.required !== undefined) {
    if (result.required > maximum)
      throw new RangeError(
        `Polygon join exceeds its ${maximum.toLocaleString()} candidate pair limit. Filter the input or choose CPU.`
      );
    progress?.(0.65, 'Reserving slots for all polygon candidates');
    result = await runMembership(input, result.required);
  }
  if (!result.summaries) throw new Error('Polygon join returned incomplete WebGPU output.');
  return result.summaries;
}
