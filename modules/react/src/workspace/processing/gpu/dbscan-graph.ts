// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  GPUDBSCAN,
  GPUGroupConvexHull,
  GPUGroupGeometry,
  GPU_DBSCAN_NOISE,
  getGPUDBSCANParameterValues,
  getGPUGeographicDistributionParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {prepareClusters} from '../points-clusters';
import type {Observation} from '../points-grid';
import type {ToolRun} from '../types';
import {MAXIMUM_CLUSTER_LOCATIONS, supportsClusterRadius} from './dbscan';
import {
  assembleClusterRows,
  CLUSTER_LABEL_FIELDS,
  measureClusterRings,
  publishClusterRows,
  SPHERICAL_CONTEXT
} from './gp-1-footprints';
import {requirePointDevice, runPointGraph, validatePointGraphCapacity} from './gp-1-graph';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

// GPUGroupConvexHull's position and label rows, group capacity, and hull vertex capacity.
const MAXIMUM_HULL_COUNT = 2 ** 24 - 1;

export function validateClusterCapacity(device: Device, count: number) {
  if (count > MAXIMUM_HULL_COUNT)
    throw new Error(
      'GPUGroupConvexHull exceeds the 16,777,215 row and vertex limit. Filter the selection.'
    );
  if (count > MAXIMUM_CLUSTER_LOCATIONS)
    throw new Error(
      'GPUDBSCAN exceeds the 16 million potential pair limit (4,000 locations). Choose CPU or filter the selection.'
    );
  const side = Math.ceil(Math.sqrt(count));
  // A group can share its border points with other core neighborhoods. Only the number
  // of input rows is a safe upper bound on both group count and total hull vertices.
  validatePointGraphCapacity(
    device,
    'GPUDBSCAN, GPUGroupGeometry and GPUGroupConvexHull',
    side ** 2,
    Math.max(64 * count, (side ** 2 + 1) * 4),
    768 * count + 32 * side ** 2
  );
  return [side, side] as const;
}

export function packClusterPositions(observations: Observation[]) {
  const [originLongitude, originLatitude] = observations[0].point;
  const geographic = new Float32Array(2 * observations.length);
  const planar = new Float32Array(geographic.length);
  let west = Infinity;
  let east = -Infinity;
  let south = Infinity;
  let north = -Infinity;
  for (const [
    index,
    {
      point: [longitude, latitude]
    }
  ] of observations.entries()) {
    const longitudeOffset = longitude - originLongitude;
    // A longitude rotation is a spherical isometry. The hull uses the original planar branch.
    const rotatedLongitude =
      longitudeOffset > 180
        ? longitudeOffset - 360
        : longitudeOffset < -180
          ? longitudeOffset + 360
          : longitudeOffset;
    const packedLongitude = Math.fround(rotatedLongitude);
    const packedLatitude = Math.fround(latitude);
    geographic[2 * index] = packedLongitude;
    geographic[2 * index + 1] = packedLatitude;
    planar[2 * index] = longitudeOffset;
    planar[2 * index + 1] = latitude - originLatitude;
    west = Math.min(west, packedLongitude);
    east = Math.max(east, packedLongitude);
    south = Math.min(south, packedLatitude);
    north = Math.max(north, packedLatitude);
  }
  return {geographic, planar, bounds: [west, south, east, north] as const};
}

export async function runDBSCAN(run: ToolRun, footprints: boolean) {
  const device = requirePointDevice(run, 'GPUDBSCAN');
  const {signal, progress} = run;
  const input = prepareClusters(run);
  const {observations, radius, minimum} = input;
  if (!supportsClusterRadius(radius))
    throw new Error('Choose a radius from 17 m to 20,015 km or use CPU.');
  if (!footprints) {
    const conflict = CLUSTER_LABEL_FIELDS.find(key => run.layer.keys.includes(key));
    if (conflict)
      throw new Error('The field “' + conflict + '” already exists. Choose the source layer.');
  }
  const count = observations.length;
  const gridSize = validateClusterCapacity(device, count);
  progress?.(0.15, 'Packing cluster locations');
  const {geographic, planar, bounds} = packClusterPositions(observations);
  const parameters = getGPUDBSCANParameterValues({
    spatialContext: SPHERICAL_CONTEXT,
    bounds,
    epsilon: radius * 1000,
    minimumSamples: minimum
  });
  progress?.(0.35, 'Clustering and tracing hulls on WebGPU');
  const result = await runPointGraph(
    device,
    signal,
    'atlas-dbscan',
    ({graph, storage}) => {
      const labels = storage('labels', 'uint32', count);
      const coreFlags = footprints ? undefined : storage('core-flags', 'uint32', count);
      const clusterCount = storage('cluster-count', 'uint32', 1);
      const clusterSizes = storage('cluster-sizes', 'uint32', count);
      const clusterBounds = storage('cluster-bounds', 'float32x4', 4 * count);
      const clusterOverflow = storage('cluster-overflow', 'uint32', 1);
      const candidateOverflow = storage('candidate-overflow', 'uint32', 1);
      graph.add(
        new GPUDBSCAN({
          spatialContext: SPHERICAL_CONTEXT,
          positions: storage('cluster-positions', 'float32x2', geographic).view,
          parameters: storage('parameters', 'float32', parameters).view,
          gridSize,
          output: {
            labels: labels.view,
            coreFlags: coreFlags?.view,
            clusterCount: clusterCount.view,
            clusters: {
              ids: storage('cluster-ids', 'uint32', count).view,
              status: {
                count: storage('published-count', 'uint32', 1).view,
                overflow: clusterOverflow.view,
                candidateOverflow: candidateOverflow.view
              }
            }
          }
        })
      );

      const hullPositions = storage('hull-positions', 'float32x2', planar).view;
      graph.add(
        new GPUGroupGeometry({
          positions: hullPositions,
          labels: labels.view,
          noiseLabel: GPU_DBSCAN_NOISE,
          groupCount: count,
          parameters: storage(
            'group-parameters',
            'float32',
            getGPUGeographicDistributionParameterValues()
          ).view,
          output: {counts: clusterSizes.view, bounds: clusterBounds.view}
        })
      );

      const offsets = storage('hull-offsets', 'uint32', count + 1);
      const counts = storage('hull-counts', 'uint32', count);
      const indices = storage('hull-indices', 'uint32', count);
      const hullOverflow = storage('hull-overflow', 'uint32', 1);
      graph.add(
        new GPUGroupConvexHull({
          positions: hullPositions,
          labels: labels.view,
          noiseLabel: GPU_DBSCAN_NOISE,
          groupCount: count,
          maximumVerticesPerGroup: Math.max(3, count),
          vertexCapacity: count,
          output: {
            offsets: offsets.view,
            counts: counts.view,
            vertexIndices: indices.view,
            status: {overflow: hullOverflow.view}
          }
        })
      );
      return {
        labels,
        coreFlags,
        clusterCount,
        clusterSizes,
        clusterBounds,
        clusterOverflow,
        candidateOverflow,
        offsets,
        counts,
        indices,
        hullOverflow
      };
    },
    async outputs => {
      progress?.(0.6, 'Reading WebGPU clusters and hulls');
      const [clusterOverflow, candidateOverflow, hullOverflow, clusterCount] = await Promise.all([
        readUint32Buffer(outputs.clusterOverflow.buffer, signal, 1),
        readUint32Buffer(outputs.candidateOverflow.buffer, signal, 1),
        readUint32Buffer(outputs.hullOverflow.buffer, signal, 1),
        readUint32Buffer(outputs.clusterCount.buffer, signal, 1)
      ]);
      checkStatusWord(clusterOverflow, 'GPUDBSCAN cluster capacity');
      checkStatusWord(candidateOverflow, 'GPUDBSCAN candidate capacity');
      checkStatusWord(hullOverflow, 'GPUGroupConvexHull vertex capacity');
      const groups = clusterCount[0];
      if (groups > count)
        throw new Error('GPUDBSCAN cluster count exceeds the allocated capacity.');
      const [labels, core, sizes, bounds, offsets, counts] = await Promise.all([
        readUint32Buffer(outputs.labels.buffer, signal, count),
        outputs.coreFlags && readUint32Buffer(outputs.coreFlags.buffer, signal, count),
        readUint32Buffer(outputs.clusterSizes.buffer, signal, groups),
        readFloat32Buffer(outputs.clusterBounds.buffer, signal, 4 * groups),
        readUint32Buffer(outputs.offsets.buffer, signal, groups + 1),
        readUint32Buffer(outputs.counts.buffer, signal, groups)
      ]);
      const vertexCount = offsets[groups];
      if (vertexCount > count)
        throw new Error('GPUGroupConvexHull vertex count exceeds the allocated capacity.');
      const indices = await readUint32Buffer(outputs.indices.buffer, signal, vertexCount);
      return {labels, core, sizes, bounds, offsets, counts, indices};
    }
  );
  signal.throwIfAborted();
  const {clusters, noiseCount} = assembleClusterRows(observations, result);
  const rings = clusters.flatMap(cluster => (cluster.ring ? [cluster.ring] : []));
  if (footprints && !rings.length)
    throw new Error(
      'No regional cluster has three non-collinear locations. Try a larger radius or inspect DBSCAN labels.'
    );
  const measures = await measureClusterRings(run, device, rings);
  signal.throwIfAborted();
  return publishClusterRows(run, footprints, input, result, clusters, noiseCount, measures);
}
