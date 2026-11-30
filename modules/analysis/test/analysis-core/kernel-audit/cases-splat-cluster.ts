// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatClustering,
  GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS,
  GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS,
  GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  type GPUSplatClusteringSettings
} from '@luma-contributors/analysis/splat-analysis';
import {makeClusteringProps} from '../../gpu-splat/gpu-splat-clustering-test-utils';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const ROWS = GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS;
const CAPACITY = GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY;
const ROUNDS = GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS;

function buildClustering(
  context: KernelAuditContext,
  rows: number,
  capacity: number,
  maximumIterations: number,
  suppliedOverlaps = false,
  settings: GPUSplatClusteringSettings = {}
) {
  const {graph, view} = context;
  const props = makeClusteringProps(view, rows, capacity);
  const contributor = context.construct(GPUSplatClustering, {
    ...props,
    ...settings,
    neighbors: {...props.neighbors, status: view('uint32', rows)},
    maximumIterations,
    distanceMode: suppliedOverlaps ? 'absolute' : 'scale-aware',
    useOverlap: true,
    useColor: true,
    useSemanticIds: true,
    useNormals: true,
    overlaps: suppliedOverlaps ? view('float32', rows * capacity) : undefined,
    parameters:
      settings.minimumClusterSize === undefined
        ? view('float32', GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH)
        : undefined
  });
  const nodes = contributor.getCommandNodes(graph);
  if (nodes.length > contributor.estimatedCommandNodeCount) {
    throw new Error(
      `Clustering declared ${nodes.length} nodes, budget ${contributor.estimatedCommandNodeCount}`
    );
  }
  for (const node of nodes) graph.add(node);
}

/** Maximum accepted clustering routes and one-above-cap construction cases. */
export const SPLAT_CLUSTER_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatClustering',
    name: 'maximum scene, list stride and rounds with inline overlap',
    build: context => buildClustering(context, ROWS, CAPACITY, ROUNDS)
  },
  {
    exportName: 'GPUSplatClustering',
    name: 'maximum shape with supplied overlaps',
    build: context =>
      buildClustering(context, ROWS, CAPACITY, ROUNDS, true, {minimumClusterSize: ROWS})
  },
  {
    exportName: 'GPUSplatClustering',
    name: 'scene row count one above the edge binding cap',
    build: context => buildClustering(context, ROWS + 1, CAPACITY, ROUNDS)
  },
  {
    exportName: 'GPUSplatClustering',
    name: 'neighbor capacity one above the walk cap',
    build: context => buildClustering(context, 2, CAPACITY + 1, ROUNDS)
  },
  {
    exportName: 'GPUSplatClustering',
    name: 'iteration count one above the unroll cap',
    build: context => buildClustering(context, 2, CAPACITY, ROUNDS + 1)
  },
  {
    exportName: 'GPUSplatClustering',
    name: 'minimum cluster size one above the scene cap',
    build: context =>
      buildClustering(context, 2, CAPACITY, ROUNDS, false, {minimumClusterSize: ROWS + 1})
  }
];
