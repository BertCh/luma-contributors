// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUBVH} from '@luma.gl/graph/gpu-spatial-index';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getSplatCollisionWalkBody,
  SPLAT_COLLISION_INDEX_BOUNDS_BODY,
  SPLAT_COLLISION_INDEX_BOUNDS_WGSL,
  SPLAT_COLLISION_INDEX_RESULT_WORDS,
  SPLAT_COLLISION_INDEX_SEED_BODY,
  SPLAT_COLLISION_INDEX_WALK_WGSL
} from './splat-collision-index-kernels';
import {getSplatCollisionIndexLayout} from './splat-collision-query-parameters';

type CollisionColumns = {
  scores: GraphDataView<'uint32'>;
  hits: GraphDataView<'uint32'>;
  unresolved: GraphDataView<'uint32'>;
  sourceRows?: GraphDataView<'uint32'>;
};

/** Refits scene centre and radius envelopes and evaluates the bounded pose/subtree tasks. @internal */
export function createIndexedCollisionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  queryCount: number,
  sceneCount: number,
  preparedQueries: GraphDataView<'uint32'>,
  preparedScene: GraphDataView<'uint32'>,
  parameters: GraphDataView<'float32'>,
  columns: CollisionColumns
): GPUCommandNode<Parameters>[] {
  const {leafCapacity, subtreeCount} = getSplatCollisionIndexLayout(sceneCount);
  const centreBounds = createCollisionBoundsTree(
    graph,
    `${id}-centre-bvh`,
    'float32x3',
    sceneCount,
    leafCapacity
  );
  const radiusBounds = createCollisionBoundsTree(
    graph,
    `${id}-radius-bvh`,
    'float32x2',
    sceneCount,
    leafCapacity
  );
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-index-bounds`,
      operation: id,
      invocationCount: sceneCount,
      bindings: [
        getWGSLKernelBinding('preparedScene', preparedScene),
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        getWGSLKernelBinding('centreMinima', centreBounds.minima, 'read_write'),
        getWGSLKernelBinding('centreMaxima', centreBounds.maxima, 'read_write'),
        getWGSLKernelBinding('radiusMinima', radiusBounds.minima, 'read_write'),
        getWGSLKernelBinding('radiusMaxima', radiusBounds.maxima, 'read_write')
      ],
      declarations: SPLAT_COLLISION_INDEX_BOUNDS_WGSL,
      body: SPLAT_COLLISION_INDEX_BOUNDS_BODY
    }),
    ...centreBounds.getCommandNodes(graph),
    ...radiusBounds.getCommandNodes(graph)
  ];
  const taskCount = queryCount * subtreeCount;
  // The seed writes the leading queryCount words. Each walk reads just that prefix and
  // writes a disjoint task record in the tail. A dispatch boundary orders seed and walks.
  const walkResults = createTransientView(
    graph,
    `${id}-walk-results`,
    'uint32',
    queryCount + taskCount * SPLAT_COLLISION_INDEX_RESULT_WORDS
  );
  const bindings = [
    getWGSLKernelBinding('preparedQueries', preparedQueries),
    getWGSLKernelBinding('preparedScene', preparedScene),
    {name: 'parameters', view: parameters, type: 'u32', access: 'read'} as const,
    getWGSLKernelBinding('centreMinima', centreBounds.nodeMinima),
    getWGSLKernelBinding('centreMaxima', centreBounds.nodeMaxima),
    getWGSLKernelBinding('radiusMinima', radiusBounds.nodeMinima),
    getWGSLKernelBinding('radiusMaxima', radiusBounds.nodeMaxima),
    getWGSLKernelBinding('walkResults', walkResults, 'read_write')
  ];
  const constants = {
    SCENE_COUNT: sceneCount,
    INTERNAL_NODE_COUNT: centreBounds.internalNodeCount,
    SUBTREE_COUNT: subtreeCount,
    QUERY_COUNT: queryCount
  };
  const seeded = subtreeCount > 1;
  if (seeded) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-index-seed`,
        operation: id,
        invocationCount: queryCount,
        workgroupSize: 64,
        bindings,
        constants,
        declarations: SPLAT_COLLISION_INDEX_WALK_WGSL,
        body: SPLAT_COLLISION_INDEX_SEED_BODY
      })
    );
  }
  const {scores, hits, unresolved, sourceRows} = columns;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-index-walk`,
      operation: id,
      invocationCount: taskCount,
      workgroupSize: 64,
      bindings,
      constants,
      declarations: SPLAT_COLLISION_INDEX_WALK_WGSL,
      body: getSplatCollisionWalkBody(seeded)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-index-unpack`,
      operation: id,
      invocationCount: taskCount,
      bindings: [
        getWGSLKernelBinding('walkResults', walkResults),
        getWGSLKernelBinding('scores', scores, 'read_write'),
        getWGSLKernelBinding('hits', hits, 'read_write'),
        getWGSLKernelBinding('unresolved', unresolved, 'read_write'),
        ...(sourceRows ? [getWGSLKernelBinding('sourceRows', sourceRows, 'read_write')] : [])
      ],
      constants: {QUERY_COUNT: queryCount},
      declarations: 'override QUERY_COUNT: u32;',
      body: /* wgsl */ `
        let base = walkResultsOffset + QUERY_COUNT + index * ${SPLAT_COLLISION_INDEX_RESULT_WORDS}u;
        scores[scoresOffset + index] = walkResults[base];
        hits[hitsOffset + index] = walkResults[base + 1u];
        unresolved[unresolvedOffset + index] = walkResults[base + 2u];
        ${sourceRows ? 'sourceRows[sourceRowsOffset + index] = walkResults[base + 3u];' : ''}
      `
    })
  );
  return nodes;
}

function createCollisionBoundsTree<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  format: 'float32x2' | 'float32x3',
  sceneCount: number,
  leafCapacity: number
): GPUBVH {
  const nodeCount = 2 * leafCapacity - 1;
  const bounds = (name: string, count: number) =>
    format === 'float32x2'
      ? createTransientView(graph, `${id}-${name}`, 'float32x2', count)
      : createTransientView(graph, `${id}-${name}`, 'float32x3', count);
  return new GPUBVH({
    id,
    minima: bounds('input-minima', sceneCount),
    maxima: bounds('input-maxima', sceneCount),
    leafCapacity,
    nodeMinima: bounds('node-minima', nodeCount),
    nodeMaxima: bounds('node-maxima', nodeCount),
    nodeChildren: createTransientView(graph, `${id}-node-children`, 'uint32x2', nodeCount),
    leafIds: createTransientView(graph, `${id}-leaf-ids`, 'uint32', leafCapacity),
    count: createTransientView(graph, `${id}-count`, 'uint32', 1),
    overflow: createTransientView(graph, `${id}-overflow`, 'uint32', 1)
  });
}
