// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from '../operations/splat-covariance-wgsl';
import type {GPUSplatScene} from '../operations/splat-scene';
import type {
  GPUSplatCollisionPoses,
  GPUSplatCollisionQueryOutput,
  GPUSplatCollisionQueryProps
} from './gpu-splat-collision-query';
import {createIndexedCollisionNodes} from './splat-collision-index-nodes';
import {
  getShapeReaders,
  SPLAT_COLLISION_CONTACT_WGSL,
  SPLAT_COLLISION_SHAPE_BYTE_LENGTH,
  SPLAT_COLLISION_SHAPE_LAYOUT_WGSL
} from './splat-collision-query-kernels';
import {
  getSplatCollisionIndexLayout,
  GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE
} from './splat-collision-query-parameters';

type QueryShape = {sceneCount: number; queryCount: number};
type QueryReduction = {
  scores: GraphDataView<'uint32'>;
  hits: GraphDataView<'uint32'>;
  unresolved: GraphDataView<'uint32'>;
  sourceRows?: GraphDataView<'uint32'>;
};

const COLLISION_SHAPE_WORD_COUNT = SPLAT_COLLISION_SHAPE_BYTE_LENGTH / 4;

export function getSplatCollisionQueryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  shape: QueryShape,
  scene: GPUSplatScene,
  queries: GPUSplatCollisionPoses,
  output: GPUSplatCollisionQueryOutput,
  parameterValues: GraphDataView<'float32'> | Float32Array,
  search: GPUSplatCollisionQueryProps['search'],
  sourceIds: GraphDataView<'uint32'> | undefined
): GPUCommandNode<Parameters>[] {
  const {sceneCount, queryCount} = shape;
  const {invalidCount, unresolvedCount, overflow} = output.status;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const rowCount = queryCount + sceneCount;
  const invalidFlags = createTransientView(graph, `${id}-invalid-flags`, 'uint32', rowCount);
  const preparedScene = createTransientView(
    graph,
    `${id}-prepared-scene`,
    'uint32',
    sceneCount * COLLISION_SHAPE_WORD_COUNT
  );
  const preparedQueries = createTransientView(
    graph,
    `${id}-prepared-queries`,
    'uint32',
    queryCount * COLLISION_SHAPE_WORD_COUNT
  );
  if (sceneCount > 0) {
    nodes.push(
      createShapeNode(
        graph,
        id,
        'scene',
        {
          positions: scene.positions,
          radii: scene.scales,
          rotations: scene.rotations,
          opacities: scene.opacities,
          mask: scene.mask
        },
        preparedScene,
        invalidFlags,
        0
      )
    );
  }
  if (queryCount > 0) {
    nodes.push(
      createShapeNode(graph, id, 'queries', queries, preparedQueries, invalidFlags, sceneCount)
    );
  }
  let reductions: QueryReduction | undefined;
  let overflowFlags: GraphDataView<'uint32'> | undefined;
  if (queryCount > 0) {
    const {parameters, nodes: parameterNodes} = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-parameters`,
      parameterValues
    );
    nodes.push(...parameterNodes);
    if (sceneCount > 0) {
      reductions = createPairReductions(
        graph,
        id,
        nodes,
        queryCount,
        sceneCount,
        preparedQueries,
        preparedScene,
        parameters,
        search,
        Boolean(output.nearestSourceIds)
      );
      overflowFlags = createTransientView(graph, `${id}-overflow-flags`, 'uint32', queryCount);
    }
    nodes.push(
      createPublishMarginsNode(graph, id, preparedQueries, parameters, output, reductions),
      createPublishCountsNode(graph, id, parameters, output, reductions?.hits, overflowFlags)
    );
    if (output.nearestSourceIds) {
      nodes.push(
        createPublishSourceIdsNode(
          graph,
          id,
          output.nearestSourceIds,
          output.validity,
          reductions?.sourceRows,
          sourceIds
        )
      );
    }
  }
  const statusReductions = [
    ['invalid-count', invalidFlags, invalidCount, 'sum'],
    ['unresolved-count', reductions?.unresolved, unresolvedCount, 'sum'],
    ['overflow', overflowFlags, overflow, 'max']
  ] as const;
  for (const [name, input, destination, operation] of statusReductions) {
    const statusId = `${id}-${name}`;
    if (input && input.length > 0) {
      nodes.push(
        ...new GPUReduction({
          id: statusId,
          input,
          output: destination,
          operation
        }).getCommandNodes(graph)
      );
    } else {
      nodes.push(
        createFillNode(graph, {
          id: statusId,
          operation: id,
          view: destination,
          type: 'u32',
          value: '0u'
        })
      );
    }
  }
  return nodes;
}

function createShapeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: 'scene' | 'queries',
  shape: GPUSplatCollisionPoses & Pick<Partial<GPUSplatScene>, 'opacities' | 'mask'>,
  prepared: GraphDataView<'uint32'>,
  invalidFlags: GraphDataView<'uint32'>,
  invalidRowOffset: number
) {
  const {positions, radii, rotations, opacities, mask} = shape;
  return createWGSLKernelNode(graph, {
    id: `${id}-prepare-${name}`,
    operation: id,
    invocationCount: positions.length,
    bindings: [
      {name: 'positions', view: positions, type: 'u32', access: 'read'},
      {name: 'radii', view: radii, type: 'u32', access: 'read'},
      getWGSLKernelBinding('rotations', rotations),
      ...(opacities ? [getWGSLKernelBinding('opacities', opacities)] : []),
      ...(mask ? [getWGSLKernelBinding('sceneMask', mask)] : []),
      getWGSLKernelBinding('prepared', prepared, 'read_write'),
      getWGSLKernelBinding('invalidFlags', invalidFlags, 'read_write')
    ],
    declarations:
      SPLAT_COVARIANCE_WGSL +
      SPLAT_COLLISION_SHAPE_LAYOUT_WGSL +
      /* wgsl */ `
      fn storeShapeWordGroup(base: u32, value: vec4u) {
        prepared[base] = value.x;
        prepared[base + 1u] = value.y;
        prepared[base + 2u] = value.z;
        prepared[base + 3u] = value.w;
      }
    `,
    body: /* wgsl */ `
      let preparedBase = preparedOffset + index * COLLISION_SHAPE_WORD_COUNT;
      let invalidRow = invalidFlagsOffset + ${invalidRowOffset}u + index;
      ${
        mask
          ? `
      if (sceneMask[sceneMaskOffset + index] == 0u) {
        storeShapeWordGroup(preparedBase, vec4u(0u));
        invalidFlags[invalidRow] = 0u;
        return;
      }
      `
          : ''
      }
      let positionBase = positionsOffset + 3u * index;
      let radiiBase = radiiOffset + 3u * index;
      let rotationBase = rotationsOffset + 4u * index;
      let position = vec3u(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
      let axisRadii = vec3u(radii[radiiBase], radii[radiiBase + 1u], radii[radiiBase + 2u]);
      let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
        rotations[rotationBase + 2u], rotations[rotationBase + 3u]);
      // Keep centre and radius encodings out of float arithmetic. The shared validator
      // still applies its quaternion and opacity rules to the remaining inputs.
      let valid = all((position & vec3u(0x7fffffffu)) < vec3u(0x7f800000u)) &&
        all(axisRadii > vec3u(0u)) && all(axisRadii < vec3u(0x7f800000u)) &&
        isSplatRowValid(vec3f(0.0), vec3f(1.0), rotation,
          ${opacities ? 'opacities[opacitiesOffset + index]' : '1.0'});
      invalidFlags[invalidRow] = select(1u, 0u, valid);
      if (!valid) {
        storeShapeWordGroup(preparedBase, vec4u(0u));
        return;
      }
      let axes = getSplatRotationMatrix(rotation);
      storeShapeWordGroup(preparedBase, vec4u(position, 1u));
      storeShapeWordGroup(preparedBase + 4u, vec4u(bitcast<vec3u>(axes[0]), axisRadii.x));
      storeShapeWordGroup(preparedBase + 8u, vec4u(bitcast<vec3u>(axes[1]), axisRadii.y));
      storeShapeWordGroup(preparedBase + 12u, vec4u(bitcast<vec3u>(axes[2]), axisRadii.z));
    `
  });
}

function createPairReductions<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodes: GPUCommandNode<Parameters>[],
  queryCount: number,
  sceneCount: number,
  preparedQueries: GraphDataView<'uint32'>,
  preparedScene: GraphDataView<'uint32'>,
  parameters: GraphDataView<'float32'>,
  search: GPUSplatCollisionQueryProps['search'],
  needsSourceRows: boolean
): QueryReduction {
  const indexed = search === 'indexed';
  const partsPerQuery = indexed
    ? getSplatCollisionIndexLayout(sceneCount).subtreeCount
    : sceneCount;
  const pairCount = queryCount * partsPerQuery;
  const pairScores = createTransientView(graph, `${id}-pair-scores`, 'uint32', pairCount);
  const pairHits = createTransientView(graph, `${id}-pair-hits`, 'uint32', pairCount);
  const pairUnresolved = createTransientView(graph, `${id}-pair-unresolved`, 'uint32', pairCount);
  const segmentOffsets = createTransientView(
    graph,
    `${id}-segment-offsets`,
    'uint32',
    queryCount + 1
  );
  const scores = createTransientView(graph, `${id}-query-scores`, 'uint32', queryCount);
  const hits = createTransientView(graph, `${id}-query-hits`, 'uint32', queryCount);
  const unresolved = createTransientView(graph, `${id}-query-unresolved`, 'uint32', queryCount);
  const indexedRows =
    indexed && needsSourceRows
      ? createTransientView(graph, `${id}-subtree-source-rows`, 'uint32', pairCount)
      : undefined;
  const partColumns = {scores: pairScores, hits: pairHits, unresolved: pairUnresolved};
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-segments`,
      operation: id,
      invocationCount: queryCount + 1,
      bindings: [getWGSLKernelBinding('segments', segmentOffsets, 'read_write')],
      constants: {PARTS_PER_QUERY: partsPerQuery},
      declarations: 'override PARTS_PER_QUERY: u32;',
      body: 'segments[segmentsOffset + index] = PARTS_PER_QUERY * index;'
    })
  );
  if (indexed) {
    nodes.push(
      ...createIndexedCollisionNodes(
        graph,
        id,
        queryCount,
        sceneCount,
        preparedQueries,
        preparedScene,
        parameters,
        {...partColumns, sourceRows: indexedRows}
      )
    );
  } else {
    nodes.push(
      createExhaustivePairNode(
        graph,
        id,
        pairCount,
        sceneCount,
        preparedQueries,
        preparedScene,
        parameters,
        partColumns
      )
    );
  }
  for (const [name, input, output, operation] of [
    ['score', pairScores, scores, 'min'],
    ['hit', pairHits, hits, 'sum'],
    ['unresolved', pairUnresolved, unresolved, 'sum']
  ] as const) {
    nodes.push(
      ...new GPUSegmentedReduction({
        id: `${id}-reduce-query-${name}`,
        input,
        output,
        segmentOffsets,
        operation
      }).getCommandNodes(graph)
    );
  }
  const sourceRows = needsSourceRows
    ? createNearestSourceRows(
        graph,
        id,
        nodes,
        partsPerQuery,
        segmentOffsets,
        scores,
        pairScores,
        indexedRows
      )
    : undefined;
  return {scores, hits, unresolved, sourceRows};
}

function createExhaustivePairNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  pairCount: number,
  sceneCount: number,
  preparedQueries: GraphDataView<'uint32'>,
  preparedScene: GraphDataView<'uint32'>,
  parameters: GraphDataView<'float32'>,
  columns: QueryReduction
) {
  const {scores: pairScores, hits: pairHits, unresolved: pairUnresolved} = columns;
  return createWGSLKernelNode(graph, {
    id: `${id}-test-pairs`,
    operation: id,
    invocationCount: pairCount,
    workgroupSize: 64,
    bindings: [
      getWGSLKernelBinding('preparedQueries', preparedQueries),
      getWGSLKernelBinding('preparedScene', preparedScene),
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      getWGSLKernelBinding('pairScores', pairScores, 'read_write'),
      getWGSLKernelBinding('pairHits', pairHits, 'read_write'),
      getWGSLKernelBinding('pairUnresolved', pairUnresolved, 'read_write')
    ],
    constants: {SCENE_COUNT: sceneCount},
    declarations:
      SPLAT_COLLISION_CONTACT_WGSL +
      /* wgsl */ `
        override SCENE_COUNT: u32;
        ${getShapeReaders('Query', 'preparedQueries')}
        ${getShapeReaders('Splat', 'preparedScene')}
      `,
    body: /* wgsl */ `
        let queryBase = preparedQueriesOffset + (index / SCENE_COUNT) * COLLISION_SHAPE_WORD_COUNT;
        let sceneBase = preparedSceneOffset + (index % SCENE_COUNT) * COLLISION_SHAPE_WORD_COUNT;
        let queryCentre = readQueryGroup(queryBase);
        let sceneCentre = readSplatGroup(sceneBase);
        let eligible = queryCentre.w != 0u && sceneCentre.w != 0u;
        var score = NO_CONTACT_SCORE;
        if (eligible) {
          let sigmaWord = parameters[parametersOffset];
          if (isCollisionParametersValid(sigmaWord, parameters[parametersOffset + 1u])) {
            score = getCollisionContactScore(readQueryShape(queryBase), readSplatShape(sceneBase),
              queryCentre.xyz, sceneCentre.xyz, sigmaWord);
          }
        }
        let collides = score != NO_CONTACT_SCORE &&
          bitcast<f32>(score) - 1.0 <= ${GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE};
        pairScores[pairScoresOffset + index] = score;
        pairHits[pairHitsOffset + index] = select(0u, 1u, collides);
        pairUnresolved[pairUnresolvedOffset + index] = select(0u, 1u, eligible && score == NO_CONTACT_SCORE);
      `
  });
}

function createNearestSourceRows<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodes: GPUCommandNode<Parameters>[],
  partsPerQuery: number,
  segmentOffsets: GraphDataView<'uint32'>,
  scores: GraphDataView<'uint32'>,
  partScores: GraphDataView<'uint32'>,
  partRows: GraphDataView<'uint32'> | undefined
) {
  const matchingRows = createTransientView(
    graph,
    `${id}-matching-rows`,
    'uint32',
    partScores.length
  );
  const sourceRows = createTransientView(graph, `${id}-query-source-rows`, 'uint32', scores.length);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-match-score-rows`,
      operation: id,
      invocationCount: partScores.length,
      bindings: [
        getWGSLKernelBinding('scores', scores),
        getWGSLKernelBinding('partScores', partScores),
        ...(partRows ? [getWGSLKernelBinding('partRows', partRows)] : []),
        getWGSLKernelBinding('matchingRows', matchingRows, 'read_write')
      ],
      constants: {PARTS_PER_QUERY: partsPerQuery},
      declarations: /* wgsl */ `
        override PARTS_PER_QUERY: u32;
        ${SPLAT_COLLISION_SHAPE_LAYOUT_WGSL}
      `,
      body: /* wgsl */ `
        let score = partScores[partScoresOffset + index];
        let matchScore = score != NO_CONTACT_SCORE &&
          score == scores[scoresOffset + index / PARTS_PER_QUERY];
        let sourceRow = ${partRows ? 'partRows[partRowsOffset + index]' : 'index % PARTS_PER_QUERY'};
        matchingRows[matchingRowsOffset + index] = select(0xffffffffu, sourceRow, matchScore);
      `
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-reduce-query-source-row`,
      input: matchingRows,
      output: sourceRows,
      segmentOffsets,
      operation: 'min'
    }).getCommandNodes(graph)
  );
  return sourceRows;
}

function createPublishSourceIdsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GraphDataView<'uint32'>,
  validity: GraphDataView<'uint32'>,
  sourceRows: GraphDataView<'uint32'> | undefined,
  sourceIds: GraphDataView<'uint32'> | undefined
) {
  if (!sourceRows) {
    return createFillNode(graph, {
      id: `${id}-publish-source-ids`,
      operation: id,
      view: output,
      type: 'u32',
      value: '0xffffffffu'
    });
  }
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-source-ids`,
    operation: id,
    invocationCount: output.length,
    bindings: [
      getWGSLKernelBinding('validity', validity),
      getWGSLKernelBinding('sourceRows', sourceRows),
      ...(sourceIds ? [getWGSLKernelBinding('sourceIds', sourceIds)] : []),
      getWGSLKernelBinding('nearestSourceIds', output, 'read_write')
    ],
    body: /* wgsl */ `
      let row = sourceRows[sourceRowsOffset + index];
      var sourceId = 0xffffffffu;
      if (row != 0xffffffffu && validity[validityOffset + index] != 0u) {
        sourceId = ${sourceIds ? 'sourceIds[sourceIdsOffset + row]' : 'row'};
      }
      nearestSourceIds[nearestSourceIdsOffset + index] = sourceId;
    `
  });
}

function createPublishMarginsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  preparedQueries: GraphDataView<'uint32'>,
  parameters: GraphDataView<'float32'>,
  output: GPUSplatCollisionQueryOutput,
  reductions: QueryReduction | undefined
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-margins`,
    operation: id,
    invocationCount: output.validity.length,
    bindings: [
      getWGSLKernelBinding('preparedQueries', preparedQueries),
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      ...(reductions
        ? [
            getWGSLKernelBinding('scores', reductions.scores),
            getWGSLKernelBinding('unresolved', reductions.unresolved)
          ]
        : []),
      getWGSLKernelBinding('nearestMargin', output.nearestMargin, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write')
    ],
    declarations: SPLAT_COLLISION_SHAPE_LAYOUT_WGSL,
    body: /* wgsl */ `
      let centreState = preparedQueries[preparedQueriesOffset + index * COLLISION_SHAPE_WORD_COUNT + 3u];
      let valid = centreState != 0u &&
        isCollisionParametersValid(parameters[parametersOffset], parameters[parametersOffset + 1u])
        ${reductions ? '&& unresolved[unresolvedOffset + index] == 0u' : ''};
      validity[validityOffset + index] = select(0u, 1u, valid);
      var marginWord = 0x7fc00000u;
      if (valid) {
        marginWord = 0x7f800000u;
        ${
          reductions
            ? `
        let score = scores[scoresOffset + index];
        if (score != NO_CONTACT_SCORE) {
          marginWord = bitcast<u32>(bitcast<f32>(score) - 1.0);
        }
        `
            : ''
        }
      }
      nearestMargin[nearestMarginOffset + index] = bitcast<f32>(marginWord);
    `
  });
}

function createPublishCountsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  parameters: GraphDataView<'float32'>,
  output: GPUSplatCollisionQueryOutput,
  hits: GraphDataView<'uint32'> | undefined,
  overflowFlags: GraphDataView<'uint32'> | undefined
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-counts`,
    operation: id,
    invocationCount: output.collides.length,
    bindings: [
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      ...(hits ? [getWGSLKernelBinding('hits', hits)] : []),
      ...(overflowFlags
        ? [getWGSLKernelBinding('overflowFlags', overflowFlags, 'read_write')]
        : []),
      getWGSLKernelBinding('collides', output.collides, 'read_write'),
      getWGSLKernelBinding('collisionCount', output.collisionCount, 'read_write')
    ],
    declarations: SPLAT_COLLISION_SHAPE_LAYOUT_WGSL,
    body: /* wgsl */ `
      let capWord = parameters[parametersOffset + 1u];
      var countCap = 0u;
      if (isCollisionCapValid(capWord)) {
        countCap = u32(bitcast<f32>(capWord));
      }
      let resolvedCount = ${hits ? 'hits[hitsOffset + index]' : '0u'};
      collides[collidesOffset + index] = select(0u, 1u, resolvedCount > 0u);
      collisionCount[collisionCountOffset + index] = min(resolvedCount, countCap);
      ${overflowFlags ? 'overflowFlags[overflowFlagsOffset + index] = select(0u, 1u, resolvedCount > countCap);' : ''}
    `
  });
}
