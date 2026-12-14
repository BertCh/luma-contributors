// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPointCloudPlaneSegmentationProps} from './gpu-pointcloud-plane-segmentation';
import {
  GENERATE_PLANE_PROPOSAL_WGSL,
  PLANE_MEMBERSHIP_WORDS_PER_TILE,
  PLANE_PARAMETERS_WGSL,
  PLANE_PROPOSAL_WORDS,
  PLANE_SCORE_WORDS,
  PLANE_SCORE_WORKGROUP_SIZE,
  READ_PLANE_PROPOSAL_WGSL,
  getPlaneInputsWGSL,
  getPlaneResidualWGSL,
  getPlaneScoreReductionWGSL
} from './plane-segmentation-kernels';
import {GPU_POINT_CLOUD_PLANE_SEGMENTATION_STATUS as PLANE_STATUS} from './plane-segmentation-parameters';

// One workgroup scores one tile. At the largest cloud, fold 2048 tiles to 32 and then to 1.
export function getPlaneScoreTileCount(pointCount: number): number {
  return Math.ceil(pointCount / PLANE_SCORE_WORKGROUP_SIZE);
}

// Includes up to three score passes, three ranking reductions (three nodes each), and eight
// nodes for the packed prefix hierarchy, plus proposal, upload, ranking and publication kernels.
export const PLANE_SEGMENTATION_COMMAND_NODE_BUDGET = 32;

/** Declares the fixed proposal batch and its stable inlier compaction. @internal */
export function getPlaneSegmentationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Pick<
    GPUPointCloudPlaneSegmentationProps,
    'positions' | 'mask' | 'normals' | 'normalStatus' | 'output'
  >,
  maximumIterations: number,
  perFrameParameters: GraphDataView<'uint32'> | Uint32Array
): GPUCommandNode<Parameters>[] {
  const {positions, mask, normals, normalStatus, output} = props;
  const {coefficients, anchor, rootMeanSquareError, sourceRows, validity, status} = output;
  const pointCount = positions.length;
  const hasProposals = pointCount >= 3;
  const internalId = `${id}-internal`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const state = createTransientView(graph, `${internalId}-state`, 'uint32', 2);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const addKernel = (
    name: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(createWGSLKernelNode(graph, {...kernel, id: `${id}-${name}`, operation: id}));
  };
  const planeOutputs = [
    write('state', state),
    write('coefficients', coefficients),
    write('anchor', anchor),
    write('rootMeanSquareError', rootMeanSquareError)
  ];
  const writePlane = /* wgsl */ `
    let missing = getNaN();
    var planeCoefficients = vec4f(missing);
    var planeAnchor = vec3f(missing);
    var error = missing;
    var outcome = ${PLANE_STATUS.degenerate}u;
    var chosenProposal = 0xffffffffu;
  `;
  const storePlane = /* wgsl */ `
    state[stateOffset] = chosenProposal;
    state[stateOffset + 1u] = outcome;
    coefficients[coefficientsOffset] = planeCoefficients.x;
    coefficients[coefficientsOffset + 1u] = planeCoefficients.y;
    coefficients[coefficientsOffset + 2u] = planeCoefficients.z;
    coefficients[coefficientsOffset + 3u] = planeCoefficients.w;
    anchor[anchorOffset] = planeAnchor.x;
    anchor[anchorOffset + 1u] = planeAnchor.y;
    anchor[anchorOffset + 2u] = planeAnchor.z;
    rootMeanSquareError[rootMeanSquareErrorOffset] = error;
  `;

  let inlierFlags: GraphDataView<'uint32'> | undefined;
  let inlierPrefixes: GraphDataView<'uint32'> | undefined;
  if (!hasProposals) {
    addKernel('empty-plane', {
      invocationCount: 1,
      bindings: planeOutputs,
      declarations: GET_NAN_WGSL,
      body: `${writePlane}\n${storePlane}`
    });
  } else {
    const settings = createSpatialStatisticsParameterNodes(
      graph,
      `${internalId}-parameters`,
      perFrameParameters
    );
    nodes.push(...settings.nodes);
    const parameters = read('parameters', settings.parameters);
    const pointBindings = [
      parameters,
      read('positions', positions),
      ...(mask ? [read('mask', mask)] : []),
      ...(normals ? [read('normals', normals)] : []),
      ...(normalStatus ? [read('normalStatus', normalStatus)] : [])
    ];
    const pointDeclarations = /* wgsl */ `
      const POINT_COUNT: u32 = ${pointCount}u;
      ${getPlaneInputsWGSL(Boolean(mask), Boolean(normals), Boolean(normalStatus))}
    `;
    const residualDeclarations = /* wgsl */ `
      ${pointDeclarations}
      ${READ_PLANE_PROPOSAL_WGSL}
      ${getPlaneResidualWGSL(Boolean(normals))}
    `;
    const proposals = createTransientView(
      graph,
      `${internalId}-proposals`,
      'float32',
      maximumIterations * PLANE_PROPOSAL_WORDS
    );
    const readProposals = read('proposals', proposals);
    addKernel('propose', {
      invocationCount: maximumIterations,
      bindings: [...pointBindings, write('proposals', proposals)],
      declarations: `${pointDeclarations}\n${GENERATE_PLANE_PROPOSAL_WGSL}`,
      body: /* wgsl */ `
        let proposal = generatePlaneProposal(index);
        let base = proposalsOffset + index * ${PLANE_PROPOSAL_WORDS}u;
        proposals[base] = proposal.normal.x;
        proposals[base + 1u] = proposal.normal.y;
        proposals[base + 2u] = proposal.normal.z;
        proposals[base + 3u] = proposal.anchor.x;
        proposals[base + 4u] = proposal.anchor.y;
        proposals[base + 5u] = proposal.anchor.z;
        proposals[base + 6u] = proposal.areaDirection.x;
        proposals[base + 7u] = proposal.areaDirection.y;
        proposals[base + 8u] = proposal.areaDirection.z;
      `
    });

    const pointTileCount = getPlaneScoreTileCount(pointCount);
    let tileCount = pointTileCount;
    const allocateScores = (tiles: number) =>
      createTransientView(
        graph,
        `${internalId}-scores-${tiles}`,
        'uint32',
        maximumIterations * tiles * PLANE_SCORE_WORDS
      );
    let scores = allocateScores(tileCount);
    const scoreGroupCount = maximumIterations * tileCount;
    // Retain the same inclusion decisions used to rank proposals, one bit per point.
    const memberships = createTransientView(
      graph,
      `${internalId}-proposal-memberships`,
      'uint32',
      scoreGroupCount * PLANE_MEMBERSHIP_WORDS_PER_TILE
    );
    addKernel('score', {
      invocationCount: scoreGroupCount * PLANE_SCORE_WORKGROUP_SIZE,
      workgroupSize: PLANE_SCORE_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        ...pointBindings,
        readProposals,
        write('nextScores', scores),
        write('memberships', memberships)
      ],
      declarations: `${residualDeclarations}\n${getPlaneScoreReductionWGSL(true)}`,
      body: /* wgsl */ `
        if (workgroupIndex >= ${scoreGroupCount}u) { return; }
        let proposal = readPlaneProposal(workgroupIndex / ${tileCount}u);
        let row = (workgroupIndex % ${tileCount}u) * SCORE_GROUP_SIZE + localInvocationIndex;
        var residual = -1.0;
        if (row < POINT_COUNT && planeIsUsable(proposal)) {
          residual = getPlaneResidual(proposal, readPlaneRow(row));
        }
        let accepted = max(residual, 0.0);
        reducePlaneTile(localInvocationIndex, select(0u, 1u, residual >= 0.0), accepted * accepted);
        if (localInvocationIndex == 0u) { writePlaneTile(workgroupIndex); }
      `
    });

    while (tileCount > 1) {
      const nextTileCount = getPlaneScoreTileCount(tileCount);
      const nextScores = allocateScores(nextTileCount);
      const foldGroupCount = maximumIterations * nextTileCount;
      addKernel(`fold-${nextTileCount}`, {
        invocationCount: foldGroupCount * PLANE_SCORE_WORKGROUP_SIZE,
        workgroupSize: PLANE_SCORE_WORKGROUP_SIZE,
        guardIndex: false,
        bindings: [read('previousScores', scores), write('nextScores', nextScores)],
        declarations: getPlaneScoreReductionWGSL(),
        body: /* wgsl */ `
          if (workgroupIndex >= ${foldGroupCount}u) { return; }
          let proposal = workgroupIndex / ${nextTileCount}u;
          let tile = (workgroupIndex % ${nextTileCount}u) * SCORE_GROUP_SIZE + localInvocationIndex;
          var support = 0u;
          var squaredError = 0.0;
          if (tile < ${tileCount}u) {
            let base = previousScoresOffset + (proposal * ${tileCount}u + tile) * ${PLANE_SCORE_WORDS}u;
            support = previousScores[base];
            squaredError = bitcast<f32>(previousScores[base + 1u]);
          }
          reducePlaneTile(localInvocationIndex, support, squaredError);
          if (localInvocationIndex == 0u) { writePlaneTile(workgroupIndex); }
        `
      });
      scores = nextScores;
      tileCount = nextTileCount;
    }

    const scoreBinding = read('scores', scores);
    const rankKeys = createTransientView(
      graph,
      `${internalId}-rank-keys`,
      'uint32',
      maximumIterations
    );
    const rank = (name: string, operation: 'min' | 'max') => {
      const scalar = createTransientView(graph, `${internalId}-${name}`, 'uint32', 1);
      nodes.push(
        ...new GPUReduction({
          id: `${internalId}-reduce-${name}`,
          input: rankKeys,
          operation,
          output: scalar
        }).getCommandNodes(graph)
      );
      return scalar;
    };
    addKernel('rank-support', {
      invocationCount: maximumIterations,
      bindings: [scoreBinding, readProposals, write('rankKeys', rankKeys)],
      declarations: READ_PLANE_PROPOSAL_WGSL,
      body: /* wgsl */ `
        let support = scores[scoresOffset + index * ${PLANE_SCORE_WORDS}u];
        rankKeys[rankKeysOffset + index] = select(0u, support + 1u, planeIsUsable(readPlaneProposal(index)));
      `
    });
    const bestSupport = rank('best-support', 'max');
    addKernel('rank-error', {
      invocationCount: maximumIterations,
      bindings: [scoreBinding, read('bestSupport', bestSupport), write('rankKeys', rankKeys)],
      body: /* wgsl */ `
        let key = rankKeys[rankKeysOffset + index];
        // Nonnegative finite float32 residual sums sort numerically as unsigned words.
        let errorWord = scores[scoresOffset + index * ${PLANE_SCORE_WORDS}u + 1u];
        rankKeys[rankKeysOffset + index] = select(0xffffffffu, errorWord, key != 0u && key == bestSupport[bestSupportOffset]);
      `
    });
    const bestError = rank('best-error', 'min');
    addKernel('rank-proposal', {
      invocationCount: maximumIterations,
      bindings: [read('bestError', bestError), write('rankKeys', rankKeys)],
      body: /* wgsl */ `
        let key = rankKeys[rankKeysOffset + index];
        rankKeys[rankKeysOffset + index] = select(0xffffffffu, index, key != 0xffffffffu && key == bestError[bestErrorOffset]);
      `
    });
    const winner = rank('first-proposal', 'min');

    addKernel('publish-plane', {
      invocationCount: 1,
      bindings: [parameters, scoreBinding, readProposals, read('winner', winner), ...planeOutputs],
      declarations: `${GET_NAN_WGSL}\n${PLANE_PARAMETERS_WGSL}\n${READ_PLANE_PROPOSAL_WGSL}`,
      body: /* wgsl */ `
        ${writePlane}
        let bestProposal = winner[winnerOffset];
        if (!parametersAreValid()) {
          outcome = ${PLANE_STATUS.invalidParameters}u;
        } else if (bestProposal != MISSING_PROPOSAL) {
          let scoreBase = scoresOffset + bestProposal * ${PLANE_SCORE_WORDS}u;
          let support = scores[scoreBase];
          outcome = ${PLANE_STATUS.insufficientSupport}u;
          if (support >= 3u) {
            let plane = readPlaneProposal(bestProposal);
            let errorSum = bitcast<f32>(scores[scoreBase + 1u]);
            planeAnchor = plane.anchor;
            planeCoefficients = vec4f(plane.normal, -dot(plane.normal, plane.anchor));
            error = sqrt(min(1.0, errorSum / f32(support))) * readDistanceThreshold();
            outcome = ${PLANE_STATUS.valid}u;
            chosenProposal = bestProposal;
          }
        }
        ${storePlane}
      `
    });

    inlierFlags = createTransientView(graph, `${internalId}-inlier-flags`, 'uint32', pointCount);
    inlierPrefixes = createTransientView(
      graph,
      `${internalId}-inlier-prefixes`,
      'uint32',
      pointCount
    );
    addKernel('classify-inliers', {
      invocationCount: pointCount,
      bindings: [
        read('memberships', memberships),
        read('state', state),
        write('flags', inlierFlags)
      ],
      body: /* wgsl */ `
        let proposal = state[stateOffset];
        var accepted = 0u;
        if (proposal != 0xffffffffu) {
          let word = membershipsOffset +
            proposal * ${pointTileCount * PLANE_MEMBERSHIP_WORDS_PER_TILE}u + index / 32u;
          accepted = (memberships[word] >> (index % 32u)) & 1u;
        }
        flags[flagsOffset + index] = accepted;
      `
    });
    nodes.push(
      ...new GPUScan({
        id: `${internalId}-scan-inliers`,
        input: inlierFlags,
        output: inlierPrefixes,
        mode: 'exclusive'
      }).getCommandNodes(graph)
    );
    if (sourceRows.length > 0) {
      addKernel('scatter-inliers', {
        invocationCount: pointCount,
        bindings: [
          read('flags', inlierFlags),
          read('prefixes', inlierPrefixes),
          write('sourceRows', sourceRows)
        ],
        body: /* wgsl */ `
          let destination = prefixes[prefixesOffset + index];
          if (flags[flagsOffset + index] != 0u && destination < ${sourceRows.length}u) {
            sourceRows[sourceRowsOffset + destination] = index;
          }
        `
      });
    }
  }

  addKernel('publish-cardinality', {
    invocationCount: 1,
    bindings: [
      read('state', state),
      ...(inlierFlags && inlierPrefixes
        ? [read('flags', inlierFlags), read('prefixes', inlierPrefixes)]
        : []),
      write('count', status.count),
      write('requiredCount', status.requiredCount),
      write('overflow', status.overflow),
      write('validity', validity)
    ],
    body: /* wgsl */ `
      let support = ${hasProposals ? `prefixes[prefixesOffset + ${pointCount - 1}u] + flags[flagsOffset + ${pointCount - 1}u]` : '0u'};
      count[countOffset] = min(support, ${sourceRows.length}u);
      requiredCount[requiredCountOffset] = support;
      overflow[overflowOffset] = select(0u, 1u, support > ${sourceRows.length}u);
      validity[validityOffset] = select(0u, 1u, state[stateOffset + 1u] == ${PLANE_STATUS.valid}u);
    `
  });
  addKernel('publish-iteration-status', {
    invocationCount: 1,
    bindings: [
      read('state', state),
      write('code', status.code),
      write('iterationCount', status.iterationCount),
      write('converged', status.converged),
      write('iterationLimitReached', status.iterationLimitReached),
      write('approximation', status.approximation)
    ],
    body: /* wgsl */ `
      let outcome = state[stateOffset + 1u];
      let attempted = ${hasProposals ? `outcome != ${PLANE_STATUS.invalidParameters}u` : 'false'};
      code[codeOffset] = outcome;
      iterationCount[iterationCountOffset] = select(0u, ${maximumIterations}u, attempted);
      converged[convergedOffset] = 0u;
      iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, attempted);
      approximation[approximationOffset] = select(0u, 1u, attempted);
    `
  });
  return nodes;
}
