// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {GET_QUIET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLActiveCountDispatch,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUImageFeatureMatchAffine} from './gpu-image-feature-match';
import {
  MAXIMUM_XFEAT_IMAGE_AXIS,
  XFEAT_AFFINE_MODEL_WORD_COUNT
} from './image-feature-match-parameters';

type UIntView = GraphDataView<'uint32'>;
type FloatView = GraphDataView<'float32'>;
const binding = getWGSLKernelBinding;
/** Purpose of XFeat affine sample draws ('XFAR'). @internal */
export const XFEAT_AFFINE_RANSAC_PURPOSE = PHILOX_PURPOSES.imageFeatureMatchAffineHypothesis.id;
// Nine bits leave room for the tie-break and keep zero reserved for no valid hypothesis.
const SCORE_ROW_BITS = 9;
const VOTE_WORKGROUP_SIZE = 256;
const SCORE_ROW_MASK = (1 << SCORE_ROW_BITS) - 1;

const POINT_LOADERS = /* wgsl */ `
fn firstPoint(pairIndex: u32) -> vec2<f32> {
  let row = compacted[compactedOffset + pairIndex];
  let base = firstOffset + 2u * row;
  return vec2<f32>(first[base], first[base + 1u]);
}
fn secondPoint(pairIndex: u32) -> vec2<f32> {
  let row = compacted[compactedOffset + pairIndex];
  let base = secondOffset + 2u * forward[forwardOffset + row];
  return vec2<f32>(second[base], second[base + 1u]);
}
`;

const CHECK_PARAMETERS = /* wgsl */ `
fn affineParametersAreValid() -> bool {
  let radius = parameters[parametersOffset + 2u];
  let seedLow = parameters[parametersOffset + 3u];
  let seedHigh = parameters[parametersOffset + 4u];
  return radius >= 0.0 && radius <= ${MAXIMUM_XFEAT_IMAGE_AXIS}.0 &&
    seedLow >= 0.0 && seedLow <= 65535.0 && floor(seedLow) == seedLow &&
    seedHigh >= 0.0 && seedHigh <= 65535.0 && floor(seedHigh) == seedHigh;
}
`;

/** Fixed-budget, parallel three-point affine hypotheses followed by deterministic consensus. */
export function createXFeatAffineNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    maximumIterations: number;
    keypointCount: number;
    parameters: FloatView;
    compacted: UIntView;
    matchCount: UIntView;
    forward: UIntView;
    first: FloatView;
    second: FloatView;
    output: GPUImageFeatureMatchAffine;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    maximumIterations,
    keypointCount,
    parameters,
    compacted,
    matchCount,
    forward,
    first,
    second,
    output
  } = props;
  const nodes: GPUCommandNode<Parameters>[] = [];
  function kernel(
    name: string,
    description: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...description,
        id: `${id}-affine-${name}`,
        operation: 'GPUImageFeatureMatch'
      })
    );
  }
  const models = createTransientView(
    graph,
    `${id}-affine-models`,
    'float32',
    maximumIterations * XFEAT_AFFINE_MODEL_WORD_COUNT
  );
  const votes = createTransientView(graph, `${id}-affine-votes`, 'uint32', maximumIterations);
  const ranks = createTransientView(graph, `${id}-affine-ranks`, 'uint32', maximumIterations);
  const winner = createTransientView(graph, `${id}-affine-winner`, 'uint32', 1);
  const matches = [
    binding('compacted', compacted),
    binding('matchCount', matchCount),
    binding('forward', forward),
    binding('first', first),
    binding('second', second),
    binding('parameters', parameters)
  ];
  kernel('propose', {
    bindings: [...matches, binding('models', models, 'read_write')],
    invocationCount: maximumIterations,
    declarations: PHILOX_WGSL + POINT_LOADERS + CHECK_PARAMETERS,
    body: `
let base = modelsOffset + index * ${XFEAT_AFFINE_MODEL_WORD_COUNT}u;
models[base + 6u] = 0.0;
let count = matchCount[matchCountOffset];
if (count < 3u || !affineParametersAreValid()) { return; }
let seed = u32(parameters[parametersOffset + 3u]) | (u32(parameters[parametersOffset + 4u]) << 16u);
let draws = philox4x32(vec4<u32>(index, 0u, 0u, 0u), vec2<u32>(seed, ${XFEAT_AFFINE_RANSAC_PURPOSE}u));
let anchor = draws.x % count;
let secondDraw = draws.y % (count - 1u);
let secondRow = secondDraw + select(0u, 1u, secondDraw >= anchor);
let lower = min(anchor, secondRow);
let upper = max(anchor, secondRow);
let thirdDraw = draws.z % (count - 2u);
let thirdShifted = thirdDraw + select(0u, 1u, thirdDraw >= lower);
let thirdRow = thirdShifted + select(0u, 1u, thirdShifted >= upper);
let firstAnchor = firstPoint(anchor);
let secondAnchor = secondPoint(anchor);
let firstEdge = firstPoint(secondRow) - firstAnchor;
let secondEdge = firstPoint(thirdRow) - firstAnchor;
let firstTarget = secondPoint(secondRow) - secondAnchor;
let secondTarget = secondPoint(thirdRow) - secondAnchor;
let determinant = firstEdge.x * secondEdge.y - firstEdge.y * secondEdge.x;
let sourceScale = max(dot(firstEdge, firstEdge), dot(secondEdge, secondEdge));
let targetDeterminant = firstTarget.x * secondTarget.y - firstTarget.y * secondTarget.x;
let targetScale = max(dot(firstTarget, firstTarget), dot(secondTarget, secondTarget));
if (abs(determinant) <= 1e-6 * sourceScale || abs(targetDeterminant) <= 1e-6 * targetScale) { return; }
let column = (secondEdge.y * firstTarget - firstEdge.y * secondTarget) / determinant;
let row = (firstEdge.x * secondTarget - secondEdge.x * firstTarget) / determinant;
let translation = secondAnchor - firstAnchor.x * column - firstAnchor.y * row;
models[base] = column.x;
models[base + 1u] = row.x;
models[base + 2u] = translation.x;
models[base + 3u] = column.y;
models[base + 4u] = row.y;
models[base + 5u] = translation.y;
models[base + 6u] = 1.0;`
  });
  kernel('clear-votes', {
    bindings: [binding('votes', votes, 'read_write')],
    invocationCount: maximumIterations,
    body: 'votes[votesOffset + index] = 0u;'
  });
  const activeVotes = createWGSLActiveCountDispatch(graph, {
    id: `${id}-affine-dispatch-votes`,
    operation: 'GPUImageFeatureMatch',
    count: matchCount,
    maximumItemCount: keypointCount,
    workgroupSize: VOTE_WORKGROUP_SIZE,
    invocationsPerItem: maximumIterations
  });
  nodes.push(activeVotes.updateNode);
  // Each actual match votes on each valid hypothesis. The sum is exact and independent of lane order.
  kernel('vote', {
    bindings: [...matches, binding('models', models), binding('votes', votes, 'atomic')],
    invocationCount: maximumIterations * keypointCount,
    workgroupSize: VOTE_WORKGROUP_SIZE,
    condition: activeVotes.condition,
    extraResources: [{buffer: activeVotes.condition.buffer, usage: 'indirect'}],
    declarations: POINT_LOADERS,
    body: `
let hypothesis = index % ${maximumIterations}u;
let pairIndex = index / ${maximumIterations}u;
let base = modelsOffset + hypothesis * ${XFEAT_AFFINE_MODEL_WORD_COUNT}u;
if (pairIndex >= matchCount[matchCountOffset] || models[base + 6u] == 0.0) { return; }
let source = firstPoint(pairIndex);
let targetPoint = secondPoint(pairIndex);
let difference = vec2<f32>(
  dot(source, vec2<f32>(models[base], models[base + 1u])) + models[base + 2u],
  dot(source, vec2<f32>(models[base + 3u], models[base + 4u])) + models[base + 5u]) - targetPoint;
let radius = parameters[parametersOffset + 2u];
if (dot(difference, difference) <= radius * radius) {
  atomicAdd(&votes[votesOffset + hypothesis], 1u);
}`
  });
  kernel('rank', {
    bindings: [binding('votes', votes), binding('ranks', ranks, 'read_write')],
    invocationCount: maximumIterations,
    body: `
let count = votes[votesOffset + index];
ranks[ranksOffset + index] = select(0u, (count << ${SCORE_ROW_BITS}u) |
  (${SCORE_ROW_MASK}u - index), count >= 3u);`
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-affine-best-consensus`,
      input: ranks,
      output: winner,
      operation: 'max'
    }).getCommandNodes(graph)
  );
  kernel('publish-fit', {
    bindings: [
      binding('winner', winner),
      binding('models', models),
      binding('coefficients', output.coefficients, 'read_write'),
      binding('inliers', output.inlierCount, 'read_write'),
      binding('validity', output.validity, 'read_write')
    ],
    invocationCount: 1,
    declarations: GET_QUIET_NAN_WGSL,
    body: `
let rank = winner[winnerOffset];
let valid = rank != 0u;
let selected = ${SCORE_ROW_MASK}u - (rank & ${SCORE_ROW_MASK}u);
validity[validityOffset] = select(0u, 1u, valid);
inliers[inliersOffset] = rank >> ${SCORE_ROW_BITS}u;
for (var component = 0u; component < 6u; component++) {
  var value = getQuietNaN();
  if (valid) { value = models[modelsOffset + selected * ${XFEAT_AFFINE_MODEL_WORD_COUNT}u + component]; }
  coefficients[coefficientsOffset + component] = value;
}`
  });
  kernel('publish-status', {
    bindings: [
      binding('matchCount', matchCount),
      binding('parameters', parameters),
      binding('winner', winner),
      binding('iterationCount', output.status.iterationCount, 'read_write'),
      binding('converged', output.status.converged, 'read_write'),
      binding('iterationLimitReached', output.status.iterationLimitReached, 'read_write'),
      binding('approximation', output.status.approximation, 'read_write')
    ],
    invocationCount: 1,
    declarations: CHECK_PARAMETERS,
    body: `
let attempted = matchCount[matchCountOffset] >= 3u && affineParametersAreValid();
iterationCount[iterationCountOffset] = select(0u, ${maximumIterations}u, attempted);
converged[convergedOffset] = 0u;
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, attempted);
approximation[approximationOffset] = select(0u, 1u, winner[winnerOffset] != 0u);`
  });
  return nodes;
}
