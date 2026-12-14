// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUCompaction, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {fp64arithmetic} from '@luma.gl/shaders';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPULinearNetworkConflationPairOutput,
  GPULinearNetworkConflationProps
} from './gpu-linear-network-conflation';
import {
  CONFLATION_FEATURE_TAIL_WGSL,
  CONFLATION_MISSING_WGSL,
  CONFLATION_RESULT_WORDS,
  CONFLATION_SCORE_BODY,
  CONFLATION_SCORE_WGSL,
  CONFLATION_SCORE_WORDS,
  CONFLATION_SEGMENT_WORDS,
  CONFLATION_STATION_MATH_WGSL,
  CONFLATION_STATION_ORDER_WGSL
} from './network-conflation-kernels';
import {createConflationDeviationNode} from './network-conflation-deviation';
import {NETWORK_CONFLATION_OPERATION} from './network-conflation-parameters';
import {
  getConflationTopologyNodes,
  type ConflationTopologyStage
} from './network-conflation-topology-nodes';
import {TOPOLOGY_STATION_WORDS} from './network-conflation-topology-kernels';

const OPERATION = NETWORK_CONFLATION_OPERATION;
const SCORE_DECLARATION = `const SCORE_WORDS: u32 = ${CONFLATION_SCORE_WORDS}u;`;
const RESULT_DECLARATIONS = /* wgsl */ `
${CONFLATION_MISSING_WGSL}
const RESULT_WORDS: u32 = ${CONFLATION_RESULT_WORDS}u;
fn writeMissing(row: u32) {
  let base = resultsOffset + row * RESULT_WORDS;
  results[base] = NO_MATCH;
  results[base + 1u] = 0u;
  results[base + 2u] = 0u;
  results[base + 3u] = MISSING_FLOAT_BITS;
  results[base + 4u] = MISSING_FLOAT_BITS;
  results[base + 5u] = MISSING_FLOAT_BITS;
}
`;

type AssignmentStages = {
  id: string;
  parameters: GraphDataView<'float32'>;
  candidatePairs: GraphDataView<'uint32x2'>;
  sourceSegments: GraphDataView<'uint32'>;
  targetSegments: GraphDataView<'uint32'>;
  targetFeatureCount: number;
  assignmentRows: GraphDataView<'uint32'>;
  unresolvedCount: GraphDataView<'uint32'>;
  segmentPairs?: GPULinearNetworkConflationPairOutput;
  topologyStage?: ConflationTopologyStage;
  candidateTruncated?: GraphDataView<'uint32'>;
};

/** Score pairs, order the intervals for union, and select one complete feature pair per target. */
export function getConflationAssignmentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: AssignmentStages
): GPUCommandNode<Parameters>[] {
  const {id, candidatePairs, sourceSegments, targetSegments, parameters, segmentPairs} = props;
  const candidateCapacity = candidatePairs.length;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const pairKeys = createTransientView(graph, `${id}-pair-keys`, 'uint32', candidateCapacity);
  const segmentKeys = createTransientView(graph, `${id}-segment-keys`, 'uint32', candidateCapacity);
  const startHighKeys = createTransientView(
    graph,
    `${id}-interval-start-high-keys`,
    'uint32',
    candidateCapacity
  );
  const startLowKeys = createTransientView(
    graph,
    `${id}-interval-start-low-keys`,
    'uint32',
    candidateCapacity
  );
  const featureUnresolved = createTransientView(
    graph,
    `${id}-feature-unresolved`,
    'uint32',
    props.targetFeatureCount
  );
  const indices = createTransientView(graph, `${id}-indices`, 'uint32', candidateCapacity);
  const scores = createTransientView(
    graph,
    `${id}-scores`,
    'float32',
    candidateCapacity * CONFLATION_SCORE_WORDS
  );
  const stationEvidence = props.topologyStage
    ? createTransientView(
        graph,
        `${id}-candidate-stations`,
        'uint32',
        candidateCapacity * TOPOLOGY_STATION_WORDS
      )
    : undefined;
  const flags = segmentPairs
    ? createTransientView(graph, `${id}-accepted`, 'uint32', candidateCapacity)
    : undefined;
  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-unresolved`,
      operation: OPERATION,
      view: featureUnresolved,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-score-pairs`,
      operation: OPERATION,
      variant: 'score-pairs',
      invocationCount: candidateCapacity,
      bindings: [
        getWGSLKernelBinding('candidatePairs', candidatePairs),
        getWGSLKernelBinding('sourceSegments', sourceSegments),
        getWGSLKernelBinding('targetSegments', targetSegments),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('pairKeys', pairKeys, 'read_write'),
        getWGSLKernelBinding('scores', scores, 'read_write'),
        getWGSLKernelBinding('featureUnresolved', featureUnresolved, 'atomic')
      ],
      modules: [fp64arithmetic],
      declarations: CONFLATION_SCORE_WGSL,
      body: CONFLATION_SCORE_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-score-indices`,
      operation: OPERATION,
      variant: 'score-indices',
      invocationCount: candidateCapacity,
      bindings: [
        getWGSLKernelBinding('candidatePairs', candidatePairs),
        getWGSLKernelBinding('pairKeys', pairKeys),
        getWGSLKernelBinding('scores', scores),
        getWGSLKernelBinding('indices', indices, 'read_write'),
        getWGSLKernelBinding('segmentKeys', segmentKeys, 'read_write'),
        getWGSLKernelBinding('startHighKeys', startHighKeys, 'read_write'),
        getWGSLKernelBinding('startLowKeys', startLowKeys, 'read_write'),
        ...(flags ? [getWGSLKernelBinding('flags', flags, 'read_write')] : [])
      ],
      declarations: `${CONFLATION_MISSING_WGSL}
${SCORE_DECLARATION}
${CONFLATION_STATION_ORDER_WGSL}`,
      body: `indices[indicesOffset + index] = index;
  let accepted = pairKeys[pairKeysOffset + index] != NO_MATCH;
  ${flags ? 'flags[flagsOffset + index] = select(0u, 1u, accepted);' : ''}
  segmentKeys[segmentKeysOffset + index] = 0u;
  startHighKeys[startHighKeysOffset + index] = 0u;
  startLowKeys[startLowKeysOffset + index] = 0u;
  if (accepted) {
    let scoreBase = scoresOffset + index * SCORE_WORDS;
    segmentKeys[segmentKeysOffset + index] = candidatePairs[candidatePairsOffset + 2u * index];
    startHighKeys[startHighKeysOffset + index] = orderedFloat(scores[scoreBase]);
    startLowKeys[startLowKeysOffset + index] = orderedFloat(scores[scoreBase + 1u]);
  }`
    })
  );

  if (stationEvidence) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-path-candidate-stations`,
        operation: OPERATION,
        variant: 'path-candidate-stations',
        invocationCount: candidateCapacity,
        bindings: [
          getWGSLKernelBinding('candidatePairs', candidatePairs),
          getWGSLKernelBinding('pairKeys', pairKeys),
          getWGSLKernelBinding('sourceSegments', sourceSegments),
          getWGSLKernelBinding('targetSegments', targetSegments),
          getWGSLKernelBinding('scores', scores),
          getWGSLKernelBinding('stationEvidence', stationEvidence, 'read_write')
        ],
        modules: [fp64arithmetic],
        declarations: `${CONFLATION_SCORE_WGSL}
const STATION_WORDS: u32 = ${TOPOLOGY_STATION_WORDS}u;`,
        // Compare local projected stations within a source segment without rounded line measures.
        body: `if (pairKeys[pairKeysOffset + index] == NO_MATCH) { return; }
  let pairBase = candidatePairsOffset + 2u * index;
  let sourceBase = sourceSegmentsOffset + candidatePairs[pairBase + 1u] * SEGMENT_WORDS;
  let targetBase = targetSegmentsOffset + candidatePairs[pairBase] * SEGMENT_WORDS;
  let sourceStart = vec2f(bitcast<f32>(sourceSegments[sourceBase]), bitcast<f32>(sourceSegments[sourceBase + 1u]));
  let sourceEnd = vec2f(bitcast<f32>(sourceSegments[sourceBase + 2u]), bitcast<f32>(sourceSegments[sourceBase + 3u]));
  let targetStart = vec2f(bitcast<f32>(targetSegments[targetBase]), bitcast<f32>(targetSegments[targetBase + 1u]));
  let targetEnd = vec2f(bitcast<f32>(targetSegments[targetBase + 2u]), bitcast<f32>(targetSegments[targetBase + 3u]));
  let sourceDelta = subtractPosition(sourceEnd, sourceStart);
  let signedDot = projectAlong(sourceDelta, subtractPosition(targetEnd, targetStart));
  let reverse = stationLess(signedDot, STATION_ZERO);
  let alongFirst = projectAlong(sourceDelta, subtractPosition(targetStart, sourceStart));
  let alongSecond = projectAlong(sourceDelta, subtractPosition(targetEnd, sourceStart));
  let scoreBase = scoresOffset + index * SCORE_WORDS;
  let first = interpolateStation(alongFirst, alongSecond, vec2f(scores[scoreBase], scores[scoreBase + 1u]));
  let second = interpolateStation(alongFirst, alongSecond, vec2f(scores[scoreBase + 2u], scores[scoreBase + 3u]));
  let destination = stationEvidenceOffset + index * STATION_WORDS;
  stationEvidence[destination] = select(0u, 1u, reverse);
  stationEvidence[destination + 1u] = bitcast<u32>(select(first.x, -first.x, reverse));
  stationEvidence[destination + 2u] = bitcast<u32>(select(first.y, -first.y, reverse));
  stationEvidence[destination + 3u] = bitcast<u32>(select(second.x, -second.x, reverse));
  stationEvidence[destination + 4u] = bitcast<u32>(select(second.y, -second.y, reverse));`
      })
    );
  }

  if (segmentPairs && flags) {
    nodes.push(
      ...getConflationPairPublicationNodes(
        graph,
        id,
        segmentPairs,
        candidatePairs,
        scores,
        indices,
        flags
      )
    );
  }
  const order = createStableLexicographicIndexSortNodes(graph, {
    id: `${id}-interval-order`,
    operation: OPERATION,
    indices,
    indicesAreIdentity: true,
    keys: [
      {view: pairKeys},
      {
        view: segmentKeys,
        keyBits: getSortKeyBits(targetSegments.length / CONFLATION_SEGMENT_WORDS - 1)
      },
      {view: startHighKeys},
      {view: startLowKeys}
    ]
  });
  nodes.push(...order.nodes);
  const {aggregates, orderedSegments, upperEnds} = appendConflationCoverageNodes(
    graph,
    nodes,
    id,
    order.sortedPrimaryKeys,
    order.sortedIndices,
    segmentKeys,
    scores
  );
  nodes.push(
    ...getConflationWinnerNodes(
      graph,
      props,
      order.sortedPrimaryKeys,
      order.sortedIndices,
      aggregates,
      orderedSegments,
      upperEnds,
      scores,
      featureUnresolved,
      stationEvidence
    )
  );
  return nodes;
}

/**
 * For sorted intervals, the newly covered length is the part past the maximum of preceding
 * ends in the same target segment. Then a fixed-order inclusive tree combines all segments
 * belonging to the same (target feature, source feature) pair.
 */
function appendConflationCoverageNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  sortedKeys: GraphDataView<'uint32'>,
  sortedIndices: GraphDataView<'uint32'>,
  segmentKeys: GraphDataView<'uint32'>,
  scores: GraphDataView<'float32'>
) {
  const capacity = sortedKeys.length;
  const orderedSegments = createTransientView(
    graph,
    `${id}-ordered-segments`,
    'uint32x2',
    capacity
  );
  const upperFirst = createTransientView(graph, `${id}-upper-first`, 'uint32x2', capacity);
  const upperSecond = createTransientView(graph, `${id}-upper-second`, 'uint32x2', capacity);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-ordered-ends`,
      operation: OPERATION,
      variant: 'ordered-ends',
      invocationCount: capacity,
      bindings: [
        getWGSLKernelBinding('sortedKeys', sortedKeys),
        getWGSLKernelBinding('sortedIndices', sortedIndices),
        getWGSLKernelBinding('segmentKeys', segmentKeys),
        getWGSLKernelBinding('scores', scores),
        getWGSLKernelBinding('orderedSegments', orderedSegments, 'read_write'),
        getWGSLKernelBinding('upperEnds', upperFirst, 'read_write')
      ],
      declarations: `${CONFLATION_MISSING_WGSL}\n${SCORE_DECLARATION}\n${CONFLATION_STATION_ORDER_WGSL}`,
      body: `let segmentBase = orderedSegmentsOffset + 2u * index;
  orderedSegments[segmentBase] = NO_MATCH;
  orderedSegments[segmentBase + 1u] = sortedKeys[sortedKeysOffset + index];
  let upperBase = upperEndsOffset + 2u * index;
  upperEnds[upperBase] = 0u;
  upperEnds[upperBase + 1u] = 0u;
  if (sortedKeys[sortedKeysOffset + index] == NO_MATCH) { return; }
  let original = sortedIndices[sortedIndicesOffset + index];
  orderedSegments[segmentBase] = segmentKeys[segmentKeysOffset + original];
  let scoreBase = scoresOffset + original * SCORE_WORDS;
  let upper = orderedStation(vec2f(scores[scoreBase + 2u], scores[scoreBase + 3u]));
  upperEnds[upperBase] = upper.y;
  upperEnds[upperBase + 1u] = upper.x;`
    })
  );
  const sameSegment = /* wgsl */ `fn sameSegment(first: u32, second: u32) -> bool {
  return sortedKeys[sortedKeysOffset + first] == sortedKeys[sortedKeysOffset + second] &&
    orderedSegments[orderedSegmentsOffset + 2u * first] == orderedSegments[orderedSegmentsOffset + 2u * second];
}`;
  let upperInput = upperFirst;
  let upperOutput = upperSecond;
  for (let stride = 1; stride < capacity; stride *= 2) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prefix-end-${stride}`,
        operation: OPERATION,
        variant: 'prefix-end',
        invocationCount: capacity,
        bindings: [
          getWGSLKernelBinding('sortedKeys', sortedKeys),
          getWGSLKernelBinding('orderedSegments', orderedSegments),
          getWGSLKernelBinding('inputEnds', upperInput),
          getWGSLKernelBinding('outputEnds', upperOutput, 'read_write')
        ],
        declarations: `override STRIDE: u32;\n${sameSegment}`,
        constants: {STRIDE: stride},
        body: `let base = inputEndsOffset + 2u * index;
  var upperEnd = vec2u(inputEnds[base + 1u], inputEnds[base]);
  if (index >= STRIDE && sameSegment(index, index - STRIDE)) {
    let previous = base - 2u * STRIDE;
    let earlier = vec2u(inputEnds[previous + 1u], inputEnds[previous]);
    if (upperEnd.x < earlier.x || (upperEnd.x == earlier.x && upperEnd.y < earlier.y)) {
      upperEnd = earlier;
    }
  }
  let destination = outputEndsOffset + 2u * index;
  outputEnds[destination] = upperEnd.y;
  outputEnds[destination + 1u] = upperEnd.x;`
      })
    );
    [upperInput, upperOutput] = [upperOutput, upperInput];
  }

  const aggregateFirst = createTransientView(graph, `${id}-coverage-first`, 'float32x3', capacity);
  const aggregateSecond = createTransientView(
    graph,
    `${id}-coverage-second`,
    'float32x3',
    capacity
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-new-coverage`,
      operation: OPERATION,
      variant: 'new-coverage',
      invocationCount: capacity,
      bindings: [
        getWGSLKernelBinding('sortedKeys', sortedKeys),
        getWGSLKernelBinding('sortedIndices', sortedIndices),
        getWGSLKernelBinding('orderedSegments', orderedSegments),
        getWGSLKernelBinding('scores', scores),
        getWGSLKernelBinding('upperEnds', upperInput),
        getWGSLKernelBinding('coverage', aggregateFirst, 'read_write')
      ],
      modules: [fp64arithmetic],
      declarations: `${CONFLATION_MISSING_WGSL}\n${SCORE_DECLARATION}\n${sameSegment}\n${CONFLATION_STATION_MATH_WGSL}`,
      body: `let base = coverageOffset + 3u * index;
  if (sortedKeys[sortedKeysOffset + index] == NO_MATCH) {
    coverage[base] = 0.0;
    coverage[base + 1u] = 0.0;
    coverage[base + 2u] = 0.0;
    return;
  }
  let original = sortedIndices[sortedIndicesOffset + index];
  let scoreBase = scoresOffset + original * SCORE_WORDS;
  var lower = vec2f(scores[scoreBase], scores[scoreBase + 1u]);
  if (index > 0u && sameSegment(index, index - 1u)) {
    let previous = upperEndsOffset + 2u * (index - 1u);
    let earlier = vec2f(fromOrderedFloat(upperEnds[previous + 1u]), fromOrderedFloat(upperEnds[previous]));
    if (stationLess(lower, earlier)) { lower = earlier; }
  }
  let upper = vec2f(scores[scoreBase + 2u], scores[scoreBase + 3u]);
  coverage[base] = stationSpan(lower, upper) * scores[scoreBase + 9u];
  coverage[base + 1u] = scores[scoreBase + 4u];
  coverage[base + 2u] = scores[scoreBase + 5u];`
    })
  );
  let aggregateInput = aggregateFirst;
  let aggregateOutput = aggregateSecond;
  for (let stride = 1; stride < capacity; stride *= 2) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prefix-coverage-${stride}`,
        operation: OPERATION,
        variant: 'prefix-coverage',
        invocationCount: capacity,
        bindings: [
          getWGSLKernelBinding('sortedKeys', sortedKeys),
          getWGSLKernelBinding('inputCoverage', aggregateInput),
          getWGSLKernelBinding('outputCoverage', aggregateOutput, 'read_write')
        ],
        declarations: 'override STRIDE: u32;',
        constants: {STRIDE: stride},
        body: `let base = inputCoverageOffset + 3u * index;
  var covered = inputCoverage[base];
  var minimumMeasure = inputCoverage[base + 1u];
  var maximumMeasure = inputCoverage[base + 2u];
  if (index >= STRIDE && sortedKeys[sortedKeysOffset + index] == sortedKeys[sortedKeysOffset + index - STRIDE]) {
    let previous = base - 3u * STRIDE;
    covered += inputCoverage[previous];
    minimumMeasure = min(minimumMeasure, inputCoverage[previous + 1u]);
    maximumMeasure = max(maximumMeasure, inputCoverage[previous + 2u]);
  }
  let destination = outputCoverageOffset + 3u * index;
  outputCoverage[destination] = covered;
  outputCoverage[destination + 1u] = minimumMeasure;
  outputCoverage[destination + 2u] = maximumMeasure;`
      })
    );
    [aggregateInput, aggregateOutput] = [aggregateOutput, aggregateInput];
  }
  return {aggregates: aggregateInput, orderedSegments, upperEnds: upperInput};
}

function getConflationWinnerNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: AssignmentStages,
  sortedKeys: GraphDataView<'uint32'>,
  sortedIndices: GraphDataView<'uint32'>,
  aggregates: GraphDataView<'float32x3'>,
  orderedSegments: GraphDataView<'uint32x2'>,
  upperEnds: GraphDataView<'uint32x2'>,
  scores: GraphDataView<'float32'>,
  featureUnresolved: GraphDataView<'uint32'>,
  stationEvidence?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const {id, targetFeatureCount, targetSegments, candidatePairs, assignmentRows: results} = props;
  const winningScore = createTransientView(
    graph,
    `${id}-winning-score`,
    'uint32',
    targetFeatureCount
  );
  const maximumDeviations = createTransientView(
    graph,
    `${id}-maximum-deviations`,
    'uint32',
    targetFeatureCount
  );
  const winningRow = createTransientView(graph, `${id}-winning-row`, 'uint32', targetFeatureCount);
  const common: Pick<
    WGSLKernelProps<Parameters>,
    'operation' | 'invocationCount' | 'declarations'
  > = {
    operation: OPERATION,
    invocationCount: sortedKeys.length,
    declarations: `const CANDIDATE_CAPACITY: u32 = ${sortedKeys.length}u;\n${CONFLATION_FEATURE_TAIL_WGSL}`
  };
  const eligibleTail = /* wgsl */ `let key = sortedKeys[sortedKeysOffset + index];
  if (!isFeaturePairTail(index, key)) { return; }
  let lengthBits = bitcast<u32>(aggregates[aggregatesOffset + 3u * index]);
  if (lengthBits == 0u) { return; }
  let targetFeature = key >> 16u;`;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-clear-winners`,
      operation: OPERATION,
      variant: 'clear-winners',
      invocationCount: targetFeatureCount,
      bindings: [
        getWGSLKernelBinding('winningScore', winningScore, 'read_write'),
        getWGSLKernelBinding('winningRow', winningRow, 'read_write'),
        getWGSLKernelBinding('maximumDeviations', maximumDeviations, 'read_write')
      ],
      declarations: CONFLATION_MISSING_WGSL,
      body: `winningScore[winningScoreOffset + index] = 0u;
  winningRow[winningRowOffset + index] = NO_MATCH;
  maximumDeviations[maximumDeviationsOffset + index] = 0u;`
    }),
    createWGSLKernelNode(graph, {
      ...common,
      id: `${id}-greatest-length`,
      variant: 'greatest-length',
      bindings: [
        getWGSLKernelBinding('sortedKeys', sortedKeys),
        getWGSLKernelBinding('aggregates', aggregates),
        getWGSLKernelBinding('winningScore', winningScore, 'atomic')
      ],
      body: `${eligibleTail}
  atomicMax(&winningScore[winningScoreOffset + targetFeature], lengthBits);`
    }),
    createWGSLKernelNode(graph, {
      ...common,
      id: `${id}-break-ties`,
      variant: 'break-ties',
      bindings: [
        getWGSLKernelBinding('sortedKeys', sortedKeys),
        getWGSLKernelBinding('aggregates', aggregates),
        getWGSLKernelBinding('winningScore', winningScore),
        getWGSLKernelBinding('winningRow', winningRow, 'atomic')
      ],
      // Feature-pair group tails are in ascending source feature order within each target feature.
      body: `${eligibleTail}
  if (lengthBits == winningScore[winningScoreOffset + targetFeature]) {
    atomicMin(&winningRow[winningRowOffset + targetFeature], index);
  }`
    }),
    ...(props.topologyStage && stationEvidence && props.candidateTruncated
      ? getConflationTopologyNodes(graph, id, props.topologyStage, {
          sortedKeys,
          sortedIndices,
          aggregates,
          candidatePairs,
          candidateTruncated: props.candidateTruncated,
          targetSegments,
          stationEvidence,
          scores,
          winningRow,
          featureUnresolved
        })
      : []),
    createConflationDeviationNode(graph, {
      id,
      sortedKeys,
      sortedIndices,
      orderedSegments,
      upperEnds,
      scores,
      winningRow,
      maximumDeviations,
      featureUnresolved
    }),
    ...new GPUReduction({
      id: `${id}-total-unresolved`,
      input: featureUnresolved,
      output: props.unresolvedCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-gather-assignment`,
      operation: OPERATION,
      variant: 'gather-assignment',
      invocationCount: targetFeatureCount,
      bindings: [
        getWGSLKernelBinding('winningRow', winningRow),
        getWGSLKernelBinding('sortedKeys', sortedKeys),
        getWGSLKernelBinding('sortedIndices', sortedIndices),
        getWGSLKernelBinding('aggregates', aggregates),
        getWGSLKernelBinding('candidatePairs', candidatePairs),
        getWGSLKernelBinding('targetSegments', targetSegments),
        getWGSLKernelBinding('maximumDeviations', maximumDeviations),
        getWGSLKernelBinding('results', results, 'read_write')
      ],
      declarations: `${RESULT_DECLARATIONS}
const SEGMENT_WORDS: u32 = ${CONFLATION_SEGMENT_WORDS}u;`,
      body: `let winner = winningRow[winningRowOffset + index];
  if (winner == NO_MATCH) { writeMissing(index); return; }
  let key = sortedKeys[sortedKeysOffset + winner];
  let aggregate = aggregatesOffset + 3u * winner;
  let original = sortedIndices[sortedIndicesOffset + winner];
  let vertexRow = candidatePairs[candidatePairsOffset + 2u * original];
  let lineLength = bitcast<f32>(targetSegments[targetSegmentsOffset + vertexRow * SEGMENT_WORDS + 5u]);
  let coverage = aggregates[aggregate];
  let base = resultsOffset + index * RESULT_WORDS;
  results[base] = key & 0xffffu;
  results[base + 1u] = bitcast<u32>(coverage);
  results[base + 2u] = bitcast<u32>(clamp(coverage / lineLength, 0.0, 1.0));
  results[base + 3u] = bitcast<u32>(aggregates[aggregate + 1u]);
  results[base + 4u] = bitcast<u32>(aggregates[aggregate + 2u]);
  results[base + 5u] = maximumDeviations[maximumDeviationsOffset + index];`
    })
  ];
}

export function writeEmptyConflationResults<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  results: GraphDataView<'uint32'>,
  featureCount: number
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-empty-assignment`,
    operation: OPERATION,
    variant: 'empty-assignment',
    invocationCount: featureCount,
    bindings: [getWGSLKernelBinding('results', results, 'read_write')],
    declarations: RESULT_DECLARATIONS,
    body: 'writeMissing(index);'
  });
}

export function publishConflationFeatures<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  results: GraphDataView<'uint32'>,
  props: GPULinearNetworkConflationProps
): GPUCommandNode<Parameters>[] {
  const {output, sourceAttribute} = props;
  const featureCount = props.target.lineOffsets.length - 1;
  const declarations = `${CONFLATION_MISSING_WGSL}
const RESULT_WORDS: u32 = ${CONFLATION_RESULT_WORDS}u;`;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-publish-features`,
      operation: OPERATION,
      variant: 'publish-features',
      invocationCount: featureCount,
      bindings: [
        getWGSLKernelBinding('results', results),
        getWGSLKernelBinding('matchedSourceRows', output.matchedSourceRows, 'read_write'),
        getWGSLKernelBinding('matchedLength', output.matchedLength, 'read_write'),
        getWGSLKernelBinding('coveredFraction', output.coveredFraction, 'read_write'),
        getWGSLKernelBinding('matchedSourceInterval', output.matchedSourceInterval, 'read_write'),
        getWGSLKernelBinding('maximumDeviation', output.maximumDeviation, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      declarations,
      body: `let base = resultsOffset + index * RESULT_WORDS;
  let sourceRow = results[base];
  matchedSourceRows[matchedSourceRowsOffset + index] = sourceRow;
  matchedLength[matchedLengthOffset + index] = bitcast<f32>(results[base + 1u]);
  coveredFraction[coveredFractionOffset + index] = bitcast<f32>(results[base + 2u]);
  matchedSourceInterval[matchedSourceIntervalOffset + 2u * index] = bitcast<f32>(results[base + 3u]);
  matchedSourceInterval[matchedSourceIntervalOffset + 2u * index + 1u] = bitcast<f32>(results[base + 4u]);
  maximumDeviation[maximumDeviationOffset + index] = bitcast<f32>(results[base + 5u]);
  validity[validityOffset + index] = select(1u, 0u, sourceRow == NO_MATCH);`
    })
  ];
  if (output.attribute && sourceAttribute) {
    const missing =
      output.attribute.format === 'uint32'
        ? 'NO_MATCH'
        : 'bitcast<f32>(MISSING_FLOAT_BITS | (index & 0u))';
    // An empty source column has no binding. The dense target column still receives no-data.
    const hasSourceValues = sourceAttribute.length > 0;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-transfer-attribute`,
        operation: OPERATION,
        variant: 'transfer-attribute',
        invocationCount: featureCount,
        bindings: [
          ...(hasSourceValues
            ? [
                getWGSLKernelBinding('results', results),
                getWGSLKernelBinding('sourceAttribute', sourceAttribute)
              ]
            : []),
          getWGSLKernelBinding('attributeOutput', output.attribute, 'read_write')
        ],
        declarations,
        body: `var value = ${missing};
  ${
    hasSourceValues
      ? `let sourceRow = results[resultsOffset + index * RESULT_WORDS];
  if (sourceRow != NO_MATCH) { value = sourceAttribute[sourceAttributeOffset + sourceRow]; }`
      : ''
  }
  attributeOutput[attributeOutputOffset + index] = value;`
      })
    );
  }
  return nodes;
}

function getConflationPairPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPULinearNetworkConflationPairOutput,
  candidatePairs: GraphDataView<'uint32x2'>,
  scores: GraphDataView<'float32'>,
  indices: GraphDataView<'uint32'>,
  flags: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const {
    status,
    targetSegmentRows,
    sourceSegmentRows,
    overlapLength,
    directionAgreement,
    maximumDeviation
  } = output;
  const compacted = createTransientView(
    graph,
    `${id}-compacted-pair-indices`,
    'uint32',
    indices.length
  );
  const pairCapacity = targetSegmentRows.length;
  return [
    ...new GPUCompaction({
      id: `${id}-accepted-pairs`,
      input: indices,
      flags,
      output: compacted,
      count: status.requiredCount
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-pair-count`,
      operation: OPERATION,
      variant: 'pair-count',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('requiredCount', status.requiredCount),
        getWGSLKernelBinding('count', status.count, 'read_write'),
        getWGSLKernelBinding('overflow', status.overflow, 'read_write')
      ],
      declarations: `const PAIR_CAPACITY: u32 = ${pairCapacity}u;`,
      body: `let total = requiredCount[requiredCountOffset];
  count[countOffset] = min(total, PAIR_CAPACITY);
  overflow[overflowOffset] = select(0u, 1u, total > PAIR_CAPACITY);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-pair-rows`,
      operation: OPERATION,
      variant: 'publish-pair-rows',
      invocationCount: pairCapacity,
      bindings: [
        getWGSLKernelBinding('count', status.count),
        getWGSLKernelBinding('compacted', compacted),
        getWGSLKernelBinding('candidatePairs', candidatePairs),
        getWGSLKernelBinding('targetSegmentRows', targetSegmentRows, 'read_write'),
        getWGSLKernelBinding('sourceSegmentRows', sourceSegmentRows, 'read_write')
      ],
      body: `if (index >= count[countOffset]) { return; }
  let original = compacted[compactedOffset + index];
  let base = candidatePairsOffset + 2u * original;
  targetSegmentRows[targetSegmentRowsOffset + index] = candidatePairs[base];
  sourceSegmentRows[sourceSegmentRowsOffset + index] = candidatePairs[base + 1u];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-pair-scores`,
      operation: OPERATION,
      variant: 'publish-pair-scores',
      invocationCount: pairCapacity,
      bindings: [
        getWGSLKernelBinding('count', status.count),
        getWGSLKernelBinding('compacted', compacted),
        getWGSLKernelBinding('scores', scores),
        getWGSLKernelBinding('overlapLength', overlapLength, 'read_write'),
        getWGSLKernelBinding('directionAgreement', directionAgreement, 'read_write'),
        getWGSLKernelBinding('maximumDeviation', maximumDeviation, 'read_write')
      ],
      declarations: SCORE_DECLARATION,
      body: `if (index >= count[countOffset]) { return; }
  let original = compacted[compactedOffset + index];
  let base = scoresOffset + original * SCORE_WORDS;
  overlapLength[overlapLengthOffset + index] = scores[base + 10u];
  maximumDeviation[maximumDeviationOffset + index] = max(abs(scores[base + 6u]), abs(scores[base + 7u]));
  directionAgreement[directionAgreementOffset + index] = scores[base + 8u];`
    })
  ];
}
