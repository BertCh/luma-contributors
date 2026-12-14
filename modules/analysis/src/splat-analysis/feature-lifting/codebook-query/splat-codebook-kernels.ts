// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSimilaritySearch, type GraphEmbeddingMatrix} from '@luma.gl/graph/gpu-vector-search';
import {captureGraphCommandNodes} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatCodebookEncodeProps} from './gpu-splat-codebook-encode';
import type {GPUSplatCodebookQueryProps} from './gpu-splat-codebook-query';
import {
  GPU_SPLAT_CODEBOOK_MISSING_INDEX,
  getSplatCodebookWordCount,
  type GPUSplatCodebookStatus
} from './splat-codebook-parameters';

const STATUS_DECLARATIONS = /* wgsl */ `
const LOCAL_LOSS_BIT: u32 = 1u;
const INPUT_INCOMPLETE_BIT: u32 = 2u;
const APPROXIMATION_BIT: u32 = 4u;`;

const CODE_DECLARATIONS = /* wgsl */ `
const MISSING_CODE: u32 = ${GPU_SPLAT_CODEBOOK_MISSING_INDEX}u;
override CODEBOOK_COUNT: u32;`;

const ELIGIBILITY_DECLARATIONS = /* wgsl */ `
override FEATURE_COUNT: u32;

fn isUsableEmbedding(vectorStart: u32) -> bool {
  var maximumMagnitude = 0u;
  // Bounded by GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT.
  for (var component = 0u; component < FEATURE_COUNT; component++) {
    maximumMagnitude = max(maximumMagnitude, vectors[vectorStart + component] & 0x7fffffffu);
  }
  // Unsigned magnitudes sort from zero through infinity and all NaNs. Require a normal
  // component so float32 denormal flushing cannot turn a nonzero norm into zero.
  return maximumMagnitude >= 0x00800000u && maximumMagnitude < 0x7f800000u;
}`;

type Stage = {
  id: string;
  operation: string;
  stageFlags: GraphDataView<'uint32'>;
};

type Embeddings = {
  vectors: GraphDataView<'float32'>;
  rowCount: number;
  eligibility: GraphDataView<'uint32'>;
};

export function getSplatCodebookEncodeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: GPUSplatCodebookEncodeProps & {id: string}
): GPUCommandNode<Parameters>[] {
  const {id, rowCount, featureCount, codebookCount, codebook, features, inputStatus, output} = plan;
  const stage = {
    id,
    operation: 'GPUSplatCodebookEncode',
    stageFlags: createTransientView(graph, `${id}-internal-stage-flags`, 'uint32', 1)
  };
  const codebookEligibility = createTransientView(
    graph,
    `${id}-internal-codebook-eligibility`,
    'uint32',
    codebookCount
  );
  const nodes = [
    createStatusInitialization(graph, stage, inputStatus?.complete, [
      inputStatus?.candidateOverflow,
      inputStatus?.precisionCullCount,
      inputStatus?.inputIncomplete,
      inputStatus?.approximation
    ]),
    createEligibilityNode(graph, stage, 'codebook', codebook, featureCount, codebookEligibility, {
      required: true
    })
  ];
  if (rowCount > 0) {
    const featureEligibility = createTransientView(
      graph,
      `${id}-internal-feature-eligibility`,
      'uint32',
      rowCount
    );
    nodes.push(
      createEligibilityNode(graph, stage, 'feature', features, featureCount, featureEligibility, {
        mask: plan.mask,
        validity: plan.validity,
        weightSum: plan.weightSum
      })
    );
    const matches = getTopCodebookMatches(
      graph,
      id,
      featureCount,
      {vectors: codebook, rowCount: codebookCount, eligibility: codebookEligibility},
      {vectors: features, rowCount, eligibility: featureEligibility}
    );
    nodes.push(
      ...matches.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-pack-codes`,
        operation: stage.operation,
        invocationCount: getSplatCodebookWordCount(rowCount),
        bindings: [
          getWGSLKernelBinding('matchIds', matches.ids),
          getWGSLKernelBinding('featureEligibility', featureEligibility),
          getWGSLKernelBinding('packedCodes', output.codes, 'read_write'),
          getWGSLKernelBinding('stageFlags', stage.stageFlags, 'atomic')
        ],
        declarations: /* wgsl */ `
${CODE_DECLARATIONS}
${STATUS_DECLARATIONS}
override ROW_COUNT: u32;

fn getSceneCode(sceneRow: u32) -> u32 {
  if (sceneRow >= ROW_COUNT) { return MISSING_CODE; }
  if (featureEligibility[featureEligibilityOffset + sceneRow] == 0u) { return MISSING_CODE; }
  let codeIndex = matchIds[matchIdsOffset + sceneRow];
  if (codeIndex < CODEBOOK_COUNT) { return codeIndex; }
  if ((atomicLoad(&stageFlags[stageFlagsOffset]) & LOCAL_LOSS_BIT) == 0u) {
    atomicOr(&stageFlags[stageFlagsOffset], LOCAL_LOSS_BIT);
  }
  return MISSING_CODE;
}`,
        constants: {ROW_COUNT: rowCount, CODEBOOK_COUNT: codebookCount},
        body: /* wgsl */ `
let evenRow = 2u * index;
let lowCode = getSceneCode(evenRow);
let highCode = getSceneCode(evenRow + 1u);
packedCodes[packedCodesOffset + index] = lowCode | (highCode << 16u);`
      })
    );
  }
  nodes.push(createStatusPublication(graph, stage, output.status));
  return nodes;
}

export function getSplatCodebookQueryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: GPUSplatCodebookQueryProps & {id: string}
): GPUCommandNode<Parameters>[] {
  const {id, rowCount, featureCount, codebookCount, codebook, codes, query, sourceIds} = plan;
  const {inputStatus, output} = plan;
  const stage = {
    id,
    operation: 'GPUSplatCodebookQuery',
    stageFlags: createTransientView(graph, `${id}-internal-stage-flags`, 'uint32', 1)
  };
  const codebookEligibility = createTransientView(
    graph,
    `${id}-internal-codebook-eligibility`,
    'uint32',
    codebookCount
  );
  const queryEligibility = createTransientView(
    graph,
    `${id}-internal-query-eligibility`,
    'uint32',
    1
  );
  const nodes = [
    createStatusInitialization(
      graph,
      stage,
      inputStatus?.complete,
      [inputStatus?.inputIncomplete],
      inputStatus?.approximation
    ),
    createEligibilityNode(graph, stage, 'codebook', codebook, featureCount, codebookEligibility, {
      required: true
    }),
    createEligibilityNode(graph, stage, 'query', query, featureCount, queryEligibility, {
      required: true
    })
  ];

  if (rowCount > 0) {
    // Cosine is symmetric. With the one query as the dataset, top-1 writes one score at each
    // codebook row, preserving direct lookup and avoiding a sort or a decoded scene matrix.
    const matches = getTopCodebookMatches(
      graph,
      id,
      featureCount,
      {vectors: query, rowCount: 1, eligibility: queryEligibility},
      {vectors: codebook, rowCount: codebookCount, eligibility: codebookEligibility}
    );
    nodes.push(
      ...matches.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-gather-scores`,
        operation: stage.operation,
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('packedCodes', codes),
          getWGSLKernelBinding('codebookScores', matches.scores),
          getWGSLKernelBinding('sourceIds', sourceIds),
          {...getWGSLKernelBinding('scores', output.scores, 'read_write'), type: 'u32'},
          getWGSLKernelBinding('validity', output.validity, 'read_write'),
          getWGSLKernelBinding('outputIds', output.sourceIds, 'read_write'),
          getWGSLKernelBinding('stageFlags', stage.stageFlags, 'atomic')
        ],
        declarations: `${CODE_DECLARATIONS}\n${STATUS_DECLARATIONS}\n${IS_FINITE_VALUE_WGSL}`,
        constants: {CODEBOOK_COUNT: codebookCount},
        body: /* wgsl */ `
let packedWord = packedCodes[packedCodesOffset + (index >> 1u)];
let codeIndex = (packedWord >> ((index & 1u) * 16u)) & MISSING_CODE;
outputIds[outputIdsOffset + index] = sourceIds[sourceIdsOffset + index];
var scoreWord = 0x7fc00000u;
var scoreValid = 0u;
if (codeIndex != MISSING_CODE) {
  if (codeIndex < CODEBOOK_COUNT) {
    let score = codebookScores[codebookScoresOffset + codeIndex];
    if (isFiniteValue(score)) {
      scoreWord = bitcast<u32>(clamp(score, -1.0, 1.0));
      scoreValid = 1u;
    }
  }
  // A bad query or codeword has already recorded local loss. Avoid contending on the flag
  // for an entire scene in that case. This also covers an unexpected unusable search score.
  if (scoreValid == 0u && (atomicLoad(&stageFlags[stageFlagsOffset]) & LOCAL_LOSS_BIT) == 0u) {
    atomicOr(&stageFlags[stageFlagsOffset], LOCAL_LOSS_BIT);
  }
}
scores[scoresOffset + index] = scoreWord;
validity[validityOffset + index] = scoreValid;`
      })
    );
  }
  nodes.push(createStatusPublication(graph, stage, output.status));
  return nodes;
}

function getTopCodebookMatches<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  featureCount: number,
  dataset: Embeddings,
  queries: Embeddings
) {
  const scratchPrefix = `${id}-internal`;
  const ids = createTransientView(graph, `${scratchPrefix}-match-ids`, 'uint32', queries.rowCount);
  const scores = createTransientView(
    graph,
    `${scratchPrefix}-match-scores`,
    'float32',
    queries.rowCount
  );
  const resultCounts = createTransientView(
    graph,
    `${scratchPrefix}-match-counts`,
    'uint32',
    queries.rowCount
  );
  const search = new GPUSimilaritySearch({
    id: `${scratchPrefix}-cosine`,
    dataset: getCodebookEmbeddingMatrix(dataset, featureCount),
    queries: getCodebookEmbeddingMatrix(queries, featureCount),
    outputIds: ids,
    outputScores: scores,
    resultCounts,
    k: 1,
    metric: 'cosine',
    tileSize: dataset.rowCount
  });
  return {ids, scores, nodes: captureGraphCommandNodes(graph, () => search.addToGraph(graph))};
}

function getCodebookEmbeddingMatrix(
  {vectors, rowCount, eligibility}: Embeddings,
  dimensions: number
): GraphEmbeddingMatrix {
  return {
    dimensions,
    rowCount,
    chunks: [
      {
        values: vectors,
        rowCount,
        rowStride: dimensions,
        byteOffset: vectors.byteOffset,
        sourceRowOffset: 0,
        validity: eligibility
      }
    ]
  };
}

function createEligibilityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  stage: Stage,
  name: string,
  vectors: GraphDataView<'float32'>,
  featureCount: number,
  eligibility: GraphDataView<'uint32'>,
  options: {
    required?: boolean;
    mask?: GraphDataView<'uint32'>;
    validity?: GraphDataView<'uint32'>;
    weightSum?: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const {required, mask, validity, weightSum} = options;
  return createWGSLKernelNode(graph, {
    id: `${stage.id}-validate-${name}`,
    operation: stage.operation,
    invocationCount: eligibility.length,
    bindings: [
      {...getWGSLKernelBinding('vectors', vectors), type: 'u32'},
      getWGSLKernelBinding('eligibility', eligibility, 'read_write'),
      ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
      ...(validity ? [getWGSLKernelBinding('validity', validity)] : []),
      ...(weightSum
        ? [{...getWGSLKernelBinding('weightSum', weightSum), type: 'u32' as const}]
        : []),
      ...(required ? [getWGSLKernelBinding('stageFlags', stage.stageFlags, 'atomic')] : [])
    ],
    declarations: `${ELIGIBILITY_DECLARATIONS}\n${required ? STATUS_DECLARATIONS : ''}`,
    constants: {FEATURE_COUNT: featureCount},
    body: /* wgsl */ `
let included = true
  ${mask ? '&& mask[maskOffset + index] != 0u' : ''}
  ${validity ? '&& validity[validityOffset + index] != 0u' : ''};
${weightSum ? 'let weightBits = weightSum[weightSumOffset + index];' : ''}
let visible = ${weightSum ? 'weightBits > 0u && weightBits < 0x7f800000u' : 'true'};
var usable = false;
if (included && visible) {
  usable = isUsableEmbedding(vectorsOffset + index * FEATURE_COUNT);
}
eligibility[eligibilityOffset + index] = u32(usable);
${required ? 'if (!usable) { atomicOr(&stageFlags[stageFlagsOffset], LOCAL_LOSS_BIT); }' : ''}`
  });
}

function createStatusInitialization<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  stage: Stage,
  complete: GraphDataView<'uint32'> | undefined,
  lossViews: readonly (GraphDataView<'uint32'> | undefined)[],
  approximation?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const lossBindings = lossViews.flatMap((view, index) =>
    view ? [getWGSLKernelBinding(`sourceLoss${index}`, view)] : []
  );
  return createWGSLKernelNode(graph, {
    id: `${stage.id}-initialize-status`,
    operation: stage.operation,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('stageFlags', stage.stageFlags, 'atomic'),
      ...(complete ? [getWGSLKernelBinding('sourceComplete', complete)] : []),
      ...lossBindings,
      ...(approximation ? [getWGSLKernelBinding('sourceApproximation', approximation)] : [])
    ],
    declarations: STATUS_DECLARATIONS,
    body: /* wgsl */ `
let inputIncomplete = false
  ${complete ? '|| sourceComplete[sourceCompleteOffset] != 1u' : ''}
  ${lossBindings.map(({name}) => `|| ${name}[${name}Offset] != 0u`).join(' ')};
let approximate = ${approximation ? 'sourceApproximation[sourceApproximationOffset] != 0u' : 'true'};
let flags = select(0u, INPUT_INCOMPLETE_BIT, inputIncomplete) |
  select(0u, APPROXIMATION_BIT, approximate);
atomicStore(&stageFlags[stageFlagsOffset], flags);`
  });
}

function createStatusPublication<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  stage: Stage,
  status: GPUSplatCodebookStatus
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${stage.id}-publish-status`,
    operation: stage.operation,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('stageFlags', stage.stageFlags),
      getWGSLKernelBinding('complete', status.complete, 'read_write'),
      getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'read_write'),
      getWGSLKernelBinding('approximation', status.approximation, 'read_write')
    ],
    declarations: STATUS_DECLARATIONS,
    body: /* wgsl */ `
let flags = stageFlags[stageFlagsOffset];
complete[completeOffset] = u32((flags & (LOCAL_LOSS_BIT | INPUT_INCOMPLETE_BIT)) == 0u);
inputIncomplete[inputIncompleteOffset] = u32((flags & INPUT_INCOMPLETE_BIT) != 0u);
approximation[approximationOffset] = u32((flags & APPROXIMATION_BIT) != 0u);`
  });
}
