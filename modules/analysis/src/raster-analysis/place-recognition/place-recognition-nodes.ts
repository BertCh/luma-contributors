// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUMatMul} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphBufferDescriptor,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSimilaritySearch, type GraphEmbeddingMatrix} from '@luma.gl/graph/gpu-vector-search';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {WGSLKernelProps} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {PlaceRecognitionPlan} from './gpu-place-recognition';
import {
  CENTER_BODY,
  COMMIT_BODY,
  COMMIT_DECLARATIONS,
  DATABASE_DECLARATIONS,
  FILTER_BODY,
  FRAME_INDEX_COMPARISON_DECLARATIONS,
  GATHER_FRAME_INDICES_BODY,
  getNormalizeBody,
  getPoolBody,
  getPrepareQueryBody,
  NORMALIZE_DECLARATIONS,
  POOL_DECLARATIONS,
  PUBLISH_STATUS_BODY,
  PUBLISH_STATUS_DECLARATIONS,
  WHITENING_SIGN_RECOVERY_BODY,
  WHITENING_SIGN_RECOVERY_DECLARATIONS
} from './place-recognition-kernels';
import {PLACE_RECOGNITION_WORKGROUP_SIZE, SEARCH_TILE_SIZE} from './place-recognition-parameters';

const binding = getWGSLKernelBinding;
const WORKGROUP_SIZE = PLACE_RECOGNITION_WORKGROUP_SIZE;
const OPERATION = 'GPUPlaceRecognition';

export function createPlaceRecognitionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: PlaceRecognitionPlan
): GPUCommandNode<Parameters>[] {
  const {
    id,
    patchCount,
    embeddingWidth,
    descriptorWidth,
    patches,
    parameters,
    frameStamp,
    whitening,
    database,
    output,
    resultCapacity
  } = plan;
  validateRequirement(
    id,
    graph === plan.graph,
    'parameters and all views must belong to the target graph'
  );
  const {device} = graph;
  validateRequirement(id, device.type === 'webgpu', 'device must support WebGPU compute');
  const {limits} = device;
  validateMaximumCount(
    id,
    'kernel workgroup width',
    WORKGROUP_SIZE,
    limits.maxComputeWorkgroupSizeX,
    'maxComputeWorkgroupSizeX'
  );
  // The optional published GPUMatMul uses a 16-by-16 tile with two float32 workgroup arrays.
  validateMaximumCount(
    id,
    'kernel workgroup invocations',
    whitening ? 256 : WORKGROUP_SIZE,
    limits.maxComputeInvocationsPerWorkgroup,
    'maxComputeInvocationsPerWorkgroup'
  );
  if (whitening) {
    validateMaximumCount(
      id,
      'whitening workgroup height',
      16,
      limits.maxComputeWorkgroupSizeY,
      'maxComputeWorkgroupSizeY'
    );
  }
  validateMaximumCount(
    id,
    'kernel workgroup storage bytes',
    whitening ? 2048 : WORKGROUP_SIZE * 12,
    limits.maxComputeWorkgroupStorageSize,
    'maxComputeWorkgroupStorageSize'
  );
  validateMaximumCount(
    id,
    'kernel storage bindings',
    8,
    limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  validateMaximumCount(
    id,
    'pooling dispatch workgroups',
    embeddingWidth,
    limits.maxComputeWorkgroupsPerDimension ** 3,
    'maxComputeWorkgroupsPerDimension cubed'
  );
  // Upstream search conservatively reserves a full storage-alignment prefix per metadata tile.
  const searchMetadataBytes = Math.min(database.capacity, SEARCH_TILE_SIZE) * 4 + 255;
  const queryActionWordCount = 4;
  const scratchBytes =
    Math.max(embeddingWidth, database.capacity, queryActionWordCount, resultCapacity) * 4;
  validateGPUStorageBindingByteLength(
    device,
    id,
    'patches, database, output and search scratch storage bindings',
    Math.max(plan.largestBindingByteLength, searchMetadataBytes, scratchBytes),
    'reduce patchCount, embeddingWidth or database.capacity'
  );
  validateMaximumCount(
    id,
    'input, output and scratch buffer bytes',
    Math.max(plan.largestBufferByteLength, scratchBytes),
    limits.maxBufferSize,
    'maxBufferSize'
  );

  const nodes: GPUCommandNode<Parameters>[] = [];
  const prefix = `${id}-internal`;
  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${prefix}-${name}`, format, length);
  function kernel(name: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        workgroupSize: WORKGROUP_SIZE,
        ...props
      })
    );
  }
  function normalize(
    name: string,
    source: GraphDataView<'float32'>,
    descriptor: GraphDataView<'float32'>,
    validity: GraphDataView<'uint32'>,
    sourceValidity?: GraphDataView<'uint32'>
  ) {
    kernel(name, {
      invocationCount: WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        binding('sourceDescriptor', source),
        binding('descriptor', descriptor, 'read_write'),
        binding('validity', validity, 'read_write'),
        ...(sourceValidity ? [binding('sourceValidity', sourceValidity)] : [])
      ],
      declarations: NORMALIZE_DECLARATIONS,
      constants: {DIMENSIONS: descriptor.length},
      body: getNormalizeBody(Boolean(sourceValidity))
    });
  }

  const pooled = scratch('pooled', 'float32', embeddingWidth);
  kernel('pool', {
    invocationCount: embeddingWidth * WORKGROUP_SIZE,
    guardIndex: false,
    bindings: [
      binding('patchEmbeddings', patches.embeddings),
      binding('parameters', parameters),
      ...(patches.validity ? [binding('patchValidity', patches.validity)] : []),
      binding('pooled', pooled, 'read_write')
    ],
    declarations: POOL_DECLARATIONS,
    constants: {PATCH_COUNT: patchCount, EMBEDDING_WIDTH: embeddingWidth},
    body: getPoolBody(Boolean(patches.validity))
  });
  if (whitening) {
    const normalized = scratch('pre-whitening', 'float32', embeddingWidth);
    const preWhiteningValidity = scratch('pre-whitening-validity', 'uint32', 1);
    const centered = scratch('centered', 'float32', embeddingWidth);
    const projected = scratch('projected', 'float32', descriptorWidth);
    normalize('normalize-pooled', pooled, normalized, preWhiteningValidity);
    kernel('center', {
      invocationCount: embeddingWidth,
      bindings: [
        binding('descriptor', normalized),
        binding('mean', whitening.mean),
        binding('centered', centered, 'read_write')
      ],
      body: CENTER_BODY
    });
    // A packed, row-major projection multiplied by one column of centered features.
    nodes.push(
      ...new GPUMatMul({
        id: `${prefix}-project`,
        left: whitening.matrix,
        right: centered,
        output: projected,
        m: descriptorWidth,
        k: embeddingWidth,
        n: 1
      }).getCommandNodes(graph)
    );
    kernel('recover-whitening-sign', {
      invocationCount: descriptorWidth,
      bindings: [
        binding('projectionMatrix', whitening.matrix),
        binding('centered', centered),
        binding('projected', projected, 'read_write')
      ],
      constants: {EMBEDDING_WIDTH: embeddingWidth},
      declarations: WHITENING_SIGN_RECOVERY_DECLARATIONS,
      body: WHITENING_SIGN_RECOVERY_BODY
    });
    normalize(
      'normalize-projection',
      projected,
      output.descriptor,
      output.validity,
      preWhiteningValidity
    );
  } else {
    normalize('normalize-pooled', pooled, output.descriptor, output.validity);
  }

  const queryAction = scratch('query-action', 'uint32', queryActionWordCount);
  const queryValidity = graph.createDataView(queryAction.buffer, {format: 'uint32', length: 1});
  const eligibility = scratch('eligibility', 'uint32', database.capacity);
  const chronologicalRanks = scratch('chronological-ranks', 'uint32', database.capacity);
  const rankedMatches = scratch('ranked-matches', 'uint32', resultCapacity);
  const databaseConstants = {DATABASE_CAPACITY: database.capacity};
  kernel('prepare-query', {
    invocationCount: 1,
    bindings: [
      binding('parameters', parameters),
      binding('frameStamp', frameStamp),
      binding('validity', output.validity),
      binding('databaseState', database.state),
      ...(patches.complete ? [binding('patchComplete', patches.complete)] : []),
      binding('queryAction', queryAction, 'read_write')
    ],
    declarations: FRAME_INDEX_COMPARISON_DECLARATIONS,
    constants: databaseConstants,
    body: getPrepareQueryBody(Boolean(patches.complete))
  });
  kernel('filter-database', {
    invocationCount: database.capacity,
    bindings: [
      binding('parameters', parameters),
      binding('frameStamp', frameStamp),
      binding('queryAction', queryAction),
      binding('databaseState', database.state),
      binding('frameIndices', database.frameIndices),
      binding('eligibility', eligibility, 'read_write'),
      binding('chronologicalRanks', chronologicalRanks, 'read_write')
    ],
    declarations: FRAME_INDEX_COMPARISON_DECLARATIONS,
    constants: databaseConstants,
    body: FILTER_BODY
  });

  const search = new GPUSimilaritySearch({
    id: `${prefix}-cosine`,
    dataset: getEmbeddingMatrix(
      database.descriptors,
      descriptorWidth,
      database.capacity,
      eligibility,
      chronologicalRanks
    ),
    queries: getEmbeddingMatrix(output.descriptor, descriptorWidth, 1, queryValidity),
    outputIds: rankedMatches,
    outputScores: output.similarity,
    resultCounts: output.status.count,
    candidateCounts: output.status.requiredCount,
    k: resultCapacity,
    metric: 'cosine',
    tileSize: SEARCH_TILE_SIZE
  });
  nodes.push(...declarePlaceRecognitionSearch(graph, search));
  kernel('gather-frame-indices', {
    invocationCount: resultCapacity,
    bindings: [
      binding('rankedMatches', rankedMatches),
      binding('queryAction', queryAction),
      binding('frameIndices', database.frameIndices),
      binding('resultIds', output.ids, 'read_write')
    ],
    declarations: DATABASE_DECLARATIONS,
    constants: databaseConstants,
    body: GATHER_FRAME_INDICES_BODY
  });
  kernel('publish-status', {
    invocationCount: 1,
    bindings: [
      binding('queryAction', queryAction),
      binding('resultCount', output.status.count),
      binding('requiredCount', output.status.requiredCount),
      binding('overflow', output.status.overflow, 'read_write'),
      binding('complete', output.status.complete, 'read_write')
    ],
    declarations: PUBLISH_STATUS_DECLARATIONS,
    constants: {RESULT_CAPACITY: resultCapacity},
    body: PUBLISH_STATUS_BODY
  });
  kernel('commit', {
    invocationCount: descriptorWidth,
    bindings: [
      binding('queryAction', queryAction),
      binding('complete', output.status.complete),
      binding('descriptor', output.descriptor),
      binding('parameters', parameters),
      binding('frameStamp', frameStamp),
      binding('databaseDescriptors', database.descriptors, 'read_write'),
      binding('frameIndices', database.frameIndices, 'read_write'),
      binding('databaseState', database.state, 'read_write')
    ],
    declarations: COMMIT_DECLARATIONS,
    constants: {...databaseConstants, DESCRIPTOR_WIDTH: descriptorWidth},
    body: COMMIT_BODY
  });
  return nodes;
}

function declarePlaceRecognitionSearch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  search: GPUSimilaritySearch
): GPUCommandNode<Parameters>[] {
  const previousFactory = Object.getOwnPropertyDescriptor(graph, 'createTransientBuffer');
  const createTransientBuffer = graph.createTransientBuffer.bind(graph);
  // Search binds handles returned by the factory. Retry a single colliding allocation while
  // retaining earlier handles and node declarations from the same synchronous search build.
  Object.defineProperty(graph, 'createTransientBuffer', {
    configurable: true,
    writable: true,
    value: (descriptor: GPUGraphBufferDescriptor) =>
      allocateScratchResource(descriptor.id, id => createTransientBuffer({...descriptor, id}))
  });
  try {
    return captureGraphCommandNodes(graph, () => search.addToGraph(graph));
  } finally {
    if (previousFactory) {
      Object.defineProperty(graph, 'createTransientBuffer', previousFactory);
    } else {
      Reflect.deleteProperty(graph, 'createTransientBuffer');
    }
  }
}

function getEmbeddingMatrix(
  values: GraphDataView<'float32'>,
  dimensions: number,
  rowCount: number,
  validity: GraphDataView<'uint32'>,
  sourceRowIds?: GraphDataView<'uint32'>
): GraphEmbeddingMatrix {
  return {
    dimensions,
    rowCount,
    chunks: [
      {
        values,
        rowCount,
        rowStride: dimensions,
        byteOffset: values.byteOffset,
        sourceRowOffset: 0,
        sourceRowIds,
        validity
      }
    ]
  };
}
