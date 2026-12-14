// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSimilaritySearch} from '@luma.gl/graph/gpu-vector-search';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  captureGraphCommandNodes,
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GET_QUIET_NAN_SEEDED_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createRasterEmbeddingMatrix,
  MAXIMUM_RASTER_EMBEDDING_DIMENSIONS
} from '../../raster-embeddings/raster-embedding-common';
import type {GPUModelTensorLayout} from '../model-capability';
import {
  MODEL_TENSOR_WORKGROUP_SIZE,
  validateModelTensorScratch,
  validateModelTensorView
} from '../model-tensor-kernels';
import {getTensorElementCount, type GPUModelTensorGeometry} from '../model-tensor-parameters';
import {MASK_DECODER_ID} from './mask-decode-parameters';

/**
 * Packed inputs for the opt-in float32 nearest-class-mean mask path. Views and dimensions are
 * compile-time. Their contents, including class availability, are read on each submission.
 * Missing class means are excluded from ranking and normalization without shifting class IDs.
 * The inclusive component limit is float32(2^62 * sqrt(3 / dimensions)) in absolute value.
 * A nonfinite or out-of-range embedding, no available means, a finite available mean outside
 * the component limit, or an accumulated float32 squared distance above 2^125 yields NoData.
 * Float32 accumulation can round distinct distances to a tie.
 */
export type GPUModelMaskDecoderNearestClassMean = {
  /** Number of components per embedding and class mean, from 1 to 1024. */
  dimensions: number;
  /** Float32 rows in full prediction-grid order, one per cell, components contiguous. */
  embeddings: GraphDataView<'float32'>;
  /** Float32 rows in model.output.classNames order, components contiguous. */
  classMeans: GraphDataView<'float32'>;
  /** One word per class. Zero excludes a mean, as does any nonfinite component. */
  classMeanValidity?: GraphDataView<'uint32'>;
};

// One dataset tile on WebGPU (at most 32 * 1024 float32s), up to two query tiles
// (inputs/results each fit a full binding; search reserves an alignment prefix). Allow one
// initialization per query tile, a dataset preparation, two passes per tile pair, a component
// preflight, and a scatter.
export const MASK_MEAN_COMMAND_NODE_ALLOWANCE = 9;
// The published squared-distance search binds two matrices, two metadata views and three outputs.
export const MASK_MEAN_STORAGE_BINDING_COUNT = 7;

// Finite missing-class logits survive the all-finite affine mapper. Even with interpolation
// roundoff, the separator lies far below every usable logit, and missing classes have zero
// float32 softmax weight. In a NoData cell, use NaN to trigger the existing invalid-pixel path.
const MISSING_MEAN_LOGIT_WGSL = '-0x1.8p125f';
const MAXIMUM_MEAN_DISTANCE_WGSL = '0x1p125f';
export const MISSING_MEAN_LOGIT_SEPARATOR_WGSL = '-0x1.4p125f';

export function validateMaskMeanInputs(
  id: string,
  input: GPUModelMaskDecoderNearestClassMean,
  predictionCellCount: number,
  classCount: number
): Readonly<GPUModelMaskDecoderNearestClassMean> {
  validateRequirement(
    id,
    typeof input === 'object' && input !== null,
    'nearestClassMean must supply embeddings, classMeans and dimensions'
  );
  const props = captureConstructionFields(input, [
    'dimensions',
    'embeddings',
    'classMeans',
    'classMeanValidity'
  ]);
  const {dimensions, embeddings, classMeans, classMeanValidity} = props;
  validateCapacity(
    id,
    'nearestClassMean.dimensions',
    dimensions,
    1,
    MAXIMUM_RASTER_EMBEDDING_DIMENSIONS
  );
  const embeddingElementCount = getTensorElementCount(
    id,
    'nearestClassMean.embeddings element count',
    predictionCellCount,
    1,
    dimensions
  );
  validateModelTensorView(
    id,
    'nearestClassMean.embeddings',
    embeddings,
    'float32',
    embeddingElementCount
  );
  validateModelTensorView(
    id,
    'nearestClassMean.classMeans',
    classMeans,
    'float32',
    classCount * dimensions
  );
  if (classMeanValidity !== undefined) {
    validateModelTensorView(
      id,
      'nearestClassMean.classMeanValidity',
      classMeanValidity,
      'uint32',
      classCount
    );
  }
  return props;
}

export function createMaskMeanLogitNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  geometry: GPUModelTensorGeometry,
  classCount: number,
  {
    nearestClassMean,
    layout
  }: {
    nearestClassMean: GPUModelMaskDecoderNearestClassMean;
    layout: GPUModelTensorLayout;
  }
) {
  const {embeddings, classMeans, classMeanValidity, dimensions} = nearestClassMean;
  const {predictionSize, predictionWordCount} = geometry;
  const predictionCellCount = predictionSize[0] * predictionSize[1];
  validateModelTensorScratch(id, graph.device, {
    'nearestClassMean prediction logits': predictionWordCount * Float32Array.BYTES_PER_ELEMENT,
    'nearestClassMean search scores': predictionWordCount * Float32Array.BYTES_PER_ELEMENT,
    'nearestClassMean search IDs': predictionWordCount * Uint32Array.BYTES_PER_ELEMENT,
    'nearestClassMean search counts and query validity':
      predictionCellCount * Uint32Array.BYTES_PER_ELEMENT,
    'nearestClassMean class validity and range flags': classCount * Uint32Array.BYTES_PER_ELEMENT
  });
  const scratchPrefix = `${id}-internal-class-mean`;
  const queryValidity = createTransientView(
    graph,
    `${scratchPrefix}-query-validity`,
    'uint32',
    predictionCellCount
  );
  const meanValidity = createTransientView(
    graph,
    `${scratchPrefix}-mean-validity`,
    'uint32',
    classCount
  );
  const unsafeMeans = createTransientView(
    graph,
    `${scratchPrefix}-unsafe-means`,
    'uint32',
    classCount
  );
  const matchIds = createTransientView(
    graph,
    `${scratchPrefix}-ids`,
    'uint32',
    predictionWordCount
  );
  const matchScores = createTransientView(
    graph,
    `${scratchPrefix}-scores`,
    'float32',
    predictionWordCount
  );
  const resultCounts = createTransientView(
    graph,
    `${scratchPrefix}-results`,
    'uint32',
    predictionCellCount
  );
  const candidateCounts = createTransientView(
    graph,
    `${scratchPrefix}-candidates`,
    'uint32',
    predictionCellCount
  );
  const predictions = createTransientView(
    graph,
    `${scratchPrefix}-logits`,
    'float32',
    predictionWordCount
  );
  const preflight = createWGSLKernelNode(graph, {
    id: `${id}-check-class-mean-components`,
    operation: MASK_DECODER_ID,
    variant: 'nearest-class-mean-component-range',
    invocationCount: Math.max(predictionCellCount, classCount),
    workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
    bindings: [
      getWGSLKernelBinding('embeddings', embeddings),
      getWGSLKernelBinding('classMeans', classMeans),
      ...(classMeanValidity ? [getWGSLKernelBinding('classMeanValidity', classMeanValidity)] : []),
      getWGSLKernelBinding('queryValidity', queryValidity, 'read_write'),
      getWGSLKernelBinding('meanValidity', meanValidity, 'read_write'),
      getWGSLKernelBinding('unsafeMeans', unsafeMeans, 'read_write')
    ],
    ...getMaskMeanPreflightKernel(
      predictionCellCount,
      classCount,
      dimensions,
      Boolean(classMeanValidity)
    )
  });
  const search = new GPUSimilaritySearch({
    id: `${scratchPrefix}-search`,
    dataset: createRasterEmbeddingMatrix(classMeans, classCount, dimensions, meanValidity),
    queries: createRasterEmbeddingMatrix(
      embeddings,
      predictionCellCount,
      dimensions,
      queryValidity
    ),
    outputIds: matchIds,
    outputScores: matchScores,
    resultCounts,
    candidateCounts,
    k: classCount,
    metric: 'squared-euclidean'
  });
  const nodes = [
    preflight,
    ...captureGraphCommandNodes(graph, () => search.addToGraph(graph)),
    createWGSLKernelNode(graph, {
      id: `${id}-scatter-class-mean-logits`,
      operation: MASK_DECODER_ID,
      variant: 'nearest-class-mean',
      invocationCount: predictionCellCount,
      workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
      bindings: [
        getWGSLKernelBinding('matchIds', matchIds),
        getWGSLKernelBinding('matchScores', matchScores),
        getWGSLKernelBinding('resultCounts', resultCounts),
        getWGSLKernelBinding('candidateCounts', candidateCounts),
        getWGSLKernelBinding('unsafeMeans', unsafeMeans),
        getWGSLKernelBinding('predictions', predictions, 'read_write')
      ],
      ...getMaskMeanScatterKernel(layout, predictionCellCount, classCount)
    })
  ];
  return {nodes, predictions};
}

function getMaskMeanPreflightKernel(
  predictionCellCount: number,
  classCount: number,
  dimensions: number,
  hasClassMeanValidity: boolean
) {
  // For component limit B, dimensions * (2B)^2 is about 3 * 2^126. Leave the
  // remaining quarter of float32 range for rounding in the published search.
  const componentLimit = Math.fround(2 ** 62 * Math.sqrt(3 / dimensions));
  return {
    declarations: /* wgsl */ `
const DIMENSIONS = ${dimensions}u;
const MAXIMUM_COMPONENT = ${componentLimit.toExponential()}f;
`,
    body: /* wgsl */ `
let rowStart = index * DIMENSIONS;
let maximumComponentBits = bitcast<u32>(MAXIMUM_COMPONENT);
if (index < ${predictionCellCount}u) {
  var largestComponent = 0u;
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let componentBits = bitcast<u32>(embeddings[embeddingsOffset + rowStart + dimension]);
    largestComponent = max(largestComponent, componentBits & 0x7fffffffu);
  }
  queryValidity[queryValidityOffset + index] = u32(largestComponent <= maximumComponentBits);
}
if (index < ${classCount}u) {
  var largestComponent = 0u;
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let componentBits = bitcast<u32>(classMeans[classMeansOffset + rowStart + dimension]);
    largestComponent = max(largestComponent, componentBits & 0x7fffffffu);
  }
  let available = largestComponent < 0x7f800000u${
    hasClassMeanValidity ? ' && classMeanValidity[classMeanValidityOffset + index] != 0u' : ''
  };
  let withinRange = largestComponent <= maximumComponentBits;
  meanValidity[meanValidityOffset + index] = u32(available && withinRange);
  unsafeMeans[unsafeMeansOffset + index] = u32(available && !withinRange);
}
`
  };
}

function getMaskMeanScatterKernel(
  layout: GPUModelTensorLayout,
  predictionCellCount: number,
  classCount: number
) {
  return {
    declarations: /* wgsl */ `
${GET_QUIET_NAN_SEEDED_WGSL}
const CLASS_COUNT = ${classCount}u;
fn predictionAddress(cell: u32, classIndex: u32) -> u32 {
  return predictionsOffset + ${
    layout === 'NHWC'
      ? 'cell * CLASS_COUNT + classIndex'
      : `classIndex * ${predictionCellCount}u + cell`
  };
}`,
    body: /* wgsl */ `
let resultCount = resultCounts[resultCountsOffset + index];
let candidateCount = candidateCounts[candidateCountsOffset + index];
let matchStart = index * CLASS_COUNT;
var valid = resultCount > 0u && resultCount == candidateCount;
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  valid = valid && unsafeMeans[unsafeMeansOffset + classIndex] == 0u;
}
if (valid) {
  // Admitted distances are finite, nonnegative and sorted ascending. Check the
  // largest accumulated score so every available class has the same tap support.
  let largestDistance = matchScores[matchScoresOffset + matchStart + resultCount - 1u];
  valid = (bitcast<u32>(largestDistance) & 0x7fffffffu) <= bitcast<u32>(${MAXIMUM_MEAN_DISTANCE_WGSL});
}
let fillValue = select(getQuietNaN(index), ${MISSING_MEAN_LOGIT_WGSL}, valid);
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  predictions[predictionAddress(index, classIndex)] = fillValue;
}
if (valid) {
  for (var rank = 0u; rank < resultCount; rank++) {
    let sortedAddress = matchStart + rank;
    let classIndex = matchIds[matchIdsOffset + sortedAddress];
    predictions[predictionAddress(index, classIndex)] = -matchScores[matchScoresOffset + sortedAddress];
  }
}
`
  };
}
