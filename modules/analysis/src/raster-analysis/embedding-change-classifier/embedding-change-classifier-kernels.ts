// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGroupAggregation, GPUHistogram} from '@luma.gl/graph/gpu-primitives';
import {GPURasterOtsuThreshold} from '@luma.gl/graph/gpu-raster';
import {GPUDenseNetwork, type GPUDenseNetworkLayout} from '../../analysis-core/dense-network/index';
import {
  createFixedPointClearNode,
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointAtomicAddWGSL,
  getFixedPointMagnitudeUnitExponent
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL, rasterBinding} from '../remote-sensing/raster-kernel-utils';
import {GPURasterEmbeddingChange} from '../raster-embeddings/gpu-raster-embedding-change';
import {RASTER_EMBEDDING_NO_LABEL} from '../raster-embeddings/raster-embedding-common';
import {
  EMBEDDING_CHANGE_HISTOGRAM_BIN_COUNT,
  EMBEDDING_CHANGE_ZONE_SCRATCH_BYTES,
  MAXIMUM_EMBEDDING_CHANGE_FIT_COMPONENT_MAGNITUDE
} from './embedding-change-classifier-parameters';
import type {
  GPURasterEmbeddingChangeClassifierModel,
  GPURasterEmbeddingChangeClassifierOutput,
  GPURasterEmbeddingChangeClassifierProps
} from './gpu-raster-embedding-change-classifier';

const OPERATION = 'GPURasterEmbeddingChangeClassifier';
const MISSING_LABEL = `${RASTER_EMBEDDING_NO_LABEL}u`;
const COSINE_DOMAIN = [0, 1] as const;

export function getEmbeddingChangeLearnedNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterEmbeddingChangeClassifierProps> & {
    model: Exclude<GPURasterEmbeddingChangeClassifierModel, {kind: 'cosine-otsu'}>;
  },
  layout: GPUDenseNetworkLayout
): GPUCommandNode<Parameters>[] {
  const {pixelCount, dimensions, before, after, beforeMask, afterMask, model, output} = props;
  const {inputWidth, outputWidth: classCount} = layout;
  const features = createTransientView(graph, `${id}-features`, 'float32', pixelCount * inputWidth);
  const usable = createTransientView(graph, `${id}-usable`, 'uint32', pixelCount);
  const logits = createTransientView(graph, `${id}-logits`, 'float32', pixelCount * classCount);
  const complete = createTransientView(graph, `${id}-dense-complete`, 'uint32', 1);
  const controls = createTransientView(
    graph,
    `${id}-dense-controls`,
    'float32',
    2 * layout.layers.length + 1
  );
  const fitLimit = MAXIMUM_EMBEDDING_CHANGE_FIT_COMPONENT_MAGNITUDE;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-features`,
      operation: OPERATION,
      variant: 'paired-features',
      invocationCount: pixelCount,
      bindings: [
        rasterBinding('before', before),
        rasterBinding('after', after),
        ...(beforeMask ? [rasterBinding('beforeMask', beforeMask)] : []),
        ...(afterMask ? [rasterBinding('afterMask', afterMask)] : []),
        rasterBinding('features', features, true),
        rasterBinding('usable', usable, true)
      ],
      declarations: RASTER_FINITE_WGSL,
      body: `
  const DIMENSIONS = ${dimensions}u;
  let sourceStart = index * DIMENSIONS;
  let featureStart = featuresOffset + index * (4u * DIMENSIONS);
  var valid = true ${beforeMask ? '&& beforeMask[beforeMaskOffset + index] != 0u' : ''}
    ${afterMask ? '&& afterMask[afterMaskOffset + index] != 0u' : ''};
  // Each invocation owns one pixel; all loops stay within the embedding dimension cap.
  if (valid) {
    for (var band = 0u; band < DIMENSIONS; band++) {
      let first = before[beforeOffset + sourceStart + band];
      let second = after[afterOffset + sourceStart + band];
      if (!finite(first) || !finite(second)) {
        valid = false;
        break;
      }
      ${
        model.kind === 'fit'
          ? `if (abs(first) > ${fitLimit}.0 || abs(second) > ${fitLimit}.0) {
        valid = false;
        break;
      }`
          : ''
      }
      let difference = abs(first - second);
      let product = first * second;
      if (!finite(difference) || !finite(product)) {
        valid = false;
        break;
      }
      features[featureStart + band] = first;
      features[featureStart + DIMENSIONS + band] = second;
      features[featureStart + 2u * DIMENSIONS + band] = difference;
      features[featureStart + 3u * DIMENSIONS + band] = product;
    }
  }
  if (!valid) {
    // Dense-network completeness is batch-wide. Invalid pixels must contribute finite rows.
    for (var component = 0u; component < 4u * DIMENSIONS; component++) {
      features[featureStart + component] = 0.0;
    }
  }
  usable[usableOffset + index] = select(0u, 1u, valid);`
    }),
    // Both supported activations ignore the control words. Declare and initialize a private view
    // to satisfy the shared dense-network interface; callers only supply model weights/biases.
    createFillNode(graph, {
      id: `${id}-initialize-controls`,
      operation: OPERATION,
      view: controls,
      type: 'f32',
      value: '0.0'
    })
  ];
  const parameters =
    model.kind === 'fit'
      ? createTransientView(graph, `${id}-fit-parameters`, 'float32', layout.parameterCount)
      : model.parameters;
  if (model.kind === 'fit') {
    nodes.push(
      ...getEmbeddingChangeFitNodes(
        graph,
        id,
        pixelCount,
        model,
        layout,
        features,
        usable,
        parameters
      )
    );
    if (output.fittedParameters) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-fit`,
          operation: OPERATION,
          variant: 'publish-fit',
          invocationCount: layout.parameterCount,
          bindings: [
            rasterBinding('modelParameters', parameters),
            rasterBinding('fittedParameters', output.fittedParameters, true)
          ],
          body: 'fittedParameters[fittedParametersOffset + index] = modelParameters[modelParametersOffset + index];'
        })
      );
    }
  }
  nodes.push(
    ...new GPUDenseNetwork({
      id: `${id}-head`,
      rowCount: pixelCount,
      inputWidth,
      layers: layout.layers,
      inputs: features,
      parameters,
      controls,
      output: {predictions: logits, status: {complete}}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-classify`,
      operation: OPERATION,
      variant: 'classify-learned',
      invocationCount: pixelCount,
      bindings: [
        rasterBinding('logits', logits),
        rasterBinding('usable', usable),
        rasterBinding('headComplete', complete),
        rasterBinding('probability', output.changeProbability, true),
        rasterBinding('labels', output.labels, true),
        rasterBinding('validity', output.validity, true)
      ],
      declarations: `${RASTER_FINITE_WGSL}
fn softmaxWeight(value: f32, largest: f32) -> f32 {
  // Below this cutoff exp would round to zero even with float32 subnormals.
  // Skip the subtraction for logits of opposite sign near the float32 limits.
  if (value < largest - 104.0) { return 0.0; }
  return exp(value - largest);
}`,
      body: `
  if (headComplete[headCompleteOffset] != 1u || usable[usableOffset + index] == 0u) {
    probability[probabilityOffset + index] = missing();
    labels[labelsOffset + index] = ${MISSING_LABEL};
    validity[validityOffset + index] = 0u;
    return;
  }
  let first = logitsOffset + index * ${classCount}u;
  var winner = 0u;
  var largest = logits[first];
  for (var classIndex = 1u; classIndex < ${classCount}u; classIndex++) {
    let score = logits[first + classIndex];
    if (score > largest) {
      largest = score;
      winner = classIndex;
    }
  }
  var changedMass = 0.0;
  for (var classIndex = 1u; classIndex < ${classCount}u; classIndex++) {
    changedMass += softmaxWeight(logits[first + classIndex], largest);
  }
  let unchangedMass = softmaxWeight(logits[first], largest);
  probability[probabilityOffset + index] = changedMass / (changedMass + unchangedMass);
  labels[labelsOffset + index] = winner;
  validity[validityOffset + index] = 1u;`
    }),
    getEmbeddingChangeStatusNode(graph, id, output, complete)
  );
  return nodes;
}

/** Fit an equal-prior isotropic Gaussian class model in the paired feature space. */
function getEmbeddingChangeFitNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  pixelCount: number,
  model: Extract<GPURasterEmbeddingChangeClassifierModel, {kind: 'fit'}>,
  layout: GPUDenseNetworkLayout,
  features: GraphDataView<'float32'>,
  usable: GraphDataView<'uint32'>,
  parameters: GraphDataView<'float32'>
): GPUCommandNode<Parameters>[] {
  const {inputWidth, outputWidth: classCount} = layout;
  const exampleCount = model.pixelRows.length;
  const sumWidth = inputWidth + 1; // Last column holds the exact class count.
  const sums = createTransientView(
    graph,
    `${id}-internal-fit-sums`,
    'uint32',
    classCount * sumWidth * FIXED_POINT_WORD_COUNT
  );
  const unitExponent = getFixedPointMagnitudeUnitExponent(
    MAXIMUM_EMBEDDING_CHANGE_FIT_COMPONENT_MAGNITUDE ** 2,
    exampleCount
  );
  return [
    createFixedPointClearNode(graph, {id: `${id}-fit-clear`, operation: OPERATION, words: sums}),
    createWGSLKernelNode(graph, {
      id: `${id}-fit-accumulate`,
      operation: OPERATION,
      variant: 'accumulate-labelled-features',
      invocationCount: exampleCount * sumWidth,
      bindings: [
        rasterBinding('pixelRows', model.pixelRows),
        rasterBinding('exampleLabels', model.labels),
        rasterBinding('usable', usable),
        rasterBinding('features', features),
        {name: 'classSums', view: sums, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: `${FIXED_POINT_WGSL}${getFixedPointAtomicAddWGSL('classSums')}`,
      body: `
  let example = index / ${sumWidth}u;
  let component = index % ${sumWidth}u;
  let pixel = pixelRows[pixelRowsOffset + example];
  let label = exampleLabels[exampleLabelsOffset + example];
  if (pixel >= ${pixelCount}u || label >= ${classCount}u) { return; }
  if (usable[usableOffset + pixel] == 0u) { return; }
  var value = 1.0;
  if (component < ${inputWidth}u) {
    value = features[featuresOffset + pixel * ${inputWidth}u + component];
  }
  addFixedPointToClassSums(label * ${sumWidth}u + component, quantizeFixedPoint(value, ${unitExponent}));`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-fit-linear-head`,
      operation: OPERATION,
      variant: 'fit-centroid-parameters',
      invocationCount: classCount,
      bindings: [
        rasterBinding('classSums', sums),
        rasterBinding('modelParameters', parameters, true)
      ],
      declarations: `${RASTER_FINITE_WGSL}${FIXED_POINT_WGSL}
fn readClassSum(cell: u32) -> f32 {
  let offset = classSumsOffset + cell * ${FIXED_POINT_WORD_COUNT}u;
  let words = vec3u(classSums[offset], classSums[offset + 1u], classSums[offset + 2u]);
  return getFixedPointFloat(words, ${unitExponent});
}`,
      body: `
  const CLASS_COUNT = ${classCount}u;
  const INPUT_WIDTH = ${inputWidth}u;
  const SUM_WIDTH = INPUT_WIDTH + 1u;
  var available = true;
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let count = readClassSum(classIndex * SUM_WIDTH + INPUT_WIDTH);
    available = available && count > 0.0;
  }
  let rowStart = index * SUM_WIDTH;
  let count = readClassSum(rowStart + INPUT_WIDTH);
  let referenceCount = readClassSum(INPUT_WIDTH);
  var bias = 0.0;
  for (var component = 0u; component < INPUT_WIDTH; component++) {
    var difference = missing();
    if (available) {
      let centroid = readClassSum(rowStart + component) / count;
      let referenceCentroid = readClassSum(component) / referenceCount;
      difference = centroid - referenceCentroid;
      // Subtract the reference logit before packing. Form the norm difference term by term.
      bias -= 0.5 * difference * (centroid + referenceCentroid);
    }
    modelParameters[modelParametersOffset + component * CLASS_COUNT + index] = difference;
  }
  modelParameters[modelParametersOffset + INPUT_WIDTH * CLASS_COUNT + index] =
    select(missing(), bias, available);`
    })
  ];
}

export function getEmbeddingChangeBaselineNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterEmbeddingChangeClassifierProps>
): GPUCommandNode<Parameters>[] {
  const {pixelCount, dimensions, before, after, beforeMask, afterMask, output} = props;
  const similarity = createTransientView(graph, `${id}-similarity`, 'float32', pixelCount);
  const scores = createTransientView(graph, `${id}-cosine-scores`, 'float32', pixelCount);
  const usable = createTransientView(graph, `${id}-cosine-usable`, 'uint32', pixelCount);
  const histogram = createTransientView(
    graph,
    `${id}-histogram`,
    'uint32',
    EMBEDDING_CHANGE_HISTOGRAM_BIN_COUNT
  );
  const threshold = createTransientView(graph, `${id}-threshold`, 'float32', 1);
  return [
    ...new GPURasterEmbeddingChange({
      id: `${id}-cosine`,
      pixelCount,
      dimensions,
      before,
      after,
      beforeMask,
      afterMask,
      output: {similarity}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-cosine-score`,
      operation: OPERATION,
      variant: 'cosine-score',
      invocationCount: pixelCount,
      bindings: [
        rasterBinding('similarity', similarity),
        rasterBinding('scores', scores, true),
        rasterBinding('usable', usable, true)
      ],
      declarations: RASTER_FINITE_WGSL,
      body: `
  let cosine = similarity[similarityOffset + index];
  let valid = finite(cosine);
  scores[scoresOffset + index] = select(0.0, 0.5 * (1.0 - cosine), valid);
  usable[usableOffset + index] = select(0u, 1u, valid);`
    }),
    ...new GPUHistogram({
      id: `${id}-histogram`,
      input: scores,
      mask: usable,
      output: histogram,
      domain: COSINE_DOMAIN
    }).getCommandNodes(graph),
    ...captureGraphCommandNodes(graph, () =>
      new GPURasterOtsuThreshold({
        id: `${id}-otsu`,
        histogram,
        domain: COSINE_DOMAIN,
        output: threshold
      }).addToGraph(graph)
    ),
    createWGSLKernelNode(graph, {
      id: `${id}-classify`,
      operation: OPERATION,
      variant: 'classify-cosine',
      invocationCount: pixelCount,
      bindings: [
        rasterBinding('scores', scores),
        rasterBinding('usable', usable),
        rasterBinding('thresholdValue', threshold),
        rasterBinding('probability', output.changeProbability, true),
        rasterBinding('labels', output.labels, true),
        rasterBinding('validity', output.validity, true)
      ],
      declarations: RASTER_FINITE_WGSL,
      body: `
  let score = scores[scoresOffset + index];
  let boundary = thresholdValue[thresholdValueOffset];
  let valid = usable[usableOffset + index] != 0u;
  probability[probabilityOffset + index] = select(missing(), score, valid);
  labels[labelsOffset + index] = select(${MISSING_LABEL}, select(0u, 1u, boundary > 0.0 && score >= boundary), valid);
  validity[validityOffset + index] = select(0u, 1u, valid);`
    }),
    getEmbeddingChangeStatusNode(graph, id, output, undefined, threshold)
  ];
}

export function getEmbeddingChangeZoneNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  zones: NonNullable<GPURasterEmbeddingChangeClassifierProps['zones']>,
  output: GPURasterEmbeddingChangeClassifierOutput,
  zoneOutput: NonNullable<GPURasterEmbeddingChangeClassifierOutput['zones']>
): readonly GPUCommandNode<Parameters>[] {
  const common = {keys: zones.zoneRaster, mask: output.validity};
  return [
    ...new GPUGroupAggregation({
      ...common,
      id: `${id}-zone-mean`,
      values: output.changeProbability,
      output: zoneOutput.mean,
      operation: 'mean',
      maxReductionScratchBytes: EMBEDDING_CHANGE_ZONE_SCRATCH_BYTES
    }).getCommandNodes(graph),
    ...new GPUGroupAggregation({
      ...common,
      id: `${id}-zone-valid-count`,
      output: zoneOutput.validCount,
      operation: 'count'
    }).getCommandNodes(graph)
  ];
}

function getEmbeddingChangeStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPURasterEmbeddingChangeClassifierOutput,
  headComplete?: GraphDataView<'uint32'>,
  threshold?: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  const publishThreshold = threshold && output.threshold;
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: OPERATION,
    variant: 'publish-status',
    invocationCount: 1,
    bindings: [
      ...(headComplete ? [rasterBinding('headComplete', headComplete)] : []),
      ...(threshold && publishThreshold ? [rasterBinding('thresholdValue', threshold)] : []),
      rasterBinding('resultComplete', output.status.complete, true),
      rasterBinding('approximation', output.status.approximation, true),
      ...(publishThreshold ? [rasterBinding('thresholdOutput', publishThreshold, true)] : [])
    ],
    body: `
  resultComplete[resultCompleteOffset] = ${headComplete ? 'headComplete[headCompleteOffset]' : '1u'};
  approximation[approximationOffset] = ${threshold ? '1u' : '0u'};
  ${publishThreshold ? 'thresholdOutput[thresholdOutputOffset] = thresholdValue[thresholdValueOffset];' : ''}`
  });
}
