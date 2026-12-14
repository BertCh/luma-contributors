// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUDenseNetwork} from '../../analysis-core/dense-network/index';
import {getDenseNetworkControlCount} from '../../analysis-core/dense-network/dense-network-parameters';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL, rasterBinding} from '../remote-sensing/raster-kernel-utils';
import {RASTER_EMBEDDING_NO_LABEL} from '../raster-embeddings/raster-embedding-common';
import type {RasterEmbeddingHeadPlan} from './embedding-head-parameters';
import {EMBEDDING_HEAD_LINEAR_RANGE_WGSL, EMBEDDING_HEAD_SOFTMAX_WGSL} from './embedding-head-wgsl';
import type {EmbeddingHeadInferenceSnapshot} from './gpu-raster-embedding-head';

const OPERATION = 'GPURasterEmbeddingHead';

export function getEmbeddingHeadInferenceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: RasterEmbeddingHeadPlan,
  pixelCount: number,
  props: EmbeddingHeadInferenceSnapshot
): readonly GPUCommandNode<Parameters>[] {
  const {layout, layers, kind} = plan;
  const {inputWidth, outputWidth, parameterCount} = layout;
  const {weights, vectors, validity, fitComplete, validityOutput, completeOutput, labels, bands} =
    props;
  const linearClassifier = kind === 'classification' && layers.length === 1;
  const inRange = linearClassifier ? 'embeddingHeadLinearValueInRange' : 'finite';
  const rangeDeclarations = linearClassifier ? EMBEDDING_HEAD_LINEAR_RANGE_WGSL : '';
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-complete`,
      operation: OPERATION,
      variant: 'initialize-model-certificate',
      invocationCount: 1,
      bindings: [
        ...(fitComplete ? [rasterBinding('fitComplete', fitComplete)] : []),
        rasterBinding('complete', completeOutput, true)
      ],
      body: `complete[completeOffset] = ${fitComplete ? 'u32(fitComplete[fitCompleteOffset] == 1u)' : '1u'};`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-check-weights`,
      operation: OPERATION,
      variant: 'check-model-weight-range',
      invocationCount: parameterCount,
      bindings: [
        rasterBinding('weights', weights),
        {name: 'complete', view: completeOutput, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: RASTER_FINITE_WGSL + rangeDeclarations,
      body: `if (!${inRange}(weights[weightsOffset + index])) { atomicStore(&complete[completeOffset], 0u); }`
    })
  ];
  const scores = createTransientView(graph, `${id}-scores`, 'float32', pixelCount * outputWidth);
  const denseComplete = createTransientView(graph, `${id}-dense-complete`, 'uint32', 1);
  // Identity and ReLU read none of the control words. Supply the shared dense layout.
  const controls = createTransientView(
    graph,
    `${id}-dense-controls`,
    'float32',
    getDenseNetworkControlCount(layers.length)
  );
  const bandValues = labels
    ? createTransientView(graph, `${id}-probabilities`, 'float32', pixelCount * outputWidth)
    : scores;
  nodes.push(
    createFillNode(graph, {
      id: `${id}-initialize-dense-controls`,
      operation: OPERATION,
      view: controls,
      type: 'f32',
      value: '1.0'
    }),
    ...new GPUDenseNetwork({
      id: `${id}-dense`,
      rowCount: pixelCount,
      inputWidth,
      layers,
      inputs: vectors,
      parameters: weights,
      controls,
      output: {predictions: scores, status: {complete: denseComplete}}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-resolve-dense`,
      operation: OPERATION,
      variant: labels ? 'softmax-and-labels' : 'regression-validity',
      invocationCount: pixelCount,
      bindings: [
        rasterBinding('vectors', vectors),
        ...(validity ? [rasterBinding('mask', validity)] : []),
        rasterBinding('scores', scores),
        rasterBinding('complete', completeOutput),
        rasterBinding('validity', validityOutput, true),
        ...(labels
          ? [
              rasterBinding('probabilities', bandValues, true),
              rasterBinding('labels', labels, true)
            ]
          : [])
      ],
      declarations: EMBEDDING_HEAD_SOFTMAX_WGSL + rangeDeclarations,
      // The dense certificate covers a whole matrix. For raster inference, reject nonfinite
      // embeddings and scores per pixel so one nodata pixel cannot invalidate its neighbors.
      body: `var usable = complete[completeOffset] == 1u${validity ? ' && mask[maskOffset + index] != 0u' : ''};
  if (usable) {
    for (var dimension = 0u; dimension < ${inputWidth}u; dimension++) {
      if (!${inRange}(vectors[vectorsOffset + index * ${inputWidth}u + dimension])) { usable = false; break; }
    }
  }
  let rowStart = scoresOffset + index * ${outputWidth}u;
  var best = 0u;
  if (usable) {
    for (var channel = 0u; channel < ${outputWidth}u; channel++) {
      let logit = scores[rowStart + channel];
      if (!finite(logit)) { usable = false; break; }
      if (logit > scores[rowStart + best]) { best = channel; }
    }
  }
  validity[validityOffset + index] = u32(usable);
  ${
    labels
      ? `labels[labelsOffset + index] = select(${RASTER_EMBEDDING_NO_LABEL}u, best, usable);
  if (!usable) { return; }
  let largest = scores[rowStart + best];
  var mass = 0.0;
  for (var channel = 0u; channel < ${outputWidth}u; channel++) {
    mass += embeddingHeadSoftmaxTerm(scores[rowStart + channel], largest);
  }
  for (var channel = 0u; channel < ${outputWidth}u; channel++) {
    probabilities[probabilitiesOffset + index * ${outputWidth}u + channel] =
      embeddingHeadSoftmaxTerm(scores[rowStart + channel], largest) / mass;
  }`
      : ''
  }`
    })
  );

  for (const [channel, band] of bands.entries()) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-band-${channel}`,
        operation: OPERATION,
        variant: 'publish-raster-band',
        invocationCount: pixelCount,
        bindings: [
          rasterBinding('validity', validityOutput),
          rasterBinding('values', bandValues),
          rasterBinding('band', band, true)
        ],
        declarations: RASTER_FINITE_WGSL + '\noverride BAND_INDEX: u32;',
        constants: {BAND_INDEX: channel},
        body: `var value = missing();
  if (validity[validityOffset + index] != 0u) {
    value = values[valuesOffset + index * ${outputWidth}u + BAND_INDEX];
  }
  band[bandOffset + index] = value;`
      })
    );
  }
  return nodes;
}
