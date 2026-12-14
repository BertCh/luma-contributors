// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUFFT2D} from '@luma.gl/graph/gpu-primitives';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPUNeuralMatMul} from '../../analysis-core/neural-kernels/index';
import {NEURAL_WORKGROUP_SIZE} from '../../analysis-core/neural-kernels/neural-kernel';
import {
  getFourierActivationBody,
  getFourierMixBody,
  getFourierPackBody
} from './fourier-neural-operator-kernels';
import type {
  FourierNeuralOperatorAffineWeights,
  FourierNeuralOperatorPlan
} from './fourier-neural-operator-parameters';
import type {FourierNeuralOperatorBindings} from './gpu-fourier-neural-operator';

const OPERATION = 'GPUFourierNeuralOperator';

export function getFourierNeuralOperatorNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: FourierNeuralOperatorPlan,
  bindings: FourierNeuralOperatorBindings
): GPUCommandNode<Parameters>[] {
  const {input, output, weights} = bindings;
  const {complete, approximation} = output.status;
  const {
    width,
    height,
    cellCount,
    hiddenLength,
    inputLength,
    outputLength,
    inputChannelCount,
    hiddenChannelCount,
    outputChannelCount
  } = plan;
  const lifted = createTransientView(graph, `${id}-lifted`, 'float32', hiddenLength);
  const next = createTransientView(graph, `${id}-next`, 'float32', hiddenLength);
  const skipped = createTransientView(graph, `${id}-skipped`, 'float32', hiddenLength);
  const projected = createTransientView(graph, `${id}-projected`, 'float32', outputLength);
  const denseComplete = createTransientView(graph, `${id}-dense-complete`, 'uint32', 1);
  const packed = createTransientView(graph, `${id}-packed`, 'float32x2', hiddenLength);
  const spectrum = createTransientView(graph, `${id}-spectrum`, 'float32x2', hiddenLength);
  const completeAtomic = getWGSLKernelBinding('complete', complete, 'atomic');
  const denseCertificate = getWGSLKernelBinding('denseComplete', denseComplete);
  const transformShape = {width, height, batchCount: hiddenChannelCount};

  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      view: complete,
      type: 'u32',
      value: '1u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-check-input`,
      operation: OPERATION,
      invocationCount: inputLength,
      workgroupSize: NEURAL_WORKGROUP_SIZE,
      declarations: IS_FINITE_VALUE_WGSL,
      bindings: [
        getWGSLKernelBinding('inputs', input.values),
        ...(input.validity ? [getWGSLKernelBinding('inputValidity', input.validity)] : []),
        completeAtomic
      ],
      body: /* wgsl */ `
let value = inputs[inputsOffset + index];
${
  input.validity
    ? `let missingInput = index % ${inputChannelCount}u == 0u &&
  inputValidity[inputValidityOffset + index / ${inputChannelCount}u] == 0u;`
    : 'let missingInput = false;'
}
if (missingInput || !isFiniteValue(value)) { atomicAnd(&complete[completeOffset], 0u); }
`
    })
  ];
  const addAffine = (
    id: string,
    source: GraphDataView<'float32'>,
    destination: GraphDataView<'float32'>,
    affine: FourierNeuralOperatorAffineWeights<GraphDataView<'float32'>>,
    innerWidth: number,
    columnCount: number
  ): void => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-check-weights`,
        operation: OPERATION,
        invocationCount: innerWidth * columnCount,
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        declarations: IS_FINITE_VALUE_WGSL,
        bindings: [
          getWGSLKernelBinding('affineWeights', affine.weights),
          getWGSLKernelBinding('bias', affine.bias),
          completeAtomic
        ],
        body: /* wgsl */ `
let invalidBias = index < ${columnCount}u && !isFiniteValue(bias[biasOffset + index]);
if (invalidBias || !isFiniteValue(affineWeights[affineWeightsOffset + index])) {
  atomicAnd(&complete[completeOffset], 0u);
}
`
      }),
      ...new GPUNeuralMatMul({
        id,
        device: graph.device,
        rowCount: cellCount,
        innerWidth,
        columnCount,
        left: source,
        right: {format: 'float32', values: affine.weights},
        bias: affine.bias,
        output: {values: destination, status: {complete: denseComplete}}
      }).getCommandNodes(graph)
    );
  };
  addAffine(
    `${id}-lift`,
    input.values,
    lifted,
    weights.lifting,
    inputChannelCount,
    hiddenChannelCount
  );

  // Graph dependencies order each read before the next write to a reused transient.
  let current = lifted;
  let destination = next;
  for (const [layerIndex, layer] of plan.layers.entries()) {
    const layerId = `${id}-layer-${layerIndex}`;
    const layerWeights = weights.layers[layerIndex];
    const first = layerIndex === 0;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${layerId}-pack`,
        operation: OPERATION,
        invocationCount: hiddenLength,
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('hidden', current),
          getWGSLKernelBinding('packed', packed, 'read_write'),
          ...(first ? [denseCertificate, completeAtomic] : [])
        ],
        body: getFourierPackBody(cellCount, hiddenChannelCount, first)
      }),
      ...new GPUFFT2D({
        ...transformShape,
        id: `${layerId}-forward`,
        input: packed,
        output: spectrum
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${layerId}-mix`,
        operation: OPERATION,
        invocationCount: hiddenLength,
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        declarations: IS_FINITE_VALUE_WGSL,
        bindings: [
          getWGSLKernelBinding('spectrum', spectrum),
          getWGSLKernelBinding('spectralWeights', layerWeights.spectralWeights),
          getWGSLKernelBinding('filtered', packed, 'read_write'),
          completeAtomic
        ],
        body: getFourierMixBody(plan, layer)
      }),
      ...new GPUFFT2D({
        ...transformShape,
        id: `${layerId}-inverse`,
        input: packed,
        output: spectrum,
        direction: 'inverse'
      }).getCommandNodes(graph)
    );
    addAffine(
      `${layerId}-skip`,
      current,
      skipped,
      layerWeights.skip,
      hiddenChannelCount,
      hiddenChannelCount
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${layerId}-activate`,
        operation: OPERATION,
        invocationCount: hiddenLength,
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        declarations: `${IS_FINITE_VALUE_WGSL}\n${layer.activationWGSL}`,
        bindings: [
          getWGSLKernelBinding('inverse', spectrum),
          getWGSLKernelBinding('skipValues', skipped),
          denseCertificate,
          getWGSLKernelBinding('hidden', destination, 'read_write'),
          completeAtomic
        ],
        body: getFourierActivationBody(cellCount, hiddenChannelCount)
      })
    );
    [current, destination] = [destination, current];
  }
  addAffine(
    `${id}-project`,
    current,
    projected,
    weights.projection,
    hiddenChannelCount,
    outputChannelCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-finalize-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        denseCertificate,
        getWGSLKernelBinding('complete', complete, 'read_write'),
        getWGSLKernelBinding('approximation', approximation, 'read_write')
      ],
      body: /* wgsl */ `
let usable = complete[completeOffset] & denseComplete[denseCompleteOffset];
complete[completeOffset] = usable;
approximation[approximationOffset] = usable;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: outputLength,
      workgroupSize: NEURAL_WORKGROUP_SIZE,
      declarations: GET_NAN_WGSL,
      bindings: [
        getWGSLKernelBinding('projected', projected),
        getWGSLKernelBinding('complete', complete),
        getWGSLKernelBinding('values', output.values, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      body: /* wgsl */ `
let usable = complete[completeOffset];
values[valuesOffset + index] = select(getNaN(), projected[projectedOffset + index], usable != 0u);
if (index < ${cellCount}u) { validity[validityOffset + index] = usable; }
`
    })
  );
  return nodes;
}
