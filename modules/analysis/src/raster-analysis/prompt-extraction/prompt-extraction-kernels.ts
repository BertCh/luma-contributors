// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

export function createPromptExtractionApproximationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  parameters: GraphDataView<'uint32'>,
  parameterWordOffset: number,
  usesEnvelope: boolean,
  approximation: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-prompt-approximation`,
    operation: id,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('promptWords', parameters),
      getWGSLKernelBinding('approximation', approximation, 'read_write')
    ],
    body: /* wgsl */ `
      let clamped = promptWords[promptWordsOffset + ${parameterWordOffset}u] != 0u;
      approximation[approximationOffset] = u32(clamped || ${usesEnvelope});
    `
  });
}

export function createPromptExtractionMaskNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  options: {
    parameters: GraphDataView<'uint32'>;
    maskLogits: GraphDataView<'float32'>;
    iou: GraphDataView<'float32'>;
    decodeComplete: GraphDataView<'uint32'>;
    values: GraphDataView<'uint32'>;
    validity: GraphDataView<'uint32'>;
  }
) {
  const {parameters, maskLogits, iou, decodeComplete, values, validity} = options;
  return createWGSLKernelNode(graph, {
    id: `${id}-threshold-mask`,
    operation: id,
    invocationCount: values.length,
    bindings: [
      getWGSLKernelBinding('promptWords', parameters),
      getWGSLKernelBinding('maskLogits', maskLogits),
      ...(iou.length > 1 ? [getWGSLKernelBinding('iou', iou)] : []),
      getWGSLKernelBinding('decodeComplete', decodeComplete),
      getWGSLKernelBinding('values', values, 'read_write'),
      getWGSLKernelBinding('validity', validity, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: /* wgsl */ `
      let threshold = bitcast<f32>(promptWords[promptWordsOffset]);
      var selectedMask = 0u;
      ${
        iou.length > 1
          ? /* wgsl */ `
      // MobileSAM emits three candidate scores in model order. Strict comparison keeps the
      // earliest candidate on a tie, including when the predicted scores are negative.
      for (var candidate = 1u; candidate < ${iou.length}u; candidate++) {
        if (iou[iouOffset + candidate] > iou[iouOffset + selectedMask]) {
          selectedMask = candidate;
        }
      }
      `
          : ''
      }
      let logit = maskLogits[maskLogitsOffset + selectedMask * ${values.length}u + index];
      let valid = decodeComplete[decodeCompleteOffset] == 1u &&
        isFiniteValue(threshold) && isFiniteValue(logit);
      validity[validityOffset + index] = u32(valid);
      values[valuesOffset + index] = u32(valid && logit > threshold);
    `
  });
}

export function createPromptExtractionPolygonStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  maskComplete: GraphDataView<'uint32'>,
  geometryComplete: GraphDataView<'uint32'>,
  complete: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-polygon-complete`,
    operation: id,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('maskComplete', maskComplete),
      getWGSLKernelBinding('geometryComplete', geometryComplete),
      getWGSLKernelBinding('complete', complete, 'read_write')
    ],
    body: /* wgsl */ `
      let hasMask = maskComplete[maskCompleteOffset] == 1u;
      let hasGeometry = geometryComplete[geometryCompleteOffset] == 1u;
      complete[completeOffset] = u32(hasMask && hasGeometry);
    `
  });
}
