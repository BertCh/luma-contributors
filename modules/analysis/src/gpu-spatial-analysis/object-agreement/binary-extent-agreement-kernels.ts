// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPU_BINARY_EXTENT_AGREEMENT_MAXIMUM_CELL_MASS} from './binary-extent-agreement-parameters';
import type {GPUBinaryExtentAgreementOutput} from './gpu-binary-extent-agreement';

export function createBinaryExtentAgreementNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  uint32Parameters: GraphDataView<'uint32'>,
  confusionMatrix: GraphDataView<'float32'>,
  sourceComplete: GraphDataView<'uint32'>,
  output: GPUBinaryExtentAgreementOutput
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation: 'binary-extent-agreement',
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('uint32Parameters', uint32Parameters),
      getWGSLKernelBinding('confusionMatrix', confusionMatrix),
      getWGSLKernelBinding('sourceComplete', sourceComplete),
      getWGSLKernelBinding('metrics', output.metrics, 'read_write'),
      getWGSLKernelBinding('complete', output.status.complete, 'read_write')
    ],
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_BITS_WGSL}
const MAXIMUM_CELL_MASS: f32 = ${getWGSLFloatLiteral(GPU_BINARY_EXTENT_AGREEMENT_MAXIMUM_CELL_MASS)};

fn isValidCellMass(cellMass: f32) -> bool {
  return isFiniteBits(cellMass) && cellMass >= 0.0 && cellMass <= MAXIMUM_CELL_MASS;
}
`,
    body: /* wgsl */ `
  var criticalSuccessIndex = getNaN();
  var frequencyBias = getNaN();
  var certified = false;
  let positiveClassIndex = uint32Parameters[uint32ParametersOffset];
  if (positiveClassIndex <= 1u && sourceComplete[sourceCompleteOffset] == 1u) {
    let negativeClassIndex = 1u - positiveClassIndex;
    let hit = confusionMatrix[confusionMatrixOffset + 3u * positiveClassIndex];
    let miss = confusionMatrix[confusionMatrixOffset + 2u * positiveClassIndex + negativeClassIndex];
    let falseAlarm = confusionMatrix[confusionMatrixOffset + 2u * negativeClassIndex + positiveClassIndex];
    let correctRejection = confusionMatrix[confusionMatrixOffset + 3u * negativeClassIndex];
    certified = isValidCellMass(hit) && isValidCellMass(miss) &&
      isValidCellMass(falseAlarm) && isValidCellMass(correctRejection);
    if (certified) {
      let observed = hit + miss;
      let unionMass = observed + falseAlarm;
      if (unionMass > 0.0) {
        criticalSuccessIndex = hit / unionMass;
      }
      if (observed > 0.0) {
        let ratio = (hit + falseAlarm) / observed;
        if (isFiniteBits(ratio)) {
          frequencyBias = ratio;
        }
      }
    }
  }
  metrics[metricsOffset] = criticalSuccessIndex;
  metrics[metricsOffset + 1u] = frequencyBias;
  complete[completeOffset] = u32(certified);
`
  });
}
