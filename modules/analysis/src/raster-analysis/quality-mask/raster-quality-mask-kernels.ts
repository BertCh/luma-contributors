// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterQualityMaskOutput} from './gpu-raster-quality-mask';
import {
  RASTER_QUALITY_REJECTED_BITS_WORD,
  RASTER_QUALITY_REQUIRED_BITS_WORD
} from './raster-quality-mask-parameters';

/** Classifies each cell independently and rewrites each destination on every encode. */
export function createRasterQualityMaskNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    cellCount,
    values,
    validity,
    noDataValue,
    parameters,
    output
  }: {
    id: string;
    cellCount: number;
    values: GraphDataView<'uint32' | 'sint32'>;
    validity: GraphDataView<'uint32'> | undefined;
    noDataValue: number | undefined;
    parameters: GraphDataView<'uint32'>;
    output: GPURasterQualityMaskOutput;
  }
): GPUCommandNode<Parameters> {
  const signed = values.format === 'sint32';
  const invalidInput = output.status?.invalidInput;
  const readWord = 'sourceWords[sourceWordsOffset + index]';
  return createWGSLKernelNode(graph, {
    id: `${id}-decode`,
    operation: 'GPURasterQualityMask',
    invocationCount: cellCount,
    bindings: [
      {name: 'sourceWords', view: values, type: signed ? 'i32' : 'u32', access: 'read'},
      ...(validity
        ? [{name: 'sourceValidity', view: validity, type: 'u32', access: 'read'} as const]
        : []),
      {name: 'policy', view: parameters, type: 'u32', access: 'read'},
      {name: 'outputMask', view: output.outputMask, type: 'u32', access: 'read_write'},
      {name: 'cellValidity', view: output.validity, type: 'u32', access: 'read_write'},
      ...(invalidInput
        ? [{name: 'invalidInput', view: invalidInput, type: 'u32', access: 'read_write'} as const]
        : [])
    ],
    declarations: noDataValue === undefined ? undefined : 'override NO_DATA_WORD: u32;',
    constants: noDataValue === undefined ? undefined : {NO_DATA_WORD: noDataValue >>> 0},
    body: /* wgsl */ `
let word = ${signed ? `bitcast<u32>(${readWord})` : readWord};
let requiredBits = policy[policyOffset + ${RASTER_QUALITY_REQUIRED_BITS_WORD}u];
let rejectedBits = policy[policyOffset + ${RASTER_QUALITY_REJECTED_BITS_WORD}u];
let sourcePresent = ${validity ? 'sourceValidity[sourceValidityOffset + index] != 0u' : 'true'};
let validCell = sourcePresent${noDataValue === undefined ? '' : ' && word != NO_DATA_WORD'};
let passesPolicy = (word & requiredBits) == requiredBits && (word & rejectedBits) == 0u;
cellValidity[cellValidityOffset + index] = select(0u, 1u, validCell);
outputMask[outputMaskOffset + index] = select(0u, 1u, validCell && passesPolicy);
${
  invalidInput
    ? `if (index == 0u) {
  invalidInput[invalidInputOffset] = select(0u, 1u, (requiredBits & rejectedBits) != 0u);
}`
    : ''
}`
  });
}
