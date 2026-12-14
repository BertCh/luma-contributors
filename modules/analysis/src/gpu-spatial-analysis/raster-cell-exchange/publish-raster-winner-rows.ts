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
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';

/**
 * Publish an already selected scalar attribute per raster pixel. The caller owns shape and
 * alias checks. A missing or incomplete winner writes the selected fill word and validity zero.
 * Source rows are read-only unless the caller publishes them as part of the result.
 *
 * @internal
 */
export function createRasterWinnerPublicationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    winnerRows?: GraphDataView<'uint32'>;
    attributes: GraphDataView<'float32'>;
    mask?: GraphDataView<'uint32'>;
    complete: GraphDataView<'uint32'>;
    values: GraphDataView<'float32'>;
    validity: GraphDataView<'uint32'>;
    missingValue: 'nan' | 'zero';
    invalidateWinnerRows?: boolean;
  }
): GPUCommandNode<Parameters> {
  const {winnerRows, complete, attributes, mask, values, validity} = props;
  const canGather = Boolean(winnerRows && attributes.length);
  const maskRows = canGather && mask?.length ? mask : undefined;
  const missingWord = props.missingValue === 'nan' ? '0x7fc00000u' : '0u';
  const writesWinnerRows = Boolean(winnerRows && props.invalidateWinnerRows);
  const bind = getWGSLKernelBinding;
  return createWGSLKernelNode(graph, {
    id: props.id,
    operation: props.operation,
    invocationCount: values.length,
    bindings: [
      ...(winnerRows && (canGather || writesWinnerRows)
        ? [bind('winnerRows', winnerRows, writesWinnerRows ? 'read_write' : 'read')]
        : []),
      ...(canGather
        ? [
            bind('complete', complete),
            {name: 'attributeWords', view: attributes, type: 'u32', access: 'read'} as const
          ]
        : []),
      ...(maskRows ? [bind('maskRows', maskRows)] : []),
      {name: 'valueWords', view: values, type: 'u32', access: 'read_write'},
      bind('validity', validity, 'read_write')
    ],
    declarations: canGather ? IS_FINITE_VALUE_BITS_WGSL : '',
    body: /* wgsl */ `
var word = ${missingWord};
var usable = false;
${
  canGather
    ? `
let row = winnerRows[winnerRowsOffset + index];
if (complete[completeOffset] == 1u && row < ${attributes.length}u) {
  let sourceWord = attributeWords[attributeWordsOffset + row];
  usable = isFiniteValueBits(sourceWord)${maskRows ? ' && maskRows[maskRowsOffset + row] != 0u' : ''};
  word = select(word, sourceWord, usable);
}`
    : ''
}
valueWords[valueWordsOffset + index] = word;
validity[validityOffset + index] = u32(usable);
${writesWinnerRows ? 'if (!usable) { winnerRows[winnerRowsOffset + index] = 0xffffffffu; }' : ''}
`
  });
}
