// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUStationStackProps} from './station-stack-recipe';

/** Each accepted row gets a slot; optional row selection is reused by the exact endpoint reducer. */
export function createStationStackMapNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUStationStackProps>,
  periods: GraphDataView<'uint32'>,
  acceptedRows: GraphDataView<'uint32'> | undefined
) {
  const {stationIds, values, mask, stationCount, periodAxis, output} = props;
  const {invalidCount} = output.status;
  return createWGSLKernelNode(graph, {
    id: `${id}-map-rows`,
    operation: 'GPUStationStack',
    bindings: [
      {name: 'stationIds', view: stationIds, type: 'u32', access: 'read'},
      {name: 'periods', view: periods, type: 'u32', access: 'read'},
      {name: 'values', view: values, type: 'u32', access: 'read'},
      ...(mask ? [{name: 'rowMask', view: mask, type: 'u32', access: 'read'} as const] : []),
      {name: 'rowSlots', view: output.rowSlots, type: 'u32', access: 'read_write'},
      {name: 'invalidCount', view: invalidCount, type: 'atomic<u32>', access: 'read_write'},
      ...(acceptedRows
        ? [{name: 'acceptedRows', view: acceptedRows, type: 'u32', access: 'read_write'} as const]
        : [])
    ],
    invocationCount: stationIds.length,
    declarations: IS_FINITE_VALUE_BITS_WGSL,
    body: `let selected = ${mask ? 'rowMask[rowMaskOffset + index] != 0u' : 'true'};
  let station = stationIds[stationIdsOffset + index];
  let period = periods[periodsOffset + index];
  let finiteValue = isFiniteValueBits(values[valuesOffset + index]);
  let accepted = selected && station < ${stationCount}u && period < ${periodAxis.count}u && finiteValue;
  var slot = 0xffffffffu;
  if (accepted) {
    slot = station * ${periodAxis.count}u + period;
  } else if (selected) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
  }
  rowSlots[rowSlotsOffset + index] = slot;
  ${acceptedRows ? 'acceptedRows[acceptedRowsOffset + index] = u32(accepted);' : ''}`
  });
}
