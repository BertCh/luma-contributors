// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  getViewBindingRange,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  validateGPUStatusPort,
  type GPUCandidateStatusPort,
  type GPUInvalidStatusPort,
  type GPUOverflowStatusPort
} from '../../analysis-core/contracts/status';
import {
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUFloat32OrUint32Values} from '../spatial-weights/float32-values';

/** Input diagnostics shared by the analytic local statistics. */
export type GPUSpatialAutocorrelationStatusPort = GPUInvalidStatusPort &
  Partial<GPUOverflowStatusPort> &
  GPUCandidateStatusPort;

/** Validates optional scalar status outputs and rejects aliases with other result buffers. @internal */
export function validateSpatialAutocorrelationStatus(
  id: string,
  status: GPUSpatialAutocorrelationStatusPort | undefined,
  outputs: readonly (GraphDataView | undefined)[]
): void {
  validateGPUStatusPort(id, status ?? {});
  const views = Object.values(status ?? {});
  for (const [name, view] of Object.entries(status ?? {})) {
    if (view) validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
  }
  if (status?.invalidCount) {
    validateViewLength(id, 'output.status.invalidCount', status.invalidCount, 1);
  }
  if (status?.candidateOverflow) {
    validateViewLength(id, 'output.status.candidateOverflow', status.candidateOverflow, 1);
  }
  validateGraphOutputsDisjointFromInputs(id, views, outputs);
  for (const [index, view] of views.entries()) {
    validateGraphOutputsDisjointFromInputs(id, [view], views.slice(index + 1));
  }
}

/** Reduces rejected input rows and forwards weight-capacity failure, without readback. @internal */
export function getSpatialAutocorrelationStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  props: {
    values: GPUFloat32OrUint32Values;
    mask?: GraphDataView<'uint32'>;
    weights: {status?: Partial<GPUOverflowStatusPort> & GPUCandidateStatusPort};
    output: {status?: GPUSpatialAutocorrelationStatusPort};
  }
): GPUCommandNode<Parameters>[] {
  const status = props.output.status;
  for (const [name, view] of [
    ['output.status.invalidCount', status?.invalidCount],
    ['output.status.overflow', status?.overflow],
    ['output.status.candidateOverflow', status?.candidateOverflow],
    ['weights.status.overflow', status?.overflow ? props.weights.status?.overflow : undefined],
    [
      'weights.status.candidateOverflow',
      status?.candidateOverflow ? props.weights.status?.candidateOverflow : undefined
    ]
  ] as const) {
    if (view) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        getViewBindingRange(view).size,
        `use a smaller packed ${name} view`
      );
    }
  }
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (status?.invalidCount) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'invalid-row flags',
      props.values.length * 4,
      'use fewer values rows'
    );
    const invalidRows = createTransientView(
      graph,
      `${id}-invalid-rows`,
      'uint32',
      props.values.length
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-invalid-rows`,
        operation,
        variant: 'invalid-rows',
        invocationCount: props.values.length,
        bindings: [
          {
            name: 'values',
            view: props.values,
            type: props.values.format === 'uint32' ? 'u32' : 'f32',
            access: 'read'
          },
          ...(props.mask
            ? [{name: 'mask', view: props.mask, type: 'u32' as const, access: 'read' as const}]
            : []),
          {name: 'invalidRows', view: invalidRows, type: 'u32', access: 'read_write'}
        ],
        declarations: IS_FINITE_BITS_WGSL,
        body: `let selected = ${props.mask ? 'mask[maskOffset + index] != 0u' : 'true'};
  invalidRows[invalidRowsOffset + index] = u32(selected && !isFiniteBits(f32(values[valuesOffset + index])));`
      }),
      ...new GPUReduction({
        id: `${id}-invalid-count`,
        input: invalidRows,
        output: status.invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }
  for (const name of ['overflow', 'candidateOverflow'] as const) {
    const output = status?.[name];
    if (!output) continue;
    const overflow = props.weights.status?.[name];
    const suffix = name === 'overflow' ? 'overflow-status' : 'candidate-overflow-status';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${suffix}`,
        operation,
        variant: suffix,
        invocationCount: 1,
        bindings: [
          ...(overflow
            ? [
                {
                  name: 'inputOverflow',
                  view: overflow,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          {name: 'overflow', view: output, type: 'u32', access: 'read_write'}
        ],
        body: `overflow[overflowOffset] = ${overflow ? 'u32(inputOverflow[inputOverflowOffset] != 0u)' : '0u'};`
      })
    );
  }
  return nodes;
}
