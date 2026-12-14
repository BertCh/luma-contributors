// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

const RADIX_WORKGROUP_SIZE = 256;

function getFirstPackedLength<Parameters>(node: GPUCommandNode<Parameters>): number | undefined {
  const input = node.resources?.[0];
  return input && 'buffer' in input && 'length' in input.buffer ? input.buffer.length : undefined;
}

/** Published packed reductions emit one group per 256 input rows and a scalar finalizer. */
export function getFlowReductionShape<Parameters>(
  node: GPUCommandNode<Parameters>
): readonly [number, number] | undefined {
  if (node.id.endsWith('-finalize') || node.id.endsWith('-clear')) return [2, 2];
  if (/-level-\d+$/.test(node.id)) {
    const length = getFirstPackedLength(node);
    if (length !== undefined) return [length, 256];
  }
  return undefined;
}

/** Zero-skips the whole polygon correction, including its raster scan and reflected FFTs. */
export function gateFlowCorrection<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodes: readonly GPUCommandNode<Parameters>[],
  active: GraphDataView<'uint32'>,
  crossingCapacity: number,
  fftDispatch: readonly [number, number, number]
): GPUCommandNode<Parameters>[] {
  const fftSlots: number[] = [];
  const shapes = nodes.map((node, slot) => {
    validateRequirement(
      id,
      node.type === 'compute' && node.condition?.source !== 'cpu',
      `${node.id} corrections need GPU compute stages`
    );
    if (node.condition?.source === 'gpu') return [2, 2] as const;
    if (node.id.startsWith(`${id}-forward-`) || node.id.startsWith(`${id}-inverse-`)) {
      fftSlots.push(slot);
      // Replaced by the exact two-dimensional transform layout below.
      return [2, 2] as const;
    }
    // The scan, segmented reductions and analysis kernels expose their bounded padded group count.
    // The rasterizer radix passes lack a workload hint and cover crossingCapacity at 256 lanes.
    const groups = node.workload?.maximumWorkgroupCount;
    if (groups !== undefined) return [2 * groups, 2] as const;
    const reduction = getFlowReductionShape(node);
    if (reduction) return reduction;
    if (/-radix-digit-\d+-(histogram|scatter)$/.test(node.id) || node.id.endsWith('-copy-pair')) {
      const length = getFirstPackedLength(node);
      validateRequirement(id, length !== undefined, `missing packed sort length for ${node.id}`);
      return [length, RADIX_WORKGROUP_SIZE] as const;
    }
    // The local sort and the bounded fractional tuple flag scan use one workgroup.
    if (node.id.endsWith('-bitonic-local') || /-compaction-normalize-\d+$/.test(node.id)) {
      return [2, 2] as const;
    }
    validateRequirement(
      id,
      node.id.startsWith(`${id}-rasterize-sort`),
      `missing dispatch geometry for ${node.id}`
    );
    return [crossingCapacity, RADIX_WORKGROUP_SIZE] as const;
  });
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-gate`,
    operation: 'GPUFlowCartogram',
    shapes
  });
  const transformDimensions = fftSlots
    .map(slot =>
      fftDispatch
        .map((size, axis) => `dispatch[dispatchOffset + ${3 * slot + axis}u] = ${size}u;`)
        .join('\n')
    )
    .join('\n');
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-arm-correction`,
      operation: 'GPUFlowCartogram',
      invocationCount: 1,
      bindings: [getWGSLKernelBinding('correctionState', active), gate.binding],
      body: `if (correctionState[correctionStateOffset] != 0u) {
  ${gate.armWGSL}
  ${transformDimensions}
} else {
  ${gate.disarmWGSL}
}`
    }),
    ...nodes.flatMap((node, slot) => {
      validateRequirement(id, node.type === 'compute', 'corrections need compute stages');
      const {condition, extraResources} = gate.getGate(slot);
      const gated = {...node, condition, resources: [...(node.resources ?? []), ...extraResources]};
      if (node.condition?.source !== 'gpu') return [gated];

      // Fractional triangulation already uses GPU-written active-count triples. Preserve its
      // dynamic geometry and mask it with the correction's state in a distinct dispatch.
      const indirect = node.condition;
      const inner = graph.createDataView(indirect.buffer, {
        format: 'uint32',
        byteOffset: indirect.byteOffset ?? 0,
        length: 3
      });
      const masked = graph.createDataView(gate.view.buffer, {
        format: 'uint32',
        byteOffset: gate.view.byteOffset + slot * 12,
        length: 3
      });
      return [
        createWGSLKernelNode(graph, {
          id: `${id}-mask-inner-dispatch-${slot}`,
          operation: 'GPUFlowCartogram',
          invocationCount: 1,
          bindings: [
            getWGSLKernelBinding('correctionState', active),
            getWGSLKernelBinding('inner', inner),
            getWGSLKernelBinding('masked', masked, 'read_write')
          ],
          body: `if (correctionState[correctionStateOffset] != 0u) {
  masked[maskedOffset] = inner[innerOffset];
  masked[maskedOffset + 1u] = inner[innerOffset + 1u];
  masked[maskedOffset + 2u] = inner[innerOffset + 2u];
} else {
  masked[maskedOffset] = 0u;
}`
        }),
        gated
      ];
    })
  ];
}
