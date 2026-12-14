// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateGPUStorageBindingByteLength} from '../../../analysis-core/index';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createRasterMaskAssociationNodes,
  preflightRasterMaskAssociation
} from '../mask-association/raster-mask-association-nodes';
import type {RasterMaskWarpPlan} from './gpu-raster-mask-warp';
import {getMaskWarpEligibilityWGSL, getMaskWarpSamplingWGSL} from './raster-mask-warp-kernels';

const OPERATION = 'GPURasterMaskWarp';
// Published GPUReduction processes 256 scalar rows per workgroup per level.
const REDUCTION_WORKGROUP_SIZE = 256;

export function getRasterMaskWarpReductionLevelCount(pixelCount: number): number {
  return Math.max(1, Math.ceil(Math.log2(pixelCount) / Math.log2(REDUCTION_WORKGROUP_SIZE)));
}

export function createRasterMaskWarpNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: RasterMaskWarpPlan
): readonly GPUCommandNode<Parameters>[] {
  const {id, pixelCount, width, height, output} = plan;
  const {complete, unresolvedCount} = output.status ?? {};
  validateGraphChunkBindingRanges(graph, id, {...plan.namedInputs, ...plan.namedOutputs});
  preflightRasterMaskAssociation(graph, plan);
  if (complete || unresolvedCount) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'coverage reduction scratch',
      Math.ceil(pixelCount / REDUCTION_WORKGROUP_SIZE) * Uint32Array.BYTES_PER_ELEMENT,
      'reduce grid pixel count'
    );
  }

  const coverage = getWGSLKernelBinding('coverage', output.coverage, 'read_write');
  const nodes = [
    // Split eligibility from sampling so even all optional inputs fit WebGPU's eight storage slots.
    createWGSLKernelNode(graph, {
      id: `${id}-eligibility`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        coverage,
        getWGSLKernelBinding('visibility', plan.visibility),
        ...(plan.flowValidity ? [getWGSLKernelBinding('flowUsable', plan.flowValidity)] : []),
        ...(plan.inputComplete
          ? [getWGSLKernelBinding('inputCertificate', plan.inputComplete)]
          : []),
        ...(plan.flowComplete ? [getWGSLKernelBinding('flowCertificate', plan.flowComplete)] : [])
      ],
      ...getMaskWarpEligibilityWGSL(plan)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-sample`,
      operation: OPERATION,
      invocationCount: pixelCount,
      constants: {WIDTH: width, HEIGHT: height},
      bindings: [
        coverage,
        getWGSLKernelBinding('inputValues', plan.inputValues),
        getWGSLKernelBinding('horizontalFlow', plan.flow.u),
        getWGSLKernelBinding('verticalFlow', plan.flow.v),
        getWGSLKernelBinding('warpedValues', output.values, 'read_write'),
        getWGSLKernelBinding('destinationUsable', output.validity, 'read_write'),
        ...(plan.inputValidity ? [getWGSLKernelBinding('sourceUsable', plan.inputValidity)] : [])
      ],
      ...getMaskWarpSamplingWGSL(plan)
    })
  ];
  if (complete || unresolvedCount) {
    const validCount = createTransientView(graph, `${id}-valid-count`, 'uint32', 1);
    nodes.push(
      ...new GPUReduction({
        id: `${id}-sum-validity`,
        input: output.validity,
        output: validCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-status`,
        operation: OPERATION,
        invocationCount: 1,
        constants: {PIXEL_COUNT: pixelCount},
        bindings: [
          getWGSLKernelBinding('validCount', validCount),
          ...(complete ? [getWGSLKernelBinding('complete', complete, 'read_write')] : []),
          ...(unresolvedCount
            ? [getWGSLKernelBinding('unresolvedCount', unresolvedCount, 'read_write')]
            : [])
        ],
        declarations: 'override PIXEL_COUNT: u32;',
        body: /* wgsl */ `
let unavailable = PIXEL_COUNT - validCount[validCountOffset];
${complete ? 'complete[completeOffset] = select(0u, 1u, unavailable == 0u);' : ''}
${unresolvedCount ? 'unresolvedCount[unresolvedCountOffset] = unavailable;' : ''}
`
      })
    );
  }
  nodes.push(...createRasterMaskAssociationNodes(graph, plan));
  return nodes;
}
