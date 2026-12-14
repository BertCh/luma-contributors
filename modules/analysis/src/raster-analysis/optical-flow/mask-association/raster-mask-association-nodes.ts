// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../../analysis-core/index';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {RasterMaskWarpPlan} from '../mask-warp/gpu-raster-mask-warp';
import {
  getRasterMaskAssociationAccumulationWGSL,
  getRasterMaskAssociationPublicationWGSL,
  getRasterMaskAssociationValidationWGSL,
  RASTER_MASK_ASSOCIATION_SELECTION_WGSL,
  RASTER_MASK_ASSOCIATION_STATUS_WGSL
} from './raster-mask-association-kernels';
import {
  RASTER_MASK_ASSOCIATION_CHOICE_STRIDE,
  RASTER_MASK_ASSOCIATION_TALLY_HEADER_LENGTH
} from './raster-mask-association-parameters';

const OPERATION = 'GPURasterMaskWarp';
// Two dictionaries, two scratch views and three output columns in either publication pass.
const ASSOCIATION_STORAGE_BINDING_COUNT = 7;

export function preflightRasterMaskAssociation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, association}: RasterMaskWarpPlan
): void {
  if (!association) return;
  validateMaximumCount(
    id,
    'association storage bindings per shader stage',
    ASSOCIATION_STORAGE_BINDING_COUNT,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  const {tallyLength, choiceLength} = getScratchLengths(association);
  for (const [name, length] of [
    ['tallies', tallyLength],
    ['choices', choiceLength]
  ] as const) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      `association ${name} scratch`,
      length * Uint32Array.BYTES_PER_ELEMENT,
      'reduce association instance capacities'
    );
  }
}

export function createRasterMaskAssociationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, association, pixelCount, output, inputComplete, flowComplete}: RasterMaskWarpPlan
): readonly GPUCommandNode<Parameters>[] {
  if (!association) return [];
  const {previousInstanceCapacity, currentInstanceCapacity} = association;
  const {tallyLength, choiceLength} = getScratchLengths(association);
  const tallyView = createTransientView(
    graph,
    `${id}-internal-association-tallies`,
    'uint32',
    tallyLength
  );
  const choiceView = createTransientView(
    graph,
    `${id}-internal-association-choices`,
    'uint32',
    choiceLength
  );
  const tallyRead = getWGSLKernelBinding('tallies', tallyView);
  const tallyAtomic = getWGSLKernelBinding('tallies', tallyView, 'atomic');
  const choiceRead = getWGSLKernelBinding('choices', choiceView);
  const dictionaries = [
    getWGSLKernelBinding('previousInstanceIds', association.previousInstanceIds),
    getWGSLKernelBinding('currentInstanceIds', association.currentInstanceIds)
  ];
  const certificateBindings = [];
  if (inputComplete) {
    certificateBindings.push(getWGSLKernelBinding('previousCertificate', inputComplete));
  }
  if (flowComplete) certificateBindings.push(getWGSLKernelBinding('flowCertificate', flowComplete));
  if (association.currentComplete) {
    certificateBindings.push(
      getWGSLKernelBinding('currentCertificate', association.currentComplete)
    );
  }
  const constants = {
    PREVIOUS_INSTANCE_CAPACITY: previousInstanceCapacity,
    CURRENT_INSTANCE_CAPACITY: currentInstanceCapacity
  };
  const nodes = [
    createFillNode(graph, {
      id: `${id}-association-clear`,
      operation: OPERATION,
      view: tallyView,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-association-validate`,
      operation: OPERATION,
      invocationCount: Math.max(previousInstanceCapacity, currentInstanceCapacity),
      constants,
      bindings: [tallyAtomic, ...dictionaries, ...certificateBindings],
      ...getRasterMaskAssociationValidationWGSL(certificateBindings.map(binding => binding.name))
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-association-accumulate`,
      operation: OPERATION,
      invocationCount: pixelCount,
      constants,
      bindings: [
        tallyAtomic,
        ...dictionaries,
        getWGSLKernelBinding('warpedInstances', output.values),
        getWGSLKernelBinding('warpedValidity', output.validity),
        getWGSLKernelBinding('currentInstances', association.currentValues),
        ...(association.currentValidity
          ? [getWGSLKernelBinding('currentValidity', association.currentValidity)]
          : [])
      ],
      ...getRasterMaskAssociationAccumulationWGSL(association.currentValidity !== undefined)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-association-select`,
      operation: OPERATION,
      invocationCount: previousInstanceCapacity + currentInstanceCapacity,
      constants,
      bindings: [tallyRead, getWGSLKernelBinding('choices', choiceView, 'read_write')],
      ...RASTER_MASK_ASSOCIATION_SELECTION_WGSL
    })
  ];
  for (const side of ['previous', 'current'] as const) {
    const isPrevious = side === 'previous';
    const rows = association.output[side];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-association-publish-${side}`,
        operation: OPERATION,
        invocationCount: isPrevious ? previousInstanceCapacity : currentInstanceCapacity,
        constants: {PREVIOUS_INSTANCE_CAPACITY: previousInstanceCapacity},
        bindings: [
          tallyRead,
          choiceRead,
          getWGSLKernelBinding(
            'ownInstanceIds',
            isPrevious ? association.previousInstanceIds : association.currentInstanceIds
          ),
          getWGSLKernelBinding(
            'oppositeInstanceIds',
            isPrevious ? association.currentInstanceIds : association.previousInstanceIds
          ),
          getWGSLKernelBinding('matchedInstanceIds', rows.matchedInstanceIds, 'read_write'),
          getWGSLKernelBinding('intersectionOverUnion', rows.intersectionOverUnion, 'read_write'),
          getWGSLKernelBinding('associationStatus', rows.associationStatus, 'read_write')
        ],
        ...getRasterMaskAssociationPublicationWGSL(side)
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-association-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        tallyRead,
        getWGSLKernelBinding('complete', association.output.status.complete, 'read_write'),
        getWGSLKernelBinding('invalidCount', association.output.status.invalidCount, 'read_write')
      ],
      ...RASTER_MASK_ASSOCIATION_STATUS_WGSL
    })
  );
  return nodes;
}

function getScratchLengths(association: NonNullable<RasterMaskWarpPlan['association']>) {
  const {previousInstanceCapacity, currentInstanceCapacity} = association;
  const totalInstanceCapacity = previousInstanceCapacity + currentInstanceCapacity;
  return {
    tallyLength:
      RASTER_MASK_ASSOCIATION_TALLY_HEADER_LENGTH +
      totalInstanceCapacity +
      previousInstanceCapacity * currentInstanceCapacity,
    choiceLength: RASTER_MASK_ASSOCIATION_CHOICE_STRIDE * totalInstanceCapacity
  };
}
