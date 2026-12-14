// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {rasterBinding} from '../remote-sensing/raster-kernel-utils';
import {
  RASTER_DATE_AXIS_WORDS_WGSL,
  getGPURasterDateAxisBinding,
  getGPURasterDateBoundWGSL,
  type GPURasterIrregularDateAxis
} from './raster-irregular-date-axis';

/**
 * Maps acquisition times to climatology slots. Interval i is [boundaries[i], boundaries[i + 1])
 * and maps to slotIndices[i]. Repeated slots are allowed, for example across calendar years.
 */
export type GPURasterDateSlots = {
  /** At least two strictly increasing Int64 rows, using the date axis's encoding, unit and epoch. */
  boundaries: GraphDataView<'uint32x2'>;
  /** Exactly one entry per interval. Entries outside slotCount and uncovered dates are skipped. */
  slotIndices: GraphDataView<'uint32'>;
};

/** Bound the shared calendar table to roughly 2,800 years of daily intervals. */
const MAXIMUM_RASTER_DATE_SLOT_INTERVAL_COUNT = 2 ** 20;

export function captureGPURasterDateSlots(
  id: string,
  dateSlots: GPURasterDateSlots
): GPURasterDateSlots {
  validateRequirement(
    id,
    dateSlots !== null && typeof dateSlots === 'object',
    'dateSlots must be a map'
  );
  const slots = captureConstructionFields(dateSlots, ['boundaries', 'slotIndices']);
  const identity = {id, contributor: id};
  validateSinglePackedView(slots.boundaries, ['uint32x2'], identity, 'dateSlots.boundaries');
  validateSinglePackedView(slots.slotIndices, ['uint32'], identity, 'dateSlots.slotIndices');
  validateCapacity(
    id,
    'dateSlots.boundaries length',
    slots.boundaries.length,
    2,
    MAXIMUM_RASTER_DATE_SLOT_INTERVAL_COUNT + 1
  );
  validateRequirement(
    id,
    slots.slotIndices.length === slots.boundaries.length - 1,
    'dateSlots.slotIndices must hold exactly one entry per interval (boundaries.length - 1)'
  );
  return slots;
}

/** Resolves the calendar once for the whole chunk, including any inactive padding. */
export function createGPURasterDateSlotNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  sliceCount: number,
  dateAxis: GPURasterIrregularDateAxis,
  dateSlots: GPURasterDateSlots
) {
  const intervalCount = dateSlots.boundaries.length - 1;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'date slot scratch',
    sliceCount * Uint32Array.BYTES_PER_ELEMENT,
    'reduce chunkSliceCount'
  );
  const sliceSlots = createTransientView(graph, `${id}-slice-slots`, 'uint32', sliceCount);
  const node = createWGSLKernelNode(graph, {
    id: `${id}-date-slots`,
    operation,
    variant: 'date-slots',
    invocationCount: sliceCount,
    bindings: [
      getGPURasterDateAxisBinding(dateAxis),
      rasterBinding('boundaries', dateSlots.boundaries),
      rasterBinding('intervalSlots', dateSlots.slotIndices),
      rasterBinding('sliceSlots', sliceSlots, true)
    ],
    declarations: `${RASTER_DATE_AXIS_WORDS_WGSL}
fn boundaryWords(boundary: u32) -> vec2<u32> {
  let word = boundariesOffset + 2u * boundary;
  return vec2<u32>(boundaries[word], boundaries[word + 1u]);
}
${getGPURasterDateBoundWGSL('upperBoundRasterDateSlot', 'boundaryWords', intervalCount + 1, 'upper')}`,
    body: `let date = rasterAxisWords(index);
let upper = upperBoundRasterDateSlot(date);
var slot = 0xffffffffu;
if (upper > 0u && upper <= ${intervalCount}u) {
  slot = intervalSlots[intervalSlotsOffset + upper - 1u];
}
sliceSlots[sliceSlotsOffset + index] = slot;`
  });
  return {node, sliceSlots};
}
