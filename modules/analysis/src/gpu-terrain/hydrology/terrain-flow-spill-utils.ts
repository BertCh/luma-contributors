// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getBoundedDispatchLayout,
  type GPUCommandGraph,
  type GPUCommandGraphNodeCondition,
  type GPUCommandNode,
  type GraphBufferUse
} from '@luma.gl/graph/gpu-core';
import {
  createRasterIterationState,
  RASTER_GATE_INTERVAL,
  type RasterIterationState
} from '../../raster-analysis/cost-distance/raster-relaxation';
import {createContributorTransientView} from '../../raster-analysis/cost-distance/raster-grid-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
export {getSpillCommonWGSL} from '../../raster-analysis/raster-grid/raster-spill-wgsl';

/** Workgroup size of every spill fill kernel; gated kernels must match their gate shape. @internal */
export const SPILL_WORKGROUP_SIZE = 256;

/** `[invocationCount, workgroupSize]` of one gated kernel shape. @internal */
export type SpillGateShape = readonly [invocationCount: number, workgroupSize: number];

/** Number of bits of `value`: `floor(log2(value)) + 1` for `value >= 1`, 0 for 0. @internal */
export function getSpillBitLength(value: number): number {
  return 32 - Math.clz32(value);
}

/**
 * Unrolled rounds of a pointer-jumping loop over a list or forest path of at most `length`
 * elements: `ceil(log2(length))` doublings plus one that confirms that nothing changed, rounded up
 * to the gate group size so that ping-pong buffers end in the first pair. @internal
 */
export function getSpillRoundCount(length: number): number {
  const doublings = getSpillBitLength(Math.max(length, 2) - 1);
  return Math.ceil((doublings + 1) / RASTER_GATE_INTERVAL) * RASTER_GATE_INTERVAL;
}

/** Condition and resource uses that gate one kernel on one slot of a dispatch gate. @internal */
export type SpillGateUse<Parameters> = {
  condition: GPUCommandGraphNodeCondition<Parameters>;
  extraResources: GraphBufferUse[];
};

/** Returns the gate use of slot `slot` of `gate` for the node `nodeId`. @internal */
export function getSpillGateUse<Parameters>(
  gate: WGSLDispatchGate<Parameters>,
  slot: number,
  nodeId: string
): SpillGateUse<Parameters> {
  const {condition, extraResources} = gate.getGate(slot);
  return {condition: {...condition, id: `${nodeId}-gate`}, extraResources};
}

/**
 * Creates the state of a gated loop whose rounds contain kernels of several shapes. Slot `i` of the
 * dispatch gate holds `shapes[i]`; `status` has `statusLength` words (at least four, see
 * {@link RasterIterationState}). The loop helpers of `raster-relaxation` gate their rounds on slot 0.
 *
 * @internal
 */
export function createSpillLoopState<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    contributorId: string;
    shapes: readonly SpillGateShape[];
    statusLength?: number;
  }
): RasterIterationState<Parameters> {
  if (props.shapes.length === 1 && (props.statusLength ?? 4) === 4) {
    return createRasterIterationState(
      graph,
      props.id,
      props.operation,
      props.shapes[0][0],
      props.contributorId
    );
  }
  const gate = createWGSLDispatchGate(graph, {
    id: `${props.id}-dispatch`,
    operation: props.operation,
    shapes: props.shapes
  });
  return {
    status: createContributorTransientView(
      graph,
      props.operation,
      props.contributorId,
      `${props.id}-status`,
      'uint32',
      props.statusLength ?? 4
    ),
    dispatch: gate.view,
    gate,
    layout: getBoundedDispatchLayout(
      props.operation,
      Math.max(props.shapes[0][0], 1),
      props.shapes[0][1],
      graph.device.limits.maxComputeWorkgroupsPerDimension
    ),
    invocationCount: props.shapes[0][0]
  };
}

/**
 * Returns a one-thread node that initializes `state` for a loop that may be switched off: when the
 * WGSL boolean expression `enabledExpression` is true it writes `[0, 1, 0, 0, ...]` and arms the
 * gate, otherwise it writes `[0, 0, 0, 0, ...]` and disarms every slot, so a disabled loop launches
 * nothing even though the dispatch buffer starts with undefined contents.
 *
 * @param enabledBindings Read bindings that `enabledExpression` uses.
 * @internal
 */
export function createSpillResetNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    state: RasterIterationState<Parameters>;
    statusLength?: number;
    enabledBindings: readonly WGSLKernelBinding[];
    enabledExpression: string;
  }
): GPUCommandNode<Parameters> {
  const words: string[] = [];
  for (let word = 0; word < (props.statusLength ?? 4); word++) {
    words.push(
      word === 1
        ? 'status[statusOffset + 1u] = select(0u, 1u, enabled);'
        : `status[statusOffset + ${word}u] = 0u;`
    );
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'spill-reset',
    bindings: [
      ...props.enabledBindings,
      {name: 'status', view: props.state.status, type: 'u32', access: 'read_write'},
      props.state.gate.binding
    ],
    invocationCount: 1,
    body: `let enabled = ${props.enabledExpression};
  ${words.join('\n  ')}
  if (enabled) {
    ${props.state.gate.armWGSL}
  } else {
    ${props.state.gate.disarmWGSL}
  }`
  });
}
