// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {WGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_LOCATION_ALLOCATION_STATUS_LAYOUT} from '../location-allocation/gpu-location-allocation';

export function readBinding(
  name: string,
  view: GraphDataView<'uint32' | 'float32'>
): WGSLKernelBinding {
  return {name, view, type: view.format === 'uint32' ? 'u32' : 'f32', access: 'read'};
}

export function writeBinding(
  name: string,
  view: GraphDataView<'uint32' | 'float32'>,
  atomic = false
): WGSLKernelBinding {
  return {
    ...readBinding(name, view),
    ...(atomic ? {type: 'atomic<u32>'} : {}),
    access: 'read_write'
  };
}

export const ALLOCATION_INVALID_WGSL = `allocationStatus[allocationStatusOffset + ${GPU_LOCATION_ALLOCATION_STATUS_LAYOUT.invalidCount}u] != 0u`;

export const REACHABLE_COST_WGSL = /* wgsl */ `
const NONE: u32 = 0xffffffffu;
const UNREACHABLE_BITS: u32 = 0x7f800000u;
fn getUnreachableCost() -> f32 {
  var bits = UNREACHABLE_BITS;
  return bitcast<f32>(bits);
}
fn isReachable(cost: f32) -> bool {
  return (bitcast<u32>(cost) & 0x7fffffffu) < UNREACHABLE_BITS;
}
`;
