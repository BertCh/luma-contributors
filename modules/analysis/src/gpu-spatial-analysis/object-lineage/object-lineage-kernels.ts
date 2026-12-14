// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  WGSLKernelBinding,
  WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_FEATURE_CONFLATION_CHANGE} from '../feature-conflation/feature-conflation-types';
import {GPU_OBJECT_LINEAGE_EVENT, GPU_OBJECT_LINEAGE_NO_ROW} from './object-lineage-types';

export type AddLineageKernel<Parameters> = (
  variant: string,
  options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
) => void;

export function read(
  name: string,
  view: GraphDataView,
  type: 'u32' | 'f32' = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

export function write(
  name: string,
  view: GraphDataView,
  type: 'u32' | 'f32' | 'atomic<u32>' = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

export const LINEAGE_STATE_WORDS = 3;
export const LINEAGE_WGSL = /* wgsl */ `
const NO_ROW: u32 = ${GPU_OBJECT_LINEAGE_NO_ROW}u;
const INPUT_INCOMPLETE: u32 = 0u;
const APPROXIMATION: u32 = 1u;
const INVALID_METRICS: u32 = 2u;
${Object.entries(GPU_OBJECT_LINEAGE_EVENT)
  .map(([name, value]) => `const EVENT_${name.toUpperCase()}: u32 = ${value}u;`)
  .join('\n')}
`;

export const STORE_EVENT_WGSL = /* wgsl */ `
fn storeEvents(slot: u32, epoch: u32, eventMask: u32, sourceRow: u32, destinationRow: u32, confidence: f32) {
  eventCounts[eventCountsOffset + slot] = countOneBits(eventMask);
  if (eventMask == 0u) { return; }
  let address = eventRecordsOffset + slot * 4u;
  eventRecords[address] = (epoch << 8u) | eventMask;
  eventRecords[address + 1u] = sourceRow;
  eventRecords[address + 2u] = destinationRow;
  eventRecords[address + 3u] = bitcast<u32>(confidence);
}
`;

export const TRANSITION_WGSL = /* wgsl */ `
const NO_PAIR: u32 = 0u;
const BAD_PAIR: u32 = 1u;
const STRUCTURAL_PAIR: u32 = 2u;
const UNCHANGED_PAIR: u32 = 3u;
const MOVE_PAIR: u32 = 4u;
const MODIFY_PAIR: u32 = 5u;
const DEGREE_WORD: u32 = 0u;
const PREFERRED_WORD: u32 = 1u;
const INHERITED_WORD: u32 = 2u;
const CONFLATION_UNCHANGED: u32 = ${GPU_FEATURE_CONFLATION_CHANGE.unchanged}u;
const CONFLATION_MOVED: u32 = ${GPU_FEATURE_CONFLATION_CHANGE.moved}u;
const CONFLATION_RESHAPED: u32 = ${GPU_FEATURE_CONFLATION_CHANGE.reshaped}u;
const CONFLATION_MAXIMUM_CLASS: u32 = ${GPU_FEATURE_CONFLATION_CHANGE.merged}u;
`;

export const STRUCTURAL_FEATURE_WGSL = /* wgsl */ `
fn getComponent(node: u32) -> u32 {
  return featureEvidence[featureEvidenceOffset + node * 3u + 1u];
}
fn isStructural(component: u32) -> bool {
  if (component == NO_ROW) { return false; }
  let address = componentCountsOffset + component * 2u;
  return componentCounts[address] > 1u || componentCounts[address + 1u] > 1u;
}
`;
