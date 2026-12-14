// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';

/** Reference-tier cap on the combined draw, and thus on each reverse-order response scan. */
export const MAXIMUM_SURVEY_REPLACEMENT_POOL_COUNT = 4096;

/**
 * Resolve a single stratum in one invocation. The first sampleCount sites in reverse hierarchical
 * order are the base. Visit the reserve in the same order and accept only enough to fill the base.
 * The original reserve list is published regardless of eligibility and consumption.
 */
export function createSurveyReplacementNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    firstPool: number;
    firstSelected: number;
    firstOversample: number;
    sampleCount: number;
    oversampleCount: number;
    statusIndex: number;
    poolRows: GraphDataView<'uint32'>;
    poolProbabilities: GraphDataView<'float32'>;
    rolePhaseIndex: number;
    poolProbabilityOffset: number;
    /** Present only for a circular pool that needs restoring to ascending hierarchical rank. */
    codes?: GraphDataView<'uint32'>;
    mask?: GraphDataView<'uint32'>;
    selectedRows: GraphDataView<'uint32'>;
    selectedProbabilities: GraphDataView<'float32'>;
    oversampleRows?: GraphDataView<'uint32'>;
    status: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const drawCount = props.sampleCount + props.oversampleCount;
  let paddedCount = 4;
  let digitCount = 1;
  while (paddedCount < drawCount) {
    paddedCount *= 4;
    digitCount++;
  }
  const reorders = props.oversampleCount > 0;
  const missing = 'bitcast<f32>(0x7fc00000u | (index & 0u))';
  return createWGSLKernelNode(graph, {
    id: props.id,
    operation: 'GPUSpatialBalancedSample',
    variant: 'reverse-hierarchical-replacement',
    // Reference tier, serial combined draw and padded traversal
    // at most four times MAXIMUM_SURVEY_REPLACEMENT_POOL_COUNT = 4096, enforced at construction.
    // contract-allow: single-invocation
    invocationCount: 1,
    bindings: [
      {name: 'poolRows', view: props.poolRows, type: 'u32', access: 'read'},
      {name: 'poolProbabilities', view: props.poolProbabilities, type: 'f32', access: 'read'},
      {name: 'selectedRows', view: props.selectedRows, type: 'u32', access: 'read_write'},
      {
        name: 'selectedProbabilities',
        view: props.selectedProbabilities,
        type: 'f32',
        access: 'read_write'
      },
      {name: 'status', view: props.status, type: 'u32', access: 'read_write'},
      ...(props.codes
        ? [{name: 'codes', view: props.codes, type: 'u32' as const, access: 'read' as const}]
        : []),
      ...(props.mask
        ? [{name: 'mask', view: props.mask, type: 'u32' as const, access: 'read' as const}]
        : []),
      ...(props.oversampleRows
        ? [
            {
              name: 'oversampleRows',
              view: props.oversampleRows,
              type: 'u32' as const,
              access: 'read_write' as const
            }
          ]
        : [])
    ],
    declarations: `
const DRAW_COUNT = ${drawCount}u;
const SAMPLE_COUNT = ${props.sampleCount}u;
const FIRST_POOL = ${props.firstPool}u;
const FIRST_SELECTED = ${props.firstSelected}u;
const FIRST_OVERSAMPLE = ${props.firstOversample}u;
const STATUS_INDEX = ${props.statusIndex}u;
fn poolRow(ordinal: u32) -> u32 {
  return poolRows[poolRowsOffset + FIRST_POOL + ordinal];
}`,
    body: `for (var slot = 0u; slot < SAMPLE_COUNT; slot++) {
    selectedRows[selectedRowsOffset + FIRST_SELECTED + slot] = 0xffffffffu;
    selectedProbabilities[selectedProbabilitiesOffset + FIRST_SELECTED + slot] =
      ${missing};
  }
  if (status[statusOffset + STATUS_INDEX + 1u] != 0u) {
    ${
      props.oversampleRows
        ? `for (var reserve = 0u; reserve < ${props.oversampleCount}u; reserve++) {
      oversampleRows[oversampleRowsOffset + FIRST_OVERSAMPLE + reserve] = 0xffffffffu;
    }`
        : ''
    }
    return;
  }

  var hierarchicalStart = 0u;
  ${
    props.codes
      ? `// Equal-probability circular selection wraps at most once in (code, row) order.
  let firstRow = poolRow(0u);
  let firstCode = codes[codesOffset + firstRow];
  for (var ordinal = 1u; ordinal < DRAW_COUNT; ordinal++) {
    let row = poolRow(ordinal);
    let code = codes[codesOffset + row];
    if (code < firstCode || (code == firstCode && row < firstRow)) {
      hierarchicalStart = ordinal;
      break;
    }
  }`
      : ''
  }

  ${
    reorders
      ? `var visited: array<u32, ${Math.ceil(drawCount / 32)}>;
  let rolePhase = u32(poolProbabilities[poolProbabilitiesOffset + ${props.rolePhaseIndex}u]);`
      : ''
  }
  var orderPosition = 0u;
  ${props.mask ? 'var respondedBaseCount = 0u;' : ''}
  var selectedCount = 0u;
  for (var ordinal = 0u; ordinal < ${reorders ? `${paddedCount}u` : 'DRAW_COUNT'}; ordinal++) {
    ${
      reorders
        ? `// Reverse the base-4 digits by reversing bits and restoring each adjacent pair.
    let reversed = reverseBits(ordinal);
    let reversedPairs = ((reversed & 0xaaaaaaaau) >> 1u) | ((reversed & 0x55555555u) << 1u);
    let hierarchicalRank = ((reversedPairs >> ${32 - 2 * digitCount}u) * DRAW_COUNT) / ${paddedCount}u;
    // Unequal subdivisions of the padded rank interval can reach the same site more than once.
    let word = hierarchicalRank >> 5u;
    let bit = 1u << (hierarchicalRank & 31u);
    if ((visited[word] & bit) != 0u) { continue; }
    visited[word] |= bit;
    let poolOrdinal = (hierarchicalStart + hierarchicalRank + rolePhase) % DRAW_COUNT;`
        : 'let poolOrdinal = ordinal;'
    }
    let row = poolRow(poolOrdinal);
    ${
      props.oversampleRows
        ? `if (orderPosition >= SAMPLE_COUNT) {
      oversampleRows[oversampleRowsOffset + FIRST_OVERSAMPLE + orderPosition - SAMPLE_COUNT] = row;
    }`
        : ''
    }
    ${
      props.mask
        ? `let responds = mask[maskOffset + row] != 0u;
    if (responds && orderPosition < SAMPLE_COUNT) { respondedBaseCount++; }`
        : ''
    }
    orderPosition++;
    if (selectedCount < SAMPLE_COUNT${props.mask ? ' && responds' : ''}) {
      let destination = FIRST_SELECTED + selectedCount;
      selectedRows[selectedRowsOffset + destination] = row;
      let poolProbability = poolProbabilities[poolProbabilitiesOffset + FIRST_POOL + poolOrdinal];
      selectedProbabilities[selectedProbabilitiesOffset + destination] = ${reorders ? 'poolProbability * (f32(SAMPLE_COUNT) / f32(DRAW_COUNT))' : 'poolProbability'};
      ${props.poolProbabilityOffset > 0 ? `selectedProbabilities[selectedProbabilitiesOffset + ${props.poolProbabilityOffset}u + destination] = poolProbability;` : ''}
      selectedCount++;
    }
  }
  ${
    props.mask
      ? `if (respondedBaseCount < SAMPLE_COUNT) {
    for (var slot = 0u; slot < selectedCount; slot++) {
      selectedProbabilities[selectedProbabilitiesOffset + FIRST_SELECTED + slot] = ${missing};
    }
  }`
      : ''
  }
  status[statusOffset + STATUS_INDEX] = selectedCount;
  status[statusOffset + STATUS_INDEX + 1u] = select(3u, 0u, selectedCount == SAMPLE_COUNT);`
  });
}
