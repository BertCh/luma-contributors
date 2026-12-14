// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUOverflowStatusPort
} from '../../analysis-core/contracts/status';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

export const MESH_WELD_OPERATION = 'GPUMeshWeld';
export const MESH_EXPANSION_OPERATION = 'GPUMeshExpansion';

// At most four 256-way levels, then at most three propagation passes, for the row caps.
export const MAXIMUM_MESH_SCAN_COMMAND_NODES = 7;

export type MeshCompactStatus = Required<
  GPUCardinalityPort & GPUOverflowStatusPort & GPUCompletenessStatusPort & GPUInvalidStatusPort
>;

export function validateMeshCompactStatusBindings(id: string, status: MeshCompactStatus): void {
  validateDisjointWritableViews(id, {
    'output.status.count': status.count,
    'output.status.requiredCount': status.requiredCount,
    'output.status.invalidCount': status.invalidCount
  });
  validateDisjointWritableViews(id, {
    'output.status.overflow': status.overflow,
    'output.status.complete': status.complete
  });
}

export function createMeshScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: string,
  length: number
): GraphDataView<'uint32'> {
  return createContributorTransientView(graph, `${id}-internal-${name}`, 'uint32', length);
}

export function getMeshScanNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: string,
  input: GraphDataView<'uint32'>,
  output: GraphDataView<'uint32'>
) {
  return new GPUScan({
    id: `${id}-internal-${name}`,
    input,
    output,
    mode: 'inclusive'
  }).getCommandNodes(graph);
}

/** Bind packed positions as raw words to preserve signed zero and subnormal coordinates. */
export function getMeshPositionBinding(
  name: string,
  view: GraphDataView<'float32x3'>,
  access: 'read' | 'read_write' = 'read'
): WGSLKernelBinding {
  return {name, view, type: 'u32', access};
}

export const COPY_MESH_POSITION_WGSL = /* wgsl */ `
fn copyMeshPosition(sourceRow: u32, destinationRow: u32) {
  let sourceWord = inputPositionsOffset + sourceRow * 3u;
  let destinationWord = outputPositionsOffset + destinationRow * 3u;
  outputPositions[destinationWord] = inputPositions[sourceWord];
  outputPositions[destinationWord + 1u] = inputPositions[sourceWord + 1u];
  outputPositions[destinationWord + 2u] = inputPositions[sourceWord + 2u];
}
`;

/** On an inclusive scan, a row that raises the prefix owns the output row prefix - 1. */
export const GET_MESH_COMPACT_ROW_WGSL = /* wgsl */ `
fn getMeshCompactRow(sourceRow: u32) -> u32 {
  let prefix = eligiblePrefix[eligiblePrefixOffset + sourceRow];
  var previous = 0u;
  if (sourceRow > 0u) {
    previous = eligiblePrefix[eligiblePrefixOffset + sourceRow - 1u];
  }
  if (prefix == previous) { return 0xffffffffu; }
  return prefix - 1u;
}
`;

export function getMeshCompactStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  status: MeshCompactStatus,
  inputInfo: GraphDataView<'uint32'>,
  triangleCapacity: number,
  acceptedPrefix?: GraphDataView<'uint32'>,
  vertexLimited?: {
    eligiblePrefix: GraphDataView<'uint32'>;
    vertexPrefix: GraphDataView<'uint32'>;
    vertexCapacity: number;
  }
) {
  const accepted = acceptedPrefix
    ? `acceptedPrefix[acceptedPrefixOffset + ${acceptedPrefix.length - 1}u]`
    : '0u';
  const eligible = vertexLimited
    ? `eligiblePrefix[eligiblePrefixOffset + ${vertexLimited.eligiblePrefix.length - 1}u]`
    : 'accepted';
  const requiredVertices = vertexLimited
    ? `vertexPrefix[vertexPrefixOffset + ${vertexLimited.vertexPrefix.length - 1}u]`
    : '0u';
  const countBindings = [
    getWGSLKernelBinding('inputInfo', inputInfo),
    ...(acceptedPrefix ? [getWGSLKernelBinding('acceptedPrefix', acceptedPrefix)] : []),
    ...(vertexLimited ? [getWGSLKernelBinding('eligiblePrefix', vertexLimited.eligiblePrefix)] : [])
  ];
  const counts = /* wgsl */ `
let accepted = ${accepted};
let retained = min(${eligible}, ${triangleCapacity}u);
let rejected = inputInfo[inputInfoOffset] - accepted;
`;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-counts`,
      operation,
      variant: 'compact-face-counts',
      invocationCount: 1,
      bindings: [
        ...countBindings,
        getWGSLKernelBinding('count', status.count, 'read_write'),
        getWGSLKernelBinding('requiredCount', status.requiredCount, 'read_write'),
        getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write')
      ],
      body: /* wgsl */ `${counts}
count[countOffset] = retained;
requiredCount[requiredCountOffset] = accepted;
invalidCount[invalidCountOffset] = rejected;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-complete`,
      operation,
      variant: 'compact-face-complete',
      invocationCount: 1,
      bindings: [
        ...countBindings,
        ...(vertexLimited
          ? [getWGSLKernelBinding('vertexPrefix', vertexLimited.vertexPrefix)]
          : []),
        getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      body: /* wgsl */ `${counts}
let didOverflow = retained < accepted || ${requiredVertices} > ${vertexLimited?.vertexCapacity ?? 0}u;
overflow[overflowOffset] = u32(didOverflow);
complete[completeOffset] = u32(!didOverflow && rejected == 0u && inputInfo[inputInfoOffset + 1u] == 1u);
`
    })
  ];
}
