// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUIndexedMeshPort} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPUMeshExpansionOutput} from './gpu-mesh-expansion';
import {
  COPY_MESH_POSITION_WGSL,
  createMeshScratch,
  GET_MESH_COMPACT_ROW_WGSL,
  getMeshCompactStatusNodes,
  getMeshPositionBinding,
  getMeshScanNodes,
  MESH_EXPANSION_OPERATION
} from './mesh-conversion-kernels';
import {preflightMeshConversionKernels} from './mesh-conversion-layout';

const LOAD_INDEXED_FACE_WGSL = /* wgsl */ `
fn getIndexedFace(faceRow: u32) -> vec3u {
  let word = inputTrianglesOffset + faceRow * 3u;
  return vec3u(inputTriangles[word], inputTriangles[word + 1u], inputTriangles[word + 2u]);
}
`;

export function getMeshExpansionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GPUIndexedMeshPort,
  output: GPUMeshExpansionOutput
) {
  const operation = MESH_EXPANSION_OPERATION;
  const scratch = (name: string, length: number) => createMeshScratch(graph, id, name, length);
  const kernel = (
    variant: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => createWGSLKernelNode(graph, {id: `${id}-${variant}`, operation, variant, ...props});
  const triangleCapacity = output.positions.length / 3;
  const inputTriangleCapacity = input.triangles.length;
  const status = input.status;
  const limit = status.iterationLimitReached;
  // The input summary is the largest group. It binds six required input words,
  // the optional smoothing limit and one scratch binding.
  preflightMeshConversionKernels(graph, id, 7 + Number(limit !== undefined), inputTriangleCapacity);
  // Match the shared compact status layout, with the clamped vertex count in word two.
  const inputInfo = scratch('input-info', 3);
  const nodes = [
    kernel('input-status', {
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('sourceCount', status.count),
        getWGSLKernelBinding('sourceRequiredCount', status.requiredCount),
        getWGSLKernelBinding('sourceVertexCount', status.vertexCount),
        getWGSLKernelBinding('sourceRequiredVertexCount', status.requiredVertexCount),
        getWGSLKernelBinding('sourceOverflow', status.overflow),
        getWGSLKernelBinding('sourceComplete', status.complete),
        ...(limit ? [getWGSLKernelBinding('sourceIterationLimit', limit)] : []),
        getWGSLKernelBinding('inputInfo', inputInfo, 'read_write')
      ],
      body: /* wgsl */ `
let reported = sourceCount[sourceCountOffset];
let reportedVertices = sourceVertexCount[sourceVertexCountOffset];
let live = min(reported, ${inputTriangleCapacity}u);
let liveVertices = min(reportedVertices, ${input.positions.length}u);
let lost = live != reported || liveVertices != reportedVertices ||
  reported != sourceRequiredCount[sourceRequiredCountOffset] ||
  reportedVertices != sourceRequiredVertexCount[sourceRequiredVertexCountOffset] ||
  sourceOverflow[sourceOverflowOffset] != 0u || sourceComplete[sourceCompleteOffset] != 1u
  ${limit ? '|| sourceIterationLimit[sourceIterationLimitOffset] != 0u' : ''};
inputInfo[inputInfoOffset] = live;
inputInfo[inputInfoOffset + 1u] = u32(!lost);
inputInfo[inputInfoOffset + 2u] = liveVertices;
`
    })
  ];
  let eligiblePrefix: GraphDataView<'uint32'> | undefined;
  if (inputTriangleCapacity > 0) {
    const eligibleFlags = scratch('eligible-flags', inputTriangleCapacity);
    eligiblePrefix = scratch('eligible-prefix', inputTriangleCapacity);
    const triangles = getWGSLKernelBinding('inputTriangles', input.triangles);
    nodes.push(
      kernel('mark-faces', {
        invocationCount: inputTriangleCapacity,
        bindings: [
          triangles,
          getWGSLKernelBinding('inputInfo', inputInfo),
          getWGSLKernelBinding('eligibleFlags', eligibleFlags, 'read_write')
        ],
        declarations: LOAD_INDEXED_FACE_WGSL,
        body: /* wgsl */ `
var eligible = false;
if (index < inputInfo[inputInfoOffset]) {
  eligible = all(getIndexedFace(index) < vec3u(inputInfo[inputInfoOffset + 2u]));
}
eligibleFlags[eligibleFlagsOffset + index] = u32(eligible);
`
      }),
      ...getMeshScanNodes(graph, id, 'eligible-face-scan', eligibleFlags, eligiblePrefix)
    );
    if (triangleCapacity > 0 && input.positions.length > 0) {
      nodes.push(
        kernel('emit-faces', {
          invocationCount: inputTriangleCapacity,
          bindings: [
            triangles,
            getWGSLKernelBinding('eligiblePrefix', eligiblePrefix),
            getMeshPositionBinding('inputPositions', input.positions),
            getMeshPositionBinding('outputPositions', output.positions, 'read_write'),
            getWGSLKernelBinding('triangleSourceRows', output.triangleSourceRows, 'read_write')
          ],
          declarations:
            LOAD_INDEXED_FACE_WGSL + GET_MESH_COMPACT_ROW_WGSL + COPY_MESH_POSITION_WGSL,
          body: /* wgsl */ `
let destination = getMeshCompactRow(index);
if (destination >= ${triangleCapacity}u) { return; }
let face = getIndexedFace(index);
let firstCorner = destination * 3u;
copyMeshPosition(face.x, firstCorner);
copyMeshPosition(face.y, firstCorner + 1u);
copyMeshPosition(face.z, firstCorner + 2u);
triangleSourceRows[triangleSourceRowsOffset + destination] = index;
`
        })
      );
    }
  }
  nodes.push(
    ...getMeshCompactStatusNodes(
      graph,
      id,
      operation,
      output.status,
      inputInfo,
      triangleCapacity,
      eligiblePrefix
    )
  );
  return nodes;
}
