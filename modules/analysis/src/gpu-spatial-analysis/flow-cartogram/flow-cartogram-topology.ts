// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {getNextPowerOfTwo} from '../../analysis-core/kernels/gpu-contributor-utils';
import {NODE_OVERLAPS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getOffsetRangeSearchSource} from '../../raster-analysis/polygon-rasterization/polygon-rasterization-parameters';
import {getSegmentBVHNodes} from '../../analysis-core/graph-support/segment-bvh';
import {SEGMENT_PREDICATES_WGSL} from '../segment-intersection/segment-intersection-wgsl';

/** Independently certify the straight edges of the rounded caller-visible geometry. */
export function createFlowTopologyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x2'>,
  ringOffsets: GraphDataView<'uint32'>,
  crossingDetected: GraphDataView<'uint32'>,
  topologyFailure: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const vertexCount = positions.length;
  const minima = createTransientView(graph, `${id}-minima`, 'float32x2', vertexCount);
  const maxima = createTransientView(graph, `${id}-maxima`, 'float32x2', vertexCount);
  const evidence = createTransientView(graph, `${id}-evidence`, 'uint32', vertexCount);
  const maximumEvidence = createTransientView(graph, `${id}-maximum-evidence`, 'uint32', 1);
  const bind = getWGSLKernelBinding;
  const geometryBindings = [bind('positions', positions), bind('rings', ringOffsets)];
  const geometryWGSL = /* wgsl */ `
${getOffsetRangeSearchSource('findRing', 'rings', ringOffsets.length - 1)}
fn getPosition(vertex: u32) -> vec2f {
  let row = positionsOffset + 2u * vertex;
  return vec2f(positions[row], positions[row + 1u]);
}
fn nextVertex(vertex: u32, ring: u32) -> u32 {
  return select(vertex + 1u, rings[ringsOffset + ring], vertex + 1u == rings[ringsOffset + ring + 1u]);
}
fn finitePoint(point: vec2f) -> bool {
  return isFiniteBits(point.x) && isFiniteBits(point.y);
}
`;
  const operation = 'GPUFlowCartogram';
  const {bvh, nodes: bvhNodes} = getSegmentBVHNodes(graph, {
    id,
    operation,
    minima,
    maxima,
    leafCapacity: getNextPowerOfTwo(vertexCount),
    spatialSort: vertexCount >= 1024
  });
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-edge-bounds`,
      operation,
      invocationCount: vertexCount,
      bindings: [
        ...geometryBindings,
        bind('minima', minima, 'read_write'),
        bind('maxima', maxima, 'read_write')
      ],
      declarations: `${SEGMENT_PREDICATES_WGSL}\n${geometryWGSL}`,
      body: `var lower = vec2f(ORIENT_FLOAT_MAXIMUM);
var upper = -lower;
let ring = findRing(index);
if (ring != SEGMENT_NONE) {
  let start = getPosition(index);
  let finish = getPosition(nextVertex(index, ring));
  if (finitePoint(start) && finitePoint(finish) && any(start != finish)) {
    lower = min(start, finish);
    upper = max(start, finish);
  }
}
let row = 2u * index;
minima[minimaOffset + row] = lower.x;
minima[minimaOffset + row + 1u] = lower.y;
maxima[maximaOffset + row] = upper.x;
maxima[maximaOffset + row + 1u] = upper.y;`
    }),
    ...bvhNodes,
    createWGSLKernelNode(graph, {
      id: `${id}-check-crossings`,
      operation,
      invocationCount: vertexCount,
      bindings: [
        ...geometryBindings,
        bind('nodeMinima', bvh.nodeMinima),
        bind('nodeMaxima', bvh.nodeMaxima),
        bind('leafIds', bvh.leafIds),
        bind('evidence', evidence, 'read_write')
      ],
      declarations: `
${SEGMENT_PREDICATES_WGSL}
${geometryWGSL}
${NODE_OVERLAPS_WGSL}
const INTERNAL_NODE_COUNT: u32 = ${bvh.internalNodeCount}u;
const VERTEX_COUNT: u32 = ${vertexCount}u;`,
      body: `evidence[evidenceOffset + index] = 0u;
let ring = findRing(index);
if (ring == SEGMENT_NONE) { return; }
let start = getPosition(index);
let finish = getPosition(nextVertex(index, ring));
if (!(finitePoint(start) && finitePoint(finish))) {
  evidence[evidenceOffset + index] = 1u;
  return;
}
if (all(start == finish)) { return; }
let lower = min(start, finish);
let upper = max(start, finish);
var uncertain = false;
var node = 0u;
// Stackless depth-first traversal of the published complete binary tree.
loop {
  if (nodeOverlaps(node, lower, upper)) {
    if (node < INTERNAL_NODE_COUNT) {
      node = node * 2u + 1u;
      continue;
    }
    let other = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
    if (other > index && other < VERTEX_COUNT) {
      let otherRing = findRing(other);
      let otherStart = getPosition(other);
      let otherFinish = getPosition(nextVertex(other, otherRing));
      // Edges that meet at a shared endpoint cannot cross in both interiors.
      if (any(otherStart != otherFinish) && any(start != otherStart) && any(start != otherFinish) &&
          any(finish != otherStart) && any(finish != otherFinish)) {
        let hit = classifySegments(start, finish, otherStart, otherFinish, false);
        if (hit.kind == KIND_PROPER) {
          evidence[evidenceOffset + index] = 2u;
          return;
        }
        uncertain = uncertain || hit.kind == KIND_UNCERTAIN;
      }
    }
  }
  while (node != 0u && (node & 1u) == 0u) { node = (node - 1u) / 2u; }
  if (node == 0u) { break; }
  node += 1u;
}
evidence[evidenceOffset + index] = u32(uncertain);`
    }),
    ...new GPUReduction({
      id: `${id}-maximum-evidence`,
      input: evidence,
      output: maximumEvidence,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-evidence`,
      operation,
      invocationCount: 1,
      bindings: [
        bind('maximumEvidence', maximumEvidence),
        bind('overflow', bvh.overflow),
        bind('failure', topologyFailure, 'read_write'),
        bind('crossingDetected', crossingDetected, 'read_write')
      ],
      body: `let result = maximumEvidence[maximumEvidenceOffset];
failure[failureOffset] = u32(result != 0u || overflow[overflowOffset] != 0u);
crossingDetected[crossingDetectedOffset] = u32(result == 2u);`
    })
  ];
}
