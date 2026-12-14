// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createSaturatedCountScanNodes} from '../../analysis-core/kernels/scan-total';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getFeatureBVHNodes} from '../spatial-join/spatial-join-passes';
import {TRAJECTORY_LOCATION_MEMBERSHIP_WGSL} from '../trajectory-staypoints/trajectory-location-membership';
import {FEATURE_CONFLATION_ID} from './feature-conflation-parameters';

type Bounds = {
  minima: GraphDataView<'float32x2'>;
  maxima: GraphDataView<'float32x2'>;
};

export function getConflationCandidateNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    left: Bounds;
    right: Bounds;
    leafCapacity: number;
    searchDistance: GraphDataView<'float32'>;
    candidatePairs: GraphDataView<'uint32x2'>;
    requiredCount: GraphDataView<'uint32'>;
    leftOffsets: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    left,
    right,
    leafCapacity,
    searchDistance,
    candidatePairs,
    requiredCount,
    leftOffsets
  } = options;
  const leftCount = left.minima.length;
  const leftCounts = createTransientView(graph, `${id}-left-pair-counts`, 'uint32', leftCount);
  const {bvh, nodes: bvhNodes} = getFeatureBVHNodes(
    graph,
    id,
    right.minima,
    right.maxima,
    leafCapacity
  );
  const inputs: WGSLKernelBinding[] = [
    {name: 'leftMinima', view: left.minima, type: 'f32', access: 'read'},
    {name: 'leftMaxima', view: left.maxima, type: 'f32', access: 'read'},
    {name: 'nodeMinima', view: bvh.nodeMinima, type: 'f32', access: 'read'},
    {name: 'nodeMaxima', view: bvh.nodeMaxima, type: 'f32', access: 'read'},
    {name: 'leafIds', view: bvh.leafIds, type: 'u32', access: 'read'},
    {name: 'marginView', view: searchDistance, type: 'f32', access: 'read'}
  ];
  const declarations = /* wgsl */ `
${TRAJECTORY_LOCATION_MEMBERSHIP_WGSL}
const INTERNAL_NODES: u32 = ${bvh.internalNodeCount}u;
const RIGHT_COUNT: u32 = ${right.minima.length}u;
const PAIR_CAPACITY: u32 = ${candidatePairs.length}u;

// Expanding a box is equivalent to comparing its axis gaps with the margin. Probe original
// tree bounds in both passes so rounded expansion cannot admit a leaf or consume a pair slot.
fn axisGapWithin(high: f32, low: f32, margin: f32) -> bool {
  if (high <= low) { return true; }
  if (bitcast<u32>(margin) == 0u) { return false; }
  let roundedGap = high - low;
  if (roundedGap != margin && max(roundedGap, margin) >= 1.175494351e-38) {
    return roundedGap < margin;
  }
  // Restrict the shared exact stored-coordinate distance predicate to a single axis.
  return withinRadius(vec2f(high, 0.0), vec2f(low, 0.0), margin);
}

fn intersectsSearchBox(node: u32, minimum: vec2f, maximum: vec2f, margin: f32) -> bool {
  let address = 2u * node;
  let nodeLow = vec2f(nodeMinima[nodeMinimaOffset + address], nodeMinima[nodeMinimaOffset + address + 1u]);
  let nodeHigh = vec2f(nodeMaxima[nodeMaximaOffset + address], nodeMaxima[nodeMaximaOffset + address + 1u]);
  return all(nodeLow <= nodeHigh) &&
    axisGapWithin(nodeLow.x, maximum.x, margin) && axisGapWithin(minimum.x, nodeHigh.x, margin) &&
    axisGapWithin(nodeLow.y, maximum.y, margin) && axisGapWithin(minimum.y, nodeHigh.y, margin);
}
`;
  // GPUBVH's unsorted leaves preserve right row order. Each left row owns its prefix segment.
  const traverse = (visit: string) => /* wgsl */ `
  let address = index * 2u;
  let minimum = vec2f(leftMinima[leftMinimaOffset + address], leftMinima[leftMinimaOffset + address + 1u]);
  let maximum = vec2f(leftMaxima[leftMaximaOffset + address], leftMaxima[leftMaximaOffset + address + 1u]);
  var found = 0u;
  if (all(minimum <= maximum)) {
    let supplied = marginView[marginViewOffset];
    let margin = select(0.0, abs(supplied), (bitcast<u32>(supplied) & 0x7f800000u) != 0x7f800000u && supplied >= 0.0);
    var node = 0u;
    loop {
      if (intersectsSearchBox(node, minimum, maximum, margin)) {
        if (node < INTERNAL_NODES) {
          node = node * 2u + 1u;
          continue;
        }
        let rightRow = leafIds[leafIdsOffset + node - INTERNAL_NODES];
        if (rightRow < RIGHT_COUNT) {
          ${visit}
          found++;
        }
      }
      // Finish at the root or advance to the next right sibling in leaf order.
      while (node != 0u && (node & 1u) == 0u) { node = (node - 1u) / 2u; }
      if (node == 0u) { break; }
      node++;
    }
  }`;
  return [
    ...bvhNodes,
    createWGSLKernelNode(graph, {
      id: `${id}-count-candidates`,
      operation: FEATURE_CONFLATION_ID,
      variant: 'count-candidates',
      invocationCount: leftCount,
      bindings: [
        ...inputs,
        {name: 'leftCounts', view: leftCounts, type: 'u32', access: 'read_write'}
      ],
      declarations,
      body: `${traverse('')}\n  leftCounts[leftCountsOffset + index] = found;`
    }),
    ...createSaturatedCountScanNodes(graph, {
      id: `${id}-scan-candidates`,
      operation: FEATURE_CONFLATION_ID,
      rowCount: leftCount,
      counts: leftCounts,
      offsets: leftOffsets,
      total: requiredCount
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-write-candidates`,
      operation: FEATURE_CONFLATION_ID,
      variant: 'write-candidates',
      invocationCount: leftCount,
      bindings: [
        ...inputs,
        {name: 'leftOffsets', view: leftOffsets, type: 'u32', access: 'read'},
        {name: 'candidatePairs', view: candidatePairs, type: 'u32', access: 'read_write'}
      ],
      declarations,
      body: `let start = leftOffsets[leftOffsetsOffset + index];
  var finish = PAIR_CAPACITY;
  if (index + 1u < ${leftCount}u) { finish = min(finish, leftOffsets[leftOffsetsOffset + index + 1u]); }
  if (start >= finish) { return; }
  ${traverse(`let slot = start + found;
          candidatePairs[candidatePairsOffset + slot * 2u] = index;
          candidatePairs[candidatePairsOffset + slot * 2u + 1u] = rightRow;
          if (slot + 1u == finish) { break; }`)}`
    })
  ];
}
