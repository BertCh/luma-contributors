// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSegmentBVHNodes} from '../../analysis-core/graph-support/segment-bvh';
import {CLEARANCE_DISTANCE_WGSL} from './clearance-distance-wgsl';
/** @internal Distinct vertex candidates include collapsed parts absent from the segment BVH. */
export function createVertexClearanceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    positions: GraphDataView<'float32x2'>;
    features: GraphDataView<'uint32'>;
    nearest: GraphDataView<'float32x4'>;
    leafCapacity: number;
    spatialSort: boolean;
    overflow?: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {id, positions, features, nearest, leafCapacity, spatialSort} = props;
  const count = positions.length;
  const minima = createTransientView(graph, `${id}-vertex-minima`, 'float32x2', count);
  const maxima = createTransientView(graph, `${id}-vertex-maxima`, 'float32x2', count);
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-vertex-bounds`,
      operation: 'GPUMinimumClearance',
      invocationCount: count,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'minima', view: minima, type: 'f32', access: 'read_write'},
        {name: 'maxima', view: maxima, type: 'f32', access: 'read_write'}
      ],
      body: `let point=vec2f(positions[positionsOffset+index*2u],positions[positionsOffset+index*2u+1u]);let usable=all((bitcast<vec2u>(point)&vec2u(0x7f800000u))!=vec2u(0x7f800000u));let minimum=select(vec2f(3.402823466e+38),point,usable);let maximum=select(vec2f(-3.402823466e+38),point,usable);minima[minimaOffset+index*2u]=minimum.x;minima[minimaOffset+index*2u+1u]=minimum.y;maxima[maximaOffset+index*2u]=maximum.x;maxima[maximaOffset+index*2u+1u]=maximum.y;`
    })
  ];
  const {bvh, nodes: bvhNodes} = getSegmentBVHNodes(graph, {
    id: `${id}-vertices`,
    operation: 'GPUMinimumClearance',
    minima,
    maxima,
    leafCapacity,
    spatialSort
  });
  nodes.push(...bvhNodes);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-vertex-probe`,
      operation: 'GPUMinimumClearance',
      invocationCount: count,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'features', view: features, type: 'u32', access: 'read'},
        {name: 'minima', view: bvh.nodeMinima, type: 'f32', access: 'read'},
        {name: 'maxima', view: bvh.nodeMaxima, type: 'f32', access: 'read'},
        {name: 'leaves', view: bvh.leafIds, type: 'u32', access: 'read'},
        {name: 'nearest', view: nearest, type: 'f32', access: 'read_write'}
      ],
      declarations: `${CLEARANCE_DISTANCE_WGSL}
const INFINITY_BITS: u32 = 0x7f800000u;
const LAST_FINITE_BITS: u32 = 0x7f7fffffu;
fn vertex(row: u32) -> vec2f {
  return vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
}
// Expand the rounded incumbent before squaring: sqrt(2) rounds downward in f32.
fn squaredUpperBound(bits: u32) -> ClearanceSquare {
  if (bits >= LAST_FINITE_BITS) { return ClearanceSquare(CLEARANCE_MISSING_BAND, 0.0); }
  let upper = bitcast<f32>(bits + 1u);
  return clearancePointSquare(vec2f(upper, 0.0), vec2f(0.0));
}
fn boxDistance(node: u32, point: vec2f) -> ClearanceSquare {
  let minimum = vec2f(minima[minimaOffset + node * 2u], minima[minimaOffset + node * 2u + 1u]);
  let maximum = vec2f(maxima[maximaOffset + node * 2u], maxima[maximaOffset + node * 2u + 1u]);
  return clearanceBoxSquare(point, minimum, maximum);
}`,
      body: `let feature = features[featuresOffset + index];
if (feature == 0xffffffffu) { return; }
let point = vertex(index);
if (any((bitcast<vec2u>(point) & vec2u(INFINITY_BITS)) == vec2u(INFINITY_BITS))) { return; }
let base = nearestOffset + index * 4u;
var bestBits = bitcast<u32>(nearest[base]);
var bestPoint = vec2f(nearest[base + 1u], nearest[base + 2u]);
let incumbentPoint = bestPoint;
let incumbentBits = bestBits;
var incumbentIsVertex = false;
var bestPartner = 0xffffffffu;
var bestSquared = squaredUpperBound(bestBits);
var stack: array<u32, 64>;
var depth = 1u;
stack[0] = 0u;
loop {
  if (depth == 0u) { break; }
  depth -= 1u;
  let node = stack[depth];
  if (clearanceSquareBefore(bestSquared, boxDistance(node, point))) { continue; }
  if (node < ${bvh.internalNodeCount}u) {
    stack[depth] = node * 2u + 1u;
    stack[depth + 1u] = node * 2u + 2u;
    depth += 2u;
    continue;
  }
  let row = leaves[leavesOffset + node - ${bvh.internalNodeCount}u];
  if (row >= ${count}u || features[featuresOffset + row] != feature) { continue; }
  let candidate = vertex(row);
  let square = clearancePointSquare(point, candidate);
  if (square.band == CLEARANCE_ZERO_BAND) { continue; }
  let bits = bitcast<u32>(clearanceSquareRoot(square));
  if (bits >= INFINITY_BITS) { continue; }
  if (bits == incumbentBits && all(candidate == incumbentPoint)) { incumbentIsVertex = true; }
  if (bits < bestBits || (bits == bestBits && row < bestPartner)) {
    bestBits = bits;
    bestSquared = squaredUpperBound(bits);
    if (clearanceSquareBefore(bestSquared, square)) { bestSquared = square; }
    bestPoint = candidate;
    bestPartner = row;
  }
}
// Keep an interior segment witness when no stored endpoint represents its tied point.
if (bestBits == incumbentBits && !incumbentIsVertex) { bestPoint = incumbentPoint; }
nearest[base] = bitcast<f32>(bestBits);
nearest[base + 1u] = bestPoint.x;
nearest[base + 2u] = bestPoint.y;`
    })
  );
  if (props.overflow)
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-vertex-overflow`,
        operation: 'GPUMinimumClearance',
        invocationCount: 1,
        bindings: [
          {name: 'input', view: bvh.overflow, type: 'u32', access: 'read'},
          {name: 'output', view: props.overflow, type: 'u32', access: 'read_write'}
        ],
        body: 'output[outputOffset]=select(0u,1u,output[outputOffset]!=0u||input[inputOffset]!=0u);'
      })
    );
  return nodes;
}
