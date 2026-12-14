// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUBVH} from '@luma.gl/graph/gpu-spatial-index';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {allocateScratchResource} from '../kernels/allocate-scratch-resource';
import {createWGSLKernelNode} from '../kernels/wgsl-kernel-nodes';
import {GET_ORDERED_KEY_WGSL, SPREAD_BITS_WGSL} from '../kernels/wgsl-common';
import {RING_RANGE_WGSL, RING_WIDE_ORDER_WGSL} from './ring-wide-arithmetic-wgsl';

/** Area, ring kind (0 shell, 1 hole, 2 unused) and group; bounds reuse the ring-stats view. */
export const RING_SHELL_RECORD_WORDS = 3;
/** The kind word leaves bit 2 available for the exact traversal flag. @internal */
export const RING_SHELL_KIND_MASK = 3;
export const RING_SHELL_EXACT_FLAG = 4;

/**
 * Start at node zero. Each hit returns the shell row and the cursor for the next subtree.
 * An exhausted traversal returns two 0xffffffffu words. The caller supplies the nodeMinima,
 * nodeMaxima and leafIds bindings and decides whether a candidate owns the hole.
 */
function getRingShellCandidateTraversalWGSL(internalNodeCount: number): string {
  const traversalEnd = 0xffffffff;
  return /* wgsl */ `
const RING_SHELL_INTERNAL_NODE_COUNT: u32 = ${internalNodeCount}u;
const RING_SHELL_TRAVERSAL_END: u32 = ${traversalEnd}u;

// Inclusive bounds in (minX, minY, maxX, maxY) order.
fn boundsContain(outer: vec4f, inner: vec4f) -> bool {
  return outer.x <= inner.x && outer.y <= inner.y && outer.z >= inner.z && outer.w >= inner.w;
}

fn findShell(startNode: u32, holeBounds: vec4f) -> vec2u {
  var node = startNode;
  while (node != ${traversalEnd}u) {
    let minimum = vec2f(nodeMinima[nodeMinimaOffset + 2u * node], nodeMinima[nodeMinimaOffset + 2u * node + 1u]);
    let maximum = vec2f(nodeMaxima[nodeMaximaOffset + 2u * node], nodeMaxima[nodeMaximaOffset + 2u * node + 1u]);
    let contains = boundsContain(vec4f(minimum, maximum), holeBounds);
    if (contains && node < RING_SHELL_INTERNAL_NODE_COUNT) {
      node = 2u * node + 1u;
      continue;
    }
    var shell = RING_SHELL_TRAVERSAL_END;
    if (contains) { shell = leafIds[leafIdsOffset + node - RING_SHELL_INTERNAL_NODE_COUNT]; }
    // Ascend through completed right children to the next subtree.
    loop {
      if (node == 0u || (node & 1u) == 1u) { break; }
      node = (node - 1u) / 2u;
    }
    node = select(node + 1u, RING_SHELL_TRAVERSAL_END, node == 0u);
    if (shell != RING_SHELL_TRAVERSAL_END) { return vec2u(shell, node); }
  }
  return vec2u(RING_SHELL_TRAVERSAL_END);
}
`;
}

/**
 * Builds a shell BVH ordered by the full 64-bit Morton code of the two float32 center keys.
 * Interleaving the order-preserving coordinate bits retains every stored center distinction:
 * an outlier cannot collapse nearby centers into one quantized key. Two stable uint32 sorts
 * (low word, then high word) preserve original ring order only for identical center keys.
 * Leaves retain original ring IDs, independently of their spatial order.
 * @internal
 */
export function getRingShellIndexNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    bounds: GraphDataView<'float32'>;
    areas: GraphDataView<'float32'>;
    /** 0 for a shell, 1 for a hole, optionally OR'd with RING_SHELL_EXACT_FLAG. */
    isHole: GraphDataView<'uint32'>;
    count: GraphDataView<'uint32'>;
    groups?: GraphDataView<'uint32'>;
    /** Optional records with a payload suffix reserved by the assembler's wide area pass. */
    records?: GraphDataView<'uint32'>;
    /** Optional view of just the leaf IDs when their allocation also stores exact areas. */
    leafIds?: GraphDataView<'uint32'>;
  }
): {
  records: GraphDataView<'uint32'>;
  bvh: GPUBVH;
  nodes: GPUCommandNode<Parameters>[];
  candidateTraversalWGSL: string;
} {
  const {id, operation} = props;
  const ringCapacity = props.isHole.length;
  const leafCapacity = 2 ** Math.ceil(Math.log2(ringCapacity));
  const nodeCount = 2 * leafCapacity - 1;
  const allocateIndexScratch = (name: 'records' | 'leaf-ids', length: number) =>
    allocateScratchResource(
      `${id}-${name}`,
      resourceId => createTransientView(graph, resourceId, 'uint32', length),
      `${id}-internal-${name}`
    );
  const records =
    props.records ?? allocateIndexScratch('records', ringCapacity * RING_SHELL_RECORD_WORDS);
  const keys = (name: string) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', ringCapacity);
  const lowKeys = keys('low-keys');
  const highKeys = keys('high-keys');
  const rows = keys('rows');
  const sortedLowKeys = keys('sorted-low-keys');
  const lowRows = keys('low-rows');
  const orderedHighKeys = keys('ordered-high-keys');
  const sortedHighKeys = keys('sorted-high-keys');
  const sortedRows = keys('sorted-rows');
  const minima = createTransientView(graph, `${id}-minima`, 'float32x2', ringCapacity);
  const maxima = createTransientView(graph, `${id}-maxima`, 'float32x2', ringCapacity);
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-records`,
      operation,
      variant: 'shell-records',
      bindings: [
        {name: 'areas', view: props.areas, type: 'f32', access: 'read'},
        {name: 'isHole', view: props.isHole, type: 'u32', access: 'read'},
        {name: 'count', view: props.count, type: 'u32', access: 'read'},
        ...(props.groups
          ? [{name: 'groups', view: props.groups, type: 'u32' as const, access: 'read' as const}]
          : []),
        {name: 'records', view: records, type: 'u32', access: 'read_write'}
      ],
      invocationCount: ringCapacity,
      body: `let base = recordsOffset + ${RING_SHELL_RECORD_WORDS}u * index;
  records[base] = bitcast<u32>(areas[areasOffset + index]);
  records[base + 1u] = select(2u, isHole[isHoleOffset + index], index < count[countOffset]);
  records[base + 2u] = ${props.groups ? 'groups[groupsOffset + index]' : '0u'};`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-keys`,
      operation,
      variant: 'shell-keys',
      bindings: [
        {name: 'bounds', view: props.bounds, type: 'f32', access: 'read'},
        {name: 'records', view: records, type: 'u32', access: 'read'},
        {name: 'lowKeys', view: lowKeys, type: 'u32', access: 'read_write'},
        {name: 'highKeys', view: highKeys, type: 'u32', access: 'read_write'},
        {name: 'rows', view: rows, type: 'u32', access: 'read_write'}
      ],
      invocationCount: ringCapacity,
      declarations: `${GET_ORDERED_KEY_WGSL}\n${SPREAD_BITS_WGSL}\n${RING_RANGE_WGSL}`,
      body: `let base = recordsOffset + ${RING_SHELL_RECORD_WORDS}u * index;
  var low = 0xffffffffu;
  var high = 0xffffffffu;
  if ((records[base + 1u] & ${RING_SHELL_KIND_MASK}u) == 0u) {
    // Near the float32 ceiling, make the scaling explicit in the bits so fast math cannot
    // reassociate the two unscaled bounds into an overflowing sum.
    let boundsBase = boundsOffset + 4u * index;
    let minimum = vec2f(bounds[boundsBase], bounds[boundsBase + 1u]);
    let maximum = vec2f(bounds[boundsBase + 2u], bounds[boundsBase + 3u]);
    var center = vec2f(0.0);
    if (ringFullExponentPoint(minimum) || ringFullExponentPoint(maximum)) {
      center = (ringQuarterPoint(minimum) + ringQuarterPoint(maximum)) * 2.0;
    } else {
      center = 0.5 * minimum + 0.5 * maximum;
    }
    let coordinateKeyX = getOrderedKey(center.x);
    let coordinateKeyY = getOrderedKey(center.y);
    low = spreadBits(coordinateKeyX & 0xffffu) | (spreadBits(coordinateKeyY & 0xffffu) << 1u);
    high = spreadBits(coordinateKeyX >> 16u) | (spreadBits(coordinateKeyY >> 16u) << 1u);
  }
  lowKeys[lowKeysOffset + index] = low;
  highKeys[highKeysOffset + index] = high;
  rows[rowsOffset + index] = index;`
    }),
    ...new GPUSort({
      id: `${id}-sort-low`,
      keys: lowKeys,
      values: rows,
      outputKeys: sortedLowKeys,
      outputValues: lowRows,
      algorithm: 'radix'
    }).getCommandNodes<Parameters>(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-order-high-keys`,
      operation,
      variant: 'shell-order-high-keys',
      bindings: [
        {name: 'highKeys', view: highKeys, type: 'u32', access: 'read'},
        {name: 'rows', view: lowRows, type: 'u32', access: 'read'},
        {name: 'orderedKeys', view: orderedHighKeys, type: 'u32', access: 'read_write'}
      ],
      invocationCount: ringCapacity,
      body: 'orderedKeys[orderedKeysOffset + index] = highKeys[highKeysOffset + rows[rowsOffset + index]];'
    }),
    ...new GPUSort({
      id: `${id}-sort-high`,
      keys: orderedHighKeys,
      values: lowRows,
      outputKeys: sortedHighKeys,
      outputValues: sortedRows,
      algorithm: 'radix'
    }).getCommandNodes<Parameters>(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-gather`,
      operation,
      variant: 'shell-gather',
      bindings: [
        {name: 'bounds', view: props.bounds, type: 'f32', access: 'read'},
        {name: 'records', view: records, type: 'u32', access: 'read'},
        {name: 'rows', view: sortedRows, type: 'u32', access: 'read'},
        {name: 'minima', view: minima, type: 'f32', access: 'read_write'},
        {name: 'maxima', view: maxima, type: 'f32', access: 'read_write'}
      ],
      invocationCount: ringCapacity,
      declarations: RING_WIDE_ORDER_WGSL,
      body: `let ring = rows[rowsOffset + index];
  let kind = records[recordsOffset + ${RING_SHELL_RECORD_WORDS}u * ring + 1u] & ${RING_SHELL_KIND_MASK}u;
  let unused = kind != 0u;
  let base = boundsOffset + 4u * ring;
  // Widen only the pruning boxes where BVH float arithmetic could flush a subnormal bound.
  minima[minimaOffset + 2u * index] = select(ringWidenSubnormalBound(bounds[base], true), 3.402823466e+38, unused);
  minima[minimaOffset + 2u * index + 1u] = select(ringWidenSubnormalBound(bounds[base + 1u], true), 3.402823466e+38, unused);
  maxima[maximaOffset + 2u * index] = select(ringWidenSubnormalBound(bounds[base + 2u], false), -3.402823466e+38, unused);
  maxima[maximaOffset + 2u * index + 1u] = select(ringWidenSubnormalBound(bounds[base + 3u], false), -3.402823466e+38, unused);`
    })
  ];
  const bvh = new GPUBVH({
    id: `${id}-bvh`,
    minima,
    maxima,
    sourceIds: sortedRows,
    leafCapacity,
    nodeMinima: createTransientView(graph, `${id}-node-minima`, 'float32x2', nodeCount),
    nodeMaxima: createTransientView(graph, `${id}-node-maxima`, 'float32x2', nodeCount),
    nodeChildren: createTransientView(graph, `${id}-node-children`, 'uint32x2', nodeCount),
    leafIds: props.leafIds ?? allocateIndexScratch('leaf-ids', leafCapacity),
    count: createTransientView(graph, `${id}-count`, 'uint32', 1),
    overflow: createTransientView(graph, `${id}-overflow`, 'uint32', 1)
  });
  nodes.push(...bvh.getCommandNodes<Parameters>(graph));
  return {
    records,
    bvh,
    nodes,
    candidateTraversalWGSL: getRingShellCandidateTraversalWGSL(bvh.internalNodeCount)
  };
}
