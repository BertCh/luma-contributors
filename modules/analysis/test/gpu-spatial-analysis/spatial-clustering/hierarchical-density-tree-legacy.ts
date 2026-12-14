// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Frozen pre-parallelization GPU kernels, used only by the same-run parity / A/B spec.
// The cluster record stride follows the current private layout (birth, parent, point count).
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import type {HierarchicalDensityShape} from '../../../src/gpu-spatial-analysis/spatial-clustering/hierarchical-density-clustering-kernels';
const OPERATION = 'HierarchicalDensitySerialReference';
function getConstants(shape: HierarchicalDensityShape): string {
  return `const ROW_COUNT: u32 = ${shape.rowCount}u;
const CLUSTER_CAPACITY: u32 = ${shape.clusterCapacity}u;
const DENDROGRAM_WORDS: u32 = 5u;
const EDGE_WORDS: u32 = 3u;
const CLUSTER_WORDS: u32 = 3u;
const SELECTION_WORDS: u32 = 4u;
const NONE: u32 = 0xffffffffu;`;
}
/** Dendrogram leaves (one per point, size 1) and an empty Kruskal union-find. @internal */
export function createHierarchicalDensityDendrogramInitNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    dendrogram: GraphDataView<'uint32'>;
    kruskal: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'dendrogram-init',
    bindings: [
      {name: 'dendrogram', view: props.dendrogram, type: 'u32', access: 'read_write'},
      {name: 'kruskal', view: props.kruskal, type: 'u32', access: 'read_write'}
    ],
    invocationCount: 2 * props.shape.rowCount,
    declarations: getConstants(props.shape),
    body: `let base = dendrogramOffset + index * DENDROGRAM_WORDS;
  dendrogram[base] = NONE;
  dendrogram[base + 1u] = select(0u, 1u, index < ROW_COUNT);
  dendrogram[base + 2u] = 0u;
  dendrogram[base + 3u] = NONE;
  dendrogram[base + 4u] = NONE;
  if (index < ROW_COUNT) {
    kruskal[kruskalOffset + index * 2u] = index;
    kruskal[kruskalOffset + index * 2u + 1u] = index;
  }`
  });
}

/**
 * Single-linkage dendrogram (the Kruskal reconstruction tree) by union-find over the sorted
 * spanning-tree edges, in one invocation: edge `k` creates node `ROW_COUNT + k` whose children are
 * the current top nodes of the two components. This is the one sequential stage: `O(n alpha(n))`
 * single-thread work (path halving, union by size), which stays far below the CPU reference's
 * cost; a parallel construction is a follow-up. @internal
 */
export function createHierarchicalDensityDendrogramNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    state: GraphDataView<'uint32'>;
    edges: GraphDataView<'uint32'>;
    edgeOrder: GraphDataView<'uint32'>;
    kruskal: GraphDataView<'uint32'>;
    dendrogram: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'dendrogram',
    bindings: [
      {name: 'state', view: props.state, type: 'u32', access: 'read'},
      {name: 'edges', view: props.edges, type: 'u32', access: 'read'},
      {name: 'edgeOrder', view: props.edgeOrder, type: 'u32', access: 'read'},
      {name: 'kruskal', view: props.kruskal, type: 'u32', access: 'read_write'},
      {name: 'dendrogram', view: props.dendrogram, type: 'u32', access: 'read_write'}
    ],
    invocationCount: 1,
    declarations: `${getConstants(props.shape)}
fn findSet(start: u32) -> u32 {
  var current = start;
  loop {
    let parent = kruskal[kruskalOffset + current * 2u];
    if (parent == current) { return current; }
    let grandparent = kruskal[kruskalOffset + parent * 2u];
    kruskal[kruskalOffset + current * 2u] = grandparent;
    current = grandparent;
  }
}`,
    body: `let edgeCount = min(state[stateOffset + 1u], ROW_COUNT - 1u);
  for (var rank = 0u; rank < edgeCount; rank++) {
    let edge = edgesOffset + edgeOrder[edgeOrderOffset + rank] * EDGE_WORDS;
    let first = findSet(edges[edge]);
    let second = findSet(edges[edge + 1u]);
    let node = ROW_COUNT + rank;
    let firstTop = kruskal[kruskalOffset + first * 2u + 1u];
    let secondTop = kruskal[kruskalOffset + second * 2u + 1u];
    let firstSize = dendrogram[dendrogramOffset + firstTop * DENDROGRAM_WORDS + 1u];
    let secondSize = dendrogram[dendrogramOffset + secondTop * DENDROGRAM_WORDS + 1u];
    let base = dendrogramOffset + node * DENDROGRAM_WORDS;
    dendrogram[base + 1u] = firstSize + secondSize;
    dendrogram[base + 2u] = edges[edge + 2u];
    dendrogram[base + 3u] = firstTop;
    dendrogram[base + 4u] = secondTop;
    dendrogram[dendrogramOffset + firstTop * DENDROGRAM_WORDS] = node;
    dendrogram[dendrogramOffset + secondTop * DENDROGRAM_WORDS] = node;
    // Union by size: the larger set keeps its root.
    var root = first;
    var child = second;
    if (firstSize < secondSize) {
      root = second;
      child = first;
    }
    kruskal[kruskalOffset + child * 2u] = root;
    kruskal[kruskalOffset + root * 2u + 1u] = node;
  }`
  });
}

/**
 * Excess-of-mass selection (scikit-learn `cluster_selection_method='eom'`,
 * `allow_single_cluster=False`) in one invocation over the condensed clusters. Cluster IDs follow
 * dendrogram node order, so children come before parents: ascending, each non-root cluster is
 * selected unless its children's best total stability is strictly larger, and passes its best up;
 * descending, a cluster under a selected one is deselected and every cluster records its selected
 * representative; ascending again, selected clusters get compact labels. Cost is linear in the
 * cluster count (at most `2 rows / minimumClusterSize + 1`). @internal
 */
export function createHierarchicalDensitySelectionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    clusterCount: GraphDataView<'uint32'>;
    stability: GraphDataView<'float32'>;
    clusterInfo: GraphDataView<'uint32'>;
    selection: GraphDataView<'uint32'>;
    selectedCount: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'selection',
    bindings: [
      {name: 'clusterCount', view: props.clusterCount, type: 'u32', access: 'read'},
      {name: 'stability', view: props.stability, type: 'f32', access: 'read'},
      {name: 'clusterInfo', view: props.clusterInfo, type: 'u32', access: 'read'},
      {name: 'selection', view: props.selection, type: 'u32', access: 'read_write'},
      {name: 'selectedCount', view: props.selectedCount, type: 'u32', access: 'read_write'}
    ],
    invocationCount: 1,
    declarations: `${getConstants(props.shape)}
fn getParentCluster(cluster: u32) -> u32 {
  return clusterInfo[clusterInfoOffset + cluster * CLUSTER_WORDS + 1u];
}`,
    body: `let count = min(clusterCount[clusterCountOffset], CLUSTER_CAPACITY);
  for (var cluster = 0u; cluster < count; cluster++) {
    let base = selectionOffset + cluster * SELECTION_WORDS;
    selection[base] = bitcast<u32>(0.0);
    selection[base + 1u] = 0u;
    selection[base + 2u] = NONE;
    selection[base + 3u] = NONE;
  }
  // Children first: select unless the children's best total is strictly larger.
  for (var cluster = 0u; cluster < count; cluster++) {
    let base = selectionOffset + cluster * SELECTION_WORDS;
    let parent = getParentCluster(cluster);
    if (parent == NONE) { continue; }
    let childBest = bitcast<f32>(selection[base]);
    let own = stability[stabilityOffset + cluster];
    var best = own;
    if (childBest > own) {
      best = childBest;
    } else {
      selection[base + 1u] = 1u;
    }
    let parentBase = selectionOffset + parent * SELECTION_WORDS;
    selection[parentBase] = bitcast<u32>(bitcast<f32>(selection[parentBase]) + best);
  }
  // Parents first: a selected ancestor deselects its descendants and becomes their representative.
  for (var step = 0u; step < count; step++) {
    let cluster = count - 1u - step;
    let base = selectionOffset + cluster * SELECTION_WORDS;
    let parent = getParentCluster(cluster);
    var inherited = NONE;
    if (parent != NONE) { inherited = selection[selectionOffset + parent * SELECTION_WORDS + 2u]; }
    if (inherited != NONE) {
      selection[base + 1u] = 0u;
      selection[base + 2u] = inherited;
    } else if (selection[base + 1u] == 1u) {
      selection[base + 2u] = cluster;
    }
  }
  // Compact labels in cluster order.
  var label = 0u;
  for (var cluster = 0u; cluster < count; cluster++) {
    let base = selectionOffset + cluster * SELECTION_WORDS;
    if (selection[base + 1u] == 1u) {
      selection[base + 3u] = label;
      label = label + 1u;
    }
  }
  selectedCount[selectedCountOffset] = label;`
  });
}

const HDBSCAN_OPERATION = 'GPUHDBSCAN';

function getFiveWordConstants(shape: HierarchicalDensityShape): string {
  return `const ROW_COUNT: u32 = ${shape.rowCount}u;
const NODE_COUNT: u32 = ${2 * shape.rowCount}u;
const MINIMUM_SAMPLES: u32 = ${shape.minimumSamples}u;
const MINIMUM_CLUSTER_SIZE: u32 = ${shape.minimumClusterSize}u;
const CLUSTER_CAPACITY: u32 = ${shape.clusterCapacity}u;
const LEAF_CAPACITY: u32 = ${shape.leafCapacity}u;
const INTERNAL_NODE_COUNT: u32 = ${shape.internalNodeCount}u;
const LEVEL_COUNT: u32 = ${shape.levelCount}u;
const EDGE_WORDS: u32 = 3u;
const NODE_WORDS: u32 = 5u;
const DENDROGRAM_WORDS: u32 = 5u;
const CLUSTER_WORDS: u32 = 3u;
const SELECTION_WORDS: u32 = 4u;
const NONE: u32 = 0xffffffffu;
const FLOAT32_MAXIMUM: f32 = 3.402823e38;
fn isFiniteNumber(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}`;
}

/** WGSL helpers over a `dendrogram` binding. */
const DENDROGRAM_WGSL = /* wgsl */ `
fn getNodeParent(node: u32) -> u32 {
  return dendrogram[dendrogramOffset + node * DENDROGRAM_WORDS];
}
fn getNodeSize(node: u32) -> u32 {
  return dendrogram[dendrogramOffset + node * DENDROGRAM_WORDS + 1u];
}
// Merge density 1 / weight; a zero weight (duplicate points) gives the largest f32 instead of
// scikit-learn's infinity, so differences stay finite.
fn getNodeLambda(node: u32) -> f32 {
  let weight = bitcast<f32>(dendrogram[dendrogramOffset + node * DENDROGRAM_WORDS + 2u]);
  return select(FLOAT32_MAXIMUM, 1.0 / weight, weight > 0.0);
}
fn isBigNode(node: u32) -> bool {
  return node != NONE && getNodeSize(node) >= MINIMUM_CLUSTER_SIZE;
}
// A node of at least minimumClusterSize points whose parent is a true split (both children big),
// or the root, starts a condensed cluster.
fn isClusterStart(node: u32) -> bool {
  if (!isBigNode(node)) { return false; }
  let parent = getNodeParent(node);
  if (parent == NONE) { return true; }
  let base = dendrogramOffset + parent * DENDROGRAM_WORDS;
  return isBigNode(dendrogram[base + 3u]) && isBigNode(dendrogram[base + 4u]);
}`;

/**
 * Initial condensing pointers per dendrogram node: word 0 points to the node itself when it starts
 * a cluster, else to its parent (pointer jumping then finds each big node's cluster start); word 1
 * points to the node itself when it is big, else to its parent (pointer jumping then finds each
 * point's lowest big ancestor, where it falls out of its cluster). Also writes the cluster-start
 * flags for the compact cluster IDs. @internal
 */
export function createHierarchicalDensityPointerInitNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    dendrogram: GraphDataView<'uint32'>;
    pointers: GraphDataView<'uint32'>;
    startFlags: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: HDBSCAN_OPERATION,
    variant: 'pointer-init',
    bindings: [
      {name: 'dendrogram', view: props.dendrogram, type: 'u32', access: 'read'},
      {name: 'pointers', view: props.pointers, type: 'u32', access: 'read_write'},
      {name: 'startFlags', view: props.startFlags, type: 'u32', access: 'read_write'}
    ],
    invocationCount: 2 * props.shape.rowCount,
    declarations: `${getFiveWordConstants(props.shape)}
${DENDROGRAM_WGSL}`,
    body: `let parent = getNodeParent(index);
  let isStart = isClusterStart(index);
  pointers[pointersOffset + index * 2u] = select(parent, index, isStart);
  pointers[pointersOffset + index * 2u + 1u] = select(parent, index, isBigNode(index));
  startFlags[startFlagsOffset + index] = select(0u, 1u, isStart);`
  });
}

/**
 * Per condensed cluster (from its start node): birth lambda (the parent split's lambda, 0 for the
 * root), parent cluster ID, and point count for heavy-path contraction. @internal
 */
export function createHierarchicalDensityClusterInfoNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    dendrogram: GraphDataView<'uint32'>;
    startFlags: GraphDataView<'uint32'>;
    clusterOffsets: GraphDataView<'uint32'>;
    pointers: GraphDataView<'uint32'>;
    clusterInfo: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: HDBSCAN_OPERATION,
    variant: 'cluster-info',
    bindings: [
      {name: 'dendrogram', view: props.dendrogram, type: 'u32', access: 'read'},
      {name: 'startFlags', view: props.startFlags, type: 'u32', access: 'read'},
      {name: 'clusterOffsets', view: props.clusterOffsets, type: 'u32', access: 'read'},
      {name: 'pointers', view: props.pointers, type: 'u32', access: 'read'},
      {name: 'clusterInfo', view: props.clusterInfo, type: 'u32', access: 'read_write'}
    ],
    invocationCount: 2 * props.shape.rowCount,
    declarations: `${getFiveWordConstants(props.shape)}
${DENDROGRAM_WGSL}`,
    body: `if (startFlags[startFlagsOffset + index] == 0u) { return; }
  let cluster = clusterOffsets[clusterOffsetsOffset + index];
  if (cluster >= CLUSTER_CAPACITY) { return; }
  let parent = getNodeParent(index);
  var birth = 0.0;
  var parentCluster = NONE;
  if (parent != NONE) {
    birth = getNodeLambda(parent);
    let parentStart = pointers[pointersOffset + parent * 2u];
    parentCluster = clusterOffsets[clusterOffsetsOffset + parentStart];
  }
  clusterInfo[clusterInfoOffset + cluster * CLUSTER_WORDS] = bitcast<u32>(birth);
  clusterInfo[clusterInfoOffset + cluster * CLUSTER_WORDS + 1u] = parentCluster;
  clusterInfo[clusterInfoOffset + cluster * CLUSTER_WORDS + 2u] = getNodeSize(index);`
  });
}

/**
 * Stability contributions, one row per dendrogram node (scikit-learn's condensed tree rows): a
 * point contributes `lambda_p - birth(C)` to the cluster `C` it falls out of at `lambda_p` (its
 * lowest big ancestor), and a child cluster `D` contributes `size(D) (birth(D) - birth(C))` to its
 * parent `C`. Other rows get the key `CLUSTER_CAPACITY`, which the segment sum skips. Also writes
 * each point's lowest cluster for the labels. @internal
 */
export function createHierarchicalDensityContributionsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    dendrogram: GraphDataView<'uint32'>;
    startFlags: GraphDataView<'uint32'>;
    clusterOffsets: GraphDataView<'uint32'>;
    pointers: GraphDataView<'uint32'>;
    clusterInfo: GraphDataView<'uint32'>;
    contributionKeys: GraphDataView<'uint32'>;
    contributions: GraphDataView<'float32'>;
    lowClusters: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: HDBSCAN_OPERATION,
    variant: 'contributions',
    bindings: [
      {name: 'dendrogram', view: props.dendrogram, type: 'u32', access: 'read'},
      {name: 'startFlags', view: props.startFlags, type: 'u32', access: 'read'},
      {name: 'clusterOffsets', view: props.clusterOffsets, type: 'u32', access: 'read'},
      {name: 'pointers', view: props.pointers, type: 'u32', access: 'read'},
      {name: 'clusterInfo', view: props.clusterInfo, type: 'u32', access: 'read'},
      {name: 'contributionKeys', view: props.contributionKeys, type: 'u32', access: 'read_write'},
      {name: 'contributions', view: props.contributions, type: 'f32', access: 'read_write'},
      {name: 'lowClusters', view: props.lowClusters, type: 'u32', access: 'read_write'}
    ],
    invocationCount: 2 * props.shape.rowCount,
    declarations: `${getFiveWordConstants(props.shape)}
${DENDROGRAM_WGSL}
fn getBirth(cluster: u32) -> f32 {
  return bitcast<f32>(clusterInfo[clusterInfoOffset + cluster * CLUSTER_WORDS]);
}`,
    body: `var key = CLUSTER_CAPACITY;
  var value = 0.0;
  if (index < ROW_COUNT) {
    var lowCluster = NONE;
    let fallNode = pointers[pointersOffset + index * 2u + 1u];
    if (fallNode != NONE) {
      let start = pointers[pointersOffset + fallNode * 2u];
      if (start != NONE) {
        let cluster = clusterOffsets[clusterOffsetsOffset + start];
        if (cluster < CLUSTER_CAPACITY) {
          lowCluster = cluster;
          key = cluster;
          value = getNodeLambda(fallNode) - getBirth(cluster);
        }
      }
    }
    lowClusters[lowClustersOffset + index] = lowCluster;
  } else if (startFlags[startFlagsOffset + index] != 0u) {
    let cluster = clusterOffsets[clusterOffsetsOffset + index];
    if (cluster < CLUSTER_CAPACITY) {
      let parentCluster = clusterInfo[clusterInfoOffset + cluster * CLUSTER_WORDS + 1u];
      if (parentCluster != NONE) {
        key = parentCluster;
        value = f32(getNodeSize(index)) * (getBirth(cluster) - getBirth(parentCluster));
      }
    }
  }
  contributionKeys[contributionKeysOffset + index] = key;
  contributions[contributionsOffset + index] = value;`
  });
}
