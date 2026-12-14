// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCommandGraphNodeCondition,
  GPUGraphBufferUse as GraphBufferUse
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

const OPERATION = 'GPUHDBSCAN';

/**
 * State words: `[valid point count, minimum spanning tree edge count]`. @internal
 */
export const HIERARCHICAL_DENSITY_STATE_WORDS = 2;
/** u32 words per Boruvka candidate and per component minimum: weight bits, low row, high row. @internal */
export const HIERARCHICAL_DENSITY_EDGE_WORDS = 3;
/** u32 words per BVH node: minimum xy, maximum xy (f32 bits), leaf row. @internal */
export const HIERARCHICAL_DENSITY_NODE_WORDS = 5;
/** u32 words per dendrogram node: parent, size, merge weight (f32 bits), left child, right child. @internal */
export const HIERARCHICAL_DENSITY_DENDROGRAM_WORDS = 5;
/** u32 words per condensed cluster: birth lambda (f32 bits), parent cluster, point count. @internal */
export const HIERARCHICAL_DENSITY_CLUSTER_WORDS = 3;
/** u32 words of the excess-of-mass work table per cluster: reserved, selected, representative, label. @internal */
export const HIERARCHICAL_DENSITY_SELECTION_WORDS = 4;

/** Sizes shared by the kernels. @internal */
export type HierarchicalDensityShape = {
  rowCount: number;
  minimumSamples: number;
  minimumClusterSize: number;
  /** Largest number of condensed clusters, `floor(2 * rows / minimumClusterSize) + 1`. */
  clusterCapacity: number;
  leafCapacity: number;
  internalNodeCount: number;
  levelCount: number;
};

/** Optional gate of an unrolled Boruvka kernel (library rule 13). @internal */
export type HierarchicalDensityGate<Parameters> = {
  condition: GPUCommandGraphNodeCondition<Parameters>;
  extraResources: GraphBufferUse[];
};

function getConstants(shape: HierarchicalDensityShape): string {
  return `const ROW_COUNT: u32 = ${shape.rowCount}u;
const NODE_COUNT: u32 = ${2 * shape.rowCount}u;
const MINIMUM_SAMPLES: u32 = ${shape.minimumSamples}u;
const MINIMUM_CLUSTER_SIZE: u32 = ${shape.minimumClusterSize}u;
const CLUSTER_CAPACITY: u32 = ${shape.clusterCapacity}u;
const LEAF_CAPACITY: u32 = ${shape.leafCapacity}u;
const INTERNAL_NODE_COUNT: u32 = ${shape.internalNodeCount}u;
const LEVEL_COUNT: u32 = ${shape.levelCount}u;
const EDGE_WORDS: u32 = ${HIERARCHICAL_DENSITY_EDGE_WORDS}u;
const NODE_WORDS: u32 = ${HIERARCHICAL_DENSITY_NODE_WORDS}u;
const DENDROGRAM_WORDS: u32 = ${HIERARCHICAL_DENSITY_DENDROGRAM_WORDS}u;
const CLUSTER_WORDS: u32 = ${HIERARCHICAL_DENSITY_CLUSTER_WORDS}u;
const SELECTION_WORDS: u32 = ${HIERARCHICAL_DENSITY_SELECTION_WORDS}u;
const NONE: u32 = 0xffffffffu;
const FLOAT32_MAXIMUM: f32 = 3.402823e38;
fn isFiniteNumber(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}`;
}

function getGate<Parameters>(gate?: HierarchicalDensityGate<Parameters>): {
  condition?: GPUCommandGraphNodeCondition<Parameters>;
  extraResources?: readonly GraphBufferUse[];
} {
  return gate ? {condition: gate.condition, extraResources: gate.extraResources} : {};
}

/** Path-halving find over an atomic `parents` binding. */
const FIND_ROOT_WGSL = /* wgsl */ `
fn findRoot(start: u32) -> u32 {
  var current = start;
  loop {
    let parent = atomicLoad(&parents[parentsOffset + current]);
    if (parent == current) {
      return current;
    }
    let grandparent = atomicLoad(&parents[parentsOffset + parent]);
    if (grandparent != parent) {
      atomicStore(&parents[parentsOffset + current], grandparent);
    }
    current = parent;
  }
}`;

/**
 * Per point: the core distance (distance to the `minimumSamples`-th nearest neighbor, the point
 * itself included, as scikit-learn computes it; +infinity when fewer neighbors exist), the BVH box
 * (empty for non-finite points), its own union-find parent, and the valid point count. @internal
 */
export function createHierarchicalDensityInitNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    positions: GraphDataView<'float32x2'>;
    timeData?: GraphDataView<'float32'>;
    /**
     * CSR of the `minimumSamples - 1` nearest other points, whose largest distance is the
     * self-inclusive core distance. Omitted when `minimumSamples` is 1, which needs no search.
     */
    neighborOffsets?: GraphDataView<'uint32'>;
    neighborDistances?: GraphDataView<'float32'>;
    boxMinima: GraphDataView<'float32x2'>;
    boxMaxima: GraphDataView<'float32x2'>;
    parents: GraphDataView<'uint32'>;
    coreDistances: GraphDataView<'float32'>;
    state: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'init',
    bindings: [
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      ...(props.timeData
        ? [{name: 'timeData', view: props.timeData, type: 'f32' as const, access: 'read' as const}]
        : []),
      ...(props.neighborOffsets && props.neighborDistances
        ? [
            {
              name: 'neighborOffsets',
              view: props.neighborOffsets,
              type: 'u32' as const,
              access: 'read' as const
            },
            {
              name: 'neighborDistances',
              view: props.neighborDistances,
              type: 'f32' as const,
              access: 'read' as const
            }
          ]
        : []),
      {name: 'boxMinima', view: props.boxMinima, type: 'f32', access: 'read_write'},
      {name: 'boxMaxima', view: props.boxMaxima, type: 'f32', access: 'read_write'},
      {name: 'parents', view: props.parents, type: 'u32', access: 'read_write'},
      {name: 'coreDistances', view: props.coreDistances, type: 'f32', access: 'read_write'},
      {name: 'state', view: props.state, type: 'atomic<u32>', access: 'read_write'}
    ],
    invocationCount: props.shape.rowCount,
    declarations: getConstants(props.shape),
    body: `let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let isValid = isFiniteNumber(x) && isFiniteNumber(y)${props.timeData ? ' && isFiniteNumber(timeData[timeDataOffset + index])' : ''};
  parents[parentsOffset + index] = index;
  var core = bitcast<f32>(0x7f800000u | (index & 0u));
  if (isValid) {
    ${
      props.neighborOffsets
        ? `let begin = neighborOffsets[neighborOffsetsOffset + index];
    let end = neighborOffsets[neighborOffsetsOffset + index + 1u];
    if (end - begin + 1u >= MINIMUM_SAMPLES) {
      core = 0.0;
      for (var slot = begin; slot < end; slot++) {
        core = max(core, neighborDistances[neighborDistancesOffset + slot]);
      }
    }`
        : 'core = 0.0;'
    }
  }
  coreDistances[coreDistancesOffset + index] = core;
  boxMinima[boxMinimaOffset + index * 2u] = select(FLOAT32_MAXIMUM, x, isValid);
  boxMinima[boxMinimaOffset + index * 2u + 1u] = select(FLOAT32_MAXIMUM, y, isValid);
  boxMaxima[boxMaximaOffset + index * 2u] = select(-FLOAT32_MAXIMUM, x, isValid);
  boxMaxima[boxMaximaOffset + index * 2u + 1u] = select(-FLOAT32_MAXIMUM, y, isValid);
  if (isValid) { atomicAdd(&state[stateOffset], 1u); }`
  });
}

/**
 * One-thread gate of a Boruvka round: arms the round's dispatches while more than one component
 * remains (valid points minus spanning-tree edges), otherwise disarms them. @internal
 */
export function createHierarchicalDensityGateNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    state: GraphDataView<'uint32'>;
    dispatchBinding: WGSLKernelBinding;
    armWGSL: string;
    disarmWGSL: string;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'gate',
    bindings: [
      {name: 'state', view: props.state, type: 'u32', access: 'read'},
      props.dispatchBinding
    ],
    invocationCount: 1,
    body: `if (state[stateOffset] > state[stateOffset + 1u] + 1u) {
    ${props.armWGSL}
  } else {
    ${props.disarmWGSL}
  }`
  });
}

/** Writes every valid point's component root (NONE for invalid points) and clears the component minima. @internal */
export function createHierarchicalDensityResolveNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    positions: GraphDataView<'float32x2'>;
    timeData?: GraphDataView<'float32'>;
    parents: GraphDataView<'uint32'>;
    components: GraphDataView<'uint32'>;
    componentBest: GraphDataView<'uint32'>;
    gate?: HierarchicalDensityGate<Parameters>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'resolve',
    bindings: [
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      ...(props.timeData
        ? [{name: 'timeData', view: props.timeData, type: 'f32' as const, access: 'read' as const}]
        : []),
      {name: 'parents', view: props.parents, type: 'atomic<u32>', access: 'read_write'},
      {name: 'components', view: props.components, type: 'u32', access: 'read_write'},
      {name: 'componentBest', view: props.componentBest, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.shape.rowCount,
    declarations: `${getConstants(props.shape)}
${FIND_ROOT_WGSL}`,
    body: `let isValid = isFiniteNumber(positions[positionsOffset + index * 2u]) &&
    isFiniteNumber(positions[positionsOffset + index * 2u + 1u])${props.timeData ? ' && isFiniteNumber(timeData[timeDataOffset + index])' : ''};
  components[componentsOffset + index] = select(NONE, findRoot(index), isValid);
  for (var word = 0u; word < EDGE_WORDS; word++) {
    componentBest[componentBestOffset + index * EDGE_WORDS + word] = NONE;
  }`,
    ...getGate(props.gate)
  });
}

/**
 * Second and third passes of the component minimum: among candidates with the minimum weight the
 * smallest low row (`word` 1), then among those the smallest high row (`word` 2). @internal
 */
export function createHierarchicalDensityTieNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    word: 1 | 2;
    components: GraphDataView<'uint32'>;
    candidates: GraphDataView<'uint32'>;
    componentBest: GraphDataView<'uint32'>;
    gate?: HierarchicalDensityGate<Parameters>;
  }
): GPUCommandNode<Parameters> {
  const matchesEarlier =
    props.word === 1
      ? 'true'
      : 'atomicLoad(&componentBest[best + 1u]) == candidates[candidatesOffset + index * EDGE_WORDS + 1u]';
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: props.word === 1 ? 'tie-low' : 'tie-high',
    bindings: [
      {name: 'components', view: props.components, type: 'u32', access: 'read'},
      {name: 'candidates', view: props.candidates, type: 'u32', access: 'read'},
      {name: 'componentBest', view: props.componentBest, type: 'atomic<u32>', access: 'read_write'}
    ],
    invocationCount: props.shape.rowCount,
    declarations: getConstants(props.shape),
    body: `let component = components[componentsOffset + index];
  let weight = candidates[candidatesOffset + index * EDGE_WORDS];
  if (component == NONE || weight == NONE) { return; }
  let best = componentBestOffset + component * EDGE_WORDS;
  if (atomicLoad(&componentBest[best]) == weight && ${matchesEarlier}) {
    atomicMin(&componentBest[best + ${props.word}u], candidates[candidatesOffset + index * EDGE_WORDS + ${props.word}u]);
  }`,
    ...getGate(props.gate)
  });
}

/**
 * Adds each component root's minimum edge to the spanning tree and unites its endpoints (lock-free,
 * larger root under smaller). Two components that chose the same edge add it once (the lower
 * root). The strict edge order guarantees that the chosen edges form a forest. @internal
 */
export function createHierarchicalDensityAddNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    components: GraphDataView<'uint32'>;
    componentBest: GraphDataView<'uint32'>;
    parents: GraphDataView<'uint32'>;
    edges: GraphDataView<'uint32'>;
    state: GraphDataView<'uint32'>;
    gate?: HierarchicalDensityGate<Parameters>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'add',
    bindings: [
      {name: 'components', view: props.components, type: 'u32', access: 'read'},
      {name: 'componentBest', view: props.componentBest, type: 'u32', access: 'read'},
      {name: 'parents', view: props.parents, type: 'atomic<u32>', access: 'read_write'},
      {name: 'edges', view: props.edges, type: 'u32', access: 'read_write'},
      {name: 'state', view: props.state, type: 'atomic<u32>', access: 'read_write'}
    ],
    invocationCount: props.shape.rowCount,
    declarations: `${getConstants(props.shape)}
${FIND_ROOT_WGSL}
fn unite(first: u32, second: u32) {
  var a = findRoot(first);
  var b = findRoot(second);
  loop {
    if (a == b) {
      return;
    }
    let low = min(a, b);
    let high = max(a, b);
    let result = atomicCompareExchangeWeak(&parents[parentsOffset + high], high, low);
    if (result.exchanged) {
      return;
    }
    a = findRoot(low);
    b = findRoot(high);
  }
}`,
    body: `if (components[componentsOffset + index] != index) { return; }
  let best = componentBestOffset + index * EDGE_WORDS;
  let weight = componentBest[best];
  if (weight == NONE) { return; }
  let low = componentBest[best + 1u];
  let high = componentBest[best + 2u];
  var other = components[componentsOffset + low];
  if (other == index) { other = components[componentsOffset + high]; }
  let otherBest = componentBestOffset + other * EDGE_WORDS;
  let isMutual = componentBest[otherBest] == weight && componentBest[otherBest + 1u] == low &&
    componentBest[otherBest + 2u] == high;
  if (isMutual && other < index) { return; }
  let slot = atomicAdd(&state[stateOffset + 1u], 1u);
  if (slot < ROW_COUNT) {
    edges[edgesOffset + slot * EDGE_WORDS] = low;
    edges[edgesOffset + slot * EDGE_WORDS + 1u] = high;
    edges[edgesOffset + slot * EDGE_WORDS + 2u] = weight;
  }
  unite(low, high);`,
    ...getGate(props.gate)
  });
}

/**
 * Sort keys of the stable spanning-tree edge chain: high row, then low row, then weight bits,
 * giving `(weight, low, high)` order. Slots at and after the edge count sort last. @internal
 */
export function createHierarchicalDensityEdgeKeysNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    word: 0 | 1 | 2;
    state: GraphDataView<'uint32'>;
    edges: GraphDataView<'uint32'>;
    order?: GraphDataView<'uint32'>;
    identity?: GraphDataView<'uint32'>;
    keys: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'state', view: props.state, type: 'u32', access: 'read'},
    {name: 'edges', view: props.edges, type: 'u32', access: 'read'}
  ];
  if (props.order) {
    bindings.push({name: 'order', view: props.order, type: 'u32', access: 'read'});
  }
  if (props.identity) {
    bindings.push({name: 'identity', view: props.identity, type: 'u32', access: 'read_write'});
  }
  bindings.push({name: 'keys', view: props.keys, type: 'u32', access: 'read_write'});
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: `edge-keys-${props.word}`,
    bindings,
    invocationCount: props.shape.rowCount,
    declarations: getConstants(props.shape),
    body: `let edgeCount = min(state[stateOffset + 1u], ROW_COUNT);
  ${props.identity ? 'identity[identityOffset + index] = index;' : ''}
  let slot = ${props.order ? 'order[orderOffset + index]' : 'index'};
  keys[keysOffset + index] = select(NONE, edges[edgesOffset + slot * EDGE_WORDS + ${props.word}u], slot < edgeCount);`
  });
}

/** Writes each point's compact label (its lowest cluster's selected representative) or NONE. @internal */
export function createHierarchicalDensityLabelsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: HierarchicalDensityShape;
    lowClusters: GraphDataView<'uint32'>;
    selection: GraphDataView<'uint32'>;
    labels: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'labels',
    bindings: [
      {name: 'lowClusters', view: props.lowClusters, type: 'u32', access: 'read'},
      {name: 'selection', view: props.selection, type: 'u32', access: 'read'},
      {name: 'labels', view: props.labels, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.shape.rowCount,
    declarations: getConstants(props.shape),
    body: `let cluster = lowClusters[lowClustersOffset + index];
  var label = NONE;
  if (cluster != NONE) {
    let representative = selection[selectionOffset + cluster * SELECTION_WORDS + 2u];
    if (representative != NONE) {
      label = selection[selectionOffset + representative * SELECTION_WORDS + 3u];
    }
  }
  labels[labelsOffset + index] = label;`
  });
}
