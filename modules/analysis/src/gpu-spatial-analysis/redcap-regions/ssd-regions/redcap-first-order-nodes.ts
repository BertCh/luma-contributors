// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {createListRankingNodes} from '../../line-merge/list-ranking';
import {GPUSpatialWeightsMinimumSpanningTree} from '../../spatial-regionalization/gpu-spatial-weights-minimum-spanning-tree';
import {
  REGIONALIZATION_CSR_WGSL,
  REGIONALIZATION_NONE_WGSL
} from '../../spatial-regionalization/regionalization-wgsl';
import {validateSpatialStatisticsBindings} from '../../spatial-weights/spatial-statistics-bindings';
import {createWeightsIncompleteNodes} from '../../spatial-weights/spatial-weights-loss';
import {GPURedcapSSDForestCut} from '../ssd-forest-cut/index';
import type {GPURedcapSSDRegionsProps} from './gpu-redcap-ssd-regions';
import {REDCAP_SSD_ID} from './redcap-ssd-parameters';

/** Leaves room for the CSR sentinel and uint32 binary-search midpoint arithmetic. */
export const REDCAP_FIRST_ORDER_MAXIMUM_SLOTS = 0x3fffffff;

/** Covers the MST's bounded Borůvka graph, three GPU scans, the Euler tour and the scorer at their caps. */
export const REDCAP_FIRST_ORDER_COMMAND_NODE_ALLOWANCE = 1024;

function read(
  name: string,
  view: GraphDataView,
  type: WGSLKernelBinding['type'] = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(
  name: string,
  view: GraphDataView,
  type: WGSLKernelBinding['type'] = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

/** @internal Turns the single-linkage minimum spanning forest into the scorer's preorder port. */
export function createRedcapFirstOrderNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURedcapSSDRegionsProps,
  rowCount: number
): GPUCommandNode<Parameters>[] {
  const {weights, values, columnCount = 1} = props;
  const slotCapacity = weights.neighbors.length;
  const arcCapacity = 2 * rowCount;
  validateSpatialStatisticsBindings(graph, id, props, {
    'CSR offsets': 4 * (rowCount + 1),
    'slot scan': 4 * (slotCapacity + 1),
    'Euler arc records': 16 * arcCapacity,
    'preorder attributes': 4 * rowCount * columnCount
  });
  const allocate = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const source = createWeightsIncompleteNodes(graph, id, [weights]);
  const nodes: GPUCommandNode<Parameters>[] = [...source.nodes];
  const incomplete = allocate('incomplete', 1);
  const unresolvedLinks = allocate('unresolved-links', 1);
  const cleanOffsets = allocate('safe-offsets', rowCount + 1);
  const treeFlags = allocate('tree-edges', slotCapacity);
  const components = allocate('components', rowCount);
  const twins = allocate('reverse-slots', slotCapacity);
  const live = allocate('live-slots', slotCapacity + 1);
  const slotPrefix = allocate('slot-prefix', slotCapacity + 1);
  const arcInfo = allocate('arc-records', 4 * arcCapacity);
  const pointers = [
    allocate('tour-next-first', arcCapacity),
    allocate('tour-next-second', arcCapacity)
  ] as const;
  const distances = [
    allocate('tour-distance-first', arcCapacity),
    allocate('tour-distance-second', arcCapacity)
  ] as const;
  const componentSizes = allocate('component-sizes', rowCount);
  const componentStarts = allocate('component-starts', rowCount);
  const eventFlags = allocate('entry-flags', arcCapacity);
  const eventPrefix = allocate('entry-prefix', arcCapacity);
  const rowTour = allocate('row-tour-records', 3 * rowCount);
  const rowOrder = allocate('row-order', rowCount);
  const parentPositions = allocate('parents', rowCount);
  const subtreeEnds = allocate('subtree-ends', rowCount);
  const declared = /* wgsl */ `
const ROWS: u32 = ${rowCount}u;
const COLUMNS: u32 = ${columnCount}u;
const SLOT_CAPACITY: u32 = ${slotCapacity}u;
${REGIONALIZATION_NONE_WGSL}`;
  const add = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...kernel,
        id: `${id}-${name}`,
        operation: REDCAP_SSD_ID,
        variant: name,
        declarations: `${declared}\n${kernel.declarations ?? ''}`
      })
    );
  };
  const scan = (name: string, input: GraphDataView<'uint32'>, output: GraphDataView<'uint32'>) => {
    nodes.push(...new GPUScan({id: `${id}-${name}`, input, output}).getCommandNodes(graph));
  };
  const sourceOffsets = read('offsets', weights.offsets);
  const offsets = read('offsets', cleanOffsets);
  const neighbors = read('neighbors', weights.neighbors);
  const invalid = write('incomplete', incomplete, 'atomic<u32>');

  add('initialize', {
    invocationCount: 1,
    bindings: [
      write('incomplete', incomplete),
      write('unresolved', unresolvedLinks),
      ...(source.view ? [read('loss', source.view)] : [])
    ],
    body: `incomplete[incompleteOffset] = ${source.view ? 'loss[lossOffset]' : '0u'};
  unresolved[unresolvedOffset] = 0u;`
  });
  add('validate-offsets', {
    invocationCount: rowCount,
    bindings: [sourceOffsets, invalid],
    body: /* wgsl */ `
  let first = offsets[offsetsOffset + index];
  let past = offsets[offsetsOffset + index + 1u];
  if ((index == 0u && first != 0u) || first > past || past > SLOT_CAPACITY) {
    atomicOr(&incomplete[incompleteOffset], 1u);
  }`
  });
  // Each lane checks one slot. Once offsets are safe, a binary search can check reciprocity
  // even when another row contains unsorted slots. The per-slot order check rejects those rows.
  add('validate-links', {
    invocationCount: slotCapacity,
    bindings: [sourceOffsets, neighbors, invalid, write('twins', twins)],
    declarations: REGIONALIZATION_CSR_WGSL,
    body: /* wgsl */ `
  twins[twinsOffset + index] = NONE;
  if (atomicLoad(&incomplete[incompleteOffset]) != 0u ||
      index >= offsets[offsetsOffset + ROWS]) { return; }
  let row = getRowOfSlot(index);
  let adjacent = neighbors[neighborsOffset + index];
  if (adjacent >= ROWS || adjacent == row ||
      (index > offsets[offsetsOffset + row] && neighbors[neighborsOffset + index - 1u] >= adjacent)) {
    atomicOr(&incomplete[incompleteOffset], 1u);
    return;
  }
  let reverse = findSlot(adjacent, row);
  if (reverse == NONE) {
    atomicOr(&incomplete[incompleteOffset], 1u);
    return;
  }
  twins[twinsOffset + index] = reverse;`
  });
  add('sanitize-offsets', {
    invocationCount: rowCount + 1,
    bindings: [sourceOffsets, read('incomplete', incomplete), write('safe', cleanOffsets)],
    body: `safe[safeOffset + index] = select(offsets[offsetsOffset + index], 0u, incomplete[incompleteOffset] != 0u);`
  });

  const standardize = props.standardize !== false;
  const standardizedValues = standardize
    ? createTransientView(graph, `${id}-standardized-values`, 'float32', values.length)
    : undefined;
  const metric = standardizedValues ?? values;
  const spanningTree = new GPUSpatialWeightsMinimumSpanningTree({
    id: `${id}-mst`,
    weights: {offsets: cleanOffsets, neighbors: weights.neighbors, weights: weights.weights},
    values,
    columnCount,
    standardize,
    output: {treeEdgeFlags: treeFlags, componentLabels: components, standardizedValues}
  });
  nodes.push(...spanningTree.getCommandNodes(graph));

  add('classify-arcs', {
    invocationCount: slotCapacity + 1,
    bindings: [
      offsets,
      neighbors,
      read('twins', twins),
      read('treeFlags', treeFlags),
      read('metric', metric, 'f32'),
      write('live', live),
      write('unresolved', unresolvedLinks, 'atomic<u32>')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: /* wgsl */ `
  live[liveOffset + index] = 0u;
  if (index >= offsets[offsetsOffset + ROWS]) { return; }
  let reverse = twins[twinsOffset + index];
  live[liveOffset + index] = treeFlags[treeFlagsOffset + min(index, reverse)];
  if (index > reverse) { return; }
  let first = neighbors[neighborsOffset + reverse];
  let second = neighbors[neighborsOffset + index];
  for (var column = 0u; column < COLUMNS; column++) {
    let firstValue = metric[metricOffset + first * COLUMNS + column];
    let secondValue = metric[metricOffset + second * COLUMNS + column];
    let firstWord = bitcast<u32>(firstValue);
    let secondWord = bitcast<u32>(secondValue);
    if (isFiniteValue(firstValue) && isFiniteValue(secondValue) &&
        firstWord != secondWord && ((firstWord | secondWord) & 0x7fffffffu) != 0u) {
      let magnitude = bitcast<u32>(firstValue - secondValue) & 0x7fffffffu;
      // The MST squares the metric difference before adding up to 32 columns.
      if (magnitude < 0x20000000u || magnitude > 0x5d800000u) {
        atomicAdd(&unresolved[unresolvedOffset], 1u);
        break;
      }
    }
  }`
  });
  scan('compact-arc-slots', live, slotPrefix);
  add('clear-tour', {
    invocationCount: arcCapacity,
    bindings: [write('arcs', arcInfo), write('flags', eventFlags)],
    body: `arcs[arcsOffset + 4u * index] = NONE;
  flags[flagsOffset + index] = 0u;`
  });
  add('record-arcs', {
    invocationCount: slotCapacity,
    bindings: [
      offsets,
      neighbors,
      read('twins', twins),
      read('live', live),
      read('prefix', slotPrefix),
      read('components', components),
      write('arcs', arcInfo)
    ],
    body: /* wgsl */ `
  if (live[liveOffset + index] == 0u) { return; }
  let reverseSlot = twins[twinsOffset + index];
  let first = neighbors[neighborsOffset + reverseSlot];
  let second = neighbors[neighborsOffset + index];
  let root = components[componentsOffset + first];
  let address = arcsOffset + 4u * prefix[prefixOffset + index];
  arcs[address] = second;
  arcs[address + 1u] = first;
  arcs[address + 2u] = prefix[prefixOffset + reverseSlot];
  arcs[address + 3u] = prefix[prefixOffset + offsets[offsetsOffset + root]];`
  });
  add('link-tour', {
    invocationCount: arcCapacity,
    bindings: [
      offsets,
      read('arcs', arcInfo),
      read('prefix', slotPrefix),
      write('nextArc', pointers[0]),
      write('distance', distances[0])
    ],
    body: /* wgsl */ `
  let address = arcsOffset + 4u * index;
  let head = arcs[address];
  nextArc[nextArcOffset + index] = NONE;
  distance[distanceOffset + index] = 0u;
  if (head == NONE) { return; }
  // Rotate around the head after the reverse arc, wrapping to its first live arc.
  let rowStart = prefix[prefixOffset + offsets[offsetsOffset + head]];
  let rowPast = prefix[prefixOffset + offsets[offsetsOffset + head + 1u]];
  let following = arcs[address + 2u] + 1u;
  let successor = select(following, rowStart, following == rowPast);
  if (successor != arcs[address + 3u]) {
    nextArc[nextArcOffset + index] = successor;
    distance[distanceOffset + index] = 1u;
  }`
  });
  const tour = createListRankingNodes(graph, {
    id: `${id}-rank-tour`,
    operation: REDCAP_SSD_ID,
    variant: 'rank-tour',
    length: arcCapacity,
    pointers,
    values: [{name: 'distance', views: distances, rule: 'add'}]
  });
  nodes.push(...tour.nodes);
  const ranked = read('distance', distances[tour.finalIndex]);

  add('size-components', {
    invocationCount: rowCount,
    bindings: [
      offsets,
      read('prefix', slotPrefix),
      read('components', components),
      ranked,
      write('sizes', componentSizes)
    ],
    body: /* wgsl */ `
  var size = 0u;
  if (components[componentsOffset + index] == index) {
    let first = prefix[prefixOffset + offsets[offsetsOffset + index]];
    let past = prefix[prefixOffset + offsets[offsetsOffset + index + 1u]];
    size = 1u;
    if (first < past) { size += (distance[distanceOffset + first] + 1u) / 2u; }
  }
  sizes[sizesOffset + index] = size;`
  });
  scan('component-prefix', componentSizes, componentStarts);

  // Each component reserves two events per row: an entry/exit for its root and each tree edge.
  // The exclusive scan of entry flags gives both the preorder index and the exclusive subtree end.
  add('record-roots', {
    invocationCount: rowCount,
    bindings: [
      read('sizes', componentSizes),
      read('starts', componentStarts),
      write('records', rowTour),
      write('flags', eventFlags)
    ],
    body: /* wgsl */ `
  let size = sizes[sizesOffset + index];
  if (size == 0u) { return; }
  let entry = 2u * starts[startsOffset + index];
  let address = recordsOffset + 3u * index;
  flags[flagsOffset + entry] = 1u;
  records[address] = entry;
  records[address + 1u] = entry + 2u * size - 1u;
  records[address + 2u] = index;`
  });
  add('record-descendants', {
    invocationCount: arcCapacity,
    bindings: [
      read('arcs', arcInfo),
      read('components', components),
      read('starts', componentStarts),
      ranked,
      write('records', rowTour),
      write('flags', eventFlags)
    ],
    body: /* wgsl */ `
  let address = arcsOffset + 4u * index;
  let child = arcs[address];
  if (child == NONE) { return; }
  let downDistance = distance[distanceOffset + index];
  let upDistance = distance[distanceOffset + arcs[address + 2u]];
  if (downDistance <= upDistance) { return; }
  let root = components[componentsOffset + child];
  let base = 2u * starts[startsOffset + root] + 1u;
  let firstDistance = distance[distanceOffset + arcs[address + 3u]];
  let entry = base + firstDistance - downDistance;
  let record = recordsOffset + 3u * child;
  flags[flagsOffset + entry] = 1u;
  records[record] = entry;
  records[record + 1u] = base + firstDistance - upDistance;
  records[record + 2u] = arcs[address + 1u];`
  });
  scan('preorder-prefix', eventFlags, eventPrefix);

  add('publish-preorder', {
    invocationCount: rowCount,
    bindings: [
      read('records', rowTour),
      read('prefix', eventPrefix),
      write('order', rowOrder),
      write('parents', parentPositions),
      write('ends', subtreeEnds)
    ],
    body: /* wgsl */ `
  let address = recordsOffset + 3u * index;
  let position = prefix[prefixOffset + records[address]];
  let parent = records[address + 2u];
  order[orderOffset + position] = index;
  parents[parentsOffset + position] = prefix[prefixOffset + records[recordsOffset + 3u * parent]];
  ends[endsOffset + position] = prefix[prefixOffset + records[address + 1u]];`
  });
  const scorer = new GPURedcapSSDForestCut({
    id: `${id}-ssd`,
    forest: {
      rowOrder,
      parentPositions,
      subtreeEnds,
      status: {inputIncomplete: incomplete, unresolvedCount: unresolvedLinks}
    },
    values: metric,
    columnCount,
    parameters: props.parameters,
    output: props.output
  });
  nodes.push(...scorer.getCommandNodes(graph));
  return nodes;
}
