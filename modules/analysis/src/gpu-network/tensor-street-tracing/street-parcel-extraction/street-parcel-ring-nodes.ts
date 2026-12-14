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
import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {EXACT_ORIENTATION_WGSL} from '../../../analysis-core/kernels/exact-orientation-wgsl';
import {createStableLexicographicIndexSortNodes} from '../../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRingShellIndexNodes} from '../../../analysis-core/ring-assembly/ring-shell-index';
import {STREET_PARCEL_NONE_WGSL} from './street-parcel-kernels';
import {STREET_PARCEL_OPERATION} from './street-parcel-parameters';
import {
  STREET_PARCEL_ASSIGN_HOLES_WGSL,
  STREET_PARCEL_CLASSIFY_RING_WGSL,
  STREET_PARCEL_RING_POSITION_WGSL,
  STREET_PARCEL_SHELL_DECLARATIONS,
  STREET_PARCEL_SPLIT_WALKS_WGSL
} from './street-parcel-ring-kernels';

const SHELL_SENTINELS = STREET_PARCEL_NONE_WGSL + 'const UNCERTAIN_SHELL: u32 = 0xfffffffeu;';

export function getStreetParcelRingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  walks: {
    count: GraphDataView<'uint32'>;
    offsets: GraphDataView<'uint32'>;
    positions: GraphDataView<'float32x2'>;
    provenance: GraphDataView<'uint32'>;
    unresolved: GraphDataView<'uint32'>;
  }
) {
  const capacity = walks.positions.length;
  const transient = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-scratch-${name}`, format, length);
  const word = (name: string, length = capacity) => transient(name, 'uint32', length);
  const read = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read'});
  const write = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' | 'atomic<u32>' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read_write'});
  const kernel = (
    name: string,
    configuration: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) =>
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-${name}`,
      operation: STREET_PARCEL_OPERATION,
      variant: name,
      ...configuration
    });
  const fillWords = (name: string, view: GraphDataView<'uint32'>, value: string) =>
    createFillNode<Parameters>(graph, {
      id: `${id}-${name}`,
      operation: STREET_PARCEL_OPERATION,
      view,
      type: 'u32',
      value
    });

  const ringKeys = word('walk-keys');
  const xKeys = word('x-keys');
  const yKeys = word('y-keys');
  const indices = word('indices');
  const groupStarts = word('group-starts');
  const vertexRanks = word('vertex-ranks');
  const vertexIds = word('vertex-ids');
  const stack = word('stack');
  const stackSlots = word('stack-slots');
  const orderedRows = word('ordered-rows');
  const ringSpans = word('ring-spans', 2 * capacity);
  const positions = transient('positions', 'float32x2', capacity);
  const provenance = word('provenance');
  const isHole = word('is-hole');
  const bounds = transient('bounds', 'float32', 4 * capacity);
  const shells = word('shells');
  // The shell BVH consumes bounds and ring kinds. The area column in its records is
  // unused here because equal-box shells are ordered using a side-of-edge test.
  const areaPlaceholder = transient('area-placeholder', 'float32', capacity);
  const sparseRingCount = word('sparse-ring-count', 1);

  const walkCount = read('walkCount', walks.count);
  const walkOffsets = read('walkOffsets', walks.offsets);
  const rawPositions = read('positions', walks.positions, 'f32');
  const spanInput = read('ringSpans', ringSpans);
  const positionInput = read('positions', positions, 'f32');
  const unresolvedOutput = write('unresolved', walks.unresolved, 'atomic<u32>');
  const ordered = createStableLexicographicIndexSortNodes<Parameters>(graph, {
    id: `${id}-sort-vertices`,
    operation: STREET_PARCEL_OPERATION,
    indices,
    indicesAreIdentity: true,
    keys: [{view: ringKeys}, {view: xKeys}, {view: yKeys}]
  });
  const shellIndex = getRingShellIndexNodes<Parameters>(graph, {
    id: `${id}-shell-index`,
    operation: STREET_PARCEL_OPERATION,
    bounds,
    areas: areaPlaceholder,
    isHole,
    count: sparseRingCount
  });
  const sorted = read('ordered', ordered.sortedIndices);
  const nodes: GPUCommandNode<Parameters>[] = [
    kernel('vertex-keys', {
      invocationCount: capacity,
      bindings: [
        walkCount,
        walkOffsets,
        rawPositions,
        write('ringKeys', ringKeys),
        write('xKeys', xKeys),
        write('yKeys', yKeys),
        write('indices', indices)
      ],
      declarations:
        STREET_PARCEL_NONE_WGSL +
        STREET_PARCEL_RING_POSITION_WGSL +
        getBinarySearchWGSL('walkOffsets'),
      body: /* wgsl */ `
  let liveCount = walkCount[walkCountOffset];
  indices[indicesOffset + index] = index;
  var ring = NONE;
  var point = vec2f(0.0);
  if (index < walkOffsets[walkOffsetsOffset + liveCount]) {
    ring = upperBoundWalkOffsets(0u, liveCount, index) - 1u;
    point = ringPosition(index);
  }
  ringKeys[ringKeysOffset + index] = ring;
  xKeys[xKeysOffset + index] = select(bitcast<u32>(point.x), 0u, point.x == 0.0);
  yKeys[yKeysOffset + index] = select(bitcast<u32>(point.y), 0u, point.y == 0.0);`
    }),
    ...ordered.nodes,
    kernel('vertex-group-starts', {
      invocationCount: capacity,
      bindings: [
        read('ringKeys', ringKeys),
        read('xKeys', xKeys),
        read('yKeys', yKeys),
        sorted,
        write('groupStarts', groupStarts)
      ],
      body: /* wgsl */ `
  var isStart = true;
  if (index != 0u) {
    let previous = ordered[orderedOffset + index - 1u];
    let current = ordered[orderedOffset + index];
    isStart = ringKeys[ringKeysOffset + previous] != ringKeys[ringKeysOffset + current] ||
      xKeys[xKeysOffset + previous] != xKeys[xKeysOffset + current] ||
      yKeys[yKeysOffset + previous] != yKeys[yKeysOffset + current];
  }
  groupStarts[groupStartsOffset + index] = u32(isStart);`
    }),
    ...new GPUScan({
      id: `${id}-vertex-ranks`,
      input: groupStarts,
      output: vertexRanks,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    kernel('index-vertices', {
      invocationCount: capacity,
      bindings: [sorted, read('ranks', vertexRanks), write('vertexIds', vertexIds)],
      body: 'vertexIds[vertexIdsOffset + ordered[orderedOffset + index]] = ranks[ranksOffset + index] - 1u;'
    }),
    fillWords('clear-stack-slots', stackSlots, '0xffffffffu'),
    fillWords('clear-ring-spans', ringSpans, '0u'),
    fillWords('clear-ordered-rows', orderedRows, '0xffffffffu'),
    kernel('split-walks', {
      invocationCount: walks.offsets.length - 1,
      bindings: [
        walkCount,
        walkOffsets,
        read('vertexIds', vertexIds),
        write('stack', stack),
        write('stackSlots', stackSlots),
        write('orderedRows', orderedRows),
        write('ringSpans', ringSpans),
        unresolvedOutput
      ],
      declarations: STREET_PARCEL_NONE_WGSL,
      body: STREET_PARCEL_SPLIT_WALKS_WGSL
    }),
    kernel('gather-ring-positions', {
      invocationCount: capacity,
      bindings: [
        read('orderedRows', orderedRows),
        rawPositions,
        read('rawProvenance', walks.provenance),
        write('positionsOut', positions, 'f32'),
        write('provenance', provenance)
      ],
      declarations: STREET_PARCEL_NONE_WGSL + STREET_PARCEL_RING_POSITION_WGSL,
      body: /* wgsl */ `
  let row = orderedRows[orderedRowsOffset + index];
  if (row == NONE) { return; }
  let point = ringPosition(row);
  positionsOut[positionsOutOffset + 2u * index] = point.x;
  positionsOut[positionsOutOffset + 2u * index + 1u] = point.y;
  provenance[provenanceOffset + index] = rawProvenance[rawProvenanceOffset + row];`
    }),
    kernel('classify-rings', {
      invocationCount: capacity,
      bindings: [
        spanInput,
        positionInput,
        write('bounds', bounds, 'f32'),
        write('isHole', isHole),
        unresolvedOutput
      ],
      declarations: EXACT_ORIENTATION_WGSL + STREET_PARCEL_RING_POSITION_WGSL,
      body: STREET_PARCEL_CLASSIFY_RING_WGSL
    }),
    fillWords('set-sparse-ring-count', sparseRingCount, `${capacity}u`),
    createFillNode<Parameters>(graph, {
      id: `${id}-initialize-index-areas`,
      operation: STREET_PARCEL_OPERATION,
      view: areaPlaceholder,
      type: 'f32',
      value: '0.0'
    }),
    ...shellIndex.nodes,
    kernel('assign-holes', {
      invocationCount: capacity,
      bindings: [
        spanInput,
        positionInput,
        read('bounds', bounds, 'f32'),
        read('nodeMinima', shellIndex.bvh.nodeMinima, 'f32'),
        read('nodeMaxima', shellIndex.bvh.nodeMaxima, 'f32'),
        read('leafIds', shellIndex.bvh.leafIds),
        read('isHole', isHole),
        write('shells', shells)
      ],
      declarations:
        SHELL_SENTINELS + shellIndex.candidateTraversalWGSL + STREET_PARCEL_SHELL_DECLARATIONS,
      body: STREET_PARCEL_ASSIGN_HOLES_WGSL
    }),
    kernel('count-unresolved-holes', {
      invocationCount: capacity,
      bindings: [spanInput, read('shells', shells), unresolvedOutput],
      declarations: SHELL_SENTINELS,
      body: /* wgsl */ `
  if (shells[shellsOffset + index] == UNCERTAIN_SHELL) {
    let address = ringSpansOffset + 2u * index;
    atomicAdd(&unresolved[unresolvedOffset], ringSpans[address + 1u] - ringSpans[address]);
  }`
    })
  ];
  return {nodes, ringSpans, positions, provenance, isHole, shells};
}
