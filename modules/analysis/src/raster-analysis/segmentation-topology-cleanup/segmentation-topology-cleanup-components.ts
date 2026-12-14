// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getCleanupGridWGSL,
  MISSING_CLEANUP_VALUE_WGSL
} from './segmentation-topology-cleanup-kernels';

const OPERATION = 'GPUSegmentationTopologyCleanup';

export function getCleanupComponentNodeCount(maximumIterations: number): number {
  return 1 + 4 * maximumIterations;
}

/**
 * Labels equal nonzero categories in one cleanup lattice. The installed binary and weak graph
 * solvers read mutable parents inside the hook dispatch. Here hooks read an immutable round
 * snapshot and propose integer minima into a separate buffer. Pointer jumping then reads the
 * finalized proposals. This fixes both the partition and the stopping round at a fixed budget.
 * @internal
 */
export function appendCleanupComponents<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  props: {
    id: string;
    width: number;
    height: number;
    connectivity: 4 | 8;
    categories: GraphDataView<'uint32'>;
    enabled: GraphDataView<'uint32'>;
    maximumIterations: number;
  }
) {
  const {id, width, height, connectivity, categories, enabled, maximumIterations} = props;
  const cellCount = width * height;
  const makeWords = (name: string, length = 1) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const roots = makeWords('roots', cellCount);
  const proposals = makeWords('proposals', cellCount);
  const changed = makeWords('changed');
  const converged = makeWords('converged');
  const iterationCount = makeWords('iteration-count');
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    shapes: [[cellCount]]
  });
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView<'uint32'>) => read(name, view, 'read_write');
  const append = (
    name: string,
    bindings: WGSLKernelBinding[],
    body: string,
    invocationCount: number,
    declarations = '',
    gated = false
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        invocationCount,
        declarations,
        bindings,
        body,
        ...(gated ? gate.getGate(0) : {})
      })
    );
  };
  append(
    'initialize',
    [
      read('categories', categories),
      read('enabled', enabled),
      write('roots', roots),
      write('converged', converged),
      write('iterationCount', iterationCount),
      gate.binding
    ],
    /* wgsl */ `
  let run = enabled[enabledOffset] != 0u;
  let category = categories[categoriesOffset + index];
  roots[rootsOffset + index] = select(MISSING, index, run && category != 0u && category != MISSING);
  if (index == 0u) {
    iterationCount[iterationCountOffset] = 0u;
    converged[convergedOffset] = u32(!run);
    if (run) { ${gate.armWGSL} } else { ${gate.disarmWGSL} }
  }`,
    cellCount,
    MISSING_CLEANUP_VALUE_WGSL
  );

  const neighborCount = connectivity;
  const neighborOffsets = connectivity === 4 ? 'FOUR_OFFSETS' : 'EIGHT_OFFSETS';
  const gridDeclarations = getCleanupGridWGSL(width, height);
  for (let round = 0; round < maximumIterations; round++) {
    append(
      `round-${round}-snapshot`,
      [read('roots', roots), write('proposals', proposals), write('changed', changed)],
      /* wgsl */ `
  proposals[proposalsOffset + index] = roots[rootsOffset + index];
  if (index == 0u) { changed[changedOffset] = 0u; }`,
      cellCount,
      '',
      true
    );
    append(
      `round-${round}-propose`,
      [
        read('roots', roots),
        read('categories', categories),
        read('proposals', proposals, 'atomic')
      ],
      /* wgsl */ `
  let parent = roots[rootsOffset + index];
  if (parent == MISSING) { return; }
  let category = categories[categoriesOffset + index];
  for (var direction = 0u; direction < ${neighborCount}u; direction++) {
    let neighbor = getNeighbor(index, ${neighborOffsets}[direction]);
    if (neighbor == MISSING || neighbor <= index) { continue; }
    let otherParent = roots[rootsOffset + neighbor];
    if (otherParent == MISSING || otherParent == parent || categories[categoriesOffset + neighbor] != category) {
      continue;
    }
    atomicMin(&proposals[proposalsOffset + max(parent, otherParent)], min(parent, otherParent));
  }`,
      cellCount,
      gridDeclarations,
      true
    );
    append(
      `round-${round}-apply`,
      [read('proposals', proposals), write('roots', roots), read('changed', changed, 'atomic')],
      /* wgsl */ `
  let parent = proposals[proposalsOffset + index];
  if (parent == MISSING) { return; }
  let nextParent = proposals[proposalsOffset + parent];
  if (nextParent != roots[rootsOffset + index]) {
    roots[rootsOffset + index] = nextParent;
    atomicStore(&changed[changedOffset], 1u);
  }`,
      cellCount,
      MISSING_CLEANUP_VALUE_WGSL,
      true
    );
    append(
      `round-${round}-advance`,
      [
        read('changed', changed),
        write('converged', converged),
        write('iterationCount', iterationCount),
        gate.binding
      ],
      /* wgsl */ `
  if (dispatch[dispatchOffset] == 0u) { return; }
  iterationCount[iterationCountOffset] += 1u;
  if (changed[changedOffset] == 0u) {
    converged[convergedOffset] = 1u;
    ${gate.disarmWGSL}
  }`,
      1
    );
  }
  return {roots, converged, iterationCount};
}
