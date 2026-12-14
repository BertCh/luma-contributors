// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURasterConnectedComponents} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPURasterSkeleton} from '../gpu-raster-skeleton';
import type {GPURasterSkeletonNetworkProps} from './gpu-raster-skeleton-network';
import {
  getSkeletonStepLengthWGSL,
  SKELETON_ARC_WGSL,
  SKELETON_NEIGHBOUR_WGSL,
  SKELETON_NETWORK_COMPONENT_ROUNDS,
  SKELETON_NETWORK_OPERATION,
  SKELETON_PATH_WGSL,
  SKELETON_READ_PATH_WGSL,
  SKELETON_REPRESENTATIVES_WGSL,
  SKELETON_WRITE_PATH_WGSL
} from './skeleton-network-kernels';

// The published raster labeller dispatches 8 × 8 workgroups.
const COMPONENT_WORKGROUP_DIMENSION = 8;

export type SkeletonNetworkTopology<Parameters> = {
  nodes: readonly GPUCommandNode<Parameters>[];
  initiallyIncident: GraphDataView<'uint32'>;
  nodeCells: GraphDataView<'uint32'>;
  paths: GraphDataView<'uint32'>;
  edges: GraphDataView<'uint32'>;
  thinningConverged: GraphDataView<'uint32'>;
  junctionsConverged: GraphDataView<'uint32'>;
  chainsConverged: GraphDataView<'uint32'>;
};

/** Structural grid overrides used by the neighbour and optional ground-distance calculations. */
function getSkeletonGridKernel(grid: GPURasterSkeletonNetworkProps['grid'], withShift: boolean) {
  return {
    declarations: `override WIDTH: u32;\noverride HEIGHT: u32;${withShift ? '\noverride PIXEL_SHIFT: f32;' : ''}`,
    constants: {
      WIDTH: grid.width,
      HEIGHT: grid.height,
      ...(withShift ? {PIXEL_SHIFT: grid.pixelInterpretation === 'area' ? 0.5 : 0} : {})
    }
  };
}

export function getSkeletonNetworkTopologyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {grid, input, parameters, uint32Parameters, cellSizeMode}: GPURasterSkeletonNetworkProps,
  maximumThinningIterations: number
): SkeletonNetworkTopology<Parameters> {
  const operation = SKELETON_NETWORK_OPERATION;
  const cellCount = grid.width * grid.height;
  const plane = (name: string, length = cellCount) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const thinningConverged = plane('thinning-converged', 1);
  const masked = plane('binary-mask');
  const skeleton = plane('skeleton');
  const adjacency = plane('adjacency');
  const junctionMask = plane('junction-mask');
  const chainMask = plane('chain-mask');
  const junctionLabels = plane('junction-labels');
  const chainLabels = plane('chain-labels');
  const junctionsConverged = plane('junctions-converged', 1);
  const chainsConverged = plane('chains-converged', 1);
  const junctionValidity = plane('junction-validity');
  const chainValidity = plane('chain-validity');
  const touchesNode = plane('chain-touches-node');
  const nodeCells = plane('node-cells');
  const initiallyIncident = plane('initially-incident');
  const firstPaths = plane('paths-first', cellCount * 2 * 3);
  const secondPaths = plane('paths-second', cellCount * 2 * 3);
  const edges = plane('edge-candidates', cellCount * 8 * 3);

  const gridKernel = getSkeletonGridKernel(grid, false);
  const stepGridKernel = getSkeletonGridKernel(
    grid,
    cellSizeMode !== undefined && cellSizeMode !== 'uniform'
  );
  const geometryDeclarations = `${gridKernel.declarations}
  ${SKELETON_ARC_WGSL}
  ${SKELETON_NEIGHBOUR_WGSL}`;
  const stepDeclarations = `${stepGridKernel.declarations}
  ${SKELETON_ARC_WGSL}
  ${SKELETON_NEIGHBOUR_WGSL}
  ${getSkeletonStepLengthWGSL(cellSizeMode ?? 'uniform')}
  ${SKELETON_PATH_WGSL}`;
  const parameterBinding = {
    name: 'parameters',
    view: parameters,
    type: 'f32',
    access: 'read'
  } as const;
  const topologyBindings = [
    {name: 'adjacency', view: adjacency, type: 'u32', access: 'read'},
    {name: 'nodeCells', view: nodeCells, type: 'u32', access: 'read'}
  ] as const;

  const maskBindings: WGSLKernelBinding[] = [
    {name: 'source', view: input.storage.values, type: 'u32', access: 'read'},
    {name: 'masked', view: masked, type: 'u32', access: 'read_write'}
  ];
  if (input.validity)
    maskBindings.push({name: 'validity', view: input.validity, type: 'u32', access: 'read'});
  if (uint32Parameters)
    maskBindings.push({
      name: 'uint32Parameters',
      view: uint32Parameters,
      type: 'u32',
      access: 'read'
    });
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-mask`,
      operation,
      invocationCount: cellCount,
      bindings: maskBindings,
      body: `let value = source[sourceOffset + index];
  masked[maskedOffset + index] = u32(value != 0u
    ${input.validity ? '&& validity[validityOffset + index] != 0u' : ''}
    ${uint32Parameters ? '&& value != uint32Parameters[uint32ParametersOffset]' : ''});`
    }),
    ...new GPURasterSkeleton({
      id: `${id}-thinning`,
      grid,
      input: masked,
      maximumIterations: maximumThinningIterations,
      output: {skeleton, status: {converged: thinningConverged}}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-classify`,
      operation,
      invocationCount: cellCount,
      declarations: geometryDeclarations,
      constants: gridKernel.constants,
      bindings: [
        {name: 'skeleton', view: skeleton, type: 'u32', access: 'read'},
        {name: 'adjacency', view: adjacency, type: 'u32', access: 'read_write'},
        {name: 'junctionMask', view: junctionMask, type: 'u32', access: 'read_write'},
        {name: 'chainMask', view: chainMask, type: 'u32', access: 'read_write'}
      ],
      body: `var neighbours = 0u;
  if (skeleton[skeletonOffset + index] != 0u) {
    for (var side = 0u; side < 8u; side++) {
      let nextCell = neighbour(index, side);
      if (nextCell != MISSING && skeleton[skeletonOffset + nextCell] != 0u) {
        neighbours |= 1u << side;
      }
    }
  }
  let degree = countOneBits(neighbours);
  adjacency[adjacencyOffset + index] = neighbours;
  junctionMask[junctionMaskOffset + index] = u32(degree >= 3u);
  chainMask[chainMaskOffset + index] = u32(degree == 2u);`
    })
  ];
  const componentWorkgroupCount =
    Math.ceil(grid.width / COMPONENT_WORKGROUP_DIMENSION) *
    Math.ceil(grid.height / COMPONENT_WORKGROUP_DIMENSION);
  for (const [name, mask, labels, validity, converged] of [
    ['junctions', junctionMask, junctionLabels, junctionValidity, junctionsConverged],
    ['chains', chainMask, chainLabels, chainValidity, chainsConverged]
  ] as const) {
    const labellerId = `${id}-${name}`;
    const labellerNodes = captureGraphCommandNodes(graph, () => {
      new GPURasterConnectedComponents({
        id: labellerId,
        width: grid.width,
        height: grid.height,
        connectivity: 8,
        input: {id: name, format: 'uint32', storage: {kind: 'buffer', values: mask}},
        output: labels,
        outputValidity: validity,
        converged,
        maximumIterations: SKELETON_NETWORK_COMPONENT_ROUNDS
      }).addToGraph(graph);
    });
    for (const node of labellerNodes) {
      // Every pass encodes one dispatch, even when an indirect grid can be zero after convergence.
      const workgroupCount = node.id.startsWith(`${labellerId}-convergence-`)
        ? 1
        : componentWorkgroupCount;
      nodes.push({
        ...node,
        workload: {
          operation,
          commandCount: 1,
          maximumWorkgroupCount: workgroupCount,
          maximumInvocationCount: workgroupCount * COMPONENT_WORKGROUP_DIMENSION ** 2,
          ...node.workload
        }
      });
    }
  }
  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-chain-markers`,
      operation,
      view: touchesNode,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-mark-open-chains`,
      operation,
      invocationCount: cellCount,
      declarations: geometryDeclarations,
      constants: gridKernel.constants,
      bindings: [
        {name: 'adjacency', view: adjacency, type: 'u32', access: 'read'},
        {name: 'chainLabels', view: chainLabels, type: 'u32', access: 'read'},
        {name: 'touchesNode', view: touchesNode, type: 'atomic<u32>', access: 'read_write'}
      ],
      body: `let label = chainLabels[chainLabelsOffset + index];
  if (label == 0u) { return; }
  let neighbours = adjacency[adjacencyOffset + index];
  for (var side = 0u; side < 8u; side++) {
    if (!hasSide(neighbours, side)) { continue; }
    let nextCell = neighbour(index, side);
    if (countOneBits(adjacency[adjacencyOffset + nextCell]) != 2u) {
      atomicOr(&touchesNode[touchesNodeOffset + label - 1u], 1u);
    }
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-representatives`,
      operation,
      invocationCount: cellCount,
      declarations: SKELETON_ARC_WGSL,
      bindings: [
        {name: 'skeleton', view: skeleton, type: 'u32', access: 'read'},
        {name: 'adjacency', view: adjacency, type: 'u32', access: 'read'},
        {name: 'junctionLabels', view: junctionLabels, type: 'u32', access: 'read'},
        {name: 'chainLabels', view: chainLabels, type: 'u32', access: 'read'},
        {name: 'touchesNode', view: touchesNode, type: 'u32', access: 'read'},
        {name: 'junctionsConverged', view: junctionsConverged, type: 'u32', access: 'read'},
        {name: 'chainsConverged', view: chainsConverged, type: 'u32', access: 'read'},
        {name: 'nodeCells', view: nodeCells, type: 'u32', access: 'read_write'}
      ],
      body: `var representative = MISSING;
  if (junctionsConverged[junctionsConvergedOffset] != 0u &&
      chainsConverged[chainsConvergedOffset] != 0u && skeleton[skeletonOffset + index] != 0u) {
    let degree = countOneBits(adjacency[adjacencyOffset + index]);
    if (degree <= 1u) {
      representative = index;
    } else if (degree >= 3u) {
      representative = junctionLabels[junctionLabelsOffset + index] - 1u;
    } else if (chainLabels[chainLabelsOffset + index] == index + 1u &&
               touchesNode[touchesNodeOffset + index] == 0u) {
      representative = index;
    }
  }
  nodeCells[nodeCellsOffset + index] = representative;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-paths`,
      operation,
      invocationCount: cellCount * 2,
      declarations: `${stepDeclarations}\n${SKELETON_WRITE_PATH_WGSL}`,
      constants: stepGridKernel.constants,
      bindings: [
        ...topologyBindings,
        parameterBinding,
        {name: 'junctionsConverged', view: junctionsConverged, type: 'u32', access: 'read'},
        {name: 'chainsConverged', view: chainsConverged, type: 'u32', access: 'read'},
        {name: 'nextPaths', view: firstPaths, type: 'u32', access: 'read_write'}
      ],
      body: `let cell = index / 2u;
  let neighbours = adjacency[adjacencyOffset + cell];
  if (junctionsConverged[junctionsConvergedOffset] == 0u || chainsConverged[chainsConvergedOffset] == 0u ||
      countOneBits(neighbours) != 2u || nodeCells[nodeCellsOffset + cell] != MISSING) {
    storePath(index, vec3<u32>(MISSING, 0u, 0u));
    return;
  }
  let firstSide = firstTrailingBit(neighbours);
  let secondSide = firstTrailingBit(neighbours & ~(1u << firstSide));
  storePath(index, getStep(cell, select(firstSide, secondSide, index % 2u != 0u)));`
    })
  );

  // Fixed ranking schedule: each jump doubles covered path length, stopping at terminal arcs.
  // A simple chain after cycle anchoring never has more steps than cells.
  let paths = firstPaths;
  let nextPaths = secondPaths;
  for (let pass = 0; pass < Math.ceil(Math.log2(cellCount)); pass++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-jump-${pass}`,
        operation,
        invocationCount: cellCount * 2,
        declarations: `${SKELETON_ARC_WGSL}\n${SKELETON_READ_PATH_WGSL}\n${SKELETON_WRITE_PATH_WGSL}`,
        bindings: [
          {name: 'paths', view: paths, type: 'u32', access: 'read'},
          {name: 'nextPaths', view: nextPaths, type: 'u32', access: 'read_write'}
        ],
        body: `let first = loadPath(index);
  if (isTerminal(first.x)) {
    storePath(index, first);
  } else {
    storePath(index, appendPath(first, loadPath(first.x)));
  }`
      })
    );
    [paths, nextPaths] = [nextPaths, paths];
  }

  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-initial-incidence`,
      operation,
      view: initiallyIncident,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-trace-edges`,
      operation,
      invocationCount: cellCount * 8,
      declarations: `${stepDeclarations}\n${SKELETON_READ_PATH_WGSL}\n${SKELETON_REPRESENTATIVES_WGSL}`,
      constants: stepGridKernel.constants,
      bindings: [
        ...topologyBindings,
        parameterBinding,
        {name: 'paths', view: paths, type: 'u32', access: 'read'},
        {name: 'edges', view: edges, type: 'u32', access: 'read_write'},
        {
          name: 'initiallyIncident',
          view: initiallyIncident,
          type: 'atomic<u32>',
          access: 'read_write'
        }
      ],
      body: `let base = edgesOffset + index * RECORD_WORDS;
  edges[base] = MISSING;
  edges[base + 1u] = 0u;
  edges[base + 2u] = 0u;
  let cell = arcCell(index);
  let side = index % SIDE_COUNT;
  let representative = nodeCells[nodeCellsOffset + cell];
  if (representative == MISSING || !hasSide(adjacency[adjacencyOffset + cell], side)) { return; }
  let nextCell = neighbour(cell, side);
  if (nodeCells[nodeCellsOffset + nextCell] == representative) { return; }
  var traced = getStep(cell, side);
  if (!isTerminal(traced.x)) {
    traced = appendPath(traced, loadPath(traced.x));
  }
  let endArc = terminalArc(traced.x);
  if (traced.x != MISSING && isTerminal(traced.x) && index < endArc) {
    edges[base] = endArc;
    edges[base + 1u] = traced.y;
    edges[base + 2u] = traced.z;
    let representatives = edgeRepresentatives(index, endArc);
    atomicOr(&initiallyIncident[initiallyIncidentOffset + representatives.x], 1u);
    atomicOr(&initiallyIncident[initiallyIncidentOffset + representatives.y], 1u);
  }`
    })
  );
  return {
    nodes,
    initiallyIncident,
    nodeCells,
    paths,
    edges,
    thinningConverged,
    junctionsConverged,
    chainsConverged
  };
}
