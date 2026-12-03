// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {addGPUGraphAlgorithmsConnectedComponents} from '@luma.gl/graph/gpu-graph-algorithms';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes, validateRequirement} from './gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from './wgsl-kernel-nodes';

/** Missing or background cell in a zero-based label raster. */
export const GPU_RASTER_COMPONENT_NO_LABEL = 0xffffffff;

export const COMPONENT_PARAMETER_FLAGS = 0;
export const COMPONENT_CLASS_NO_DATA = 1;
export const COMPONENT_HAS_CLASS_NO_DATA = 1;

/** The upstream weak-component solver accepts at most 1024 bounded rounds. */
export const MAXIMUM_COMPONENT_ITERATIONS = 1024;
export const DEFAULT_COMPONENT_ITERATIONS = 32;

/** Dispatch width of the published weak-component passes in luma.gl 10.0. */
export const COMPONENT_WORKGROUP_SIZE = 256;

const NO_LABEL = `${GPU_RASTER_COMPONENT_NO_LABEL}u`;
const MISSING_UNSIGNED_CATEGORY = '0xffffffffu';

/** Two alternating buffers end in the original buffer. Each pass doubles the ancestor distance. */
export function getComponentFlattenPassCount(cellCount: number): number {
  return 2 * Math.ceil(Math.ceil(Math.log2(cellCount)) / 2);
}

/** Builds the minimum-cell parent forest for an equal-class raster. @internal */
export function getComponentForestNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  props: {
    input: GPURasterBufferBand<'uint32' | 'sint32'>;
    grid: Pick<GPURasterMetadata, 'width' | 'height'>;
    connectivity?: 4 | 8;
    foregroundClasses?: GraphDataView<'uint32' | 'sint32'>;
    parameters?: GraphDataView<'uint32'>;
    maximumIterations?: number;
  },
  status: {converged: GraphDataView<'uint32'>; iterationCount: GraphDataView<'uint32'>},
  vertexMask: GraphDataView<'uint32'>,
  parents: GraphDataView<'uint32'>,
  forestReady: GraphDataView<'uint32'>,
  solverWorkgroupCount: number
): GPUCommandNode<Parameters>[] {
  const {
    input,
    grid,
    foregroundClasses,
    parameters,
    maximumIterations = DEFAULT_COMPONENT_ITERATIONS
  } = props;
  const {converged, iterationCount} = status;
  const cellCount = parents.length;
  const neighborSlotCount = props.connectivity === 8 ? 4 : 2;
  const offsets = createTransientView(graph, `${id}-adjacency-offsets`, 'uint32', cellCount + 1);
  const neighbors = createTransientView(
    graph,
    `${id}-adjacency-neighbors`,
    'uint32',
    cellCount * neighborSlotCount
  );
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-component-gate`,
    operation,
    shapes: [
      [1, COMPONENT_WORKGROUP_SIZE],
      [cellCount, COMPONENT_WORKGROUP_SIZE]
    ]
  });
  const membership = [
    input.format === 'uint32' ? `category != ${MISSING_UNSIGNED_CATEGORY}` : 'true',
    input.validity ? 'inputValidity[inputValidityOffset + index] != 0u' : 'true',
    parameters
      ? `((parameters[parametersOffset + ${COMPONENT_PARAMETER_FLAGS}u] & ${COMPONENT_HAS_CLASS_NO_DATA}u) == 0u || category != parameters[parametersOffset + ${COMPONENT_CLASS_NO_DATA}u])`
      : input.noDataValue === undefined
        ? 'true'
        : `category != ${input.noDataValue >>> 0}u`,
    foregroundClasses ? getForegroundClassExpression(foregroundClasses.length) : 'true'
  ].join(' && ');
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-topology`,
      operation,
      variant: 'equal-class-lattice',
      bindings: [
        readWords('classValues', input.storage.values),
        ...(input.validity ? [readWords('inputValidity', input.validity)] : []),
        ...(foregroundClasses?.length ? [readWords('foregroundClasses', foregroundClasses)] : []),
        ...(parameters ? [readWords('parameters', parameters)] : []),
        writeWords('vertexMask', vertexMask),
        writeWords('offsets', offsets),
        writeWords('neighbors', neighbors)
      ],
      invocationCount: cellCount,
      declarations: `const WIDTH: u32 = ${grid.width}u;
const HEIGHT: u32 = ${grid.height}u;
const NEIGHBOR_SLOTS: u32 = ${neighborSlotCount}u;

fn writeNeighbor(slot: u32, neighbor: u32, category: u32, inBounds: bool) {
  var endpoint = ${NO_LABEL};
  if (inBounds && classValues[classValuesOffset + neighbor] == category) {
    endpoint = neighbor;
  }
  neighbors[neighborsOffset + slot] = endpoint;
}`,
      body: `let category = classValues[classValuesOffset + index];
  vertexMask[vertexMaskOffset + index] = u32(${membership});
  let column = index % WIDTH;
  let row = index / WIDTH;
  let hasRight = column + 1u < WIDTH;
  let hasBelow = row + 1u < HEIGHT;
  let firstSlot = index * NEIGHBOR_SLOTS;
  offsets[offsetsOffset + index] = firstSlot;
  if (index == 0u) { offsets[offsetsOffset + ${cellCount}u] = ${neighbors.length}u; }
  writeNeighbor(firstSlot, index + 1u, category, hasRight);
  writeNeighbor(firstSlot + 1u, index + WIDTH, category, hasBelow);
  ${
    neighborSlotCount === 4
      ? `writeNeighbor(firstSlot + 2u, index + WIDTH - 1u, category, hasBelow && column > 0u);
  writeNeighbor(firstSlot + 3u, index + WIDTH + 1u, category, hasBelow && hasRight);`
      : ''
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-arm`,
      operation,
      variant: 'iteration-start',
      bindings: [
        gate.binding,
        writeWords('iterationCount', iterationCount),
        writeWords('forestReady', forestReady)
      ],
      invocationCount: 1,
      body: `iterationCount[iterationCountOffset] = 0u;
  forestReady[forestReadyOffset] = 1u;
  ${gate.armWGSL}`
    })
  ];

  const solverId = `${id}-weak-components`;
  const [initialize, ...roundNodes] = captureGraphCommandNodes(graph, () =>
    addGPUGraphAlgorithmsConnectedComponents(graph, {
      id: solverId,
      offsets,
      neighbors,
      output: parents,
      vertexMask,
      converged,
      iterations: maximumIterations
    })
  );
  // The luma.gl 10.0 graph API declares direct compute nodes. The graph's public condition
  // mechanism replaces their direct dispatch with indirect dispatch, without changing the solver.
  // Check the pass layout so an upstream schedule change cannot silently break the gate.
  const passesPerRound = 3;
  validateRequirement(
    id,
    initialize?.type === 'compute' &&
      initialize.id === `${solverId}-initialize` &&
      !initialize.condition &&
      roundNodes.length === maximumIterations * passesPerRound,
    'upstream weak-component solver must declare initialization and three passes per round'
  );
  // The installed solver does not price dispatches. A gated pass still encodes one indirect
  // command, and the armed layout is its maximum workgroup and invocation count.
  const vertexWorkload = {
    operation,
    commandCount: 1,
    maximumWorkgroupCount: solverWorkgroupCount,
    maximumInvocationCount: solverWorkgroupCount * COMPONENT_WORKGROUP_SIZE
  };
  const resetWorkload = {
    ...vertexWorkload,
    maximumWorkgroupCount: 1,
    maximumInvocationCount: COMPONENT_WORKGROUP_SIZE
  };
  nodes.push({...initialize, workload: {...vertexWorkload, variant: 'weak-components-initialize'}});
  for (let round = 0; round < maximumIterations; round++) {
    for (const [passIndex, passName] of ['reset', 'hook', 'jump'].entries()) {
      const node = roundNodes[round * passesPerRound + passIndex];
      validateRequirement(
        id,
        node?.type === 'compute' &&
          node.id === `${solverId}-iteration-${round}-${passName}` &&
          !node.condition,
        `upstream weak-component round ${round} must declare an unconditional ${passName} compute pass`
      );
      const {condition, extraResources} = gate.getGate(passIndex === 0 ? 0 : 1);
      nodes.push({
        ...node,
        condition,
        resources: [...(node.resources ?? []), ...extraResources],
        workload: {
          ...(passIndex === 0 ? resetWorkload : vertexWorkload),
          variant: `weak-components-${passName}`
        }
      });
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-advance-${round}`,
        operation,
        variant: 'iteration-advance',
        bindings: [
          readWords('converged', converged),
          writeWords('iterationCount', iterationCount),
          gate.binding
        ],
        invocationCount: 1,
        body: `if (dispatch[dispatchOffset] != 0u) {
    iterationCount[iterationCountOffset] += 1u;
    if (converged[convergedOffset] != 0u) { ${gate.disarmWGSL} }
  }`
      })
    );
  }

  // If the solver stopped at its budget, every parent still points to its own class/component and
  // is at or below its child. Squaring a snapshot of this forest each pass reaches a fixed root
  // within ceil(log2(cellCount)) passes. The rounded-up even count leaves roots in parents.
  const flattenPassCount = getComponentFlattenPassCount(cellCount);
  if (flattenPassCount > 0) {
    const alternate = createTransientView(graph, `${id}-alternate-parents`, 'uint32', cellCount);
    const {condition, extraResources} = gate.getGate(1);
    for (let pass = 0; pass < flattenPassCount; pass++) {
      const [source, destination] = pass % 2 === 0 ? [parents, alternate] : [alternate, parents];
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-flatten-${pass}`,
          operation,
          variant: 'flatten-partial-forest',
          bindings: [readWords('source', source), writeWords('destination', destination)],
          invocationCount: cellCount,
          workgroupSize: COMPONENT_WORKGROUP_SIZE,
          condition,
          extraResources,
          body: `var parent = source[sourceOffset + index];
  if (parent != ${NO_LABEL}) { parent = source[sourceOffset + parent]; }
  destination[destinationOffset + index] = parent;`
        })
      );
    }
  }
  return nodes;
}

function getForegroundClassExpression(classCount: number): string {
  if (classCount === 0) return 'false';
  return `(${Array.from(
    {length: classCount},
    (_, index) => `category == foregroundClasses[foregroundClassesOffset + ${index}u]`
  ).join(' || ')})`;
}

function readWords(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read'};
}

function writeWords(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read_write'};
}
