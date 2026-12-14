// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getWeakComponentForestNodes} from './weak-component-forest';
import {createWGSLKernelNode, type WGSLKernelBinding} from './wgsl-kernel-nodes';

export {COMPONENT_WORKGROUP_SIZE, getComponentFlattenPassCount} from './weak-component-forest';

/** Missing or background cell in a zero-based label raster. */
export const GPU_RASTER_COMPONENT_NO_LABEL = 0xffffffff;

export const COMPONENT_PARAMETER_FLAGS = 0;
export const COMPONENT_CLASS_NO_DATA = 1;
export const COMPONENT_HAS_CLASS_NO_DATA = 1;

/** The upstream weak-component solver accepts at most 1024 bounded rounds. */
export const MAXIMUM_COMPONENT_ITERATIONS = 1024;
export const DEFAULT_COMPONENT_ITERATIONS = 32;

const NO_LABEL = `${GPU_RASTER_COMPONENT_NO_LABEL}u`;
const MISSING_UNSIGNED_CATEGORY = '0xffffffffu';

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
  return [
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
    ...getWeakComponentForestNodes(graph, {
      id,
      operation,
      offsets,
      neighbors,
      vertexMask,
      parents,
      converged,
      iterationCount,
      forestReady,
      maximumIterations,
      solverWorkgroupCount
    })
  ];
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
