// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from './wgsl-kernel-nodes';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView
} from './gpu-contributor-utils';

type SortedEdges = {
  id?: string;
  rows: number;
  rowIndices: GPUGraphDataView<'uint32'>;
  columnIndices: GPUGraphDataView<'uint32'>;
  values: GPUGraphDataView<'float32'>;
  rowOffsets: GPUGraphDataView<'uint32'>;
  outputColumnIndices: GPUGraphDataView<'uint32'>;
  outputValues: GPUGraphDataView<'float32'>;
};

/** Build adjacency offsets for an already sorted edge list and preserve its edge order. */
export function createSortedEdgeOffsets(edges: SortedEdges) {
  const {id = 'sorted-edges', rows, rowIndices} = edges;
  validateCapacity(id, 'rows', rows, 0, 0xfffffffe);
  for (const [name, view] of Object.entries({
    rowIndices,
    columnIndices: edges.columnIndices,
    rowOffsets: edges.rowOffsets,
    outputColumnIndices: edges.outputColumnIndices
  }))
    validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
  validateSinglePackedView(edges.values, ['float32'], `${id} values`);
  validateSinglePackedView(edges.outputValues, ['float32'], `${id} outputValues`);
  validateRequirement(
    id,
    edges.rowOffsets.length >= rows + 1,
    'rowOffsets must include a terminal offset'
  );
  validateRequirement(
    id,
    edges.columnIndices.length === rowIndices.length &&
      edges.values.length === rowIndices.length &&
      edges.outputColumnIndices.length >= rowIndices.length &&
      edges.outputValues.length >= rowIndices.length,
    'columns and values must cover all sorted edges'
  );
  const captured = {...edges};
  return {
    getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>) {
      const {
        id = 'sorted-edges',
        rows,
        rowIndices,
        columnIndices,
        values,
        rowOffsets,
        outputColumnIndices,
        outputValues
      } = captured;
      return [
        createWGSLKernelNode(graph, {
          id,
          operation: 'createSortedEdgeOffsets',
          variant: 'adjacency',
          invocationCount: Math.max(rows + 1, rowIndices.length),
          bindings: [
            {name: 'sources', view: rowIndices, type: 'u32', access: 'read'},
            {name: 'targets', view: columnIndices, type: 'u32', access: 'read'},
            {name: 'weights', view: values, type: 'f32', access: 'read'},
            {name: 'starts', view: rowOffsets, type: 'u32', access: 'read_write'},
            {name: 'neighbors', view: outputColumnIndices, type: 'u32', access: 'read_write'},
            {name: 'costs', view: outputValues, type: 'f32', access: 'read_write'}
          ],
          body: `if (index < ${rowIndices.length}u) {
    neighbors[neighborsOffset + index] = targets[targetsOffset + index];
    costs[costsOffset + index] = weights[weightsOffset + index];
   }
   if (index <= ${rows}u) {
    var first = 0u;
    var end = ${rowIndices.length}u;
    while (first < end) {
     let middle = first + (end-first)/2u;
     if (sources[sourcesOffset + middle] < index) { first = middle+1u; }
     else { end = middle; }
    }
    starts[startsOffset + index] = first;
   }`
        })
      ];
    }
  };
}
