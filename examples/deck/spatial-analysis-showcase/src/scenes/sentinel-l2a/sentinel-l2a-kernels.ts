// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

type WordView = GraphDataView<'uint32'>;
type FloatView = GraphDataView<'float32'>;

/** Intersect the native reflectance validity with clear SCL footprints, before interpolation. */
export function addSentinelNativeValidity<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: {validity: WordView; width: number; resolution: number},
  classification: {values: WordView; validity: WordView; width: number},
  validity: WordView
): void {
  // All native windows share the same upper-left corner and a whole-cell 60 m extent.
  // 10 m centers share a parent SCL cell; a 60 m footprint covers nine SCL cells exactly.
  const footprint = source.resolution === 60 ? 3 : 1;
  const cellsPerClassification = source.resolution === 10 ? 2 : 1;
  graph.add(
    createWGSLKernelNode(graph, {
      id,
      operation: 'SentinelL2ASclValidity',
      invocationCount: validity.length,
      bindings: [
        {name: 'reflectanceValidity', type: 'u32', access: 'read', view: source.validity},
        {name: 'classValues', type: 'u32', access: 'read', view: classification.values},
        {name: 'classValidity', type: 'u32', access: 'read', view: classification.validity},
        {name: 'outputValidity', type: 'u32', access: 'read_write', view: validity}
      ],
      body: /* wgsl */ `
let column = (index % ${source.width}u) / ${cellsPerClassification}u * ${footprint}u;
let row = (index / ${source.width}u) / ${cellsPerClassification}u * ${footprint}u;
var keep = reflectanceValidity[reflectanceValidityOffset + index] != 0u;
for (var rowOffset = 0u; rowOffset < ${footprint}u; rowOffset++) {
  for (var columnOffset = 0u; columnOffset < ${footprint}u; columnOffset++) {
    let classIndex = (row + rowOffset) * ${classification.width}u + column + columnOffset;
    let label = classValues[classValuesOffset + classIndex];
    keep = keep && classValidity[classValidityOffset + classIndex] != 0u &&
      label >= 4u && label <= 6u;
  }
}
outputValidity[outputValidityOffset + index] = u32(keep);`
    })
  );
}

/** Convert two already validity-aware index planes to the medoid's cell-major slice layout. */
export function addSentinelIndexSlice<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  vegetation: FloatView,
  burnRatio: FloatView,
  values: FloatView,
  sliceIndex: number,
  sliceCount: number
): void {
  graph.add(
    createWGSLKernelNode(graph, {
      id,
      operation: 'SentinelL2APackIndices',
      invocationCount: vegetation.length,
      bindings: [
        {name: 'vegetation', type: 'f32', access: 'read', view: vegetation},
        {name: 'burnRatio', type: 'f32', access: 'read', view: burnRatio},
        {name: 'observations', type: 'f32', access: 'read_write', view: values}
      ],
      body: /* wgsl */ `
let destination = observationsOffset + (index * ${sliceCount}u + ${sliceIndex}u) * 2u;
observations[destination] = vegetation[vegetationOffset + index];
observations[destination + 1u] = burnRatio[burnRatioOffset + index];`
    })
  );
}

export function addSentinelCompositePlanes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  composite: FloatView,
  medoidStatus: WordView,
  output: {vegetation: FloatView; burnRatio: FloatView; validity: WordView}
): void {
  graph.add(
    createWGSLKernelNode(graph, {
      id,
      operation: 'SentinelL2ACompositePlanes',
      invocationCount: output.validity.length,
      bindings: [
        {name: 'composite', type: 'f32', access: 'read', view: composite},
        {name: 'medoidStatus', type: 'u32', access: 'read', view: medoidStatus},
        {name: 'vegetation', type: 'f32', access: 'read_write', view: output.vegetation},
        {name: 'burnRatio', type: 'f32', access: 'read_write', view: output.burnRatio},
        {name: 'outputValidity', type: 'u32', access: 'read_write', view: output.validity}
      ],
      body: /* wgsl */ `
vegetation[vegetationOffset + index] = composite[compositeOffset + index * 2u];
burnRatio[burnRatioOffset + index] = composite[compositeOffset + index * 2u + 1u];
outputValidity[outputValidityOffset + index] = u32(medoidStatus[medoidStatusOffset + index] == 0u);`
    })
  );
}
