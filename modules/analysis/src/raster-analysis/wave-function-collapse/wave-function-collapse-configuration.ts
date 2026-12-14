// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {ROUND_DISPATCH_WORDS} from './wave-function-collapse-nodes';
import {
  getWaveFunctionCollapseParameterWordCount,
  MAXIMUM_WAVE_FUNCTION_COLLAPSE_CELL_COUNT,
  MAXIMUM_WAVE_FUNCTION_COLLAPSE_ITERATIONS,
  MAXIMUM_WAVE_FUNCTION_COLLAPSE_TILE_COUNT
} from './wave-function-collapse-parameters';

export type WaveFunctionCollapseGridProps = {
  id?: string;
  grid: GPURasterMetadata;
  tileCount: number;
  /** Optional allowed-tile masks in row-major grid order. Omission starts every domain full. */
  initialDomains?: GraphDataView<'uint32'>;
  /** Packed rules and seed from getGPUWaveFunctionCollapseParameterValues. */
  parameters: GraphDataView<'uint32'>;
  /** Maximum total sweeps, including fixed-point checks. Defaults to 128. */
  maximumIterations?: number;
};

export type WaveFunctionCollapseGrid = {
  id: string;
  width: number;
  height: number;
  tileCount: number;
  maximumIterations: number;
  initialDomains?: GraphDataView<'uint32'>;
  parameters: GraphDataView<'uint32'>;
};

export const PROPAGATION_STATUS_FIELDS = [
  'complete',
  'converged',
  'contradiction',
  'iterationCount',
  'iterationLimitReached'
] as const;

export function getWaveFunctionCollapseGrid(
  props: WaveFunctionCollapseGridProps,
  defaultId: string
): WaveFunctionCollapseGrid {
  const {
    id = defaultId,
    grid,
    tileCount,
    maximumIterations = 128,
    initialDomains,
    parameters
  } = captureConstructionFields(props, [
    'id',
    'grid',
    'tileCount',
    'maximumIterations',
    'initialDomains',
    'parameters'
  ]);
  validateRequirement(
    id,
    grid != null && typeof grid === 'object',
    'grid must supply raster metadata'
  );
  const capturedGrid = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation'
  ]);
  validateRequirement(
    id,
    Array.isArray(capturedGrid.affine),
    'grid affine must be six finite values'
  );
  const cellCount = validateRasterGrid(id, capturedGrid);
  validateCapacity(id, 'grid cell count', cellCount, 1, MAXIMUM_WAVE_FUNCTION_COLLAPSE_CELL_COUNT);
  validateCapacity(id, 'tileCount', tileCount, 1, MAXIMUM_WAVE_FUNCTION_COLLAPSE_TILE_COUNT);
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    MAXIMUM_WAVE_FUNCTION_COLLAPSE_ITERATIONS
  );
  return {
    id,
    width: capturedGrid.width,
    height: capturedGrid.height,
    tileCount,
    maximumIterations,
    initialDomains,
    parameters
  };
}

export function captureWaveFunctionCollapseStatus<
  Status extends object,
  const Fields extends readonly (keyof Status & string)[]
>(
  id: string,
  status: Status,
  fields: Fields & (number extends Fields['length'] ? never : unknown)
): Readonly<Pick<Status, Fields[number]>> {
  const requirement = `output.status must contain only ${fields.join(', ')}`;
  validateRequirement(id, status != null && typeof status === 'object', requirement);
  validateStatusFields(id, status, fields, () => requirement);
  return captureConstructionFields<Status, Fields>(status, fields);
}

export function validateWaveFunctionCollapseViews(
  grid: WaveFunctionCollapseGrid,
  contributor: string,
  resultName: 'tileIds' | 'domains',
  result: GraphDataView<'uint32'>,
  status: Readonly<Record<string, GraphDataView<'uint32'>>>
): readonly (GraphDataView | undefined)[] {
  const {id, width, height, initialDomains, parameters, tileCount} = grid;
  const resultPath = `output.${resultName}`;
  const inputs = {initialDomains, parameters};
  const outputs: Record<string, GraphDataView<'uint32'>> = {[resultPath]: result};
  for (const [name, view] of Object.entries(status)) outputs[`output.status.${name}`] = view;
  const ports: Record<string, GraphDataView<'uint32'> | undefined> = {...inputs, ...outputs};
  for (const [name, view] of Object.entries(ports)) {
    if (name === 'initialDomains' && view === undefined) continue;
    const length =
      name === 'parameters'
        ? getWaveFunctionCollapseParameterWordCount(tileCount)
        : name === 'initialDomains' || name === resultPath
          ? width * height
          : 1;
    validateSinglePackedView(view!, ['uint32'], {id, contributor}, name);
    validateViewLength(id, name, view!, length);
  }
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  const buffers = new Map<object, string>();
  for (const [name, view] of Object.entries(outputs)) {
    const buffer = getGraphViewBufferIdentity(view);
    const conflict = buffers.get(buffer);
    validateRequirement(
      id,
      conflict === undefined,
      `${name} must use a different buffer from ${conflict}`
    );
    buffers.set(buffer, name);
  }
  return Object.values(ports);
}

export function validateWaveFunctionCollapseBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  grid: WaveFunctionCollapseGrid,
  views: readonly (GraphDataView | undefined)[]
): void {
  const {id, width, height, maximumIterations} = grid;
  validateGraphViewsBelongToGraph(id, graph, views);
  validateRasterStorageBindings(graph, id, views, {
    'each domain plane, per-cell key plane, and largest minimum-reduction level':
      width * height * Uint32Array.BYTES_PER_ELEMENT,
    'each indirect dispatch table':
      Math.max(1, Math.ceil(maximumIterations / 2)) *
      ROUND_DISPATCH_WORDS *
      Uint32Array.BYTES_PER_ELEMENT
  });
}
