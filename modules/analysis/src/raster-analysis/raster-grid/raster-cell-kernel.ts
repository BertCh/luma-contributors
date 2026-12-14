// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCommandGraph, GPUCommandGraphNode, GPUGraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  snapshotRasterGrid,
  validateRasterBuffersDistinct,
  validateRasterGrid,
  validateRasterInputBand
} from '../raster-band-utils';

// Default WebGPU per-stage storage budget, including the result validity plane.
const PORTABLE_STORAGE_BINDINGS = 8;

type Band = GPURasterBufferBand<'float32'>;
type Validity = GPUGraphDataView<'uint32'>;

export type RasterCellOutput<Name extends string> = Record<Name, GPUGraphDataView<'float32'>> & {
  /** One per cell, zero if any input or result is invalid. All result bands then contain NaN. */
  validity: Validity;
};

export type RasterCellProps<Name extends string, Output> = {
  id?: string;
  /** Common grid for all bands. Cells are independent. */
  grid: GPURasterMetadata;
  /** Co-registered scalar bands with optional raw no-data, scale, offset and validity. */
  input: Record<Name, Band>;
  /** Caller-owned packed results, one value per grid cell. */
  output: Output;
};

type Formula = {
  id: string;
  operation: string;
  inputs: readonly string[];
  outputs: readonly string[];
  helpers?: string;
  body: string;
};

type CellPass = {
  id: string;
  bindings: WGSLKernelBinding[];
  declarations?: string;
  body: string;
};

function sample(name: string): string {
  return `${name}[${name}Offset + index]`;
}

export function captureCellGrid(id: string, grid: GPURasterMetadata) {
  validateRequirement(id, !!grid && typeof grid === 'object', 'grid is required');
  const metadata = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(id, Array.isArray(metadata.affine), 'grid.affine must be six finite values');
  return snapshotRasterGrid(metadata);
}

export function validateCellView(
  id: string,
  path: string,
  view: GPUGraphDataView,
  format: 'float32' | 'uint32'
) {
  validateSinglePackedView(view, [format], {id, contributor: id}, path);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${path} must use Buffer.STORAGE`
  );
}

function captureBand(id: string, name: string, source: Band, grid: GPURasterMetadata) {
  const path = `input.${name}`;
  validateRequirement(
    id,
    !!source && typeof source === 'object',
    `${path} requires a float32 buffer band`
  );
  const band = captureConstructionFields(source, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    band.format === 'float32' && band.storage?.kind === 'buffer',
    `${path} must be a float32 buffer band`
  );
  const values = band.storage.values;
  validateCellView(id, `${path}.storage.values`, values, 'float32');
  if (band.validity !== undefined)
    validateCellView(id, `${path}.validity`, band.validity, 'uint32');
  validateRasterInputBand(id, {...band, storage: {kind: 'buffer', values}}, grid, path);
  return {...band, values};
}

// Read the source-domain sentinel before calibration, even when scale is zero.
function loadBand(band: ReturnType<typeof captureBand>, position: number, invalid: string): string {
  const {noDataValue, scale = 1, offset = 0} = band;
  const missing =
    noDataValue === undefined || Number.isNaN(noDataValue)
      ? ''
      : ` || raw${position} == ${getWGSLFloatLiteral(noDataValue)}`;
  const calibration =
    scale === 1 && offset === 0
      ? `let value${position} = raw${position};`
      : /* wgsl */ `
    let value${position} = raw${position} * ${getWGSLFloatLiteral(scale)} + ${getWGSLFloatLiteral(offset)};
    if (!isFiniteValue(value${position})) { return ${invalid}; }`;
  return /* wgsl */ `
    let raw${position} = ${sample('source' + position)};
    if (!isFiniteValue(raw${position})${missing}) { return ${invalid}; }
    ${calibration}`;
}

/**
 * Shared cell dispatch. The widest water and weather equations use seven scalar fields plus
 * validity. Fold masks into that destination first only when they cannot fit alongside the data.
 * Passes retain only captured GPU views and shader text, never caller-owned metadata maps.
 */
export abstract class RasterCellKernel {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly operation: string;
  private readonly cellCount: number;
  private readonly passes: CellPass[] = [];

  protected constructor(
    props: RasterCellProps<string, Record<string, GPUGraphDataView> & {validity: Validity}>,
    formula: Formula
  ) {
    const captured = captureConstructionFields(props, ['id', 'grid', 'input', 'output']);
    const id = captured.id ?? formula.id;
    this.id = id;
    this.operation = formula.operation;
    const grid = captureCellGrid(id, captured.grid);
    this.cellCount = validateRasterGrid(id, grid);
    const bands = formula.inputs.map(name => captureBand(id, name, captured.input?.[name], grid));
    const masks = [...new Set(bands.flatMap(band => (band.validity ? [band.validity] : [])))];
    const results = formula.outputs.map(name => captured.output?.[name]);
    const validity = captured.output?.validity;
    const outputs = [...results, validity];
    for (const [position, view] of outputs.entries()) {
      const path = `output.${formula.outputs[position] ?? 'validity'}`;
      validateViewLength(id, path, view, this.cellCount);
      validateCellView(id, path, view, position === results.length ? 'uint32' : 'float32');
    }
    const inputs = [...bands.map(band => band.values), ...masks];
    validateRasterBuffersDistinct(id, outputs, inputs);
    validateGraphViewsBelongToGraph(id, validity.buffer.graph, [...inputs, ...outputs]);

    const flag: WGSLKernelBinding = {
      name: 'cellValidity',
      view: validity,
      type: 'u32',
      access: 'read_write'
    };
    const valid = sample(flag.name);
    validateRequirement(
      id,
      results.length >= 1 && results.length <= 4,
      'the cell calculation must return one scalar or a vector with two to four components'
    );
    validateRequirement(
      id,
      bands.length + outputs.length <= PORTABLE_STORAGE_BINDINGS,
      `input and output planes must fit ${PORTABLE_STORAGE_BINDINGS} storage bindings`
    );
    const separateMasks = inputs.length + outputs.length > PORTABLE_STORAGE_BINDINGS;
    const bindings = masks.map(
      (view, position): WGSLKernelBinding => ({
        name: `mask${position}`,
        view,
        type: 'u32',
        access: 'read'
      })
    );
    const included = bindings.map(binding => `${sample(binding.name)} != 0u`).join(' && ');
    if (separateMasks) {
      this.passes.push({
        id: `${id}-masks`,
        bindings: [...bindings, flag],
        body: `${valid} = select(0u, 1u, ${included});`
      });
    }

    const parameters = formula.inputs.map(name => `${name}: f32`).join(', ');
    const argumentsList = bands.map((_, position) => `value${position}`).join(', ');
    const resultType = results.length === 1 ? 'f32' : `vec${results.length}f`;
    const invalid = `${resultType}(getNaN())`;
    const maskTest = separateMasks ? `${valid} != 0u` : included;
    const destinations = results.map((_, position) => sample(`result${position}`));
    const components = results.map((_, position) =>
      results.length === 1 ? 'computed' : `computed[${position}]`
    );
    this.passes.push({
      id: `${id}-evaluate`,
      bindings: [
        ...bands.map(
          (band, position): WGSLKernelBinding => ({
            name: `source${position}`,
            view: band.values,
            type: 'f32',
            access: 'read'
          })
        ),
        ...(separateMasks ? [] : bindings),
        ...results.map(
          (view, position): WGSLKernelBinding => ({
            name: `result${position}`,
            view,
            type: 'f32',
            access: 'read_write'
          })
        ),
        flag
      ],
      declarations: /* wgsl */ `
        ${GET_NAN_WGSL}
        ${IS_FINITE_VALUE_WGSL}
        ${formula.helpers ?? ''}
        fn evaluateCell(${parameters}) -> ${resultType} {
          ${formula.body}
        }
        fn readCell(index: u32) -> ${resultType} {
          ${maskTest ? `if (!(${maskTest})) { return ${invalid}; }` : ''}
          ${bands.map((band, position) => loadBand(band, position, invalid)).join('\n')}
          return evaluateCell(${argumentsList});
        }`,
      body: /* wgsl */ `
        let computed = readCell(index);
        let success = ${components.map(component => `isFiniteValue(${component})`).join(' && ')};
        ${destinations.map((destination, position) => `${destination} = select(getNaN(), ${components[position]}, success);`).join('\n')}
        ${valid} = select(0u, 1u, success);`
    });
    this.estimatedCommandNodeCount = this.passes.length;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandGraphNode<Parameters>[] {
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'grid cell plane',
      this.cellCount * Float32Array.BYTES_PER_ELEMENT,
      'tile the input grid'
    );
    for (const pass of this.passes) {
      validateGraphChunkBindingRanges(
        graph,
        this.id,
        Object.fromEntries(pass.bindings.map(({name, view}) => [name, view]))
      );
    }
    return this.passes.map(pass =>
      createWGSLKernelNode(graph, {
        ...pass,
        operation: this.operation,
        invocationCount: this.cellCount
      })
    );
  }
}
