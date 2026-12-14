// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode, GPUGraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateRasterBuffersDistinct,
  validateRasterGrid,
  validateRasterInputBand
} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {captureCellGrid, validateCellView} from '../raster-grid/raster-cell-kernel';
import {MAXIMUM_LANDSCAPE_WINDOW_RADIUS} from './landscape-window-limits';

type LabelBand = GPURasterBufferBand<'uint32'>;
export type LandscapeWindowProps<Input extends string, Output> = {
  id?: string;
  /** Common grid of all aligned labels. Each cell contributes one observation. */
  grid: GPURasterMetadata;
  /** Square radius, 1–8 pixels. Also the halo required before cropping to an output tile. */
  radius: number;
  /** Packed uint32 bands, identity calibration, with optional validity masks and no-data. */
  input: Record<Input, LabelBand>;
  /** Four separate packed output planes of exactly one value per cell. */
  output: Output;
};

type WindowFormula = {
  id: string;
  operation: string;
  inputs: readonly [string] | readonly [string, string];
  /** Two float metrics and one integer diagnostic. */
  outputs: readonly [string, string, string];
  /** Invalid class codes use the missing category sentinel. Invalid counts use zero. */
  missingCategory?: boolean;
  /** Evaluate a clipped window, checking the center before scanning. */
  evaluate: string;
};

function bindLabels(
  id: string,
  name: string,
  source: LabelBand,
  grid: GPURasterMetadata,
  bindings: WGSLKernelBinding[]
): string {
  const path = `input.${name}`;
  validateRequirement(
    id,
    !!source && typeof source === 'object',
    `${path} requires a uint32 buffer band`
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
    band.format === 'uint32' && band.storage?.kind === 'buffer',
    `${path} must be a uint32 buffer band`
  );
  const values = band.storage.values;
  validateCellView(id, `${path}.storage.values`, values, 'uint32');
  if (band.validity !== undefined)
    validateCellView(id, `${path}.validity`, band.validity, 'uint32');
  validateRequirement(
    id,
    (band.scale ?? 1) === 1 && (band.offset ?? 0) === 0,
    `${path} requires identity scale and offset (1, 0)`
  );
  validateRasterInputBand(id, {...band, storage: {kind: 'buffer', values}}, grid, path);
  bindings.push({name, view: values, type: 'u32', access: 'read'});
  // The paired reader runs only after a valid reference sample, so a shared mask
  // needs only the reference binding and one load.
  const checkMask =
    band.validity &&
    !bindings.some(binding => binding.name === 'referenceMask' && binding.view === band.validity);
  if (checkMask && band.validity) {
    bindings.push({name: `${name}Mask`, view: band.validity, type: 'u32', access: 'read'});
  }
  return /* wgsl */ `
fn read_${name}(cell: u32) -> u32 {
  ${checkMask ? `if (${name}Mask[${name}MaskOffset + cell] == 0u) { return MISSING; }` : ''}
  let code = ${name}[${name}Offset + cell];
  ${band.noDataValue !== undefined ? `if (code == ${band.noDataValue}u) { return MISSING; }` : ''}
  return code;
}`;
}

// The first row has no upper neighbors. Missing cells clear their bit, so cardinal
// pairs and boxes cannot bridge a gap. Each row is read once during the scan.
export function scanBinaryRows(readLabel: string, rowBody: string): string {
  return /* wgsl */ `
  var previousObserved = 0u;
  var previousOccupied = 0u;
  for (var row = 0u; row < extent.y; row++) {
    let rowStart = origin + row * GRID_WIDTH;
    var observed = 0u;
    var occupied = 0u;
    for (var column = 0u; column < extent.x; column++) {
      let code = ${readLabel}(rowStart + column);
      if (code == MISSING) { continue; }
      if (code > 1u) { return missingResult(); }
      observed |= 1u << column;
      occupied |= code << column;
    }
    ${rowBody}
    previousObserved = observed;
    previousOccupied = occupied;
  }`;
}

/** Common dispatch for categorical moving windows. No global patch table or intermediate buffer. */
export abstract class LandscapeWindowKernel {
  readonly id: string;
  readonly requiredHalo: number;
  private readonly operation: string;
  private readonly bindings: WGSLKernelBinding[] = [];
  private readonly cellCount: number;
  private readonly declarations: string;

  protected constructor(
    props: LandscapeWindowProps<string, Record<string, GPUGraphDataView>>,
    formula: WindowFormula
  ) {
    const {
      grid: metadata,
      input,
      output,
      radius,
      id = formula.id
    } = captureConstructionFields(props, ['grid', 'input', 'output', 'radius', 'id']);
    const grid = captureCellGrid(id, metadata);
    this.id = id;
    this.operation = formula.operation;
    this.cellCount = validateRasterGrid(id, grid);
    validateCapacity(id, 'radius', radius, 1, MAXIMUM_LANDSCAPE_WINDOW_RADIUS);
    this.requiredHalo = radius;
    const readers = formula.inputs.map(name =>
      bindLabels(id, name, input?.[name], grid, this.bindings)
    );
    const sources = this.bindings.map(binding => binding.view);
    const destinations = [...formula.outputs, 'validity'].map((name, position) => {
      const view = output?.[name];
      const path = `output.${name}`;
      validateCellView(id, path, view, position < 2 ? 'float32' : 'uint32');
      validateViewLength(id, path, view, this.cellCount);
      this.bindings.push({
        name: `result${position}`,
        view,
        type: position < 2 ? 'f32' : 'u32',
        access: 'read_write'
      });
      return view;
    });
    validateRasterBuffersDistinct(id, destinations, sources);
    validateGraphViewsBelongToGraph(id, destinations[0].buffer.graph, [
      ...sources,
      ...destinations
    ]);

    this.declarations = /* wgsl */ `
${GET_NAN_WGSL}
const GRID_WIDTH = ${grid.width}u;
const GRID_HEIGHT = ${grid.height}u;
const RADIUS = ${radius}u;
const MISSING = 0xffffffffu;
struct WindowResult {
  first: f32,
  second: f32,
  detail: u32,
  valid: u32
}
fn missingResult() -> WindowResult {
  return WindowResult(getNaN(), getNaN(), ${formula.missingCategory ? 'MISSING' : '0u'}, 0u);
}
${readers.join('\n')}
fn evaluateWindow(center: u32) -> WindowResult {
  let location = vec2u(center % GRID_WIDTH, center / GRID_WIDTH);
  let before = min(vec2u(RADIUS), location);
  let after = min(vec2u(RADIUS), vec2u(GRID_WIDTH, GRID_HEIGHT) - location - vec2u(1u));
  let origin = center - before.x - before.y * GRID_WIDTH;
  let extent = before + after + vec2u(1u);
  ${formula.evaluate}
}`;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandGraphNode<Parameters>[] {
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'grid cell plane',
      this.cellCount * Uint32Array.BYTES_PER_ELEMENT,
      'tile the input grid'
    );
    validateRasterStorageBindings(
      graph,
      this.id,
      this.bindings.map(binding => binding.view)
    );
    return [
      createWGSLKernelNode(graph, {
        id: this.id,
        operation: this.operation,
        invocationCount: this.cellCount,
        bindings: this.bindings,
        declarations: this.declarations,
        body: /* wgsl */ `
let result = evaluateWindow(index);
result0[result0Offset + index] = result.first;
result1[result1Offset + index] = result.second;
result2[result2Offset + index] = result.detail;
result3[result3Offset + index] = result.valid;`
      })
    ];
  }
}
