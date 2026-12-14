// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPU_POLYGON_RASTERIZATION_NO_ZONE} from '../polygon-rasterization/polygon-rasterization-parameters';
import type {
  GPURasterStackAlignmentBandOutput,
  GPURasterStackAlignmentClip
} from './raster-stack-alignment-recipe';
import type {RasterStackOverviewPlan} from './stack-alignment-parameters';

export function createStackAlignmentPublishNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  width: number,
  cellCount: number,
  pixelBounds: GraphDataView<'uint32'> | undefined,
  source: {
    values: GraphDataView<'float32' | 'sint32' | 'uint32'>;
    validityOrStatus: GraphDataView<'uint32'>;
    remapped: boolean;
    overview?: RasterStackOverviewPlan;
  },
  output: GPURasterStackAlignmentBandOutput,
  invalid: GraphDataView<'uint32'>,
  clip?: GPURasterStackAlignmentClip
) {
  const height = cellCount / width;
  const {overview} = source;
  const columnOffset = overview?.columnOffset ?? 0;
  const rowOffset = overview?.rowOffset ?? 0;
  const sourceWidth = overview?.metadata.width ?? width;
  const sourceHeight = overview?.metadata.height ?? height;

  // Intersect before emitting WGSL. A completely disjoint source can have a large signed
  // offset, but the shader only receives nonnegative in-range coordinates and never loads it.
  const firstColumn = Math.min(width, Math.max(0, -columnOffset));
  const firstRow = Math.min(height, Math.max(0, -rowOffset));
  const lastColumn = Math.max(firstColumn, Math.min(width, sourceWidth - columnOffset));
  const lastRow = Math.max(firstRow, Math.min(height, sourceHeight - rowOffset));
  const sourceColumn = lastColumn > firstColumn ? firstColumn + columnOffset : 0;
  const sourceRow = lastRow > firstRow ? firstRow + rowOffset : 0;
  const categorical = output.values.format !== 'float32';
  const type =
    output.values.format === 'uint32' ? 'u32' : output.values.format === 'sint32' ? 'i32' : 'f32';
  const missing =
    type === 'u32'
      ? '0xffffffffu'
      : type === 'i32'
        ? 'bitcast<i32>(0xffffffffu)'
        : 'bitcast<f32>(0x7fc00000u | (index & 0u))';

  return createWGSLKernelNode(graph, {
    id,
    operation: 'RasterStackAlignmentPublish',
    invocationCount: cellCount,
    bindings: [
      {name: 'alignedValues', view: source.values, type, access: 'read'},
      {name: 'alignedRows', view: source.validityOrStatus, type: 'u32', access: 'read'},
      ...(pixelBounds
        ? [{name: 'windowBounds', view: pixelBounds, type: 'u32' as const, access: 'read' as const}]
        : []),
      ...(clip
        ? [{name: 'zones', view: clip.zones, type: 'u32' as const, access: 'read' as const}]
        : []),
      ...(clip?.status
        ? [
            {
              name: 'clipOverflow',
              view: clip.status.overflow,
              type: 'u32' as const,
              access: 'read' as const
            }
          ]
        : []),
      {name: 'outputValues', view: output.values, type, access: 'read_write'},
      {name: 'outputValidity', view: output.validity, type: 'u32', access: 'read_write'},
      {name: 'invalid', view: invalid, type: 'u32', access: 'read_write'}
    ],
    // Specialize the window coordinates independently of the shader's optional bindings.
    declarations: /* wgsl */ `
override DESTINATION_WIDTH: u32;
${pixelBounds ? 'override DESTINATION_HEIGHT: u32;' : ''}
override SOURCE_WIDTH: u32;
override FIRST_COLUMN: u32;
override FIRST_ROW: u32;
override LAST_COLUMN: u32;
override LAST_ROW: u32;
override SOURCE_COLUMN: u32;
override SOURCE_ROW: u32;
${categorical ? '' : IS_FINITE_VALUE_WGSL}`,
    constants: {
      DESTINATION_WIDTH: width,
      ...(pixelBounds ? {DESTINATION_HEIGHT: height} : {}),
      SOURCE_WIDTH: sourceWidth,
      FIRST_COLUMN: firstColumn,
      FIRST_ROW: firstRow,
      LAST_COLUMN: lastColumn,
      LAST_ROW: lastRow,
      SOURCE_COLUMN: sourceColumn,
      SOURCE_ROW: sourceRow
    },
    body: /* wgsl */ `
let column = index % DESTINATION_WIDTH;
let row = index / DESTINATION_WIDTH;
${
  pixelBounds
    ? `let windowLeft = windowBounds[windowBoundsOffset];
let windowTop = windowBounds[windowBoundsOffset + 1u];
let windowRight = windowBounds[windowBoundsOffset + 2u];
let windowBottom = windowBounds[windowBoundsOffset + 3u];
let inWindow = windowRight <= DESTINATION_WIDTH && windowBottom <= DESTINATION_HEIGHT &&
  column >= windowLeft && column < windowRight && row >= windowTop && row < windowBottom;`
    : ''
}
var valid = false;
var value = ${missing};
if (column >= FIRST_COLUMN && column < LAST_COLUMN &&
    row >= FIRST_ROW && row < LAST_ROW
    ${pixelBounds ? '&& inWindow' : ''}
    ${clip ? `&& zones[zonesOffset + index] != ${GPU_POLYGON_RASTERIZATION_NO_ZONE}u` : ''}
    ${clip?.status ? '&& clipOverflow[clipOverflowOffset] == 0u' : ''}) {
  let alignedIndex = (row - FIRST_ROW + SOURCE_ROW) * SOURCE_WIDTH +
    (column - FIRST_COLUMN + SOURCE_COLUMN);
  let alignedValue = alignedValues[alignedValuesOffset + alignedIndex];
  valid = alignedRows[alignedRowsOffset + alignedIndex] ${source.remapped ? '==' : '!='} 0u
    ${categorical ? '' : '&& isFiniteValue(alignedValue)'};
  if (valid) { value = alignedValue; }
}
outputValues[outputValuesOffset + index] = value;
outputValidity[outputValidityOffset + index] = u32(valid);
invalid[invalidOffset + index] = u32(!valid);`
  });
}
