// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {MapFeature} from '../../../map/features';
import type {ToolInput, ToolRun} from '../types';
import {createWorkflowBudget} from '../workflow-model';
import type {ColumnGraph} from './column-graph';
import {isAtMostFloat32} from './pack';

export const MAXIMUM_H3_CELLS = 65_536;
export const MAXIMUM_H3_ROWS = 250_000;
export const H3_DIRECTIONS = 6;
export const H3_EDGE_VERTICES = 3;

export class H3WebGPUUnsupported extends Error {}

export type H3OutputRun = ToolRun & {outputLimits?: Parameters<typeof createWorkflowBudget>[0]};

export function createH3OutputCheck({outputLimits}: H3OutputRun) {
  const budget = createWorkflowBudget(outputLimits);
  return (rows: number, fields: number, getExactFields?: () => number) => {
    const cells = (fieldCount: number) => rows * (1 + 2 * fieldCount);
    budget.check(rows, cells(fields), getExactFields && (() => cells(getExactFields())));
  };
}

export function checkH3Capacity(
  operation: string,
  count: number,
  maximum: number,
  quantity: string,
  estimatedBytes: number
) {
  if (count > maximum)
    throw new H3WebGPUUnsupported(
      `${operation} exceeds the ${maximum.toLocaleString()} ${quantity} limit. Filter the input or choose the CPU engine.`
    );
  if (estimatedBytes > 128 * 1024 ** 2)
    throw new H3WebGPUUnsupported(
      `${operation} exceeds the 128 MiB WebGPU working budget. Filter the input or choose the CPU engine.`
    );
}

export function checkH3Binding(
  device: Device | undefined,
  operation: string,
  largestBinding: number
) {
  if (!device) return;
  const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
  if (largestBinding > limit)
    throw new H3WebGPUUnsupported(
      `${operation} exceeds the ${limit.toLocaleString()}-byte WebGPU storage binding limit. Filter the input or choose the CPU engine.`
    );
}

/** Reuse preparation when the dispatcher selects WebGPU for the same immutable row snapshot. */
export function cacheH3Preparation<Fields extends string[], Result>(
  prepare: (input: ToolInput, ...fields: Fields) => Result
) {
  const cache = new WeakMap<
    ToolInput['rows'],
    {layer: ToolInput['layer']; settings: string; packed: Result}
  >();
  return (input: ToolInput, ...fields: Fields) => {
    const settings = JSON.stringify(fields);
    const previous = cache.get(input.rows);
    if (previous?.layer === input.layer && previous.settings === settings) return previous.packed;
    const packed = prepare(input, ...fields);
    cache.set(input.rows, {layer: input.layer, settings, packed});
    return packed;
  };
}

export function createCellStorage({graph, storage}: ColumnGraph) {
  return function cellStorage<Format extends 'uint32' | 'float32' | 'uint32x2' | 'float32x2'>(
    name: string,
    format: Format,
    source: number | Uint32Array | Float32Array
  ) {
    const buffer = storage(name, source);
    const {id, byteLength, usage} = buffer;
    const view = graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
      format,
      length: byteLength / (format === 'uint32x2' || format === 'float32x2' ? 8 : 4)
    });
    return {buffer, view};
  };
}

export function readCellKey(words: Uint32Array, row: number) {
  const low = words[row * 2].toString(16).padStart(8, '0');
  return words[row * 2 + 1].toString(16) + low;
}

export function writeCellKey(words: Uint32Array, row: number, cell: string) {
  words[row * 2] = Number.parseInt(cell.slice(-8), 16);
  words[row * 2 + 1] = Number.parseInt(cell.slice(0, -8), 16);
}

export function readCellBoundary(
  positions: Float32Array,
  row: number,
  count: number,
  stride: number,
  close: boolean
) {
  if (count < (close ? 3 : 2) || count > stride)
    throw new Error('WebGPU returned an incomplete H3 boundary. Choose the CPU engine.');
  const coordinates: number[][] = [];
  for (let vertex = 0; vertex < count; vertex++) {
    const offset = 2 * (row * stride + vertex);
    const longitude = positions[offset];
    const latitude = positions[offset + 1];
    if (
      !Number.isFinite(longitude) ||
      !Number.isFinite(latitude) ||
      Math.abs(longitude) > 180 ||
      Math.abs(latitude) > 90
    )
      throw new Error('WebGPU returned an invalid H3 boundary coordinate. Choose the CPU engine.');
    coordinates.push([longitude, latitude]);
  }
  if (close) coordinates.push([...coordinates[0]]);
  if (
    coordinates.some(
      ([longitude], index) =>
        index > 0 && !isAtMostFloat32(Math.abs(coordinates[index - 1][0] - longitude), 180)
    )
  )
    throw new Error('Filter out H3 cells crossing the date line before mapping their boundaries.');
  const [originLongitude, originLatitude] = coordinates[0];
  const [lastLongitude, lastLatitude] = coordinates[count - 1];
  let collapsed = lastLongitude === originLongitude && lastLatitude === originLatitude;
  if (close) {
    let twiceArea = 0;
    for (let vertex = 1; vertex < count; vertex++) {
      const [longitude, latitude] = coordinates[vertex];
      const [previousLongitude, previousLatitude] = coordinates[vertex - 1];
      twiceArea +=
        (previousLongitude - originLongitude) * (latitude - originLatitude) -
        (longitude - originLongitude) * (previousLatitude - originLatitude);
    }
    collapsed = twiceArea === 0;
  }
  if (collapsed)
    throw new Error(
      'An H3 boundary collapsed at float32 precision. Reduce the resolution or choose the CPU engine.'
    );
  return coordinates;
}

export function createCellFeature(
  cell: string,
  resolution: number,
  boundary: number[][],
  properties: MapFeature['properties']
): MapFeature {
  return {
    type: 'Feature',
    properties: {cell, resolution, ...properties},
    geometry: {type: 'Polygon', coordinates: [boundary]}
  };
}
