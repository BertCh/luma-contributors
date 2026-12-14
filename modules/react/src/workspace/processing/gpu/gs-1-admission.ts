// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getColumn, getPermutations} from '../statistics-input';
import type {ToolInput, ToolRun, ToolValues} from '../types';

type AreaTool = 'Contiguity lag' | 'Correlogram';
type AreaInput = ToolInput & Pick<ToolRun, 'values'>;

export const MAXIMUM_CONTIGUITY_ROWS = 50_000;
const MAXIMUM_VERTICES = 500_000;
const MAXIMUM_EDGES = 1_000_000;
const MAXIMUM_PAIRS = 4_000_000;
const MAXIMUM_PERMUTATION_EDGE_VISITS = 40_000_000;

function getContiguityOrder(input: {values: ToolValues}, fallback: number) {
  const order = Number(input.values['order'] ?? fallback);
  if (!Number.isInteger(order) || order < 1 || order > 6)
    throw new Error('Choose an order from 1 to 6.');
  return order;
}

export function estimateContiguity(
  input: Pick<ToolInput, 'layer' | 'rows'>,
  operation: string,
  minimumRows: number,
  order: number,
  inferenceOrders = 0,
  permutations = 0
) {
  const {rows, layer} = input;
  const rowCount = rows.length;
  if (rowCount < minimumRows) throw new Error('Select at least ' + minimumRows + ' features.');
  if (rowCount > MAXIMUM_CONTIGUITY_ROWS)
    throw new Error(
      operation + ' exceeds the 50,000 rows limit. Filter the input or choose the CPU engine.'
    );

  let vertexCount = 0;
  for (const row of rows) {
    const geometry = layer.features[row]?.geometry;
    if (geometry?.type !== 'Polygon' && geometry?.type !== 'MultiPolygon')
      throw new Error(operation + ' requires polygon features.');
    for (const polygon of geometry.type === 'Polygon'
      ? [geometry.coordinates]
      : geometry.coordinates) {
      for (const ring of polygon) vertexCount += ring.length;
    }
  }
  if (!vertexCount) throw new Error(operation + ' requires polygon vertices.');
  if (vertexCount > MAXIMUM_VERTICES)
    throw new Error(
      operation + ' exceeds the 500,000 vertices limit. Filter the input or choose the CPU engine.'
    );

  const workCapacity = Math.min(MAXIMUM_EDGES, rowCount * (rowCount - 1));
  const edgeCapacity = Math.min(workCapacity, rowCount * 32);
  const ringCapacity = Math.min(workCapacity, rowCount * 64 * order);
  const pairCapacity = Math.min(MAXIMUM_PAIRS, Math.max(4 * vertexCount, 4 * edgeCapacity));
  const permutationBlocks = (permutations + 1) * Math.ceil(rowCount / 2048);
  if (inferenceOrders * permutations * ringCapacity > MAXIMUM_PERMUTATION_EDGE_VISITS) {
    throw new Error(
      operation +
        ' exceeds the 40,000,000 permutation-edge work limit. Reduce the order or permutations, filter the input or choose the CPU engine.'
    );
  }
  // Allow for sorting, scanning and ring expansion scratch, plus contributor outputs.
  const ringStages = inferenceOrders || Number(order > 1);
  const largestBinding = Math.max(
    vertexCount * 16,
    pairCapacity * 8,
    workCapacity * 4,
    rowCount * 24,
    permutationBlocks * 4
  );
  const estimatedBytes =
    vertexCount * 256 +
    pairCapacity * 128 +
    (edgeCapacity + workCapacity) * 32 +
    ringStages * (workCapacity * 40 + ringCapacity * 48 + rowCount * 512 + permutationBlocks * 12) +
    inferenceOrders * (ringCapacity * 48 + rowCount * 8);
  if (estimatedBytes > 128 * 1024 * 1024)
    throw new Error(
      operation +
        ' exceeds the 128 MiB WebGPU working budget. Filter the input or choose the CPU engine.'
    );
  return {edgeCapacity, pairCapacity, ringCapacity, workCapacity, largestBinding};
}

function checkMeasurementPrecision(input: AreaInput) {
  const observations = getColumn(input, input.values['field']);
  const originalValues = new Map<number, number>();
  for (const row of input.rows) {
    const value = observations[row];
    if (!Number.isFinite(value)) continue;
    const rounded = Math.fround(value);
    if (!Number.isFinite(rounded))
      throw new Error('Some measurements exceed the WebGPU float32 range. Choose the CPU engine.');
    const original = originalValues.get(rounded);
    if (original !== undefined && original !== value)
      throw new Error(
        'Distinct measurements coincide at WebGPU float32 precision. Choose the CPU engine.'
      );
    originalValues.set(rounded, value);
  }
}

export function prepareAreaTool(input: AreaInput, tool: AreaTool) {
  const correlogram = tool === 'Correlogram';
  const order = getContiguityOrder(input, correlogram ? 3 : 1);
  const permutationCount = correlogram ? getPermutations(input.values) : 0;
  const plan = estimateContiguity(
    input,
    tool,
    correlogram ? 3 : 2,
    order,
    correlogram ? order : 0,
    permutationCount
  );
  checkMeasurementPrecision(input);
  return {order, permutationCount, plan};
}

export function supportsAreaTool(input: AreaInput & Pick<ToolRun, 'engine'>, tool: AreaTool) {
  // Explicit runs report the specific refusal in run() rather than the dispatcher's generic error.
  if (input.engine === 'WebGPU') return true;
  try {
    prepareAreaTool(input, tool);
    return true;
  } catch {
    return false;
  }
}
