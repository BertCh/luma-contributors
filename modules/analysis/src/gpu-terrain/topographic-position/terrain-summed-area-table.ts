// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan, GPUScanUint64, GPUTranspose} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_WGSL_HELPERS} from '../../raster-analysis/raster-band-utils';
import {
  getStorageBindingElementLimit,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';

/**
 * Largest grid cell count (`width * height`) of the summed-area table behind
 * {@link GPUTerrainTopographicPosition} and {@link GPUTerrainWeissLandforms} on `device`: the
 * low-word table holds three `uint32` planes (sum, square, count), 12 bytes per cell, in one
 * storage binding, so 11184810 (about 3344 x 3344) on a default device (128 MiB bindings). The
 * scans and the transpose run over the whole grid, so the table is not chunked. The relief mean
 * filters use the same value to choose the exact table over the separable fallback.
 */
export function getGPUTerrainSummedAreaMaximumCellCount(device: Device): number {
  return getStorageBindingElementLimit(device, 12);
}

/**
 * Largest quantized magnitude accepted by the quantize kernel. Elevations whose quantized value
 * would leave the signed 32-bit range are treated as invalid.
 *
 * @internal
 */
const TERRAIN_SUMMED_AREA_MAXIMUM_QUANTIZED = 2147483520;

/**
 * WGSL helpers for modular 64-bit integer arithmetic on `vec2<u32>` (low, high) words, plus the
 * shared elevation quantizer. Every operation wraps modulo 2^64, which is what makes box sums
 * from a modular summed-area table exact. Requires an `INVERSE_QUANTUM` constant.
 *
 * @internal
 */
export const TERRAIN_SUMMED_AREA_WGSL_HELPERS = /* wgsl */ `
${RASTER_WGSL_HELPERS}
const MAXIMUM_QUANTIZED: f32 = ${getWGSLFloatLiteral(TERRAIN_SUMMED_AREA_MAXIMUM_QUANTIZED)};
fn add64(left: vec2<u32>, right: vec2<u32>) -> vec2<u32> {
  let low = left.x + right.x;
  return vec2<u32>(low, left.y + right.y + select(0u, 1u, low < left.x));
}
fn subtract64(left: vec2<u32>, right: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(left.x - right.x, left.y - right.y - select(0u, 1u, left.x < right.x));
}
fn multiplyWide32(left: u32, right: u32) -> vec2<u32> {
  let left0 = left & 0xffffu;
  let left1 = left >> 16u;
  let right0 = right & 0xffffu;
  let right1 = right >> 16u;
  let product00 = left0 * right0;
  let product01 = left0 * right1;
  let product10 = left1 * right0;
  let product11 = left1 * right1;
  let middle = (product00 >> 16u) + (product01 & 0xffffu) + (product10 & 0xffffu);
  return vec2<u32>(
    (product00 & 0xffffu) | (middle << 16u),
    product11 + (product01 >> 16u) + (product10 >> 16u) + (middle >> 16u)
  );
}
fn multiply64By32(left: vec2<u32>, right: u32) -> vec2<u32> {
  let wide = multiplyWide32(left.x, right);
  return vec2<u32>(wide.x, wide.y + left.y * right);
}
fn negate64(value: vec2<u32>) -> vec2<u32> {
  return subtract64(vec2<u32>(0u, 0u), value);
}
fn unsigned64ToFloat(value: vec2<u32>) -> f32 {
  return f32(value.y) * 4294967296.0 + f32(value.x);
}
// Converts the magnitude, not the two's-complement words: f32(hi) * 2^32 + f32(lo) of a small
// negative value cancels -2^32 against a low word rounded up to 2^32.
fn signed64ToFloat(value: vec2<u32>) -> f32 {
  if (bitcast<i32>(value.y) < 0i) {
    return -unsigned64ToFloat(negate64(value));
  }
  return unsigned64ToFloat(value);
}
fn isQuantizable(elevation: f32) -> bool {
  return isFiniteValue(elevation) && abs(elevation * INVERSE_QUANTUM) <= MAXIMUM_QUANTIZED;
}
fn quantizeElevation(elevation: f32) -> i32 {
  return i32(round(elevation * INVERSE_QUANTUM));
}`;

/** Absolute quantization: `q = round(z / quantum)`. */
const ABSOLUTE_QUANTIZE_WGSL = /* wgsl */ `let elevation = elevationValues[elevationValuesOffset + index];
  let isValid = elevationValidity[elevationValidityOffset + index] != 0u && isQuantizable(elevation);
  var quantized = 0i;
  if (isValid) {
    quantized = quantizeElevation(elevation);
  }`;

/**
 * Largest absolute quantized magnitude `|round(z / quantum)|` of the origin-relative table,
 * `2^62`, so that the 64-bit difference from the anchor cannot wrap.
 */
const TERRAIN_SUMMED_AREA_ABSOLUTE_LIMIT = 2 ** 62;

/**
 * Exact signed 64-bit words of an integer-valued float32. The magnitude has at most 24 significant
 * bits, so its high part (scaled by the power of two `2^-32` and floored) and the remaining low
 * part are both exact; the low part is below `2^32`.
 */
const ORIGIN_RELATIVE_QUANTIZE_HELPERS_WGSL = /* wgsl */ `
const ABSOLUTE_LIMIT: f32 = ${getWGSLFloatLiteral(TERRAIN_SUMMED_AREA_ABSOLUTE_LIMIT)};
fn getSigned64FromInteger(integer: f32) -> vec2<u32> {
  let magnitude = abs(integer);
  let high = floor(magnitude * ${getWGSLFloatLiteral(2 ** -32)});
  let words = vec2<u32>(u32(magnitude - high * 4294967296.0), u32(high));
  return select(words, negate64(words), integer < 0.0);
}`;

/**
 * Origin-relative quantization `q = round(z / quantum) - anchor / quantum`, formed exactly in
 * 64 bits. The anchor lies on the quantum lattice, so `q` is the absolute quantized elevation
 * shifted by a constant, and every box difference equals the absolute one: a distant first valid
 * elevation cannot change the rounding of local samples (no float32 `z - anchor` subtraction).
 * Cells whose `q` leaves the accepted signed 32-bit range are invalid.
 */
const ORIGIN_RELATIVE_QUANTIZE_WGSL = /* wgsl */ `let scaled = elevationValues[elevationValuesOffset + index] * INVERSE_QUANTUM;
  let rounded = round(scaled);
  let anchorScaled = anchor[anchorOffset] * INVERSE_QUANTUM;
  var isValid = elevationValidity[elevationValidityOffset + index] != 0u &&
    isFiniteValue(scaled) && abs(rounded) < ABSOLUTE_LIMIT &&
    isFiniteValue(anchorScaled) && abs(anchorScaled) < ABSOLUTE_LIMIT;
  var quantized = 0i;
  if (isValid) {
    let offset = subtract64(getSigned64FromInteger(rounded), getSigned64FromInteger(anchorScaled));
    let low = bitcast<i32>(offset.x);
    isValid = offset.y == select(0u, 0xffffffffu, low < 0i) &&
      low >= -${TERRAIN_SUMMED_AREA_MAXIMUM_QUANTIZED}i && low <= ${TERRAIN_SUMMED_AREA_MAXIMUM_QUANTIZED}i;
    if (isValid) {
      quantized = low;
    }
  }`;

/** Result of {@link addTerrainSummedAreaTableNodes}. @internal */
export type TerrainSummedAreaTable<Parameters> = {
  /**
   * Low words: three planes of `width * height` words (sum low, square low, count), each the
   * column-major inclusive prefix of the row-major inclusive prefix. Index
   * `plane * pixelCount + column * height + row`. See {@link TERRAIN_SUMMED_AREA_BOX_WGSL}.
   */
  lowTable: GraphDataView<'uint32'>;
  /** High words: two planes (sum high, square high) with the same layout. */
  highTable: GraphDataView<'uint32'>;
  /** GPU-selected, quantum-snapped first valid elevation for an origin-relative table. */
  anchor?: GraphDataView<'float32'>;
  /** Command nodes in execution order. */
  nodes: GPUCommandNode<Parameters>[];
};

/**
 * Adds the nodes that build an exact modular summed-area table of quantized elevations.
 *
 * Elevations are quantized to signed integers `q = round(z / quantum)`. With originRelative the
 * GPU selects the first finite valid value as a quantum-snapped anchor and the table holds
 * `round(z / quantum) - anchor / quantum`, formed exactly in 64 bits, so box differences never
 * depend on the anchor; only the accepted range (`|q| <= 2147483520`, and absolute quantized
 * magnitudes below `2^62`) is relative to it. A quantize kernel writes
 * `q` (sign-extended to 64 bits), `q²` (64 bits), and a valid-cell flag; invalid cells contribute
 * zero. One global row-major inclusive scan (`GPUScanUint64` / `GPUScan`), a `GPUTranspose`, and a
 * second global scan over the column-major data produce the table. No segment restarts are needed:
 * every box sum is a difference of table entries, and modular arithmetic makes those differences
 * exact whenever the true box sum fits in 64 bits, however large the table entries become. A
 * single-cell box returns that cell's quantized value and validity, so consumers need no other
 * elevation binding.
 *
 * Two ping-pong stages of `5 * width * height` words hold the intermediate results; low and high
 * words live in separate buffers as `GPUScanUint64` requires.
 *
 * @internal
 */
export function addTerrainSummedAreaTableNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    width: number;
    height: number;
    elevation: GPURasterBufferBand;
    quantum: number;
    /**
     * Whether the table holds the `q²` plane. Defaults to true. With false the table has only the
     * sum and count planes (low words: sum, count; high words: sum), which saves a third of the
     * memory and the square scans; read it with {@link TERRAIN_SUMMED_AREA_SUM_COUNT_BOX_WGSL}.
     */
    includeSquares?: boolean;
    /** Quantize relative to the first finite valid cell (GPU-selected). Defaults to false. */
    originRelative?: boolean;
  }
): TerrainSummedAreaTable<Parameters> {
  const {id, width, height} = props;
  const includeSquares = props.includeSquares ?? true;
  const lowPlaneCount = includeSquares ? 3 : 2;
  const highPlaneCount = includeSquares ? 2 : 1;
  const countPlane = lowPlaneCount - 1;
  const pixelCount = width * height;
  // Every caller validates or chooses by getGPUTerrainSummedAreaMaximumCellCount(graph.device).
  validateMaximumCount(
    id,
    'summed-area table cells',
    pixelCount,
    getGPUTerrainSummedAreaMaximumCellCount(graph.device)
  );
  const createStage = (stage: string) => ({
    low: createTransientView(
      graph,
      `${id}-summed-area-${stage}-low`,
      'uint32',
      lowPlaneCount * pixelCount
    ),
    high: createTransientView(
      graph,
      `${id}-summed-area-${stage}-high`,
      'uint32',
      highPlaneCount * pixelCount
    )
  });
  const first = createStage('first');
  const second = createStage('second');
  type Stage = typeof first;
  const getPlane = (view: GraphDataView<'uint32'>, plane: number): GraphDataView<'uint32'> =>
    graph.createDataView(view.buffer, {
      format: 'uint32',
      length: pixelCount,
      byteOffset: view.byteOffset + plane * pixelCount * 4
    });
  const elevationValidity = props.elevation.validity;
  if (!elevationValidity) {
    throw new Error(`${id} summed-area table requires a canonical elevation band`);
  }
  const anchorIndex = props.originRelative
    ? createTransientView(graph, `${id}-anchor-index`, 'uint32', 1)
    : undefined;
  const anchor = props.originRelative
    ? createTransientView(graph, `${id}-anchor`, 'float32', 1)
    : undefined;
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (anchorIndex && anchor) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-anchor-reset`,
        operation: 'GPUTerrainTopographicPosition',
        bindings: [{name: 'anchorIndex', view: anchorIndex, type: 'u32', access: 'read_write'}],
        invocationCount: 1,
        body: 'anchorIndex[anchorIndexOffset] = 0xffffffffu;'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-anchor-select`,
        operation: 'GPUTerrainTopographicPosition',
        bindings: [
          {name: 'values', view: props.elevation.storage.values, type: 'f32', access: 'read'},
          {name: 'validity', view: elevationValidity, type: 'u32', access: 'read'},
          {name: 'anchorIndex', view: anchorIndex, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: pixelCount,
        declarations: RASTER_WGSL_HELPERS,
        body: `if (validity[validityOffset + index] != 0u && isFiniteValue(values[valuesOffset + index])) {
          atomicMin(&anchorIndex[anchorIndexOffset], index);
        }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-anchor-publish`,
        operation: 'GPUTerrainTopographicPosition',
        bindings: [
          {name: 'values', view: props.elevation.storage.values, type: 'f32', access: 'read'},
          {name: 'anchorIndex', view: anchorIndex, type: 'u32', access: 'read'},
          {name: 'anchor', view: anchor, type: 'f32', access: 'read_write'}
        ],
        invocationCount: 1,
        body: `let first = anchorIndex[anchorIndexOffset];
          var origin = 0.0;
          if (first != 0xffffffffu) { origin = values[valuesOffset + first]; }
          // Snap only small anchors; large f32 values already lie on the quantum lattice.
          if (abs(origin) < ${getWGSLFloatLiteral(props.quantum * 2 ** 23)}) {
            origin = round(origin * ${getWGSLFloatLiteral(1 / props.quantum)}) * ${getWGSLFloatLiteral(props.quantum)};
          }
          anchor[anchorOffset] = origin;`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-summed-area-quantize`,
      operation: 'GPUTerrainTopographicPosition',
      variant: 'quantize',
      bindings: [
        {
          name: 'elevationValues',
          view: props.elevation.storage.values,
          type: 'f32',
          access: 'read'
        },
        ...(anchor
          ? [{name: 'anchor', view: anchor, type: 'f32' as const, access: 'read' as const}]
          : []),
        {name: 'elevationValidity', view: elevationValidity, type: 'u32', access: 'read'},
        {name: 'lowPlanes', view: first.low, type: 'u32', access: 'read_write'},
        {name: 'highPlanes', view: first.high, type: 'u32', access: 'read_write'}
      ],
      invocationCount: pixelCount,
      declarations: `const PIXEL_COUNT: u32 = ${pixelCount}u;
const INVERSE_QUANTUM: f32 = ${getWGSLFloatLiteral(1 / props.quantum)};
${TERRAIN_SUMMED_AREA_WGSL_HELPERS}${anchor ? ORIGIN_RELATIVE_QUANTIZE_HELPERS_WGSL : ''}`,
      body: `${anchor ? ORIGIN_RELATIVE_QUANTIZE_WGSL : ABSOLUTE_QUANTIZE_WGSL}
  lowPlanes[lowPlanesOffset + index] = bitcast<u32>(quantized);
  lowPlanes[lowPlanesOffset + ${countPlane}u * PIXEL_COUNT + index] = select(0u, 1u, isValid);
  highPlanes[highPlanesOffset + index] = select(0u, 0xffffffffu, quantized < 0i);${
    includeSquares
      ? `
  let magnitude = u32(abs(quantized));
  let square = multiplyWide32(magnitude, magnitude);
  lowPlanes[lowPlanesOffset + PIXEL_COUNT + index] = square.x;
  highPlanes[highPlanesOffset + PIXEL_COUNT + index] = square.y;`
      : ''
  }`
    })
  );
  const addScans = (stage: string, input: Stage, output: Stage) => {
    for (const [name, plane] of includeSquares
      ? ([
          ['sum', 0],
          ['square', 1]
        ] as const)
      : ([['sum', 0]] as const)) {
      nodes.push(
        ...new GPUScanUint64({
          id: `${id}-summed-area-${stage}-${name}`,
          inputLow: getPlane(input.low, plane),
          inputHigh: getPlane(input.high, plane),
          outputLow: getPlane(output.low, plane),
          outputHigh: getPlane(output.high, plane)
        }).getCommandNodes(graph)
      );
    }
    nodes.push(
      ...new GPUScan({
        id: `${id}-summed-area-${stage}-count`,
        input: getPlane(input.low, countPlane),
        output: getPlane(output.low, countPlane),
        mode: 'inclusive'
      }).getCommandNodes(graph)
    );
  };
  // Row-major inclusive prefix: first -> second.
  addScans('rows', first, second);
  // Transpose every plane: second -> first (column-major).
  for (const [word, planeCount] of [
    ['low', lowPlaneCount],
    ['high', highPlaneCount]
  ] as const) {
    for (let plane = 0; plane < planeCount; plane++) {
      nodes.push(
        ...new GPUTranspose({
          id: `${id}-summed-area-transpose-${word}-${plane}`,
          input: getPlane(second[word], plane),
          output: getPlane(first[word], plane),
          rows: height,
          columns: width
        }).getCommandNodes(graph)
      );
    }
  }
  // Column-major inclusive prefix of the row prefixes: first -> second.
  addScans('columns', first, second);
  return {lowTable: second.low, highTable: second.high, anchor, nodes};
}

/**
 * WGSL box-sum reader for a table built by {@link addTerrainSummedAreaTableNodes}.
 *
 * Requires bindings named `lowTable` and `highTable`, constants `WIDTH`, `HEIGHT`, `PIXEL_COUNT`, and
 * {@link TERRAIN_SUMMED_AREA_WGSL_HELPERS}. `readBoxSums(firstColumn, lastColumn, firstRow,
 * lastRow)` returns the exact sums over the inclusive, in-raster box.
 *
 * Derivation: with `P` the row-major inclusive prefix and `Q` the column-major inclusive prefix of
 * `P`, a column range `sum_{r=r0}^{r1} P[r, c]` is `Q[cH + r1] - Q[cH + r0 - 1]`, and a box is
 * the difference of two column ranges. The left column range for `firstColumn = 0` is the linear
 * predecessor `P[r - 1, W - 1]`, which is column `W - 1` shifted up one row.
 *
 * @internal
 */
export const TERRAIN_SUMMED_AREA_BOX_WGSL = /* wgsl */ `
struct TerrainBoxSums {
  sum: vec2<u32>,
  square: vec2<u32>,
  count: u32,
}
fn readTablePlane64(plane: u32, linearIndex: i32) -> vec2<u32> {
  if (linearIndex < 0i) {
    return vec2<u32>(0u, 0u);
  }
  let offset = plane * PIXEL_COUNT + u32(linearIndex);
  return vec2<u32>(lowTable[lowTableOffset + offset], highTable[highTableOffset + offset]);
}
fn readTableCount(linearIndex: i32) -> u32 {
  if (linearIndex < 0i) {
    return 0u;
  }
  return lowTable[lowTableOffset + 2u * PIXEL_COUNT + u32(linearIndex)];
}
fn readColumnRange(column: i32, firstRow: i32, lastRow: i32) -> TerrainBoxSums {
  var upper: i32;
  var lower: i32;
  if (column >= 0i) {
    upper = column * i32(HEIGHT) + lastRow;
    lower = column * i32(HEIGHT) + firstRow - 1i;
  } else {
    let lastColumnStart = (i32(WIDTH) - 1i) * i32(HEIGHT);
    upper = lastColumnStart + lastRow - 1i;
    lower = lastColumnStart + max(firstRow, 1i) - 2i;
  }
  return TerrainBoxSums(
    subtract64(readTablePlane64(0u, upper), readTablePlane64(0u, lower)),
    subtract64(readTablePlane64(1u, upper), readTablePlane64(1u, lower)),
    readTableCount(upper) - readTableCount(lower)
  );
}
fn readBoxSums(firstColumn: i32, lastColumn: i32, firstRow: i32, lastRow: i32) -> TerrainBoxSums {
  let right = readColumnRange(lastColumn, firstRow, lastRow);
  let left = readColumnRange(firstColumn - 1i, firstRow, lastRow);
  return TerrainBoxSums(
    subtract64(right.sum, left.sum),
    subtract64(right.square, left.square),
    right.count - left.count
  );
}`;

/**
 * WGSL box-sum reader for a table built with `includeSquares: false`: the same derivation as
 * {@link TERRAIN_SUMMED_AREA_BOX_WGSL} over the sum and count planes only (low words: sum, count;
 * high words: sum). `readBoxSums(firstColumn, lastColumn, firstRow, lastRow)` returns the exact
 * modular sum of the quantized elevations and the count of valid cells over the inclusive,
 * in-raster box. Requires the same bindings and constants as {@link TERRAIN_SUMMED_AREA_BOX_WGSL};
 * the two readers cannot share a module.
 *
 * @internal
 */
export const TERRAIN_SUMMED_AREA_SUM_COUNT_BOX_WGSL = /* wgsl */ `
struct TerrainBoxSums {
  sum: vec2<u32>,
  count: u32,
}
fn readTableSum64(linearIndex: i32) -> vec2<u32> {
  if (linearIndex < 0i) {
    return vec2<u32>(0u, 0u);
  }
  return vec2<u32>(lowTable[lowTableOffset + u32(linearIndex)], highTable[highTableOffset + u32(linearIndex)]);
}
fn readTableCount(linearIndex: i32) -> u32 {
  if (linearIndex < 0i) {
    return 0u;
  }
  return lowTable[lowTableOffset + PIXEL_COUNT + u32(linearIndex)];
}
fn readColumnRange(column: i32, firstRow: i32, lastRow: i32) -> TerrainBoxSums {
  var upper: i32;
  var lower: i32;
  if (column >= 0i) {
    upper = column * i32(HEIGHT) + lastRow;
    lower = column * i32(HEIGHT) + firstRow - 1i;
  } else {
    let lastColumnStart = (i32(WIDTH) - 1i) * i32(HEIGHT);
    upper = lastColumnStart + lastRow - 1i;
    lower = lastColumnStart + max(firstRow, 1i) - 2i;
  }
  return TerrainBoxSums(
    subtract64(readTableSum64(upper), readTableSum64(lower)),
    readTableCount(upper) - readTableCount(lower)
  );
}
fn readBoxSums(firstColumn: i32, lastColumn: i32, firstRow: i32, lastRow: i32) -> TerrainBoxSums {
  let right = readColumnRange(lastColumn, firstRow, lastRow);
  let left = readColumnRange(firstColumn - 1i, firstRow, lastRow);
  return TerrainBoxSums(subtract64(right.sum, left.sum), right.count - left.count);
}`;
