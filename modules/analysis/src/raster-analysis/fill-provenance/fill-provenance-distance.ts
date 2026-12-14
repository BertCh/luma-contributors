// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUBVH} from '@luma.gl/graph/gpu-spatial-index';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {fp64arithmetic} from '@luma.gl/shaders';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_QUIET_NAN_SEEDED_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {MAXIMUM_RASTER_FILL_DISTANCE} from './fill-provenance-parameters';
import type {GPURasterFillProvenanceOutput} from './gpu-raster-fill-provenance';

/** Bounds each tile's gathering and leaf search to 64 raster positions. */
const TILE_SIZE = 8;
/** Limits storage and bounds the private traversal stack to 21 entries. */
const MAXIMUM_TILE_COUNT = 2 ** 20;

export function getRasterFillDistanceLayout(id: string, {width, height}: GPURasterMetadata) {
  const columnBits = Math.ceil(Math.log2(Math.ceil(width / TILE_SIZE)));
  const rowBits = Math.ceil(Math.log2(Math.ceil(height / TILE_SIZE)));
  const leafCapacity = 2 ** (columnBits + rowBits);
  validateMaximumCount(id, 'grid padded distance tile count', leafCapacity, MAXIMUM_TILE_COUNT);
  return {
    columnBits,
    rowBits,
    leafCapacity,
    nodeCount: 2 * leafCapacity - 1,
    levelCount: columnBits + rowBits + 1
  };
}

const AFFINE_DISTANCE_WGSL = /* wgsl */ `
const MAXIMUM_WORLD_DISTANCE: f32 = ${MAXIMUM_RASTER_FILL_DISTANCE};

struct RasterWorldAxis {
  column: vec2<f32>,
  row: vec2<f32>,
  exponent: i32,
}

fn readWorldAxis(coordinate: u32) -> RasterWorldAxis {
  let base = affineOffset + 4u * coordinate;
  return RasterWorldAxis(
    vec2<f32>(affine[base], affine[base + 1u]),
    vec2<f32>(affine[base + 2u], affine[base + 3u]),
    i32(affine[affineOffset + 8u + coordinate]));
}

fn getAxisDisplacement(delta: vec2<f32>, axis: RasterWorldAxis) -> f32 {
  let column = vec2<f32>(delta.x, 0.0);
  let row = vec2<f32>(delta.y, 0.0);
  let columnProduct = mul_fp64(column, axis.column);
  let rowProduct = mul_fp64(row, axis.row);
  let displacement = sum_fp64(columnProduct, rowProduct).x;
  let productMagnitude = max(abs(columnProduct.x), abs(rowProduct.x));
  if (productMagnitude == 0.0 || abs(displacement) > productMagnitude * 0.000000059604644775390625) {
    return displacement;
  }
  // Cancel the high products before combining them with the low products. Rounding each
  // combined product to two words can discard the entire residual of a near-parallel shear.
  let high = sum_fp64(mul_fp64(column, vec2<f32>(axis.column.x, 0.0)),
    mul_fp64(row, vec2<f32>(axis.row.x, 0.0)));
  let low = sum_fp64(mul_fp64(column, vec2<f32>(axis.column.y, 0.0)),
    mul_fp64(row, vec2<f32>(axis.row.y, 0.0)));
  return sum_fp64(high, low).x;
}

fn getAxisBoxBound(lower: vec2<f32>, upper: vec2<f32>, axis: RasterWorldAxis) -> f32 {
  let columnBounds = axis.column.x * vec2<f32>(lower.x, upper.x);
  let rowBounds = axis.row.x * vec2<f32>(lower.y, upper.y);
  let minimum = min(columnBounds.x, columnBounds.y) + min(rowBounds.x, rowBounds.y);
  let maximum = max(columnBounds.x, columnBounds.y) + max(rowBounds.x, rowBounds.y);
  // Round the box outward. The error covers the omitted low coefficients and float32
  // operations in the projection. Near cancellation it can only reduce pruning.
  let magnitude = max(abs(columnBounds.x), abs(columnBounds.y)) +
    max(abs(rowBounds.x), abs(rowBounds.y));
  return max(0.0, max(minimum, -maximum) - magnitude * 0.000001);
}

fn getWorldLength(displacement: vec2<f32>, exponent: vec2<i32>) -> f32 {
  let parts = frexp(abs(displacement));
  let powers = select(vec2<i32>(-4096), parts.exp + exponent, parts.fract != vec2<f32>(0.0));
  let scale = max(powers.x, powers.y);
  if (scale == -4096) { return 0.0; }
  // A filled cell has at least one representable distance in the interpolation disk.
  // Farther candidates and bounds can exceed float32 and saturate here.
  if (scale > 128) { return MAXIMUM_WORLD_DISTANCE; }
  let magnitude = length(ldexp(parts.fract, max(powers - vec2<i32>(scale), vec2<i32>(-126))));
  if (scale == 128 && magnitude >= 0.9999999403953552) { return MAXIMUM_WORLD_DISTANCE; }
  return ldexp(magnitude, scale);
}

fn getNodeMinimum(node: u32) -> vec2<f32> {
  let offset = nodeMinimaOffset + 2u * node;
  return vec2<f32>(nodeMinima[offset], nodeMinima[offset + 1u]);
}

fn getNodeMaximum(node: u32) -> vec2<f32> {
  let offset = nodeMaximaOffset + 2u * node;
  return vec2<f32>(nodeMaxima[offset], nodeMaxima[offset + 1u]);
}

fn getNodeWorldBound(node: u32, query: vec2<f32>, worldX: RasterWorldAxis, worldY: RasterWorldAxis) -> f32 {
  let minimum = getNodeMinimum(node);
  let maximum = getNodeMaximum(node);
  if (any(minimum > maximum)) { return -1.0; }
  let lower = minimum - query;
  let upper = maximum - query;
  let displacement = vec2<f32>(getAxisBoxBound(lower, upper, worldX), getAxisBoxBound(lower, upper, worldY));
  return getWorldLength(displacement, vec2<i32>(worldX.exponent, worldY.exponent)) * 0.999998;
}

fn isObserved(cell: u32) -> bool {
  return surfaceValidity[surfaceValidityOffset + cell] != 0u &&
    fillMask[fillMaskOffset + cell] == 0u;
}
`;

/**
 * Build the published BVH over occupied tile bounds at each encoding. Morton tile order
 * keeps neighboring tiles together even on rectangular grids. Position bounds are exact
 * integer pixels, so high world origins and rounded absolute world coordinates never enter
 * the hierarchy. The query prunes by affine world-distance lower bounds.
 */
export function createRasterFillDistanceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  output: GPURasterFillProvenanceOutput,
  layout: ReturnType<typeof getRasterFillDistanceLayout>,
  affine: GraphDataView<'float32'>
): readonly GPUCommandNode<Parameters>[] {
  const {columnBits, rowBits, leafCapacity, nodeCount, levelCount} = layout;
  const minima = createTransientView(graph, `${id}-tile-minima`, 'float32x2', leafCapacity);
  const maxima = createTransientView(graph, `${id}-tile-maxima`, 'float32x2', leafCapacity);
  const bvh = new GPUBVH({
    id: `${id}-observations`,
    minima,
    maxima,
    leafCapacity,
    nodeMinima: createTransientView(graph, `${id}-node-minima`, 'float32x2', nodeCount),
    nodeMaxima: createTransientView(graph, `${id}-node-maxima`, 'float32x2', nodeCount),
    nodeChildren: createTransientView(graph, `${id}-children`, 'uint32x2', nodeCount),
    leafIds: createTransientView(graph, `${id}-leaf-ids`, 'uint32', leafCapacity),
    count: createTransientView(graph, `${id}-tree-count`, 'uint32', 1),
    overflow: createTransientView(graph, `${id}-tree-overflow`, 'uint32', 1)
  });
  const pairedBits = Math.min(columnBits, rowBits);
  const observationBindings = [
    {name: 'surfaceValidity', view: output.validity, type: 'u32', access: 'read'},
    {name: 'fillMask', view: output.filled, type: 'u32', access: 'read'}
  ] as const;

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-observation-tiles`,
      operation: 'GPURasterFillProvenance',
      invocationCount: leafCapacity,
      bindings: [
        ...observationBindings,
        {name: 'tileMinima', view: minima, type: 'f32', access: 'read_write'},
        {name: 'tileMaxima', view: maxima, type: 'f32', access: 'read_write'}
      ],
      body: `
var columnTile = 0u;
var rowTile = 0u;
for (var bit = 0u; bit < ${pairedBits}u; bit++) {
  columnTile |= ((index >> (2u * bit)) & 1u) << bit;
  rowTile |= ((index >> (2u * bit + 1u)) & 1u) << bit;
}
${columnBits === rowBits ? '' : `${columnBits > rowBits ? 'columnTile' : 'rowTile'} |= (index >> ${2 * pairedBits}u) << ${pairedBits}u;`}
let tileOrigin = vec2<u32>(columnTile, rowTile) * ${TILE_SIZE}u;
var minimum = vec2<u32>(0xffffffffu);
var maximum = vec2<u32>(0u);
for (var rowOffset = 0u; rowOffset < ${TILE_SIZE}u; rowOffset++) {
  let row = tileOrigin.y + rowOffset;
  if (row >= ${grid.height}u) { break; }
  for (var columnOffset = 0u; columnOffset < ${TILE_SIZE}u; columnOffset++) {
    let column = tileOrigin.x + columnOffset;
    if (column >= ${grid.width}u) { break; }
    let cell = row * ${grid.width}u + column;
    if (surfaceValidity[surfaceValidityOffset + cell] != 0u && fillMask[fillMaskOffset + cell] == 0u) {
      let pixel = vec2<u32>(column, row);
      minimum = min(minimum, pixel);
      maximum = max(maximum, pixel);
    }
  }
}
tileMinima[tileMinimaOffset + 2u * index] = f32(minimum.x);
tileMinima[tileMinimaOffset + 2u * index + 1u] = f32(minimum.y);
tileMaxima[tileMaximaOffset + 2u * index] = f32(maximum.x);
tileMaxima[tileMaximaOffset + 2u * index + 1u] = f32(maximum.y);
`
    }),
    ...bvh.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-world-distance`,
      operation: 'GPURasterFillProvenance',
      invocationCount: grid.width * grid.height,
      bindings: [
        ...observationBindings,
        {name: 'nodeMinima', view: bvh.nodeMinima, type: 'f32', access: 'read'},
        {name: 'nodeMaxima', view: bvh.nodeMaxima, type: 'f32', access: 'read'},
        {name: 'affine', view: affine, type: 'f32', access: 'read'},
        {name: 'distances', view: output.nearestObservedDistance, type: 'f32', access: 'read_write'}
      ],
      modules: [fp64arithmetic],
      declarations: `${GET_QUIET_NAN_SEEDED_WGSL}\n${AFFINE_DISTANCE_WGSL}`,
      body: `
if (surfaceValidity[surfaceValidityOffset + index] == 0u) {
  distances[distancesOffset + index] = getQuietNaN(index);
  return;
}
if (fillMask[fillMaskOffset + index] == 0u) {
  distances[distancesOffset + index] = 0.0;
  return;
}
let query = vec2<f32>(f32(index % ${grid.width}u), f32(index / ${grid.width}u));
let worldX = readWorldAxis(0u);
let worldY = readWorldAxis(1u);
let exponent = vec2<i32>(worldX.exponent, worldY.exponent);
var best = MAXIMUM_WORLD_DISTANCE;
var stackNodes: array<u32, ${levelCount}>;
var stackBounds: array<f32, ${levelCount}>;
stackNodes[0] = 0u;
stackBounds[0] = 0.0;
var depth = 1u;
loop {
  if (depth == 0u) { break; }
  depth--;
  let node = stackNodes[depth];
  if (stackBounds[depth] > best) { continue; }
  if (node < ${leafCapacity - 1}u) {
    let left = 2u * node + 1u;
    let right = left + 1u;
    let leftBound = getNodeWorldBound(left, query, worldX, worldY);
    let rightBound = getNodeWorldBound(right, query, worldX, worldY);
    // Visit the nearer bound first to shrink the search region before popping its sibling.
    let leftFirst = leftBound <= rightBound;
    let farNode = select(left, right, leftFirst);
    let farBound = select(leftBound, rightBound, leftFirst);
    let nearNode = select(right, left, leftFirst);
    let nearBound = select(rightBound, leftBound, leftFirst);
    if (farBound >= 0.0 && farBound <= best) {
      stackNodes[depth] = farNode;
      stackBounds[depth] = farBound;
      depth++;
    }
    if (nearBound >= 0.0 && nearBound <= best) {
      stackNodes[depth] = nearNode;
      stackBounds[depth] = nearBound;
      depth++;
    }
    continue;
  }
  let minimum = vec2<u32>(getNodeMinimum(node));
  let maximum = vec2<u32>(getNodeMaximum(node));
  // Every leaf fits one tile. Walk only its occupied pixel bounding rectangle.
  for (var rowOffset = 0u; rowOffset < ${TILE_SIZE}u; rowOffset++) {
    let row = minimum.y + rowOffset;
    if (row > maximum.y) { break; }
    for (var columnOffset = 0u; columnOffset < ${TILE_SIZE}u; columnOffset++) {
      let column = minimum.x + columnOffset;
      if (column > maximum.x) { break; }
      if (isObserved(row * ${grid.width}u + column)) {
        let delta = vec2<f32>(f32(column), f32(row)) - query;
        let displacement = vec2<f32>(getAxisDisplacement(delta, worldX), getAxisDisplacement(delta, worldY));
        best = min(best, getWorldLength(displacement, exponent));
      }
    }
  }
}
distances[distancesOffset + index] = best;
`
    })
  ];
}
