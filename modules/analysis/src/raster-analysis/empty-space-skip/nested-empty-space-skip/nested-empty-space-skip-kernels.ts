// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {getEmptySpaceSkipRayGeometryWGSL} from '../empty-space-skip-traversal-wgsl';
import type {GPUNestedEmptySpaceSkipTraversalInput} from './gpu-nested-empty-space-skip-traversal';
import {
  GPU_NESTED_EMPTY_SPACE_SKIP_BRICK_KIND,
  GPU_NESTED_EMPTY_SPACE_SKIP_CELL_STATE
} from './nested-empty-space-skip-parameters';

function getNestedEmptySpaceSkipWGSL(hasBrickCells: boolean): string {
  const {unknown, empty, branch, cells} = GPU_NESTED_EMPTY_SPACE_SKIP_BRICK_KIND;
  const cellState = GPU_NESTED_EMPTY_SPACE_SKIP_CELL_STATE;
  return /* wgsl */ `
${getEmptySpaceSkipRayGeometryWGSL()}

override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
override GRID_DEPTH: u32;
override ROOT_BRICK_SIDE: u32;
override BRICK_LEVEL_COUNT: u32;
override BRICK_COUNT: u32;
override MAXIMUM_ITERATIONS: u32;
${hasBrickCells ? 'override BRICK_CELL_WORD_COUNT: u32;' : ''}

const NESTED_SKIP_UNKNOWN_BRICK: u32 = ${unknown}u;
const NESTED_SKIP_EMPTY_BRICK: u32 = ${empty}u;
const NESTED_SKIP_BRANCH: u32 = ${branch}u;
const NESTED_SKIP_DENSE_BRICK: u32 = ${cells}u;
const NESTED_SKIP_UNKNOWN_CELL: u32 = ${cellState.unknown}u;
const NESTED_SKIP_EMPTY_CELL: u32 = ${cellState.empty}u;
const NESTED_SKIP_OCCUPIED_CELL: u32 = ${cellState.occupied}u;

struct NestedEmptySpaceSkipBrick {
  lower: vec3u,
  side: u32,
  kind: u32,
  brickAddress: u32,
}

struct NestedEmptySpaceSkipHit {
  cellIndex: u32,
  iterationCount: u32,
  complete: u32,
  iterationLimitReached: u32,
}

fn findNestedEmptySpaceSkipBrick(cell: vec3u) -> NestedEmptySpaceSkipBrick {
  var lower = vec3u(0u);
  var side = ROOT_BRICK_SIDE;
  var brickIndex = 0u;
  // The shared axis cap of 8192 bounds BRICK_LEVEL_COUNT to 14.
  // contract-allow: single-invocation at most 14 levels.
  for (var level = 0u; level < BRICK_LEVEL_COUNT; level++) {
    let word = bricksOffset + 2u * brickIndex;
    let kind = bricks[word];
    let brickAddress = bricks[word + 1u];
    if (kind != NESTED_SKIP_BRANCH) {
      return NestedEmptySpaceSkipBrick(lower, side, kind, brickAddress);
    }
    // One-based octets after the root. The range test precedes the subtraction and rules
    // out a truncated child block; forward links and halving rule out cycles.
    if (side == 1u || brickAddress <= brickIndex || brickAddress >= BRICK_COUNT ||
        (brickAddress - 1u) % 8u != 0u || BRICK_COUNT - brickAddress < 8u) {
      return NestedEmptySpaceSkipBrick(lower, side, NESTED_SKIP_UNKNOWN_BRICK, 0u);
    }
    side /= 2u;
    let upperHalf = (cell - lower) / vec3u(side);
    brickIndex = brickAddress + upperHalf.x + 2u * upperHalf.y + 4u * upperHalf.z;
    lower += upperHalf * side;
  }
  return NestedEmptySpaceSkipBrick(lower, side, NESTED_SKIP_UNKNOWN_BRICK, 0u);
}

fn readNestedEmptySpaceSkipCell(
  brick: NestedEmptySpaceSkipBrick, cell: vec3u, dimensions: vec3u
) -> u32 {
  ${
    hasBrickCells
      ? /* wgsl */ `
  let size = min(brick.lower + vec3u(brick.side), dimensions) - brick.lower;
  let wordCount = (size.x * size.y * size.z + 15u) / 16u;
  if (brick.brickAddress >= BRICK_CELL_WORD_COUNT ||
      wordCount > BRICK_CELL_WORD_COUNT - brick.brickAddress) {
    return NESTED_SKIP_UNKNOWN_CELL;
  }
  let localCell = cell - brick.lower;
  let localIndex = localCell.x + size.x * (localCell.y + size.y * localCell.z);
  let word = brickCells[brickCellsOffset + brick.brickAddress + localIndex / 16u];
  return (word >> (2u * (localIndex % 16u))) & 3u;`
      : 'return NESTED_SKIP_UNKNOWN_CELL;'
  }
}

fn traceNestedEmptySpaceSkip(start: vec3i, end: vec3i, dimensions: vec3u) -> NestedEmptySpaceSkipHit {
  if (!areEmptySpaceSkipEndpointsInRange(start, end)) {
    return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, 0u, 0u, 0u);
  }
  let ray = makeEmptySpaceSkipRay(start, end);
  let interval = clipEmptySpaceSkipRay(ray, dimensions);
  if (compareEmptySpaceSkipTime(interval.entry, interval.exit) >= 0i) {
    return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, 0u, 1u, 0u);
  }

  var cell = getEmptySpaceSkipCellAt(ray, dimensions, interval.entry);
  // Every continuing visit consumes at least one DDA cell. The largest budget is the
  // sum of grid extents; brick lookups within a visit only descend one root-to-leaf path.
  // contract-allow: single-invocation at most 24,576 visits for three axes of 8192 cells.
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    let brick = findNestedEmptySpaceSkipBrick(vec3u(cell));
    var lower = cell;
    var upper = cell + vec3i(1i);
    if (brick.kind == NESTED_SKIP_EMPTY_BRICK) {
      lower = vec3i(brick.lower);
      upper = vec3i(min(brick.lower + vec3u(brick.side), dimensions));
    } else if (brick.kind == NESTED_SKIP_DENSE_BRICK) {
      let state = readNestedEmptySpaceSkipCell(brick, vec3u(cell), dimensions);
      if (state == NESTED_SKIP_OCCUPIED_CELL) {
        let coordinate = vec3u(cell);
        let cellIndex = coordinate.x + dimensions.x * (coordinate.y + dimensions.y * coordinate.z);
        return NestedEmptySpaceSkipHit(cellIndex, iteration + 1u, 1u, 0u);
      }
      if (state != NESTED_SKIP_EMPTY_CELL) {
        return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, iteration + 1u, 0u, 0u);
      }
    } else {
      return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, iteration + 1u, 0u, 0u);
    }

    let nextTime = getEmptySpaceSkipBoxExit(ray, lower, upper).time;
    if (compareEmptySpaceSkipTime(nextTime, interval.exit) >= 0i) {
      return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, iteration + 1u, 1u, 0u);
    }
    // A brick jump can cross intervening voxel planes. Recover the post-event cell on
    // all three axes, including any tied voxel planes that are not faces of the brick.
    if (brick.kind == NESTED_SKIP_EMPTY_BRICK && brick.side > 1u) {
      cell = getEmptySpaceSkipCellAt(ray, dimensions, nextTime);
    } else {
      cell = stepEmptySpaceSkipCell(ray, cell, nextTime);
    }
  }
  return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, MAXIMUM_ITERATIONS, 0u, 1u);
}
`;
}

export function createNestedEmptySpaceSkipNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GPUNestedEmptySpaceSkipTraversalInput,
  rayStarts: GraphDataView<'sint32x3'>,
  rayEnds: GraphDataView<'sint32x3'>,
  hits: GraphDataView<'uint32x4'>,
  maximumIterations: number
): GPUCommandNode<Parameters> {
  const {dimensions, bricks, brickCells} = input;
  const [width, height, depth] = dimensions;
  const rootLevel = Math.ceil(Math.log2(Math.max(width, height, depth)));
  return createWGSLKernelNode(graph, {
    id: `${id}-trace`,
    operation: 'nested-empty-space-skip-traversal',
    variant: brickCells ? 'dense-bricks' : 'brick-tags',
    bindings: [
      getWGSLKernelBinding('bricks', bricks),
      ...(brickCells ? [getWGSLKernelBinding('brickCells', brickCells)] : []),
      getWGSLKernelBinding('rayStarts', rayStarts),
      getWGSLKernelBinding('rayEnds', rayEnds),
      getWGSLKernelBinding('hits', hits, 'read_write')
    ],
    invocationCount: rayStarts.length,
    declarations: getNestedEmptySpaceSkipWGSL(brickCells !== undefined),
    constants: {
      GRID_WIDTH: width,
      GRID_HEIGHT: height,
      GRID_DEPTH: depth,
      ROOT_BRICK_SIDE: 2 ** rootLevel,
      BRICK_LEVEL_COUNT: rootLevel + 1,
      BRICK_COUNT: bricks.length,
      MAXIMUM_ITERATIONS: maximumIterations,
      ...(brickCells ? {BRICK_CELL_WORD_COUNT: brickCells.length} : {})
    },
    body: /* wgsl */ `let startWord = rayStartsOffset + 3u * index;
  let endWord = rayEndsOffset + 3u * index;
  let start = vec3i(rayStarts[startWord], rayStarts[startWord + 1u], rayStarts[startWord + 2u]);
  let end = vec3i(rayEnds[endWord], rayEnds[endWord + 1u], rayEnds[endWord + 2u]);
  let hit = traceNestedEmptySpaceSkip(start, end, vec3u(GRID_WIDTH, GRID_HEIGHT, GRID_DEPTH));
  let word = hitsOffset + 4u * index;
  hits[word] = hit.cellIndex;
  hits[word + 1u] = hit.iterationCount;
  hits[word + 2u] = hit.complete;
  hits[word + 3u] = hit.iterationLimitReached;`
  });
}
