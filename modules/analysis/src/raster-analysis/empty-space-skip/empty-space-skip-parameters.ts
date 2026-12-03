// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Matches the dense voxelizer's axis bound and caps line-tree depth at 13. */
export const GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS = 8192;

/** Six uint32 distances per cell fit below the standard 128 MiB storage binding limit. */
export const GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT = 4_194_304;

/** No occupied cell in this direction, no occupied cell in the grid, or no ray hit. */
export const GPU_EMPTY_SPACE_SKIP_MISSING = 0xffffffff;

/** Ray endpoints are signed integer ticks in corner-based grid coordinates. */
export const GPU_EMPTY_SPACE_SKIP_TICKS_PER_CELL = 256;

/** Allows endpoints outside the grid and keeps signed differences and face offsets in i32. */
export const GPU_EMPTY_SPACE_SKIP_MAXIMUM_ENDPOINT_TICKS = 2 ** 22;

// A packed scan partitions at most 4,194,304 rows into 256-row blocks, so it has at most
// three hierarchy levels and two offset passes. Allow four more nodes for the public lowering.
const SCAN_COMMAND_NODE_ALLOWANCE = 9;

export const EMPTY_SPACE_SKIP_OPERATION = 'empty-space-skip-field';

export type EmptySpaceSkipDimensions = readonly [number, number, number];

export function getEmptySpaceSkipPlan(
  dimensions: EmptySpaceSkipDimensions,
  directionCount: 4 | 6,
  hasChebyshevDistance: boolean
) {
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const strides = [1, dimensions[0], dimensions[0] * dimensions[1]];
  const axes = dimensions.map((length, axis) => ({length, stride: strides[axis]}));
  const chebyshevPasses = hasChebyshevDistance
    ? axes
        .slice(1)
        .filter(({length}) => length > 1)
        .map(({length, stride}) => {
          const levels = Math.ceil(Math.log2(length));
          return {length, stride, levels, leafCount: 2 ** levels, lineCount: cellCount / length};
        })
    : [];
  const treeLength = Math.max(
    0,
    ...chebyshevPasses.map(({leafCount, lineCount}) => 2 * leafCount * lineCount)
  );
  const directionalNodeCount = axes
    .slice(0, directionCount / 2)
    .reduce(
      (count, {length}) => count + (length === 1 ? 1 : 2 * (2 + SCAN_COMMAND_NODE_ALLOWANCE)),
      0
    );
  const chebyshevNodeCount = chebyshevPasses.length
    ? chebyshevPasses.reduce((count, {levels}) => count + 2 + levels, 0)
    : Number(hasChebyshevDistance);
  return {
    axes,
    cellCount,
    directionCount,
    chebyshevPasses,
    treeLength,
    usesScan: axes.some(({length}) => length > 1),
    estimatedCommandNodeCount: directionalNodeCount + chebyshevNodeCount + 1
  };
}

export type EmptySpaceSkipPlan = ReturnType<typeof getEmptySpaceSkipPlan>;
