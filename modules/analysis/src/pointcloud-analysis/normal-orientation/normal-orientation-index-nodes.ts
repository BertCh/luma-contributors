// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {FOREST_EXACT_SQUARED_DISTANCE_WGSL} from '../../analysis-core/kernels/exact-planar-squared-distance-wgsl';
import {
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {NORMAL_ORIENTATION_READ_POSITION_WGSL} from './normal-orientation-euclidean-wgsl';
import {
  NORMAL_ORIENTATION_AXIS_DECODE_WGSL,
  NORMAL_ORIENTATION_INDEX_WINDOWS_BODY
} from './normal-orientation-index-wgsl';
import {NORMAL_ORIENTATION_READ_AXIS_WGSL} from './normal-orientation-kernels';

/** Builds one sorted slab index from the usable rows and prepares its bounded radius windows. */
export function getNormalOrientationIndexNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  declarations: string,
  positions: GraphDataView<'float32x3'>,
  axes: GraphDataView<'float32x3'>,
  state: GraphDataView<'uint32'>
) {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const pointCount = positions.length;
  const allocate = (name: string, length = pointCount) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const axisNames = ['X', 'Y', 'Z'] as const;
  const axisKeys = axisNames.map(axis => allocate(`keys-${axis}`));
  const extents = axisNames.map(axis => allocate(`extent-${axis}`, 2));
  const usable = allocate('usable');
  const positionsBinding = {...getWGSLKernelBinding('positions', positions), type: 'u32' as const};

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-extents`,
      operation,
      variant: 'indexed-prepare-extents',
      invocationCount: pointCount,
      bindings: [
        positionsBinding,
        getWGSLKernelBinding('axes', axes),
        getWGSLKernelBinding('usable', usable, 'read_write'),
        ...axisNames.map((axis, coordinate) =>
          getWGSLKernelBinding(`keys${axis}`, axisKeys[coordinate], 'read_write')
        )
      ],
      declarations: [
        declarations,
        GET_ORDERED_KEY_FROM_BITS_WGSL,
        GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
        NORMAL_ORIENTATION_READ_POSITION_WGSL,
        NORMAL_ORIENTATION_READ_AXIS_WGSL
      ].join('\n'),
      body: /* wgsl */ `
let words = readPositionWords(index);
usable[usableOffset + index] = u32(any(readAxis(index) != vec3f(0.0)));
keysX[keysXOffset + index] = getZeroNormalizedOrderedKeyFromBits(words.x);
keysY[keysYOffset + index] = getZeroNormalizedOrderedKeyFromBits(words.y);
keysZ[keysZOffset + index] = getZeroNormalizedOrderedKeyFromBits(words.z);`
    })
  );
  for (const [coordinate, axis] of axisNames.entries()) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-extent-${axis}`,
        input: axisKeys[coordinate],
        mask: usable,
        output: extents[coordinate],
        operation: 'extent'
      }).getCommandNodes(graph)
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-choose-axis`,
      operation,
      variant: 'indexed-choose-axis',
      // The exact squared-distance WGSL bounds carry propagation and comparison by its 14-word array.
      // contract-allow: single-invocation Visits at most 14 words per arithmetic loop for the 3 reduced axes.
      invocationCount: 1,
      bindings: [
        // The shared distance declarations include a planar position reader.
        positionsBinding,
        getWGSLKernelBinding('state', state, 'read_write'),
        ...axisNames.map((axis, coordinate) =>
          getWGSLKernelBinding(`extent${axis}`, extents[coordinate])
        )
      ],
      declarations: /* wgsl */ `
${declarations}
${NORMAL_ORIENTATION_AXIS_DECODE_WGSL}
${FOREST_EXACT_SQUARED_DISTANCE_WGSL}
fn getSquaredAxisSpan(lower: u32, upper: u32) -> ForestSquaredDistance {
  var squared: ForestSquaredDistance;
  // An empty extent is two zero keys. Equal keys always give zero span.
  if (lower != upper) {
    addForestSquaredAxis(&squared, getOrientationAxisWord(lower), getOrientationAxisWord(upper));
  }
  return squared;
}`,
      body: /* wgsl */ `
var squaredX = getSquaredAxisSpan(extentX[extentXOffset], extentX[extentXOffset + 1u]);
var squaredY = getSquaredAxisSpan(extentY[extentYOffset], extentY[extentYOffset + 1u]);
var squaredZ = getSquaredAxisSpan(extentZ[extentZOffset], extentZ[extentZOffset + 1u]);
// Compare the unrounded spans through their exact squares. Ties prefer X, then Y, then Z.
let planarAxis = select(0u, 1u, compareForestSquaredDistances(&squaredY, &squaredX) > 0i);
let chooseZ = compareForestSquaredDistances(&squaredZ, &squaredX) > 0i &&
  compareForestSquaredDistances(&squaredZ, &squaredY) > 0i;
state[stateOffset + INDEX_AXIS] = select(planarAxis, 2u, chooseZ);`
    })
  );

  const keys = allocate('keys');
  const rows = allocate('rows');
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-make-sort-keys`,
      operation,
      variant: 'indexed-make-sort-keys',
      invocationCount: pointCount,
      bindings: [
        getWGSLKernelBinding('state', state),
        getWGSLKernelBinding('usable', usable),
        ...axisNames.map((axis, coordinate) =>
          getWGSLKernelBinding(`keys${axis}`, axisKeys[coordinate])
        ),
        getWGSLKernelBinding('keys', keys, 'read_write'),
        getWGSLKernelBinding('rows', rows, 'read_write')
      ],
      declarations,
      body: /* wgsl */ `
rows[rowsOffset + index] = index;
let axis = state[stateOffset + INDEX_AXIS];
let axisKey = vec3u(
  keysX[keysXOffset + index], keysY[keysYOffset + index], keysZ[keysZOffset + index]
)[axis];
keys[keysOffset + index] = select(NONE, axisKey, usable[usableOffset + index] != 0u);`
    })
  );
  const sortedKeys = allocate('sorted-keys');
  const sortedRows = allocate('sorted-rows');
  nodes.push(
    ...new GPUSort({
      id: `${id}-sort`,
      keys,
      values: rows,
      outputKeys: sortedKeys,
      outputValues: sortedRows,
      algorithm: 'bitonic'
    }).getCommandNodes(graph)
  );
  // [0, pointCount) holds the exclusive window ends by sorted rank. The second half is
  // the inverse permutation, so the canonical tie-break can recover a retained edge's slot.
  const indexRows = allocate('windows-and-ranks', 2 * pointCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-find-windows`,
      operation,
      variant: 'indexed-find-windows',
      invocationCount: pointCount,
      bindings: [
        positionsBinding,
        getWGSLKernelBinding('sortedKeys', sortedKeys),
        getWGSLKernelBinding('sortedRows', sortedRows),
        getWGSLKernelBinding('indexRows', indexRows, 'read_write'),
        getWGSLKernelBinding('state', state, 'atomic')
      ],
      declarations: [
        declarations,
        NORMAL_ORIENTATION_AXIS_DECODE_WGSL,
        NORMAL_ORIENTATION_READ_POSITION_WGSL,
        FOREST_EXACT_SQUARED_DISTANCE_WGSL
      ].join('\n'),
      body: NORMAL_ORIENTATION_INDEX_WINDOWS_BODY
    })
  );
  return {nodes, sortedRows, indexRows};
}
