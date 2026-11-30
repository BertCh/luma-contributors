// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUReduction,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createSaturatedCountScanNodes} from '../../analysis-core/kernels/scan-total';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {GET_ORDERED_KEY_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatFramePort, SplatTileLayout} from './splat-frame-port';
import {GPU_SPLAT_FRAME_RECORD_STRIDE} from './splat-limits';
import {
  SPLAT_FRAME_ENDPOINT_WGSL,
  SPLAT_FRAME_PROJECTION_WGSL
} from './splat-frame-projection-wgsl';
import type {GPUSplatScene} from './splat-scene';

/** Largest row count whose 32-byte records fit in a core 128 MiB storage binding. @internal */
export const GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT = 4194304;
/** Largest pair count whose uint32 sort columns fit in a core 128 MiB storage binding. @internal */
export const GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT = 33554432;
/** Largest tile count whose uint32 CSR offsets including the final offset fit in 128 MiB. @internal */
export const GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT = 33554431;
/** Three uint32 rectangle words per scene row: first column, first row and width. @internal */
export const SPLAT_FRAME_RECTANGLE_BYTE_LENGTH = 12;

const OPERATION = 'GPUSplatFrame';
const CAMERA_KIND = {perspective: 0, orthographic: 1, slice: 2} as const;

type FrameNodeProps = {
  id: string;
  frame: GPUSplatFramePort;
  scene: Readonly<GPUSplatScene>;
  layout: SplatTileLayout;
  workingPairCount: number;
  parameters?: GraphDataView<'float32'>;
  literalSettings?: Float32Array;
};

/** Builds the projection, scan, pair expansion, sort, CSR and status commands. @internal */
export function getSplatFrameNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: FrameNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, frame, workingPairCount} = props;
  const {status, rowCount, tileOffsets} = frame;
  const clearTileOffsets = () =>
    createFillNode(graph, {
      id: `${id}-clear-tile-offsets`,
      operation: OPERATION,
      view: tileOffsets,
      type: 'u32',
      value: '0u'
    });
  if (rowCount === 0) {
    return [createFrameStatusNode(graph, props), clearTileOffsets()];
  }

  const rectangles = createTransientView(graph, `${id}-rectangles`, 'uint32x3', rowCount);
  const rowCounts = createTransientView(graph, `${id}-row-counts`, 'uint32', rowCount);
  const rowOffsets = createTransientView(graph, `${id}-row-offsets`, 'uint32', rowCount);
  const projectionLossRows = createTransientView(
    graph,
    `${id}-projection-loss-rows`,
    'uint32',
    rowCount
  );
  const projectionLoss = createTransientView(graph, `${id}-projection-loss`, 'uint32', 1);
  const invalidRows = status.invalidCount
    ? createTransientView(graph, `${id}-invalid-rows`, 'uint32', rowCount)
    : undefined;
  const settings = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-settings`,
    props.parameters ?? props.literalSettings!
  );
  const nodes = [
    ...settings.nodes,
    createProjectionNode(graph, props, settings.parameters),
    createTileCountNode(graph, props, rectangles, rowCounts, projectionLossRows, invalidRows),
    ...createSaturatedCountScanNodes(graph, {
      id: `${id}-scan`,
      operation: OPERATION,
      counts: rowCounts,
      offsets: rowOffsets,
      rowCount,
      total: status.requiredCount
    }),
    ...new GPUReduction({
      id: `${id}-any-projection-loss`,
      operation: 'max',
      input: projectionLossRows,
      output: projectionLoss
    }).getCommandNodes(graph),
    createFrameStatusNode(graph, props, projectionLoss)
  ];
  if (status.invalidCount && invalidRows) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-invalid-count`,
        operation: 'sum',
        input: invalidRows,
        output: status.invalidCount
      }).getCommandNodes(graph)
    );
  }
  nodes.push(
    ...(workingPairCount > 0
      ? getSplatFramePairNodes(graph, props, rectangles, rowOffsets)
      : [clearTileOffsets()])
  );
  return nodes;
}

function createProjectionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, frame, scene}: FrameNodeProps,
  parameters: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-project`,
    operation: OPERATION,
    variant: 'project',
    bindings: [
      getWGSLKernelBinding('positions', scene.positions),
      getWGSLKernelBinding('scales', scene.scales),
      getWGSLKernelBinding('rotations', scene.rotations),
      getWGSLKernelBinding('opacities', scene.opacities),
      getWGSLKernelBinding('camera', frame.cameraParameters),
      getWGSLKernelBinding('settings', parameters),
      ...(scene.mask ? [getWGSLKernelBinding('rowMask', scene.mask)] : []),
      {...getWGSLKernelBinding('records', frame.records, 'read_write'), type: 'u32'}
    ],
    invocationCount: frame.rowCount,
    constants: {
      FRAME_CAMERA_KIND: CAMERA_KIND[frame.cameraKind],
      FRAME_WIDTH: frame.width,
      FRAME_HEIGHT: frame.height
    },
    declarations: SPLAT_FRAME_PROJECTION_WGSL,
    body: `let record = recordsOffset + index * ${GPU_SPLAT_FRAME_RECORD_STRIDE}u;
  ${writeRecord('0u')}
  ${scene.mask ? 'if (rowMask[rowMaskOffset + index] == 0u) { return; }' : ''}
  let positionWord = positionsOffset + index * 3u;
  let scaleWord = scalesOffset + index * 3u;
  let rotationWord = rotationsOffset + index * 4u;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
  let scale = vec3f(scales[scaleWord], scales[scaleWord + 1u], scales[scaleWord + 2u]);
  let rotation = vec4f(rotations[rotationWord], rotations[rotationWord + 1u], rotations[rotationWord + 2u], rotations[rotationWord + 3u]);
  let opacity = opacities[opacitiesOffset + index];
  if (!isSplatRowValid(position, scale, rotation, opacity)) {
    ${frame.status.invalidCount ? 'records[record + 7u] = 0xbf800000u;' : ''}
    return;
  }
  let lowPass = settings[settingsOffset];
  let supportSigma = settings[settingsOffset + 1u];
  if (!isSplatFinite(lowPass) || lowPass < 0.0 ||
      !isSplatFinite(supportSigma) || supportSigma <= 0.0) {
    return;
  }
  let projected = projectFrameGaussian(position, scale, rotation, opacity, lowPass, supportSigma);
  if (projected.unresolvedConic) {
    records[record + 7u] = 0x80000000u; // Negative-zero diagnostic, stored as exact bits.
    return;
  }
  if (projected.radius == 0.0) { return; }
  records[record] = bitcast<u32>(projected.mean.x);
  records[record + 1u] = bitcast<u32>(projected.mean.y);
  records[record + 2u] = bitcast<u32>(projected.depth);
  records[record + 3u] = bitcast<u32>(projected.conic.x);
  records[record + 4u] = bitcast<u32>(projected.conic.y);
  records[record + 5u] = bitcast<u32>(projected.conic.z);
  records[record + 6u] = bitcast<u32>(projected.amplitude);
  records[record + 7u] = bitcast<u32>(projected.radius);`
  });
}

function writeRecord(value: string): string {
  return Array.from(
    {length: GPU_SPLAT_FRAME_RECORD_STRIDE},
    (_, word) => `records[record + ${word}u] = ${value};`
  ).join('\n  ');
}

function createTileCountNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, frame, layout}: FrameNodeProps,
  rectangles: GraphDataView<'uint32x3'>,
  rowCounts: GraphDataView<'uint32'>,
  projectionLossRows: GraphDataView<'uint32'>,
  invalidRows: GraphDataView<'uint32'> | undefined
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-tile-count`,
    operation: OPERATION,
    variant: 'tile-count',
    bindings: [
      {...getWGSLKernelBinding('records', frame.records, 'read_write'), type: 'u32'},
      getWGSLKernelBinding('rectangles', rectangles, 'read_write'),
      getWGSLKernelBinding('rowCounts', rowCounts, 'read_write'),
      getWGSLKernelBinding('projectionLossRows', projectionLossRows, 'read_write'),
      ...(invalidRows ? [getWGSLKernelBinding('invalidRows', invalidRows, 'read_write')] : [])
    ],
    invocationCount: frame.rowCount,
    declarations: `override FRAME_WIDTH: u32;
override FRAME_HEIGHT: u32;
override FRAME_TILE_SIZE: u32;
override FRAME_TILE_COLUMNS: u32;
override FRAME_TILE_ROWS: u32;

${SPLAT_FRAME_ENDPOINT_WGSL}`,
    constants: {
      FRAME_WIDTH: frame.width,
      FRAME_HEIGHT: frame.height,
      FRAME_TILE_SIZE: frame.tileSize,
      FRAME_TILE_COLUMNS: layout.tileColumns,
      FRAME_TILE_ROWS: layout.tileRows
    },
    body: `let record = recordsOffset + index * ${GPU_SPLAT_FRAME_RECORD_STRIDE}u;
  let radiusWord = records[record + 7u];
  let radius = bitcast<f32>(radiusWord);
  projectionLossRows[projectionLossRowsOffset + index] = select(0u, 1u, radiusWord == 0x80000000u);
  rowCounts[rowCountsOffset + index] = 0u;
  ${
    invalidRows
      ? `// The projection marks input-invalid rows in the radius until this stage publishes it.
  invalidRows[invalidRowsOffset + index] = select(0u, 1u, radius < 0.0);
  if (radius < 0.0) { records[record + 7u] = 0u; }`
      : ''
  }
  if (radius <= 0.0) { return; }
  let mean = vec2f(bitcast<f32>(records[record]), bitcast<f32>(records[record + 1u]));
  let lower = vec2i(getFrameClippedEndpoint(mean.x, -radius, FRAME_WIDTH),
    getFrameClippedEndpoint(mean.y, -radius, FRAME_HEIGHT));
  let upper = vec2i(getFrameClippedEndpoint(mean.x, radius, FRAME_WIDTH),
    getFrameClippedEndpoint(mean.y, radius, FRAME_HEIGHT));
  if (any(upper < vec2i(0)) || any(lower >= vec2i(i32(FRAME_WIDTH), i32(FRAME_HEIGHT)))) {
    ${writeRecord('0u')}
    return;
  }
  let tileSize = vec2u(FRAME_TILE_SIZE);
  let minimum = vec2u(max(lower, vec2i(0))) / tileSize;
  let maximum = min(vec2u(upper) / tileSize, vec2u(FRAME_TILE_COLUMNS - 1u, FRAME_TILE_ROWS - 1u));
  let extent = maximum - minimum + vec2u(1u);
  let rectangle = rectanglesOffset + index * 3u;
  rectangles[rectangle] = minimum.x;
  rectangles[rectangle + 1u] = minimum.y;
  rectangles[rectangle + 2u] = extent.x;
  rowCounts[rowCountsOffset + index] = extent.x * extent.y;`
  });
}

function createFrameStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, frame}: FrameNodeProps,
  projectionLoss?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {status, rowCount, pairRows} = frame;
  const empty = rowCount === 0;
  return createWGSLKernelNode(graph, {
    id: `${id}-status`,
    operation: OPERATION,
    variant: 'status',
    bindings: [
      getWGSLKernelBinding('count', status.count, 'read_write'),
      getWGSLKernelBinding('requiredCount', status.requiredCount, empty ? 'read_write' : 'read'),
      getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
      ...(projectionLoss ? [getWGSLKernelBinding('projectionLoss', projectionLoss)] : []),
      ...(empty && status.invalidCount
        ? [getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write')]
        : [])
    ],
    invocationCount: 1,
    declarations: empty ? '' : 'override FRAME_PAIR_CAPACITY: u32;',
    constants: empty ? {} : {FRAME_PAIR_CAPACITY: pairRows.length},
    body: empty
      ? `count[countOffset] = 0u;
  requiredCount[requiredCountOffset] = 0u;
  overflow[overflowOffset] = 0u;
  ${status.invalidCount ? 'invalidCount[invalidCountOffset] = 0u;' : ''}`
      : `let required = requiredCount[requiredCountOffset];
  count[countOffset] = min(required, FRAME_PAIR_CAPACITY);
  overflow[overflowOffset] = select(0u, 1u, required > FRAME_PAIR_CAPACITY || projectionLoss[projectionLossOffset] != 0u);`
  });
}

function getSplatFramePairNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, frame, layout, workingPairCount}: FrameNodeProps,
  rectangles: GraphDataView<'uint32x3'>,
  rowOffsets: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const {tileCount, tileColumns} = layout;
  const createPairColumn = (name: string) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', workingPairCount);
  const tileKeys = createPairColumn('tile-keys');
  const depthKeys = createPairColumn('depth-keys');
  const indices = createPairColumn('pair-indices');
  const sourceRows = createPairColumn('source-rows');
  const expand = createWGSLKernelNode(graph, {
    id: `${id}-expand-pairs`,
    operation: OPERATION,
    variant: 'expand-pairs',
    bindings: [
      getWGSLKernelBinding('pairCount', frame.status.count),
      getWGSLKernelBinding('rectangles', rectangles),
      getWGSLKernelBinding('rowOffsets', rowOffsets),
      getWGSLKernelBinding('records', frame.records),
      getWGSLKernelBinding('tileKeys', tileKeys, 'read_write'),
      getWGSLKernelBinding('depthKeys', depthKeys, 'read_write'),
      getWGSLKernelBinding('indices', indices, 'read_write'),
      getWGSLKernelBinding('sourceRows', sourceRows, 'read_write')
    ],
    invocationCount: workingPairCount,
    constants: {
      FRAME_ROWS: frame.rowCount,
      FRAME_TILE_COLUMNS: tileColumns,
      FRAME_TILE_COUNT: tileCount
    },
    declarations: `${GET_ORDERED_KEY_WGSL}
${getBinarySearchWGSL('rowOffsets')}
override FRAME_ROWS: u32;
override FRAME_TILE_COLUMNS: u32;
override FRAME_TILE_COUNT: u32;`,
    body: `indices[indicesOffset + index] = index;
  if (index >= pairCount[pairCountOffset]) {
    tileKeys[tileKeysOffset + index] = FRAME_TILE_COUNT;
    depthKeys[depthKeysOffset + index] = 0xffffffffu;
    sourceRows[sourceRowsOffset + index] = 0u;
    return;
  }
  // The last row starting at or before the slot owns it. Upper bound also skips
  // repeated offsets from zero-count rows that precede a nonempty row.
  let row = upperBoundRowOffsets(0u, FRAME_ROWS, index) - 1u;
  let localSlot = index - rowOffsets[rowOffsetsOffset + row];
  let rectangle = rectanglesOffset + row * 3u;
  let columns = rectangles[rectangle + 2u];
  let tileX = rectangles[rectangle] + localSlot % columns;
  let tileY = rectangles[rectangle + 1u] + localSlot / columns;
  let depth = records[recordsOffset + row * ${GPU_SPLAT_FRAME_RECORD_STRIDE}u + 2u];
  // Use one key for both signed zeros, so they tie numerically and retain row order.
  let isZero = (bitcast<u32>(depth) & 0x7fffffffu) == 0u;
  depthKeys[depthKeysOffset + index] = select(getOrderedKey(depth), 0x80000000u, isZero);
  tileKeys[tileKeysOffset + index] = tileY * FRAME_TILE_COLUMNS + tileX;
  sourceRows[sourceRowsOffset + index] = row;`
  });
  const sorted = createStableLexicographicIndexSortNodes(graph, {
    id: `${id}-pair-sort`,
    operation: OPERATION,
    indices,
    indicesAreIdentity: true,
    keys: [{view: tileKeys, keyBits: 32 - Math.clz32(tileCount)}, {view: depthKeys}]
  });
  return [
    expand,
    ...sorted.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-publish-pairs`,
      operation: OPERATION,
      variant: 'publish-pairs',
      bindings: [
        getWGSLKernelBinding('count', frame.status.count),
        getWGSLKernelBinding('sortedIndices', sorted.sortedIndices),
        getWGSLKernelBinding('sourceRows', sourceRows),
        getWGSLKernelBinding('pairRows', frame.pairRows, 'read_write')
      ],
      invocationCount: workingPairCount,
      body: `if (index < count[countOffset]) {
    let sourceIndex = sortedIndices[sortedIndicesOffset + index];
    pairRows[pairRowsOffset + index] = sourceRows[sourceRowsOffset + sourceIndex];
  }`
    }),
    createSortedSegmentOffsetsNode(graph, {
      id: `${id}-tile-offsets`,
      operation: OPERATION,
      segmentCount: tileCount,
      sortedKeys: sorted.sortedPrimaryKeys,
      segmentOffsets: frame.tileOffsets
    })
  ];
}
