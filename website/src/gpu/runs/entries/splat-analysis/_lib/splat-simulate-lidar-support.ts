// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatRayGridParameterValues,
  GPUSplatRayGrid,
  validateSplatRayGridQueryCompatibility,
  type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraphCPUCondition} from '@luma.gl/graph/gpu-core';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import {addSplatDisplayKernel} from './display';
import {allocateSplatStatus, getSplatMapGrid} from './graph';
import {getWorldOfMap, type SplatSceneData} from './scene';

const CELL_SIZE = 26;
const HORIZONTAL_PADDING = 88;
const VERTICAL_PADDING = 32;
const PAIR_CAPACITY_PER_ROW = 16;

const RANGE_LIMITS = [50, 150, 400] as const;
export const LIDAR_RANGE_KEY = [
  {label: `<${RANGE_LIMITS[0]} m`, swatch: 3},
  {label: `${RANGE_LIMITS[0]}–<${RANGE_LIMITS[1]} m`, swatch: 0},
  {label: `${RANGE_LIMITS[1]}–<${RANGE_LIMITS[2]} m`, swatch: 1},
  {label: `${RANGE_LIMITS[2]} m+`, swatch: 6}
] as const;

/** Background from the ground heights and hut centres used to generate the input splats. */
export function createLiDARContext(data: SplatSceneData, aspect: number) {
  // Use the exact canvas extent for drawing. The scene data and ray grid keep their own bounds.
  const halfEast = data.extent.halfNorth * aspect;
  const map = {...data, extent: {...data.extent, halfEast}};
  const grid = getSplatMapGrid(map, 96);
  const cellWidth = (2 * halfEast) / grid.width;
  const elevations = Float32Array.from({length: grid.width * grid.height}, (_, index) =>
    data.getGroundElevation(
      grid.westEdge + ((index % grid.width) + 0.5) * cellWidth,
      grid.northEdge - (Math.floor(index / grid.width) + 0.5) * grid.cellSize
    )
  );
  const huts = Float32Array.from(data.huts.flatMap(hut => getWorldOfMap(map, ...hut)));
  return {map, grid, elevations, huts};
}

/** Index static Gaussian support on the first submission of this graph. */
export function addLiDARRayGrid(
  builder: RunBuilder,
  scene: GPUSplatScene,
  {extent: {halfEast, halfNorth, bottom, top}}: SplatSceneData
) {
  const rowCount = scene.positions.length;
  validateSplatRayGridQueryCompatibility(rowCount);
  // Include support past the map edges and hold scenery on narrow canvases.
  const gridHalfEast = Math.max(420, halfEast + HORIZONTAL_PADDING);
  const gridHalfNorth = halfNorth + HORIZONTAL_PADDING;
  const origin = [-gridHalfEast, -gridHalfNorth, bottom - VERTICAL_PADDING] as const;
  const dimensions = [
    Math.ceil((2 * gridHalfEast) / CELL_SIZE),
    Math.ceil((2 * gridHalfNorth) / CELL_SIZE),
    Math.ceil((top - bottom + 2 * VERTICAL_PADDING) / CELL_SIZE)
  ] as const;
  const [columns, rows, layers] = dimensions;
  const cellOffsets = builder.allocate('ray-cell-offsets', 'uint32', columns * rows * layers + 1);
  const sceneRows = builder.allocate('ray-scene-rows', 'uint32', rowCount * PAIR_CAPACITY_PER_ROW);
  const settings = builder.upload(
    'ray-grid-settings',
    'float32',
    getGPUSplatRayGridParameterValues({origin, cellSize: CELL_SIZE})
  );
  const status = allocateSplatStatus(builder, 'ray-grid', [
    'count',
    'requiredCount',
    'overflow',
    'candidateOverflow',
    'unresolvedCount',
    'complete'
  ]);
  const grid = new GPUSplatRayGrid({
    scene,
    dimensions,
    maximumRowCells: 64,
    parameters: settings.view,
    output: {cellOffsets: cellOffsets.view, sceneRows: sceneRows.view, status: status.views}
  });
  // Every grid result is caller-owned and stays available when its producer is skipped.
  let frameCount = 0;
  const condition: GPUCommandGraphCPUCondition<void> = {
    id: 'lidar-first-submission',
    source: 'cpu',
    evaluate: () => frameCount === 1
  };
  builder.graph.add(grid.getCommandNodes(builder.graph).map(node => ({...node, condition})));
  return {
    port: grid.port,
    beginFrame() {
      frameCount++;
    }
  };
}

/** Display color index from the scanner's own range, with an open-ended far band. */
export function addLiDARRangeBands(
  builder: RunBuilder,
  ranges: RunBuffer<'float32'>,
  validity: RunBuffer<'uint32'>
) {
  const bands = builder.allocate('return-range-bands', 'uint32', ranges.length);
  addSplatDisplayKernel(builder, {
    id: 'lidar-range-colors',
    count: ranges.length,
    bindings: {
      ranges: {buffer: ranges, type: 'f32', access: 'read'},
      validity: {buffer: validity, type: 'u32', access: 'read'},
      bands: {buffer: bands, type: 'u32', access: 'read_write'}
    },
    body: `if (validity[validityOffset + index] == 0u) {
      bands[bandsOffset + index] = 0xffffffffu;
      return;
    }
    let distanceAlongBeam = ranges[rangesOffset + index];
    bands[bandsOffset + index] = ${RANGE_LIMITS.map(
      limit => `u32(distanceAlongBeam >= ${limit}.0)`
    ).join(' + ')};`
  });
  return bands;
}
