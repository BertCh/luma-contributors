// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatRayGridParameterValues,
  GPUSplatRayGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuilder} from '../../../define-run';
import {allocateSplatStatus, type UploadedSplatScene} from './graph';
import type {SplatSceneData} from './scene';

const PADDING = 40;

/** Index the padded survey bounds, including the fixed forest patches in a narrow viewport. */
export function addSceneRayGrid(
  builder: RunBuilder,
  data: SplatSceneData,
  scene: UploadedSplatScene['scene'],
  cellSize: number,
  pairsPerRow: number,
  shouldBuildIndex?: () => boolean
) {
  const {halfNorth, bottom, top} = data.extent;
  const halfEast = Math.max(data.extent.halfEast, 400);
  const origin = [-halfEast - PADDING, -halfNorth - PADDING, bottom - PADDING] as const;
  const dimensions = [
    Math.ceil((2 * halfEast + 2 * PADDING) / cellSize),
    Math.ceil((2 * halfNorth + 2 * PADDING) / cellSize),
    Math.ceil((top - bottom + 2 * PADDING) / cellSize)
  ] as const;
  const [columns, rows, levels] = dimensions;
  const pairCapacity = data.count * pairsPerRow;
  const settings = builder.upload(
    'ray-grid-settings',
    'float32',
    getGPUSplatRayGridParameterValues({origin, cellSize})
  );
  const cellOffsets = builder.allocate('ray-grid-offsets', 'uint32', columns * rows * levels + 1);
  const sceneRows = builder.allocate('ray-grid-pairs', 'uint32', pairCapacity);
  const status = allocateSplatStatus(builder, 'ray-grid', [
    'count',
    'requiredCount',
    'overflow',
    'candidateOverflow'
  ]);
  const grid = new GPUSplatRayGrid({
    scene,
    dimensions,
    parameters: settings.view,
    maximumRowCells: 64,
    output: {cellOffsets: cellOffsets.view, sceneRows: sceneRows.view, status: status.views}
  });
  if (shouldBuildIndex) {
    // Raycast keeps the scene and settings fixed. Its imported CSR and status buffers persist
    // across graph replays, so only the first submission of each build needs these commands.
    builder.graph.add({
      getCommandNodes: graph =>
        grid.getCommandNodes(graph).map(node => ({
          ...node,
          condition: {id: 'initialize-ray-grid', source: 'cpu', evaluate: shouldBuildIndex}
        }))
    });
  } else {
    builder.graph.add(grid);
  }
  return {
    port: grid.port,
    cellOffsets,
    cellSize,
    dimensions,
    origin,
    pairCapacity,
    status: status.buffers,
    writeSupportSigma(supportSigma: number) {
      settings.write(getGPUSplatRayGridParameterValues({origin, cellSize, supportSigma}));
    }
  };
}
