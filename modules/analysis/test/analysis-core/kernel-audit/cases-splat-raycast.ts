// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatRaycast,
  GPUSplatDepthCamera,
  GPU_SPLAT_DEPTH_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_RAYCAST_PARAMETER_LENGTH,
  GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import {
  GPU_SPLAT_MAXIMUM_CELL_RESPONSES,
  GPU_SPLAT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS
} from '../../../src/splat-analysis/operations/splat-ray-walk-nodes';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const exportName = 'GPUSplatRaycast';
type Shape = {
  dimensions: readonly [number, number, number];
  rays: number;
  sceneRows: number;
  pairCapacity?: number;
  maximumRayCells: number;
  maximumCellSplats: number;
  maximumCellResponses: number;
};

function buildRaycast(
  context: KernelAuditContext,
  overrides: Partial<Shape> = {},
  maximal = false
) {
  const {graph, view, construct, maximumRows} = context;
  const {
    dimensions,
    rays,
    sceneRows,
    pairCapacity,
    maximumRayCells,
    maximumCellSplats,
    maximumCellResponses
  }: Shape = {
    dimensions: maximal ? [8192, 4095, 1] : [4, 4, 4],
    rays: maximal ? GPU_SPLAT_MAXIMUM_RAY_COUNT : 16,
    sceneRows: maximal ? GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS : 16,
    maximumRayCells: GPU_SPLAT_MAXIMUM_RAY_CELLS,
    maximumCellSplats: GPU_SPLAT_MAXIMUM_CELL_SPLATS,
    maximumCellResponses: GPU_SPLAT_MAXIMUM_CELL_RESPONSES,
    ...overrides
  };
  const gridStatus = {
    count: view('uint32', 1),
    requiredCount: view('uint32', 1),
    overflow: view('uint32', 1),
    candidateOverflow: view('uint32', 1),
    complete: view('uint32', 1),
    unresolvedCount: view('uint32', 1),
    invalidCount: view('uint32', 1)
  };
  graph.add(
    construct(GPUSplatRaycast, {
      scene: {
        positions: view('float32x3', sceneRows),
        scales: view('float32x3', sceneRows),
        rotations: view('float32x4', sceneRows),
        opacities: view('float32', sceneRows),
        mask: view('uint32', sceneRows)
      },
      rayGrid: {
        rowCount: sceneRows,
        dimensions,
        parameters: view('float32', GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH),
        cellOffsets: view('uint32', dimensions.reduce((product, axis) => product * axis, 1) + 1),
        sceneRows: view('uint32', pairCapacity ?? (maximal ? maximumRows(4) : 16)),
        status: gridStatus
      },
      maximumRayCells,
      maximumCellSplats,
      maximumCellResponses,
      origins: view('float32x3', rays),
      directions: view('float32x3', rays),
      segments: view('float32x2', rays),
      parameters: view('float32', GPU_SPLAT_RAYCAST_PARAMETER_LENGTH),
      output: {
        transmittances: view('float32', rays),
        opacities: view('float32', rays),
        hitDistances: view('float32', rays),
        hitRows: view('uint32', rays),
        hitPositions: view('float32x3', rays),
        hitNormals: view('float32x3', rays),
        densityIntegrals: view('float32', rays),
        rowStatus: view('uint32', rays),
        status: {candidateOverflow: view('uint32', 1)}
      }
    })
  );
}

/** Maximal ray batches and ordered walks, with companion shape and capacity rejections. */
export const SPLAT_RAYCAST_CASES: KernelAuditCase[] = [
  ...[
    {
      name: 'maximal ray batch with all measurement and status bindings',
      rayCount: GPU_SPLAT_MAXIMUM_RAY_COUNT
    },
    {name: 'empty ray batch with status bindings only', rayCount: 0}
  ].map(
    ({name, rayCount}): KernelAuditCase => ({
      exportName: 'GPUSplatDepthCamera',
      name,
      build: ({graph, view, construct}) => {
        graph.add(
          construct(GPUSplatDepthCamera, {
            directions: view('float32x3', rayCount),
            cameraForward: rayCount > 0 ? view('float32x3', 1) : undefined,
            raycast: {
              hitDistances: view('float32', rayCount),
              hitNormals: view('float32x3', rayCount),
              rowStatus: view('uint32', rayCount),
              status: {candidateOverflow: view('uint32', 1)}
            },
            parameters: view('uint32', GPU_SPLAT_DEPTH_CAMERA_PARAMETER_LENGTH),
            output: {
              range: view('float32', rayCount),
              axialDepth: rayCount > 0 ? view('float32', rayCount) : undefined,
              incidenceAngle: view('float32', rayCount),
              validity: view('uint32', rayCount),
              status: {candidateOverflow: view('uint32', 1), complete: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  {
    exportName,
    name: 'maximal batch, grid axis and pair binding',
    build: context => buildRaycast(context, {}, true)
  },
  {
    exportName,
    name: 'maximal CSR offset binding',
    build: context => buildRaycast(context, {dimensions: [31, 601, 1801]}, true)
  },
  {
    exportName,
    name: 'ray cells one above cap',
    build: context => buildRaycast(context, {maximumRayCells: GPU_SPLAT_MAXIMUM_RAY_CELLS + 1})
  },
  {
    exportName,
    name: 'cell list one above cap',
    build: context => buildRaycast(context, {maximumCellSplats: GPU_SPLAT_MAXIMUM_CELL_SPLATS + 1})
  },
  {
    exportName,
    name: 'ordered responses one above cap',
    build: context =>
      buildRaycast(context, {maximumCellResponses: GPU_SPLAT_MAXIMUM_CELL_RESPONSES + 1})
  },
  {
    exportName,
    name: 'ray count one above cap',
    build: context => buildRaycast(context, {rays: GPU_SPLAT_MAXIMUM_RAY_COUNT + 1})
  },
  {
    exportName,
    name: 'scene rows one above cap',
    build: context => buildRaycast(context, {sceneRows: GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1})
  },
  {
    exportName,
    name: 'grid axis one above cap',
    build: context => buildRaycast(context, {dimensions: [8193, 1, 1]})
  },
  {
    exportName,
    name: 'grid volume one above cap',
    build: context => buildRaycast(context, {dimensions: [33, 251, 4051]})
  },
  {
    exportName: exportName,
    name: 'CSR offset sentinel one word above the core binding limit',
    build: context =>
      buildRaycast(context, {dimensions: [8192, 4096, 1], sceneRows: 1, pairCapacity: 1, rays: 1})
  }
];
