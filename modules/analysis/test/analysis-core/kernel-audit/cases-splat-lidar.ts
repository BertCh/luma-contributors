// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatSimulateLiDAR,
  GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH,
  GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH,
  type GPUSplatLiDARPatternProps
} from '@luma-contributors/analysis/splat-analysis';
import {
  GPU_SPLAT_MAXIMUM_CELL_RESPONSES,
  GPU_SPLAT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS
} from '../../../src/splat-analysis/operations/splat-ray-walk-nodes';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const EXPORT_NAME = 'GPUSplatSimulateLiDAR';
type ScanShape = Exclude<GPUSplatLiDARPatternProps, {pattern: 'directions'}>;
type Shape = {
  dimensions: readonly [number, number, number];
  rays: number;
  sceneRows: number;
  pairCapacity?: number;
  maximumRayCells: number;
  maximumCellSplats: number;
  maximumCellResponses: number;
  scan?: ScanShape;
};

function buildLidar(context: KernelAuditContext, overrides: Partial<Shape> = {}, maximal = false) {
  const {graph, view, construct, maximumRows} = context;
  const shape: Shape = {
    dimensions: maximal ? [8192, 4095, 1] : [4, 4, 4],
    rays: maximal ? GPU_SPLAT_MAXIMUM_RAY_COUNT : 16,
    sceneRows: maximal ? GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS : 16,
    maximumRayCells: GPU_SPLAT_MAXIMUM_RAY_CELLS,
    maximumCellSplats: GPU_SPLAT_MAXIMUM_CELL_SPLATS,
    maximumCellResponses: GPU_SPLAT_MAXIMUM_CELL_RESPONSES,
    ...overrides
  };
  const {dimensions, rays, sceneRows, scan, pairCapacity} = shape;
  const scalar = () => view('uint32', 1);
  const gridStatus = {
    count: scalar(),
    requiredCount: scalar(),
    overflow: scalar(),
    candidateOverflow: scalar(),
    complete: scalar(),
    unresolvedCount: scalar(),
    invalidCount: scalar()
  };
  graph.add(
    construct(GPUSplatSimulateLiDAR, {
      ...(scan ?? {pattern: 'directions', directions: view('float32x3', rays)}),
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
        cellOffsets: view('uint32', dimensions[0] * dimensions[1] * dimensions[2] + 1),
        sceneRows: view('uint32', pairCapacity ?? (maximal ? maximumRows(4) : 16)),
        status: gridStatus
      },
      parameters: view('float32', GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH),
      maximumRayCells: shape.maximumRayCells,
      maximumCellSplats: shape.maximumCellSplats,
      maximumCellResponses: shape.maximumCellResponses,
      noise: maximal,
      output: {
        ranges: view('float32', rays),
        positions: view('float32x3', rays),
        intensities: view('float32', rays),
        returnCounts: view('uint32', rays),
        validity: view('uint32', rays),
        sourceRows: view('uint32', rays),
        lastRanges: view('float32', rays),
        lastPositions: view('float32x3', rays),
        lastSourceRows: view('uint32', rays),
        status: {firstReturnCount: scalar(), candidateOverflow: scalar()}
      }
    })
  );
}

/** Peak accepted LiDAR storage and traversal shapes with noise enabled, plus capacity rejections. */
export const SPLAT_LIDAR_CASES: KernelAuditCase[] = [
  {
    exportName: EXPORT_NAME,
    name: 'maximal batch, scene and grid axis',
    build: context => buildLidar(context, {}, true)
  },
  {
    exportName: EXPORT_NAME,
    name: 'maximal raster batch and CSR binding',
    build: context =>
      buildLidar(
        context,
        {dimensions: [31, 601, 1801], scan: {pattern: 'raster', width: 2048, height: 1024}},
        true
      )
  },
  {
    exportName: EXPORT_NAME,
    name: 'maximal spinning batch',
    build: context =>
      buildLidar(
        context,
        {
          scan: {
            pattern: 'spinning',
            channelCount: 1,
            azimuthStepCount: GPU_SPLAT_MAXIMUM_RAY_COUNT
          }
        },
        true
      )
  },
  {
    exportName: EXPORT_NAME,
    name: 'ray cells one above cap',
    build: context => buildLidar(context, {maximumRayCells: GPU_SPLAT_MAXIMUM_RAY_CELLS + 1})
  },
  {
    exportName: EXPORT_NAME,
    name: 'cell list one above cap',
    build: context => buildLidar(context, {maximumCellSplats: GPU_SPLAT_MAXIMUM_CELL_SPLATS + 1})
  },
  {
    exportName: EXPORT_NAME,
    name: 'ordered responses one above cap',
    build: context =>
      buildLidar(context, {maximumCellResponses: GPU_SPLAT_MAXIMUM_CELL_RESPONSES + 1})
  },
  {
    exportName: EXPORT_NAME,
    name: 'ray count one above cap',
    build: context => buildLidar(context, {rays: GPU_SPLAT_MAXIMUM_RAY_COUNT + 1})
  },
  {
    exportName: EXPORT_NAME,
    name: 'scene rows one above cap',
    build: context => buildLidar(context, {sceneRows: GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1})
  },
  {
    exportName: EXPORT_NAME,
    name: 'grid axis one above cap',
    build: context => buildLidar(context, {dimensions: [8193, 1, 1]})
  },
  {
    exportName: EXPORT_NAME,
    name: 'grid volume one above cap',
    build: context => buildLidar(context, {dimensions: [33, 251, 4051]})
  },
  {
    exportName: EXPORT_NAME,
    name: 'channelCount one above cap',
    build: context =>
      buildLidar(context, {
        scan: {
          pattern: 'spinning',
          channelCount: GPU_SPLAT_MAXIMUM_RAY_COUNT + 1,
          azimuthStepCount: 1
        }
      })
  },
  {
    exportName: EXPORT_NAME,
    name: 'azimuthStepCount one above cap',
    build: context =>
      buildLidar(context, {
        scan: {
          pattern: 'spinning',
          channelCount: 1,
          azimuthStepCount: GPU_SPLAT_MAXIMUM_RAY_COUNT + 1
        }
      })
  },
  {
    exportName: EXPORT_NAME,
    name: 'width one above cap',
    build: context =>
      buildLidar(context, {
        scan: {pattern: 'raster', width: GPU_SPLAT_MAXIMUM_RAY_COUNT + 1, height: 1}
      })
  },
  {
    exportName: EXPORT_NAME,
    name: 'height one above cap',
    build: context =>
      buildLidar(context, {
        scan: {pattern: 'raster', width: 1, height: GPU_SPLAT_MAXIMUM_RAY_COUNT + 1}
      })
  },
  {
    exportName: EXPORT_NAME,
    name: 'CSR offset sentinel one word above the core binding limit',
    build: context =>
      buildLidar(context, {dimensions: [8192, 4096, 1], sceneRows: 1, pairCapacity: 1, rays: 1})
  }
];
