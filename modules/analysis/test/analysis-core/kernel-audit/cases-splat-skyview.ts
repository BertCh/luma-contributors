// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatSkyViewFactor,
  GPU_SPLAT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS,
  GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH,
  GPU_SPLAT_SKY_VIEW_FACTOR_PARAMETER_LENGTH,
  GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT,
  GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT
} from '@luma-contributors/analysis/splat-analysis';
import {
  getDeclaredNodes,
  type KernelAuditCase,
  type KernelAuditContext
} from './kernel-audit-context';

const exportName = 'GPUSplatSkyViewFactor';

type Shape = {
  dimensions: readonly [number, number, number];
  targetCount: number;
  directionCount: number;
  sectorCount: number;
  sceneRows: number;
  pairCapacity?: number;
  maximumRayCells: number;
  maximumCellSplats: number;
  withNormals: boolean;
  liveParameters: boolean;
  withUpstreamInvalidCount: boolean;
};

function buildSkyView(
  context: KernelAuditContext,
  overrides: Partial<Shape> = {},
  maximal = false
) {
  const {graph, view, construct, maximumRows} = context;
  const {
    dimensions,
    targetCount,
    directionCount,
    sectorCount,
    sceneRows,
    pairCapacity,
    maximumRayCells,
    maximumCellSplats,
    withNormals,
    liveParameters,
    withUpstreamInvalidCount
  }: Shape = {
    dimensions: maximal ? [8192, 4095, 1] : [4, 4, 4],
    targetCount: maximal
      ? GPU_SPLAT_MAXIMUM_RAY_COUNT / GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT
      : 2,
    directionCount: GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT,
    sectorCount: GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT,
    sceneRows: maximal ? GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS : 2,
    maximumRayCells: GPU_SPLAT_MAXIMUM_RAY_CELLS,
    maximumCellSplats: GPU_SPLAT_MAXIMUM_CELL_SPLATS,
    withNormals: true,
    liveParameters: true,
    withUpstreamInvalidCount: true,
    ...overrides
  };
  graph.add(
    construct(GPUSplatSkyViewFactor, {
      scene: {
        positions: view('float32x3', sceneRows),
        scales: view('float32x3', sceneRows),
        rotations: view('float32x4', sceneRows),
        opacities: view('float32', sceneRows),
        mask: view('uint32', sceneRows)
      },
      rayGrid: {
        dimensions,
        rowCount: sceneRows,
        parameters: view('float32', GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH),
        cellOffsets: view('uint32', dimensions.reduce((product, axis) => product * axis, 1) + 1),
        sceneRows: view('uint32', pairCapacity ?? (maximal ? maximumRows(4) : 16)),
        status: {
          count: view('uint32', 1),
          requiredCount: view('uint32', 1),
          overflow: view('uint32', 1),
          ...(withUpstreamInvalidCount ? {invalidCount: view('uint32', 1)} : {}),
          complete: view('uint32', 1),
          candidateOverflow: view('uint32', 1),
          unresolvedCount: view('uint32', 1)
        }
      },
      targets: view('float32x3', targetCount),
      normals: withNormals ? view('float32x3', targetCount) : undefined,
      parameters: liveParameters
        ? view('float32', GPU_SPLAT_SKY_VIEW_FACTOR_PARAMETER_LENGTH)
        : undefined,
      maximumRayCells,
      maximumCellSplats,
      directionCount,
      sectorCount,
      output: {
        skyViewFactors: view('float32', targetCount),
        openness: view('float32', targetCount * sectorCount),
        validity: view('uint32', targetCount),
        targetStatus: view('uint32', targetCount),
        status: {
          candidateOverflow: view('uint32', 1),
          invalidCount: view('uint32', 1),
          approximation: view('uint32', 1)
        }
      }
    })
  );
}

/** Maximal sky-view and inherited ray-walk shapes, with refusal and classification companions. */
export const SPLAT_SKYVIEW_CASES: KernelAuditCase[] = [
  {
    exportName,
    name: 'maximal sky views, ray batch and grid axis',
    build: context => buildSkyView(context, {}, true)
  },
  {
    exportName,
    name: 'maximal CSR offset storage',
    build: context => buildSkyView(context, {dimensions: [31, 601, 1801]}, true)
  },
  {
    exportName,
    name: 'empty scene with staged settings and default normal',
    build: context =>
      buildSkyView(context, {sceneRows: 0, withNormals: false, liveParameters: false})
  },
  {
    exportName,
    name: 'directions one above cap',
    build: context =>
      buildSkyView(context, {directionCount: GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT + 1})
  },
  {
    exportName,
    name: 'sectors one above cap',
    build: context =>
      buildSkyView(context, {sectorCount: GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT + 1})
  },
  {
    exportName,
    name: 'pairs one above cap',
    build: context =>
      buildSkyView(context, {
        targetCount: GPU_SPLAT_MAXIMUM_RAY_COUNT + 1,
        directionCount: 1,
        sectorCount: 1
      })
  },
  {
    exportName,
    name: 'ray cells one above cap',
    build: context => buildSkyView(context, {maximumRayCells: GPU_SPLAT_MAXIMUM_RAY_CELLS + 1})
  },
  {
    exportName,
    name: 'cell candidates one above cap',
    build: context => buildSkyView(context, {maximumCellSplats: GPU_SPLAT_MAXIMUM_CELL_SPLATS + 1})
  },
  {
    exportName,
    name: 'scene rows one above cap',
    build: context => buildSkyView(context, {sceneRows: GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1})
  },
  {
    exportName,
    name: 'grid axis one above cap',
    build: context => buildSkyView(context, {dimensions: [8193, 1, 1]})
  },
  {
    exportName,
    name: 'grid volume one above cap',
    build: context => buildSkyView(context, {dimensions: [33, 251, 4051]})
  },
  {
    exportName: 'GPUSplatSkyViewFactor',
    name: 'maximal targets at one direction and sector',
    build: context =>
      buildSkyView(
        context,
        {targetCount: GPU_SPLAT_MAXIMUM_RAY_COUNT, directionCount: 1, sectorCount: 1},
        true
      )
  },
  {
    exportName: 'GPUSplatSkyViewFactor',
    name: 'maximum openness output binding',
    build: context =>
      buildSkyView(
        context,
        {
          targetCount: context.maximumRows(4 * GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT),
          directionCount: 1
        },
        true
      )
  },
  {
    exportName: 'GPUSplatSkyViewFactor',
    name: 'one target above the openness output binding',
    build: context =>
      buildSkyView(context, {
        targetCount: context.maximumRows(4 * GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT) + 1,
        directionCount: 1
      })
  },
  {
    exportName: exportName,
    name: 'CSR offset sentinel one word above the core binding limit',
    build: context =>
      buildSkyView(context, {
        dimensions: [8192, 4096, 1],
        sceneRows: 1,
        pairCapacity: 1,
        targetCount: 1,
        directionCount: 1
      })
  },
  {
    exportName: exportName,
    name: 'maximal masked scene classifies rows without upstream invalid count',
    build: context => {
      buildSkyView(context, {withUpstreamInvalidCount: false}, true);
      // The common audit records every declared shader. Require the fallback node in this fixture.
      const classifier = getDeclaredNodes(context).some(node => {
        const {id, compile} = node as {id: string; compile?: unknown};
        return id === 'gpu-splat-sky-view-factor-classify-scene' && typeof compile === 'function';
      });
      if (!classifier) throw new Error('Expected the sky-view scene classification kernel');
    }
  }
];
