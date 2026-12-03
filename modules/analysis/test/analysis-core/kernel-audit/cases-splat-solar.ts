// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatRelight,
  GPUSplatSolarExposure,
  GPU_SPLAT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS,
  GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH,
  GPU_SPLAT_RELIGHT_MAXIMUM_ROWS,
  GPU_SPLAT_RELIGHT_PARAMETER_LENGTH,
  GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS,
  GPU_SPLAT_SOLAR_EXPOSURE_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import {GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS} from '../../../src/splat-analysis/operations/splat-voxel-grid';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const exportName = 'GPUSplatSolarExposure';

type SolarAuditShape = {
  dimensions: [number, number, number];
  targets: number;
  directions: number;
  sceneRows: number;
  pairCapacity?: number;
  maximumRayCells: number;
  maximumCellSplats: number;
  maximumBindings: boolean;
};

function buildSolar(context: KernelAuditContext, overrides: Partial<SolarAuditShape> = {}) {
  const {graph, view, construct, maximumRows} = context;
  const {
    dimensions,
    targets,
    directions,
    sceneRows,
    pairCapacity,
    maximumRayCells,
    maximumCellSplats,
    maximumBindings
  }: SolarAuditShape = {
    dimensions: [2, 2, 2],
    targets: 2,
    directions: 3,
    sceneRows: 2,
    maximumRayCells: GPU_SPLAT_MAXIMUM_RAY_CELLS,
    maximumCellSplats: GPU_SPLAT_MAXIMUM_CELL_SPLATS,
    maximumBindings: false,
    ...overrides
  };
  graph.add(
    construct(GPUSplatSolarExposure, {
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
        sceneRows: view('uint32', pairCapacity ?? (maximumBindings ? maximumRows(4) : 4)),
        status: {
          count: view('uint32', 1),
          requiredCount: view('uint32', 1),
          overflow: view('uint32', 1),
          candidateOverflow: view('uint32', 1),
          complete: view('uint32', 1),
          unresolvedCount: view('uint32', 1)
        }
      },
      targets: view('float32x3', targets),
      normals: view('float32x3', targets),
      sunDirections: view('float32x4', directions),
      directionCount: directions,
      parameters: view('float32', GPU_SPLAT_SOLAR_EXPOSURE_PARAMETER_LENGTH),
      maximumRayCells,
      maximumCellSplats,
      output: {
        exposures: view('float32', targets),
        unobstructedExposures: view('float32', targets),
        sunlitWeights: view('float32', targets),
        validity: view('uint32', targets),
        targetStatus: view('uint32', targets),
        status: {
          candidateOverflow: view('uint32', 1),
          invalidCount: view('uint32', 1)
        }
      }
    })
  );
}

/** Maximal solar pair and scene shapes, with a refusal just above every applicable cap. */
export const SPLAT_SOLAR_CASES: KernelAuditCase[] = [
  {
    exportName,
    name: 'maximal directions, pairs, grid axis and pair binding',
    build: context =>
      buildSolar(context, {
        directions: GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS,
        targets: GPU_SPLAT_MAXIMUM_RAY_COUNT / GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS,
        sceneRows: GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS,
        dimensions: [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS, 4095, 1],
        maximumBindings: true
      })
  },
  {
    exportName,
    name: 'maximal targets and CSR offset binding',
    build: context =>
      buildSolar(context, {
        directions: 1,
        targets: GPU_SPLAT_MAXIMUM_RAY_COUNT,
        dimensions: [31, 601, 1801]
      })
  },
  {
    exportName: 'GPUSplatRelight',
    name: 'material at the row cap with both visibility ports and all status inputs',
    build: ({graph, construct, view}) => {
      const rowCount = GPU_SPLAT_RELIGHT_MAXIMUM_ROWS;
      const inputStatus = () => ({
        candidateOverflow: view('uint32', 1),
        complete: view('uint32', 1),
        approximation: view('uint32', 1),
        invalidCount: view('uint32', 1)
      });
      graph.add(
        construct(GPUSplatRelight, {
          positions: view('float32x3', rowCount),
          normals: view('float32x3', rowCount),
          albedo: view('float32x4', rowCount),
          roughness: view('float32', rowCount),
          metallic: view('float32', rowCount),
          mask: view('uint32', rowCount),
          normalStatus: inputStatus(),
          solarExposure: {
            exposures: view('float32', rowCount),
            validity: view('uint32', rowCount),
            status: inputStatus()
          },
          skyView: {
            skyViewFactors: view('float32', rowCount),
            validity: view('uint32', rowCount),
            status: inputStatus()
          },
          parameters: view('float32', GPU_SPLAT_RELIGHT_PARAMETER_LENGTH),
          output: {
            colors: view('float32x4', rowCount),
            validity: view('uint32', rowCount),
            status: {
              approximation: view('uint32', 1),
              candidateOverflow: view('uint32', 1),
              inputIncomplete: view('uint32', 1),
              invalidCount: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName,
    name: 'direction count one above cap',
    build: context =>
      buildSolar(context, {directions: GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS + 1})
  },
  {
    exportName,
    name: 'target-direction count one above cap',
    build: context => buildSolar(context, {directions: 1, targets: GPU_SPLAT_MAXIMUM_RAY_COUNT + 1})
  },
  {
    exportName,
    name: 'ray cells one above cap',
    build: context => buildSolar(context, {maximumRayCells: GPU_SPLAT_MAXIMUM_RAY_CELLS + 1})
  },
  {
    exportName,
    name: 'cell list one above cap',
    build: context => buildSolar(context, {maximumCellSplats: GPU_SPLAT_MAXIMUM_CELL_SPLATS + 1})
  },
  {
    exportName,
    name: 'scene rows one above cap',
    build: context => buildSolar(context, {sceneRows: GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1})
  },
  {
    exportName,
    name: 'grid axis one above cap',
    build: context =>
      buildSolar(context, {dimensions: [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS + 1, 1, 1]})
  },
  {
    exportName,
    name: 'grid volume one above cap',
    build: context => buildSolar(context, {dimensions: [33, 251, 4051]})
  },
  {
    exportName: exportName,
    name: 'CSR offset sentinel one word above the core binding limit',
    build: context =>
      buildSolar(context, {
        dimensions: [8192, 4096, 1],
        sceneRows: 1,
        pairCapacity: 1,
        targets: 1,
        directions: 1
      })
  }
];
