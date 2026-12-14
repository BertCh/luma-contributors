// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUSplatWalkableSurfaceParameterValues,
  GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH,
  type GPUSplatWalkableSurfaceProps
} from '@luma-contributors/analysis/splat-analysis';
import type {
  GPUComputationCaptureGeometry,
  GPUComputationKeySpace
} from '@luma-contributors/analysis/computation-record';
import type {LensScenarioRunOptions} from '../../types';
import {SPLAT_WALKABLE_DATASET, SPLAT_WALKABLE_SURFACE_SCENARIO_ID} from './scenario-ids';
import {runSplatLens, type SplatLensSession} from './splat-lens-session';
import {runExample} from './splat-walkable-surface.example';

const GRID = {
  width: 3,
  height: 1,
  affine: [1, 0, 0, 0, -1, 1],
  pixelInterpretation: 'area'
} as const satisfies GPURasterMetadata;
const LAYER_COUNT = 4;
const SCENE_COUNT = 4;
const CELL_COUNT = GRID.width * GRID.height;
const MAXIMUM_ITERATIONS = 4;
const SETTINGS = {sigmaLevel: 1, minimumHeadroom: 1, maximumFloorElevation: 1, flatSlowness: 2};

const CELLS = {
  id: 'cells',
  label: 'Floor column from west to east',
  size: CELL_COUNT,
  indexSpace: '2d',
  shape: [GRID.width, GRID.height]
} as const satisfies GPUComputationKeySpace;
const geometry: GPUComputationCaptureGeometry = {
  kind: 'raster',
  shape: CELLS.shape,
  affine: GRID.affine,
  pixelInterpretation: GRID.pixelInterpretation,
  coordinateModel: 'projected',
  unit: 'm',
  frameId: SPLAT_WALKABLE_DATASET.id
};

export function createSplatWalkableFixture(
  columns: SplatLensSession
): GPUSplatWalkableSurfaceProps {
  const splats = {keySpace: 'splats'};
  const cells = {keySpace: CELLS.id, geometry};
  const status = (name: string, meaning: string) =>
    columns.output(name, 'uint32', 1, {keySpace: 'status', meaning});
  return {
    scene: {
      positions: columns.input(
        'positions',
        'float32x3',
        Float32Array.of(0.5, 0.5, 0.5, 1.5, 0.5, 0.5, 2.5, 0.5, 0.5, 2.5, 0.5, 1.5),
        {...splats, meaning: 'Three floor centres and one overhead centre, in metres'}
      ),
      scales: columns.input(
        'scales',
        'float32x3',
        new Float32Array(SCENE_COUNT * 3).fill(0.25),
        splats
      ),
      rotations: columns.input(
        'rotations',
        'float32x4',
        Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0),
        splats
      ),
      opacities: columns.input(
        'opacities',
        'float32',
        new Float32Array(SCENE_COUNT).fill(1),
        splats
      )
    },
    grid: GRID,
    minimumElevation: 0,
    layerHeight: 1,
    layerCount: LAYER_COUNT,
    maximumReachCells: 1,
    maximumIterations: MAXIMUM_ITERATIONS,
    parameters: columns.input(
      'walkabilityParameters',
      'float32',
      getGPUSplatWalkableSurfaceParameterValues(SETTINGS),
      {keySpace: 'settings'}
    ),
    output: {
      occupancy: columns.output('occupancy', 'uint32', CELL_COUNT * LAYER_COUNT, {
        keySpace: 'voxels',
        meaning: 'One where a sampled vertical interval intersects the layer'
      }),
      elevation: columns.output('elevation', 'float32', CELL_COUNT, {
        ...cells,
        meaning: 'Walkable floor elevation in metres'
      }),
      slowness: columns.output('slowness', 'float32', CELL_COUNT, {
        ...cells,
        meaning: 'Travel cost in seconds per metre. Missing on the blocked column'
      }),
      validity: columns.output('validity', 'uint32', CELL_COUNT, {
        ...cells,
        meaning: 'One for a walkable floor'
      }),
      regionLabels: columns.output('regionLabels', 'uint32', CELL_COUNT, {
        ...cells,
        meaning: 'Minimum index in each four-connected region. 0xffffffff marks a barrier'
      }),
      status: {
        invalidCount: status('invalidCount', 'Malformed, unmasked splats'),
        unresolvedCount: status('unresolvedCount', 'Splats outside the supported numeric domain'),
        candidateOverflow: status('candidateOverflow', 'At least one clipped horizontal footprint'),
        approximation: status('approximation', 'Occupancy and floor were sampled on a lattice'),
        iterationCount: status('iterationCount', 'Completed region labelling rounds'),
        converged: status('converged', 'Four-connected region labelling converged'),
        iterationLimitReached: status(
          'iterationLimitReached',
          'Region labelling exhausted its budget'
        ),
        complete: status('complete', 'Raster ready and region labelling converged')
      }
    }
  };
}

export async function run(device: Device, options?: LensScenarioRunOptions) {
  return runSplatLens(
    device,
    {
      id: SPLAT_WALKABLE_SURFACE_SCENARIO_ID,
      operator: 'GPUSplatWalkableSurface',
      datasetVersion: `${SPLAT_WALKABLE_DATASET.id}:1`
    },
    async session => {
      await runExample(session.graph, createSplatWalkableFixture(session));
      return {
        keySpaces: [
          CELLS,
          {id: 'splats', label: 'Scene Gaussian row', size: SCENE_COUNT, indexSpace: '1d'},
          {
            id: 'voxels',
            label: 'Layer-major occupancy, low to high',
            size: CELL_COUNT * LAYER_COUNT,
            indexSpace: '1d'
          },
          {id: 'status', label: 'Walkability batch status', size: 1, indexSpace: '1d'},
          {
            id: 'settings',
            label: 'Packed walkability settings',
            size: GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH,
            indexSpace: '1d'
          }
        ],
        datum: CELLS,
        choices: [
          {stage: 'support', name: 'layerHeight', value: 1, unit: 'm', sweepable: false},
          {stage: 'operator', name: 'sigmaLevel', value: SETTINGS.sigmaLevel, sweepable: true},
          {
            stage: 'operator',
            name: 'minimumHeadroom',
            value: SETTINGS.minimumHeadroom,
            unit: 'm',
            sweepable: true
          },
          {
            stage: 'operator',
            name: 'maximumFloorElevation',
            value: SETTINGS.maximumFloorElevation,
            unit: 'm',
            sweepable: true
          },
          {
            stage: 'iteration',
            name: 'maximumIterations',
            value: MAXIMUM_ITERATIONS,
            sweepable: true
          }
        ]
      };
    },
    options
  );
}
