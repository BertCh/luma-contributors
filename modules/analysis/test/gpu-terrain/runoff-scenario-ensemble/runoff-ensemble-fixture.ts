// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  type GPUTerrainSurfaceRunoffSettings
} from '../../../src/gpu-terrain/surface-runoff/terrain-surface-runoff-parameters';
import {
  getGPUTerrainRunoffEnsembleParameterValues,
  type GPUTerrainRunoffEnsembleWorld,
  type GPUTerrainShallowWaterRunoffEnsembleWorld
} from '../../../src/gpu-terrain/surface-runoff/scenario-evaluator/scenario-ensemble/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';

export type RunoffEnsembleTestAllocate = <Format extends 'float32' | 'float32x2' | 'uint32'>(
  name: string,
  format: Format,
  length: number,
  data?: Float32Array | Uint32Array
) => GraphDataView<Format>;

export type RunoffWorldFixture = {
  depth: readonly number[];
  depthRemainder?: readonly number[];
  faceDischarge?: readonly number[];
  settings: GPUTerrainSurfaceRunoffSettings;
};

export const FIXTURE_GRID = makeGPURasterMetadata({width: 3, height: 1, cellSize: [1, 8]});
export const CELL_COUNT = 3;
export const TERRAIN_VALIDITY = [1, 1, 0];

export const WORLD_FIXTURES: readonly RunoffWorldFixture[] = [
  {depth: [0.5, 0.5, 0], settings: {timeStep: 1 / 32, rainfallRate: 2}},
  {
    depth: [0.375, 0.375, 0],
    settings: {timeStep: 1 / 32, rainfallRate: 0.5, infiltrationRate: 0.5}
  },
  {
    depth: [1, -0, 0],
    faceDischarge: [-0, 0.125, 0, 0, 0, -0, 0, 0, 0, 0],
    settings: {timeStep: 0.25, rainfallRate: 4}
  }
];

export function createRunoffTerrain(
  allocate: RunoffEnsembleTestAllocate,
  grid = FIXTURE_GRID,
  elevation?: readonly number[],
  validity: readonly number[] = TERRAIN_VALIDITY
) {
  const cellCount = grid.width * grid.height;
  const bed = allocate('bed', 'float32', cellCount, elevation && Float32Array.from(elevation));
  return makeGPURasterBand(bed, grid, {
    validity: allocate('bed-validity', 'uint32', cellCount, Uint32Array.from(validity))
  });
}

export function createRunoffSummary(
  allocate: RunoffEnsembleTestAllocate,
  depthThreshold = 0.375,
  cellCount = CELL_COUNT
) {
  return {
    depthThreshold: allocate(
      'depth-threshold',
      'float32',
      1,
      getGPUTerrainRunoffEnsembleParameterValues(depthThreshold)
    ),
    output: {
      validCount: allocate('summary-valid-count', 'uint32', cellCount),
      validity: allocate('summary-validity', 'uint32', cellCount),
      exceedanceProbability: allocate('summary-probability', 'float32', cellCount),
      status: {
        complete: allocate('summary-complete', 'uint32', 1),
        invalidCount: allocate('summary-invalid-count', 'uint32', 1)
      }
    }
  };
}

export function createRunoffWorld(
  allocate: RunoffEnsembleTestAllocate,
  grid: GPURasterMetadata,
  name: string,
  fixture: RunoffWorldFixture
): GPUTerrainRunoffEnsembleWorld {
  const cellCount = grid.width * grid.height;
  const faceCount = getGPUTerrainSurfaceRunoffFaceCount(grid.width, grid.height);
  const words = (field: string, length = 1) => allocate(`${name}-${field}`, 'uint32', length);
  const floats = (field: string, length = 1, data?: readonly number[]) =>
    allocate(`${name}-${field}`, 'float32', length, data && Float32Array.from(data));
  const parameters = packRunoffWorldSettings(fixture.settings, grid);
  return {
    parameters: allocate(`${name}-parameters`, 'float32', parameters.length, parameters),
    state: {
      depth: floats('depth', cellCount, fixture.depth),
      depthRemainder: floats('remainder', cellCount, fixture.depthRemainder),
      faceDischarge: floats('discharge', faceCount, fixture.faceDischarge),
      maximumDepth: floats('maximum-depth', cellCount, fixture.depth)
    },
    output: {
      velocityMagnitude: floats('velocity', cellCount),
      validity: words('cell-validity', cellCount),
      status: {
        complete: words('complete'),
        approximation: words('approximation'),
        iterationCount: words('iteration-count'),
        validity: words('valid-state'),
        cflExceeded: words('cfl-exceeded'),
        simulatedTime: floats('simulated-time'),
        lastTimeStep: floats('last-time-step'),
        massBalance: {
          initialStorage: floats('initial-storage'),
          rainIn: floats('rain-in'),
          infiltrationLoss: floats('infiltration-loss'),
          outflow: floats('outflow'),
          stored: floats('stored'),
          residual: floats('residual')
        }
      }
    }
  };
}

export function createShallowWaterWorld(
  allocate: RunoffEnsembleTestAllocate,
  grid: GPURasterMetadata,
  name: string,
  fixture: RunoffWorldFixture
): GPUTerrainShallowWaterRunoffEnsembleWorld {
  const base = createRunoffWorld(allocate, grid, name, fixture);
  const words = (field: string) => allocate(`${name}-${field}`, 'uint32', 1);
  return {
    parameters: base.parameters,
    state: {
      ...base.state,
      momentum: allocate(`${name}-momentum`, 'float32x2', grid.width * grid.height)
    },
    output: {
      ...base.output,
      status: {
        ...base.output.status,
        converged: words('converged'),
        iterationLimitReached: words('iteration-limit-reached'),
        rejectionCount: words('rejection-count'),
        retryLimitReached: words('retry-limit-reached'),
        minimumDurationReached: words('minimum-duration-reached')
      }
    }
  };
}

export function packRunoffWorldSettings(
  settings: GPUTerrainSurfaceRunoffSettings,
  grid = FIXTURE_GRID
) {
  return getGPUTerrainSurfaceRunoffParameterValues({manningRoughness: 0, ...settings}, grid);
}
