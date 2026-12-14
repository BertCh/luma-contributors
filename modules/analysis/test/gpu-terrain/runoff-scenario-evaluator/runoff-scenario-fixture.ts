// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getGPUMultilevelMonteCarloParameterValues} from '../../../src/analysis-core/multilevel-monte-carlo/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/surface-runoff/index';
import {
  getGPUTerrainRunoffForcingParameterValues,
  type GPUTerrainRunoffObservation,
  type GPUTerrainRunoffMultilevelMonteCarloProps,
  type GPUTerrainRunoffScenarioLevel
} from '../../../src/gpu-terrain/surface-runoff/scenario-evaluator/index';
import {BASE_RAINFALL, INFILTRATION_RATE, RAINFALL_RANGE} from './runoff-scenario-reference';

export const SEED = 789;
export const SCENARIO_OFFSET = 7;
export const PATH_COUNT = 2;
export const EXPECTED_VOLUMES = [0.25, 0.375];

export type RunoffTestAllocate = <Format extends 'float32' | 'uint32'>(
  name: string,
  format: Format,
  length: number,
  values?: Float32Array | Uint32Array
) => GraphDataView<Format>;

export type RunoffLevelFixtureOptions = {
  width?: number;
  height?: number;
  cellSize?: number;
  timeStep?: number;
  elevation?: readonly number[];
  boundary?: GPUTerrainRunoffScenarioLevel['boundary'];
  infiltrationRate?: number;
  courantFactor?: number;
  manningRoughness?: number;
};

export function makeRunoffLevelFixture(
  allocate: RunoffTestAllocate,
  name: string,
  fine: boolean,
  stepCounts: readonly number[],
  options: RunoffLevelFixtureOptions = {}
): GPUTerrainRunoffScenarioLevel {
  const {
    width = fine ? 2 : 1,
    height = fine ? 2 : 1,
    cellSize = fine ? 1 : 2,
    timeStep = fine ? 0.125 : 0.25,
    boundary,
    infiltrationRate = INFILTRATION_RATE,
    courantFactor = 1,
    manningRoughness
  } = options;
  const cellCount = width * height;
  const grid = makeGPURasterMetadata({width, height, cellSize});
  const bed = options.elevation
    ? Float32Array.from(options.elevation)
    : new Float32Array(cellCount);
  const values = allocate(`${name}-bed`, 'float32', cellCount, bed);
  const validity =
    fine && width === 2 && height === 2
      ? allocate(`${name}-mask`, 'uint32', cellCount, Uint32Array.of(1, 1, 1, 0))
      : undefined;
  const elevation = makeGPURasterBand(values, grid, {id: `${name}-bed`, validity});
  const observations = stepCounts.map((stepCount, index): GPUTerrainRunoffObservation => {
    const words = (port: string, length = 1) =>
      allocate(`${name}-${index}-${port}`, 'uint32', length);
    const floats = (port: string, length = 1) =>
      allocate(`${name}-${index}-${port}`, 'float32', length);
    return {
      stepCount,
      state: {
        depth: floats('depth', cellCount),
        depthRemainder: floats('depth-remainder', cellCount),
        maximumDepth: floats('maximum-depth', cellCount),
        faceDischarge: floats('face-discharge', getGPUTerrainSurfaceRunoffFaceCount(width, height))
      },
      output: {
        velocityMagnitude: floats('speed', cellCount),
        validity: words('cell-validity', cellCount),
        status: {
          complete: words('complete'),
          validity: words('validity'),
          approximation: words('approximation'),
          iterationCount: words('iteration-count'),
          cflExceeded: words('cfl-exceeded'),
          simulatedTime: floats('simulated-time'),
          lastTimeStep: floats('last-step'),
          massBalance: {
            initialStorage: floats('initial-storage'),
            rainIn: floats('rain'),
            infiltrationLoss: floats('infiltration'),
            outflow: floats('outflow'),
            stored: floats('stored'),
            residual: floats('residual')
          }
        }
      }
    };
  });
  const parameterValues = getGPUTerrainSurfaceRunoffParameterValues(
    {timeStep, infiltrationRate, courantFactor, manningRoughness},
    grid
  );
  return {
    grid,
    elevation,
    boundary,
    timeStep,
    observations,
    parameterTemplate: allocate(
      `${name}-template`,
      'float32',
      parameterValues.length,
      parameterValues
    ),
    parameters: allocate(
      `${name}-parameters`,
      'float32',
      GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
    )
  };
}

export function makeForcingFixture(allocate: RunoffTestAllocate) {
  const values = getGPUTerrainRunoffForcingParameterValues({
    rainfallRate: BASE_RAINFALL,
    rainfallRateRange: RAINFALL_RANGE
  });
  return allocate('forcing', 'float32', values.length, values);
}

export function makeMonteCarloFixture(
  allocate: RunoffTestAllocate
): GPUTerrainRunoffMultilevelMonteCarloProps {
  const parameters = getGPUMultilevelMonteCarloParameterValues({
    seed: SEED,
    scenarioOffset: SCENARIO_OFFSET,
    costs: [1, 3],
    targetMSE: 1
  });
  const floats = (name: string, length = 1) => allocate(name, 'float32', length);
  const words = (name: string, length = 1) => allocate(name, 'uint32', length);
  return {
    pilotSampleCount: PATH_COUNT,
    maximumSampleCount: PATH_COUNT,
    parameters: allocate('monte-carlo-parameters', 'uint32', parameters.length, parameters),
    coarse: makeRunoffLevelFixture(allocate, 'coarse', false, [1]),
    fine: makeRunoffLevelFixture(allocate, 'fine', true, [2]),
    forcing: makeForcingFixture(allocate),
    output: {
      responses: floats('responses', 8 * PATH_COUNT),
      mean: floats('mean', 2),
      variance: floats('variance', 2),
      pilotVariance: floats('pilot-variance', 2),
      sampleCount: words('sample-count', 2),
      estimate: floats('estimate'),
      estimatedMSE: floats('estimated-mse'),
      estimatedCost: floats('estimated-cost'),
      eagerForwardCost: floats('eager-forward-cost'),
      controlCoefficient: floats('control-coefficient'),
      validity: words('validity'),
      status: {approximation: words('approximation'), invalidCount: words('invalid-count')}
    }
  };
}
