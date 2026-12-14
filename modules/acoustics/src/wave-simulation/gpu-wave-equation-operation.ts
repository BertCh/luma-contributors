// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  validateOperationGraphNames
} from '@luma-contributors/analysis/analysis-core';
import {GPUWaveEquation1D} from './gpu-wave-equation-1d';
import {GPUWaveEquation2D} from './gpu-wave-equation-2d';
import {captureWaveConstructionFields, captureWaveDomain} from './wave-construction-snapshot';
import {
  validateWaveGrid,
  validateWaveSubmissionSteps,
  WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS
} from './wave-equation-grid';
import type {WaveGridDescriptor, WaveSimulationParameters} from './wave-simulation-types';

/** Shared CPU/GPU operation configuration with named graph inputs and outputs. */
export type WaveEquationOperationProps = {
  /** Unique operation ID, default 'wave-equation'. */
  id?: string;
  /** One- or two-dimensional local Cartesian grid with cell size in metres and time step in seconds. */
  grid: WaveGridDescriptor;
  /** Stiffness in m⁴/s² and boundary condition. Damping in inverse seconds comes from parameters. */
  simulation: WaveSimulationParameters;
  /** Even steps per submission, from 2 through WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION. */
  stepCount: number;
  /** Sponge thickness in cells, default 8. */
  absorbingLayerCells?: number;
  /** Float32 row-major current level, in metres of displacement or pascals of pressure. */
  current: string;
  /** Float32 row-major previous level, in the same units as current. */
  previous: string;
  /** Graph input with at least eight float32 values from getWaveEquationParameterValues and finite, nonnegative damping. */
  parameters: string;
  /** Optional graph input with one uint32 per cell. Zero denotes an obstacle. */
  mask?: string;
  /** Output graph destinations, distinct from each other and from the inputs. */
  output: {
    /** Float32 row-major newest level, in the same units as current. */
    current: string;
    /** Float32 row-major level one step earlier, in the same units as current. */
    previous: string;
  };
};

/** Captures and validates the topology and names for both operation forms. */
export function prepareWaveOperation(inputProps: WaveEquationOperationProps) {
  const captured = captureWaveConstructionFields(inputProps, [
    'id',
    'grid',
    'simulation',
    'stepCount',
    'absorbingLayerCells',
    'current',
    'previous',
    'parameters',
    'mask',
    'output'
  ]);
  const {grid, simulation} = captureWaveDomain(captured.grid, captured.simulation);
  const {
    id = 'wave-equation',
    stepCount,
    absorbingLayerCells = WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS
  } = captured;
  const output = captureWaveConstructionFields(captured.output, ['current', 'previous']);
  const inputs = {
    current: captured.current,
    previous: captured.previous,
    parameters: captured.parameters,
    ...(captured.mask !== undefined ? {mask: captured.mask} : {})
  };
  const outputs = {nextCurrent: output.current, nextPrevious: output.previous};
  validateOperationGraphNames(id, inputs, outputs);
  const {cellCount} = validateWaveGrid(id, grid, simulation, absorbingLayerCells);
  validateWaveSubmissionSteps(id, stepCount);
  return {id, grid, simulation, stepCount, absorbingLayerCells, inputs, outputs, cellCount};
}

/**
 * GPU graph operation for one wave submission. Grid dimensions select the contributor.
 * Named graph values hold the two initial levels and the two separately allocated outputs.
 */
export class GPUWaveEquationOperation extends GPUContributorOperation {
  /** Declares packed float32 output levels matching the grid cell count. */
  constructor(inputProps: WaveEquationOperationProps) {
    const {id, inputs, outputs, grid, simulation, stepCount, absorbingLayerCells, cellCount} =
      prepareWaveOperation(inputProps);
    super({
      id,
      inputs,
      outputs: {
        nextCurrent: {value: outputs.nextCurrent, format: 'float32', length: cellCount},
        nextPrevious: {value: outputs.nextPrevious, format: 'float32', length: cellCount}
      },
      createContributor: getView => {
        const Contributor = grid.dimensions === 1 ? GPUWaveEquation1D : GPUWaveEquation2D;
        return new Contributor({
          id,
          grid,
          simulation,
          stepCount,
          absorbingLayerCells,
          parameters: getView('parameters', 'float32'),
          mask: inputs.mask !== undefined ? getView('mask', 'uint32') : undefined,
          initialState: {
            current: getView('current', 'float32'),
            previous: getView('previous', 'float32')
          },
          output: {
            current: getView<'float32'>('nextCurrent'),
            previous: getView<'float32'>('nextPrevious')
          }
        });
      }
    });
  }
}
