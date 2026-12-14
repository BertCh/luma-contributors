// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '@luma-contributors/analysis/analysis-core';
import {CPUAnalysisOperation} from '@luma-contributors/analysis/analysis-core';
import {prepareWaveOperation, type WaveEquationOperationProps} from './gpu-wave-equation-operation';
import {computeWaveEquationOnCPU} from './wave-equation-cpu';

/** Float64 CPU twin with the same named inputs and packed output levels as the GPU operation. */
export class CPUWaveEquationOperation extends CPUAnalysisOperation {
  /** Declares packed float32 output levels matching the grid cell count. */
  constructor(inputProps: WaveEquationOperationProps) {
    const {id, inputs, outputs, grid, simulation, stepCount, absorbingLayerCells, cellCount} =
      prepareWaveOperation(inputProps);
    super({
      id,
      inputs,
      outputs: {
        [outputs.nextCurrent]: {type: 'vector', format: 'float32', length: cellCount},
        [outputs.nextPrevious]: {type: 'vector', format: 'float32', length: cellCount}
      },
      execute({inputs: values}) {
        const {current, previous} = computeWaveEquationOnCPU(
          {
            current: getCPUOperationFloat32Rows(id, values, 'current'),
            previous: getCPUOperationFloat32Rows(id, values, 'previous')
          },
          {
            grid,
            simulation,
            stepCount,
            absorbingLayerCells,
            parameters: getCPUOperationFloat32Rows(id, values, 'parameters'),
            mask:
              inputs.mask !== undefined ? getCPUOperationUint32Rows(id, values, 'mask') : undefined
          }
        );
        return {[outputs.nextCurrent]: current, [outputs.nextPrevious]: previous};
      }
    });
  }
}
