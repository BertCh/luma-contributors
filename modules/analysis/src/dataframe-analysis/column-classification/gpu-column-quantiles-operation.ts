// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getColumnQuantilesOperationPorts} from './column-quantiles-operation-ports';
import {GPUColumnQuantiles} from './gpu-column-quantiles';

/** Graph-value props shared by the GPU and CPU quantile operations. */
export type ColumnQuantilesOperationProps = {
  id?: string;
  values: string;
  /** Explicit length of values (and mask and outputMask when present). */
  rowCount: number;
  mask?: string;
  /** Packed with getColumnQuantilesParameterValues (either backend) or its GPU-limited spelling. */
  parameters: string;
  rationalProbabilities?: string;
  quantileCount: number;
  output: {
    quantiles: string;
    validCount: string;
    outputMask?: string;
    filterBounds?: string;
  };
};

/** Vector operation form. */
export class GPUColumnQuantilesOperation extends GPUContributorOperation {
  constructor(inputProps: ColumnQuantilesOperationProps) {
    const {props, inputs, outputs} = getColumnQuantilesOperationPorts(inputProps);
    const id = props.id ?? 'column-quantiles';
    validateCapacity(id, 'rowCount', props.rowCount, 1);
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const values = getView('values', 'float32');
        // The CPU form rejects the same declaration when it runs; without an outputMask nothing
        // else on this form reads rowCount.
        validateRequirement(
          id,
          values.length === props.rowCount,
          `values length must equal rowCount; values length ${values.length} must equal rowCount ${props.rowCount}`
        );
        return new GPUColumnQuantiles({
          id: props.id,
          values,
          parameters: getView('parameters', 'float32'),
          mask: props.mask !== undefined ? getView('mask', 'uint32') : undefined,
          rationalProbabilities:
            props.rationalProbabilities !== undefined
              ? getView('rationalProbabilities', 'uint32')
              : undefined,
          quantileCount: props.quantileCount,
          output: {
            quantiles: getView<'float32'>('quantiles'),
            validCount: getView<'uint32'>('validCount'),
            outputMask:
              props.output.outputMask !== undefined ? getView<'uint32'>('outputMask') : undefined,
            filterBounds:
              props.output.filterBounds !== undefined
                ? getView<'float32'>('filterBounds')
                : undefined
          }
        });
      }
    });
  }
}
