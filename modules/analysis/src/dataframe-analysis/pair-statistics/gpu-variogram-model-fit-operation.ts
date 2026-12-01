// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUVariogramModelFit} from './gpu-variogram-model-fit';
import {VARIOGRAM_MODEL_FIT_DEFAULT_MODELS} from './variogram-model-fit-operation-defaults';
import {getVariogramModelFitOperationPorts} from './variogram-model-fit-operation-ports';
import type {VariogramModelType, VariogramModelWeighting} from './variogram-model';
import {validateVariogramModelFitChoices} from './variogram-model-fit-requirements';

export {VARIOGRAM_MODEL_FIT_DEFAULT_MODELS};

/**
 * Properties shared by {@link GPUVariogramModelFitOperation} and `CPUVariogramModelFitOperation`:
 * names of `GPUGraph` values in place of views. Either class built from the same properties reads
 * and writes the same graph values.
 */
export type VariogramModelFitOperationProps = {
  id?: string;
  /** `float32` graph value: representative lag per bin. */
  distances: string;
  /** `float32` graph value: empirical semivariance per bin. */
  semivariances: string;
  /** `uint32` graph value: pair count per bin. */
  pairCounts: string;
  /** Model families; output row order follows it. Defaults to spherical, exponential, Gaussian. */
  models?: readonly VariogramModelType[];
  /** Least-squares weighting. Defaults to `'cressie'`. */
  weighting?: VariogramModelWeighting;
  /** Log-range ladder length in both forms, 3–1024. Defaults to 200. */
  rangeSteps?: number;
  /** Golden-section budget per weighting pass in both forms, 0–64. Defaults to GPU 32 / CPU 60. */
  maximumIterations?: number;
  /** Graph values the fit writes, one row per model. */
  output: {
    /** `float32x4`: [nugget, partial sill, effective range, weighted residual]. */
    parameters: string;
    /** `float32x4`: [usable bins, unweighted squared residual, AIC, relative log-range bracket]. */
    diagnostics: string;
    /** `uint32`: 0 interior solution; 1 insufficient bins; 2 numerical failure; 3 boundary/budget. */
    status: string;
  };
};

/**
 * `GPUVariogramModelFit` as a `GPUGraph` operation. `CPUVariogramModelFitOperation` is its CPU twin.
 *
 * Compile-time: every property. Per-frame: none (the bins are graph values).
 */
export class GPUVariogramModelFitOperation extends GPUContributorOperation {
  constructor(inputProps: VariogramModelFitOperationProps) {
    const {props, inputs, outputs} = getVariogramModelFitOperationPorts(inputProps);
    const id = props.id ?? 'variogram-model-fit';
    validateVariogramModelFitChoices(
      id,
      props.models ?? VARIOGRAM_MODEL_FIT_DEFAULT_MODELS,
      props.weighting ?? 'cressie'
    );
    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUVariogramModelFit({
          id,
          distances: getView('distances', 'float32'),
          semivariances: getView('semivariances', 'float32'),
          pairCounts: getView('pairCounts', 'uint32'),
          models: props.models,
          weighting: props.weighting,
          rangeSteps: props.rangeSteps,
          maximumIterations: props.maximumIterations,
          output: {
            parameters: getView<'float32x4'>('parameters'),
            diagnostics: getView<'float32x4'>('diagnostics'),
            status: getView<'uint32'>('status')
          }
        })
    });
  }
}
