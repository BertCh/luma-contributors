// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {VariogramModelFitOperationProps} from './gpu-variogram-model-fit-operation';
import {VARIOGRAM_MODEL_FIT_DEFAULT_MODELS} from './variogram-model-fit-operation-defaults';
import {
  evaluateVariogramModel,
  fitVariogramModelWithDiagnostics,
  getVariogramModelSearchOptions,
  type VariogramModelInput,
  type VariogramModelType,
  type VariogramModelWeighting
} from './variogram-model';
import {getVariogramModelFitOperationPorts} from './variogram-model-fit-operation-ports';
import {validateVariogramModelFitChoices} from './variogram-model-fit-requirements';

function validateVariogramModelFitBins(id: string, input: VariogramModelInput): void {
  // The message keeps the GPU contributor's wording as its prefix and names the offending array.
  for (const name of ['semivariances', 'pairCounts'] as const) {
    if (input[name].length !== input.distances.length) {
      throw new Error(
        `${id} invalid model or bin topology: ${name} has ${input[name].length} bins but distances ` +
          `has ${input.distances.length}; every bin array must hold one entry per distance bin`
      );
    }
  }
}

/** Options of {@link computeVariogramModelFitOnCPU}. */
export type CPUVariogramModelFitOptions = {
  /** Model families; output row order follows it. Defaults to spherical, exponential, Gaussian. */
  models?: readonly VariogramModelType[];
  /** Least-squares weighting. Defaults to `'cressie'`. */
  weighting?: VariogramModelWeighting;
  /** Log-range ladder length, 3–1024. Defaults to 200. */
  rangeSteps?: number;
  /** Golden-section refinements per weighting pass, 0–64. Defaults to 60 on CPU. */
  maximumIterations?: number;
};

/** Result of {@link computeVariogramModelFitOnCPU}, in the layout of `GPUVariogramModelFit`. */
export type CPUVariogramModelFitResult = {
  /** Per model: [nugget, partial sill, effective range, weighted residual]. */
  parameters: Float32Array;
  /** Per model: [usable bins, unweighted squared residual, AIC, relative log-range bracket]. */
  diagnostics: Float32Array;
  /** Per model: 0 interior solution; 1 insufficient bins; 2 numerical failure; 3 boundary/budget. */
  status: Uint32Array;
};

/**
 * Fits each model family to empirical variogram bins with `fitVariogramModel` in float64 and
 * returns the rows `GPUVariogramModelFit` writes, rounded to float32.
 *
 * What differs from the GPU fit:
 * - Status 2 is set only when a fitted value is not finite. The GPU fit also refuses inputs whose
 *   float32 objective cannot be evaluated; float64 fits those.
 * - CPU defaults to 60 refinement steps, GPU to 32. Explicit rangeSteps and maximumIterations
 *   bind both searches. CPU refines up to its budget in float64; GPU may stop at bracket 1e-5.
 * - The bracket diagnostic is the measured final log-range bracket. Both forms set status 3
 *   for an endpoint ladder optimum or a final bracket wider than 1e-5.
 * - Cressie weights have no floor other than the smallest float64. An exact zero field keeps
 *   its initial finite pair weights instead of reweighting the already exact zero fit.
 *
 * @param input Empirical bins. Bins with no pairs, a non-finite value or a non-positive lag are
 *   skipped.
 * @param options Model families, weighting and search budgets.
 * @returns One row per model.
 * @throws If bin arrays have unequal lengths, a model family or the weighting is unknown.
 */
export function computeVariogramModelFitOnCPU(
  input: VariogramModelInput,
  options: CPUVariogramModelFitOptions = {}
): CPUVariogramModelFitResult {
  validateVariogramModelFitBins('variogram-model-fit', input);
  const searchOptions = getVariogramModelSearchOptions(options, 'variogram-model-fit');
  const models = options.models ?? VARIOGRAM_MODEL_FIT_DEFAULT_MODELS;
  const weighting = options.weighting ?? 'cressie';
  validateVariogramModelFitChoices('variogram-model-fit', models, weighting);
  const distances: number[] = [];
  const semivariances: number[] = [];
  const pairCounts: number[] = [];
  const length = input.distances.length;
  for (let bin = 0; bin < length; bin++) {
    const distance = input.distances[bin];
    const semivariance = input.semivariances[bin];
    const pairCount = input.pairCounts[bin];
    if (
      Number.isFinite(distance) &&
      Number.isFinite(semivariance) &&
      distance > 0 &&
      pairCount > 0
    ) {
      distances.push(distance);
      semivariances.push(semivariance);
      pairCounts.push(pairCount);
    }
  }
  const binCount = distances.length;
  let minimumLag = Number.POSITIVE_INFINITY;
  let maximumLag = Number.NEGATIVE_INFINITY;
  for (const distance of distances) {
    minimumLag = Math.min(minimumLag, distance);
    maximumLag = Math.max(maximumLag, distance);
  }
  // The rule of the GPU fit: two usable bins at two different lags.
  const isFittable = binCount >= 2 && maximumLag > minimumLag;

  const parameters = new Float32Array(models.length * 4).fill(Number.NaN);
  const diagnostics = new Float32Array(models.length * 4).fill(Number.NaN);
  const status = new Uint32Array(models.length);
  models.forEach((model, modelIndex) => {
    if (!isFittable) {
      status[modelIndex] = 1;
      return;
    }
    const search = fitVariogramModelWithDiagnostics(
      {distances, semivariances, pairCounts},
      {model, weighting, ...searchOptions}
    );
    const fit = search.model;
    let unweightedResidual = 0;
    for (let bin = 0; bin < binCount; bin++) {
      const difference = semivariances[bin] - evaluateVariogramModel(fit, distances[bin]);
      unweightedResidual += difference * difference;
    }
    const row = [fit.nugget, fit.sill, fit.range, fit.residual];
    if (
      !row.every(value => Number.isFinite(Math.fround(value))) ||
      !Number.isFinite(Math.fround(unweightedResidual))
    ) {
      status[modelIndex] = 2;
      return;
    }
    parameters.set(row, modelIndex * 4);
    diagnostics.set(
      [
        binCount,
        unweightedResidual,
        binCount * Math.log(Math.max(unweightedResidual / binCount, 1e-30)) + 6,
        search.logRangeBracket
      ],
      modelIndex * 4
    );
    status[modelIndex] = search.atBoundary || search.logRangeBracket > 1e-5 ? 3 : 0;
  });
  return {parameters, diagnostics, status};
}

/**
 * CPU twin of `GPUVariogramModelFitOperation`: the same graph values, fitted by
 * {@link computeVariogramModelFitOnCPU}. The executor reads the bins back before it and uploads
 * the three small outputs after it. Prefer it over the GPU fit: the bins are a few hundred rows
 * at most, and the float64 fit has no representability limit (measured in one graph on the test
 * GPU: 0.5 ms against 1.6 to 2.5 ms).
 *
 * Explicit `rangeSteps` and `maximumIterations` bind every weighting pass just as on GPU.
 * CPU defaults remain 200 ladder points and 60 refinements when those props are omitted.
 * Unequal bin lengths throw the GPU contributor's `invalid model or bin topology` error,
 * prefixed by this operation's ID and followed by the offending array and both lengths.
 */
export class CPUVariogramModelFitOperation extends CPUAnalysisOperation {
  constructor(inputProps: VariogramModelFitOperationProps) {
    const {props, inputs, outputs} = getVariogramModelFitOperationPorts(inputProps);
    const id = props.id ?? 'variogram-model-fit';
    const models = props.models ?? VARIOGRAM_MODEL_FIT_DEFAULT_MODELS;
    const weighting = props.weighting ?? 'cressie';
    const searchOptions = getVariogramModelSearchOptions(props, id);
    validateRequirement(
      id,
      models.length >= 1 && models.length <= 5,
      'models must name one to five model families'
    );
    validateVariogramModelFitChoices(id, models, weighting);
    super({
      id,
      inputs,
      outputs: getContributorOutputDeclarations(outputs),
      execute({inputs}) {
        const bins = {
          distances: getCPUOperationFloat32Rows(id, inputs, 'distances'),
          semivariances: getCPUOperationFloat32Rows(id, inputs, 'semivariances'),
          pairCounts: getCPUOperationUint32Rows(id, inputs, 'pairCounts')
        };
        validateVariogramModelFitBins(id, bins);
        const result = computeVariogramModelFitOnCPU(bins, {models, weighting, ...searchOptions});
        return Object.fromEntries(
          Object.entries(outputs).map(([port, output]) => [
            output.value,
            result[port as keyof typeof result]
          ])
        );
      }
    });
  }
}
