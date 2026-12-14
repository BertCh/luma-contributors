// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import type {SpatialLagImpactsOperationProps} from './gpu-spatial-lag-impacts-operation';
import {getSpatialLagImpactsFromTraces} from './spatial-weights-traces-parameters';
import {snapshotSpatialLagImpactsProps} from './spatial-lag-impacts-snapshot';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH,
  resolveSpatialLagImpactsBound
} from './spatial-lag-impacts-parameters';

/** Packed input rows, in the contributor's scalar float32 layout. */
export type CPUSpatialLagImpactsInput = {
  coefficients: Float32Array;
  powerTraces: Float32Array;
  powerSums: Float32Array;
  infinityNorm: Float32Array;
  /** Optional packed fit status. Only its first word is read. */
  status?: Uint32Array;
  /** Optional one-word runtime rhoBound. */
  parameters?: Float32Array;
};

/** Compile-time settings; the CPU has no 256-power shader limit. */
export type CPUSpatialLagImpactsOptions = Pick<
  SpatialLagImpactsOperationProps,
  | 'coefficientStride'
  | 'rhoIndex'
  | 'firstPredictorIndex'
  | 'predictorCount'
  | 'rowCount'
  | 'maximumPower'
  | 'rhoBound'
>;

/** Three float32 values [direct, indirect, total] per predictor row. */
export type CPUSpatialLagImpactsResult = {impacts: Float32Array};

function validateOptions(
  id: string,
  options: CPUSpatialLagImpactsOptions,
  hasParameters: boolean
): number {
  validateCapacity(id, 'predictorCount', options.predictorCount);
  validateCapacity(id, 'rowCount', options.rowCount);
  validateCapacity(id, 'maximumPower', options.maximumPower);
  validateCapacity(id, 'coefficientStride', options.coefficientStride);
  validateCapacity(id, 'rhoIndex', options.rhoIndex, 0);
  const firstPredictorIndex = options.firstPredictorIndex ?? 1;
  validateCapacity(id, 'firstPredictorIndex', firstPredictorIndex, 0);
  validateRequirement(
    id,
    options.rhoIndex < firstPredictorIndex ||
      options.rhoIndex >= firstPredictorIndex + options.predictorCount,
    'rhoIndex must not be a predictor row'
  );
  return resolveSpatialLagImpactsBound(id, options.rhoBound, hasParameters);
}

/**
 * Evaluates the documented truncated impacts in float64 and writes [direct, indirect, total]
 * per predictor in float32 using getSpatialLagImpactsFromTraces, which recovers small
 * indirect effects from the per-power differences when the full impacts nearly cancel.
 *
 * What differs from the GPU contributor:
 * - Float64 intermediate arithmetic, rounded once at output; compare with relative tolerance 3e-6.
 * - The shader-only maximumPower <= 256 limit is dropped; the requested truncation is retained.
 * - Both forms of rhoBound compare against the exact product of the float32 input words.
 * - Non-finite coefficients and traces propagate through the public helper; subnormals are kept.
 *
 * @throws If an input array cannot hold the rows the GPU reads, naming that argument.
 */
export function computeSpatialLagImpactsOnCPU(
  input: CPUSpatialLagImpactsInput,
  options: CPUSpatialLagImpactsOptions
): CPUSpatialLagImpactsResult {
  const id = 'computeSpatialLagImpactsOnCPU';
  const rhoBound = validateOptions(id, options, input.parameters !== undefined);
  return evaluateSpatialLagImpactsOnCPU(id, input, options, rhoBound);
}

function evaluateSpatialLagImpactsOnCPU(
  id: string,
  input: CPUSpatialLagImpactsInput,
  options: CPUSpatialLagImpactsOptions,
  rhoBound: number
): CPUSpatialLagImpactsResult {
  const firstPredictorIndex = options.firstPredictorIndex ?? 1;
  const lastRow = Math.max(options.rhoIndex, firstPredictorIndex + options.predictorCount - 1);
  if (input.coefficients.length < lastRow * options.coefficientStride + 1) {
    throw new Error(`${id} coefficients must hold every predictor row and the rho row`);
  }
  for (const name of ['powerTraces', 'powerSums'] as const) {
    if (input[name].length < options.maximumPower) {
      throw new Error(`${id} ${name} must hold maximumPower values`);
    }
  }
  if (input.infinityNorm.length < 1) throw new Error(`${id} infinityNorm must hold one value`);
  if (input.status) validateCapacity(id, 'status.length', input.status.length);
  if (input.parameters) {
    validateCapacity(
      id,
      'parameters.length',
      input.parameters.length,
      GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH,
      GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH
    );
  }
  const impacts = new Float32Array(options.predictorCount * 3).fill(NaN);
  const rho = input.coefficients[options.rhoIndex * options.coefficientStride];
  const infinityNorm = input.infinityNorm[0];
  const scaledMagnitude = Math.abs(rho) * infinityNorm;
  const runtimeBound = input.parameters?.[0];
  const bound = runtimeBound ?? rhoBound;
  if (
    !Number.isFinite(rho) ||
    !Number.isFinite(bound) ||
    bound <= 0 ||
    !Number.isFinite(infinityNorm) ||
    infinityNorm < 0 ||
    !(scaledMagnitude < bound) ||
    (input.status && input.status[0] !== 0)
  ) {
    return {impacts};
  }
  const powerTraces = input.powerTraces.subarray(0, options.maximumPower);
  const powerSums = input.powerSums.subarray(0, options.maximumPower);
  for (let predictor = 0; predictor < options.predictorCount; predictor++) {
    const beta = input.coefficients[(firstPredictorIndex + predictor) * options.coefficientStride];
    const result = getSpatialLagImpactsFromTraces(
      rho,
      beta,
      powerTraces,
      powerSums,
      options.rowCount,
      infinityNorm
    );
    impacts.set([result.direct, result.indirect, result.total], predictor * 3);
  }
  return {impacts};
}

/** CPU twin; the shader power cap is dropped, with the same graph layouts and truncation. */
export class CPUSpatialLagImpactsOperation extends CPUAnalysisOperation {
  constructor(props: SpatialLagImpactsOperationProps) {
    props = snapshotSpatialLagImpactsProps(props);
    const id = props.id ?? 'spatial-lag-impacts';
    const rhoBound = validateOptions(id, props, props.parameters !== undefined);
    const inputs = {
      coefficients: props.coefficients,
      ...props.traces,
      ...(props.status !== undefined ? {status: props.status} : {}),
      ...(props.parameters !== undefined ? {parameters: props.parameters} : {})
    };
    validateOperationGraphNames(id, inputs, props.output);
    super({
      id,
      inputs,
      outputs: {
        [props.output.impacts]: {
          type: 'vector',
          format: 'float32',
          length: props.predictorCount * 3
        }
      },
      execute({inputs}) {
        const result = evaluateSpatialLagImpactsOnCPU(
          id,
          {
            coefficients: getCPUOperationFloat32Rows(id, inputs, 'coefficients'),
            powerTraces: getCPUOperationFloat32Rows(id, inputs, 'powerTraces'),
            powerSums: getCPUOperationFloat32Rows(id, inputs, 'powerSums'),
            infinityNorm: getCPUOperationFloat32Rows(id, inputs, 'infinityNorm'),
            status: props.status ? getCPUOperationUint32Rows(id, inputs, 'status') : undefined,
            parameters: props.parameters
              ? getCPUOperationFloat32Rows(id, inputs, 'parameters')
              : undefined
          },
          props,
          rhoBound
        );
        return {[props.output.impacts]: result.impacts};
      }
    });
  }
}
