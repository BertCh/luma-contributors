// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUIterationStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  type WritableStatusDestinations
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Caller-owned interval destinations in observation-major order, intercept first. */
export type GPUMGWRCoefficientConfidenceIntervalOutput = {
  /** Equal-tailed empirical percentile bounds, both NaN when validity is zero. */
  bounds: GraphDataView<'float32x2'>;
  /** One when every supplied draw contributed a coefficient and the level is valid. */
  validity: GraphDataView<'uint32'>;
  /** Number of usable draws at each coefficient, including when the interval is unavailable. */
  validCount: GraphDataView<'uint32'>;
  /** One if any draw exhausted the backfit or a component search iteration budget. */
  status: Required<Pick<GPUIterationStatusPort, 'iterationLimitReached'>>;
};

/** Fixed-design response draws for full joint reselection and coefficient refitting. */
export type GPUMGWRCoefficientConfidenceInterval = {
  /** Packed response views aligned to the original rows. Each draw must cover the original complete-case sample. */
  responses: readonly GraphDataView<'float32'>[];
  /** One per-frame float32 confidence level in (0, 1]. Omit to use 0.95. */
  parameters?: GraphDataView<'float32'>;
  output: GPUMGWRCoefficientConfidenceIntervalOutput;
};

/** @internal Bounds the per-coefficient private sorting array and its insertion sort. */
export const MGWR_MAXIMUM_RESAMPLE_COUNT = 32;

/** @internal Bounds total additional candidate and selected-fit pair visits in dense refits. */
export const MGWR_MAXIMUM_RESAMPLE_WORK = 268435456;

/** @internal Encode the default at the same precision as a supplied level. */
export const DEFAULT_MGWR_COEFFICIENT_CONFIDENCE_LEVEL = Math.fround(0.95);

/** @internal Validate the shared fixed-design ensemble shape. */
export function validateMGWRCoefficientResamples(
  id: string,
  responses: readonly unknown[],
  hasCandidates: boolean
): void {
  validateRequirement(
    id,
    Array.isArray(responses),
    'coefficientConfidenceInterval.responses must be an array'
  );
  validateCapacity(
    id,
    'coefficientConfidenceInterval.responses.length',
    responses.length,
    2,
    MGWR_MAXIMUM_RESAMPLE_COUNT
  );
  validateRequirement(
    id,
    hasCandidates,
    'coefficientConfidenceInterval requires bandwidthCandidates for reselection'
  );
}

/** @internal Snapshot either bound views or graph names without copying the input resources. */
export function captureMGWRCoefficientConfidenceInterval<Response, Bounds, Count>(
  id: string,
  interval:
    | {
        responses: readonly Response[];
        parameters?: Response;
        output: {
          bounds: Bounds;
          validity: Count;
          validCount: Count;
          status: {iterationLimitReached: Count};
        };
      }
    | undefined,
  hasCandidates: boolean,
  destinations: WritableStatusDestinations
) {
  if (!interval) return undefined;
  const {responses: responsePorts} = captureConstructionFields(interval, ['responses']);
  validateRequirement(
    id,
    Array.isArray(responsePorts),
    'coefficientConfidenceInterval.responses must be an array'
  );
  // Copy at most one extra entry so an over-capacity list is rejected without a large allocation.
  const responses = Object.freeze(
    Array.from(
      {length: Math.min(responsePorts.length, MGWR_MAXIMUM_RESAMPLE_COUNT + 1)},
      (_, index) => responsePorts[index]
    )
  );
  validateMGWRCoefficientResamples(id, responses, hasCandidates);
  const {parameters, output} = captureConstructionFields(interval, ['parameters', 'output']);
  validateRequirement(
    id,
    Boolean(output),
    'coefficientConfidenceInterval.output requires bounds, validity, validCount and status'
  );
  const capturedOutput = captureConstructionFields(output, [
    'bounds',
    'validity',
    'validCount',
    'status'
  ]);
  validateRequirement(
    id,
    Boolean(capturedOutput.status) && typeof capturedOutput.status === 'object',
    'coefficientConfidenceInterval.output.status requires iterationLimitReached'
  );
  const status = captureWritableStatusFields(
    id,
    capturedOutput.status,
    ['iterationLimitReached'],
    'coefficientConfidenceInterval.output.status',
    destinations
  );
  return Object.freeze({
    responses,
    parameters,
    output: Object.freeze({...capturedOutput, status})
  });
}

/** Pack one confidence level for the MGWR coefficient interval parameters view. */
export function getGPUMGWRCoefficientConfidenceIntervalParameterValues(
  confidenceLevel = DEFAULT_MGWR_COEFFICIENT_CONFIDENCE_LEVEL
): Float32Array {
  validateRequirement(
    'multiscale-geographically-weighted-regression',
    typeof confidenceLevel === 'number' && Math.fround(confidenceLevel) > 0 && confidenceLevel <= 1,
    'coefficientConfidenceInterval confidenceLevel must be finite in (0, 1] and positive in float32'
  );
  return Float32Array.of(confidenceLevel);
}
