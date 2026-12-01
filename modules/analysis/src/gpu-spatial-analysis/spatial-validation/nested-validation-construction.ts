// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {
  GPUNestedInterpolationCandidate,
  GPUNestedInterpolationValidationProps
} from './gpu-nested-interpolation-validation';
import type {NestedInterpolationValidationOperationProps} from './gpu-nested-interpolation-validation-operation';
import type {CPUNestedInterpolationValidationOptions} from './cpu-nested-interpolation-validation-operation';

const NESTED_VALIDATION_FIELDS = [
  'id',
  'mode',
  'rowCount',
  'positions',
  'response',
  'training',
  'testing',
  'innerBlocks',
  'foldCount',
  'innerFoldCount',
  'innerBufferDistance',
  'seed',
  'neighborCount',
  'candidates',
  'output'
] as const;

type NestedValidationInput = CPUNestedInterpolationValidationOptions &
  Partial<GPUNestedInterpolationValidationProps | NestedInterpolationValidationOperationProps> & {
    rowCount?: number;
  };
type NestedValidationFields = (typeof NESTED_VALIDATION_FIELDS)[number];
type NestedValidationSnapshot<Input> = Readonly<
  Pick<Input, Extract<keyof Input, NestedValidationFields>>
>;

type CandidateFields = GPUNestedInterpolationCandidate &
  Partial<Omit<Extract<GPUNestedInterpolationCandidate, {mode: 'rbf'}>, 'mode'>> &
  Partial<Pick<Extract<GPUNestedInterpolationCandidate, {mode: 'ordinary-kriging'}>, 'covariance'>>;

const CANDIDATE_FIELDS = [
  'mode',
  'covariance',
  'kernel',
  'degree',
  'epsilon',
  'smoothing'
] as const satisfies readonly (keyof CandidateFields)[];
type CandidateSnapshot<Candidate> = Candidate extends GPUNestedInterpolationCandidate
  ? Readonly<Pick<Candidate, Extract<keyof Candidate, (typeof CANDIDATE_FIELDS)[number]>>>
  : never;

function captureCandidate(
  candidate: GPUNestedInterpolationCandidate
): CandidateSnapshot<GPUNestedInterpolationCandidate>;
function captureCandidate(candidate: CandidateFields) {
  return captureConstructionFields(candidate, CANDIDATE_FIELDS);
}

/** @internal Capture a nested candidate ladder and port map before validation or lowering. */
export function snapshotNestedValidationProps(
  input: GPUNestedInterpolationValidationProps
): NestedValidationSnapshot<GPUNestedInterpolationValidationProps>;
export function snapshotNestedValidationProps(
  input: NestedInterpolationValidationOperationProps
): NestedValidationSnapshot<NestedInterpolationValidationOperationProps>;
export function snapshotNestedValidationProps(
  input: CPUNestedInterpolationValidationOptions
): NestedValidationSnapshot<CPUNestedInterpolationValidationOptions>;
export function snapshotNestedValidationProps(input: NestedValidationInput) {
  const props = captureConstructionFields(input, NESTED_VALIDATION_FIELDS);
  return Object.freeze({
    ...props,
    ...(props.output
      ? {
          output: captureConstructionFields(props.output, [
            'selected',
            'scores',
            'predictions',
            'metrics',
            'status'
          ])
        }
      : {}),
    candidates: Object.freeze(
      props.candidates.map(candidate => {
        const captured = captureCandidate(candidate);
        return captured.mode === 'ordinary-kriging'
          ? Object.freeze({
              ...captured,
              covariance: captureConstructionFields(captured.covariance, [
                'model',
                'range',
                'sill',
                'nugget',
                'smoothness'
              ])
            })
          : captured;
      })
    )
  });
}
