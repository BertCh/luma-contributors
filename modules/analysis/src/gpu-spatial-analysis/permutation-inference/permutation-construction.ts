// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotWeightsDescription} from '../spatial-weights/weights-construction-snapshot';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';
import type {GPUChunkedSpatialWeights} from '../spatial-weights/gpu-chunked-spatial-weights';
import type {GPUGlobalPermutationTestProps} from './gpu-global-permutation-test';
import type {GPULocalPermutationTestOutput} from './gpu-local-permutation-test';
import {
  GLOBAL_PERMUTATION_STATUS_FIELDS,
  PERMUTATION_STATUS_FIELDS,
  validatePermutationStatusKeys
} from './permutation-cause-status';

type LocalPermutationRequiredFields = 'id' | 'weights' | 'output';

type TupleContains<
  Keys extends readonly PropertyKey[],
  Key extends PropertyKey
> = Keys extends readonly [
  infer First extends PropertyKey,
  ...infer Rest extends readonly PropertyKey[]
]
  ? [First] extends [Key]
    ? true
    : TupleContains<Rest, Key>
  : false;

type MissingRequiredFields<
  Keys extends readonly PropertyKey[],
  RequiredField extends LocalPermutationRequiredFields = LocalPermutationRequiredFields
> = RequiredField extends LocalPermutationRequiredFields
  ? TupleContains<Keys, RequiredField> extends true
    ? never
    : RequiredField
  : never;

/** Capture local inference and recipe ports once while keeping buffer contents per frame. @internal */
export function snapshotLocalPermutationProps<
  Props extends {
    id?: string;
    weights: GPUSpatialWeights | GPUChunkedSpatialWeights;
    output: GPULocalPermutationTestOutput;
  },
  const Keys extends readonly (keyof Props)[]
>(
  props: Props,
  fields: Keys &
    (number extends Keys['length'] ? never : unknown) &
    ([MissingRequiredFields<Keys>] extends [never] ? unknown : never),
  defaultId = 'local-permutation-test'
) {
  const captured = captureConstructionFields<Props, Keys>(props, fields) as Readonly<
    Pick<Props, Keys[number] | LocalPermutationRequiredFields>
  >;
  const output = captureConstructionFields(captured.output, [
    'analysisCount',
    'exceedances',
    'pseudoPValues',
    'observed',
    'significant',
    'classes',
    'quadrants',
    'adjustedPValues',
    'permutationCounts',
    'islandCount',
    'status'
  ]);
  const id = captured.id ?? defaultId;
  validateRequirement(id, Boolean(output.status), 'output.status is required');
  validatePermutationStatusKeys(id, output.status, true);
  const fieldsWithoutReplacements: Omit<typeof captured, 'weights' | 'output'> = captured;
  return Object.freeze({
    ...fieldsWithoutReplacements,
    weights: snapshotWeightsDescription(captured.weights),
    output: Object.freeze({
      ...output,
      status: captureConstructionFields(output.status, [
        ...PERMUTATION_STATUS_FIELDS,
        'neighborOverflow'
      ])
    })
  });
}

/** Capture declared global options and output fields, including inherited accessors. @internal */
export function snapshotGlobalPermutationProps(props: GPUGlobalPermutationTestProps) {
  const captured = captureConstructionFields(props, [
    'id',
    'weights',
    'values',
    'secondValues',
    'mask',
    'parameters',
    'statistic',
    'maximumPermutations',
    'alternative',
    'islands',
    'stopAfterExceedances',
    'permutationBatchSize',
    'output'
  ]);
  const output = captureConstructionFields(captured.output, [
    'analysisCount',
    'islandCount',
    'summary',
    'referenceDistribution',
    'histogram',
    'status'
  ]);
  if (output.status) {
    validatePermutationStatusKeys(captured.id ?? 'global-permutation-test', output.status, false);
  }
  return Object.freeze({
    ...captured,
    weights: snapshotWeightsDescription(captured.weights),
    output: Object.freeze({
      ...output,
      status: output.status
        ? captureConstructionFields(output.status, GLOBAL_PERMUTATION_STATUS_FIELDS)
        : undefined
    })
  });
}
