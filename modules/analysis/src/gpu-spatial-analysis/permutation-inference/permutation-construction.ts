// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotWeightsDescription} from '../spatial-weights/weights-construction-snapshot';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';
import type {GPUChunkedSpatialWeights} from '../spatial-weights/gpu-chunked-spatial-weights';
import type {GPUGlobalPermutationTestProps} from './gpu-global-permutation-test';
import type {GPULocalPermutationTestOutput} from './gpu-local-permutation-test';
import {PERMUTATION_STATUS_FIELDS, validatePermutationStatusKeys} from './permutation-cause-status';

/** Capture local inference and recipe ports once while keeping buffer contents per frame. @internal */
export function snapshotLocalPermutationProps<
  Props extends {
    id?: string;
    weights: GPUSpatialWeights | GPUChunkedSpatialWeights;
    output: GPULocalPermutationTestOutput;
  }
>(props: Props, fields: readonly (keyof Props)[], defaultId = 'local-permutation-test'): Props {
  const captured = snapshotConstructionFields(props, fields);
  const output = snapshotConstructionFields(captured.output, [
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
  return Object.freeze({
    ...captured,
    weights: snapshotWeightsDescription(captured.weights),
    output: Object.freeze({
      ...output,
      status: snapshotConstructionFields(output.status, [
        ...PERMUTATION_STATUS_FIELDS,
        'neighborOverflow'
      ])
    })
  });
}

/** Capture declared global options and output fields, including inherited accessors. @internal */
export function snapshotGlobalPermutationProps(
  props: GPUGlobalPermutationTestProps
): GPUGlobalPermutationTestProps {
  const captured = snapshotConstructionFields(props, [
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
  const output = snapshotConstructionFields(captured.output, [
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
        ? snapshotConstructionFields(output.status, PERMUTATION_STATUS_FIELDS)
        : undefined
    })
  });
}
