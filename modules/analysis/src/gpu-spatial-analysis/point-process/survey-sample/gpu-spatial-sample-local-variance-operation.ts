// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUSpatialSampleLocalVariance,
  resolveSurveyVarianceSpatialContext,
  type GPUSpatialSampleLocalVarianceProps
} from './gpu-spatial-sample-local-variance';
import {MAXIMUM_LOCAL_VARIANCE_SITE_COUNT} from './survey-variance-nodes';

export type SpatialSampleLocalVarianceOperationProps = Pick<
  GPUSpatialSampleLocalVarianceProps,
  'id' | 'spatialContext'
> & {
  rowCount: number;
  positions: string;
  values: string;
  inclusionProbabilities: string;
  /** Graph value containing one uint32 target population count. */
  parameters?: string;
  output: {variance: string; validity: string; status: {invalidCount: string}};
};

/** @internal Capture named graph ports before either backend declares them. */
export function snapshotLocalVarianceOperation(input: SpatialSampleLocalVarianceOperationProps) {
  const props = captureConstructionFields(input, [
    'id',
    'spatialContext',
    'rowCount',
    'positions',
    'values',
    'inclusionProbabilities',
    'parameters',
    'output'
  ]);
  const output = captureConstructionFields(props.output, ['variance', 'validity', 'status']);
  const status = captureWritableStatusFields(
    props.id ?? 'spatial-sample-local-variance',
    output.status,
    ['invalidCount'],
    'output.status',
    'resource-names'
  );
  return Object.freeze({
    ...props,
    spatialContext: props.spatialContext
      ? snapshotConstructionSpatialContext(props.spatialContext)
      : undefined,
    output: Object.freeze({...output, status})
  });
}

/** @internal Common resource declarations for CPU and GPU operation forms. */
export function getLocalVarianceOperationPorts(props: SpatialSampleLocalVarianceOperationProps) {
  return {
    inputs: {
      positions: props.positions,
      values: props.values,
      inclusionProbabilities: props.inclusionProbabilities,
      ...(props.parameters === undefined ? {} : {parameters: props.parameters})
    },
    outputs: {
      variance: {value: props.output.variance, format: 'float32', length: 1},
      validity: {value: props.output.validity, format: 'uint32', length: 1},
      invalidCount: {value: props.output.status.invalidCount, format: 'uint32', length: 1}
    }
  } as const;
}

/** Named graph operation for the finite-stratum local variance contributor. */
export class GPUSpatialSampleLocalVarianceOperation extends GPUContributorOperation {
  constructor(input: SpatialSampleLocalVarianceOperationProps) {
    const props = snapshotLocalVarianceOperation(input);
    const id = props.id ?? 'spatial-sample-local-variance';
    validateCapacity(id, 'rowCount', props.rowCount, 1, MAXIMUM_LOCAL_VARIANCE_SITE_COUNT);
    const spatialContext = resolveSurveyVarianceSpatialContext(id, props.spatialContext);
    super({
      id,
      ...getLocalVarianceOperationPorts(props),
      createContributor: getView => {
        const positions = getView('positions', 'float32x2');
        validateViewLength(id, 'positions (rowCount)', positions, props.rowCount);
        return new GPUSpatialSampleLocalVariance({
          id,
          spatialContext,
          positions,
          values: getView('values', 'float32'),
          inclusionProbabilities: getView('inclusionProbabilities', 'float32'),
          parameters: props.parameters === undefined ? undefined : getView('parameters', 'uint32'),
          output: {
            variance: getView<'float32'>('variance'),
            validity: getView<'uint32'>('validity'),
            status: {invalidCount: getView<'uint32'>('invalidCount')}
          }
        });
      }
    });
  }
}
