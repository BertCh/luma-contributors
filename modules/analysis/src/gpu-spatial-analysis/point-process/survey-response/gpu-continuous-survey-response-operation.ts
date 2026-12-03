// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  CONTINUOUS_SURVEY_RESPONSE_ID,
  SURVEY_RESPONSE_STATUS_FIELDS,
  type SurveyResponseStatusField,
  validateSurveyResponseShape
} from './continuous-survey-response-layout';
import {GPUContinuousSurveyResponse} from './gpu-continuous-survey-response';

export type ContinuousSurveyResponseOperationProps = {
  id?: string;
  waves: number;
  capacity: number;
  stratumCount: number;
  outputCapacity: number;
  provenance: string;
  waveStatus: string;
  strata: string;
  mask: string;
  frameIds?: string;
  inclusionProbabilities?: string;
  output: {
    sourceRows: string;
    strata: string;
    inclusionProbabilities: string;
    status: Record<SurveyResponseStatusField, string>;
  };
};

/** @internal Resolve the common CPU and GPU operation declarations. */
export function getSurveyResponseOperationLayout(
  input: ContinuousSurveyResponseOperationProps,
  backend: 'gpu' | 'cpu'
) {
  const props = captureConstructionFields(input, [
    'id',
    'waves',
    'capacity',
    'stratumCount',
    'outputCapacity',
    'provenance',
    'waveStatus',
    'strata',
    'mask',
    'frameIds',
    'inclusionProbabilities',
    'output'
  ]);
  const id = props.id ?? CONTINUOUS_SURVEY_RESPONSE_ID;
  const output = captureConstructionFields(props.output, [
    'sourceRows',
    'strata',
    'inclusionProbabilities',
    'status'
  ]);
  const status = captureWritableStatusFields(
    id,
    output.status,
    SURVEY_RESPONSE_STATUS_FIELDS,
    'output.status',
    'resource-names'
  );
  const hasFrameIds = props.frameIds !== undefined;
  const hasProbabilities = props.inclusionProbabilities !== undefined;
  validateSurveyResponseShape(id, props, hasFrameIds, hasProbabilities, backend);
  const {outputCapacity} = props;
  return {
    id,
    shape: {
      waves: props.waves,
      capacity: props.capacity,
      stratumCount: props.stratumCount,
      outputCapacity
    },
    hasFrameIds,
    hasProbabilities,
    inputs: {
      provenance: props.provenance,
      waveStatus: props.waveStatus,
      strata: props.strata,
      mask: props.mask,
      ...(props.frameIds !== undefined ? {frameIds: props.frameIds} : {}),
      ...(props.inclusionProbabilities !== undefined
        ? {inclusionProbabilities: props.inclusionProbabilities}
        : {})
    },
    outputs: {
      sourceRows: {value: output.sourceRows, format: 'uint32', length: outputCapacity},
      selectedStrata: {value: output.strata, format: 'uint32', length: outputCapacity},
      selectedProbabilities: {
        value: output.inclusionProbabilities,
        format: 'float32',
        length: outputCapacity
      },
      count: {value: status.count, format: 'uint32', length: 1},
      requiredCount: {value: status.requiredCount, format: 'uint32', length: 1},
      overflow: {value: status.overflow, format: 'uint32', length: 1},
      complete: {value: status.complete, format: 'uint32', length: 1},
      unresolvedCount: {value: status.unresolvedCount, format: 'uint32', length: 1},
      inputIncomplete: {value: status.inputIncomplete, format: 'uint32', length: 1}
    }
  } as const;
}

/** Mixed graph operation for ordered continuous-frame response substitution. */
export class GPUContinuousSurveyResponseOperation extends GPUContributorOperation {
  constructor(input: ContinuousSurveyResponseOperationProps) {
    const {id, shape, hasFrameIds, hasProbabilities, inputs, outputs} =
      getSurveyResponseOperationLayout(input, 'gpu');
    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUContinuousSurveyResponse({
          id,
          waves: shape.waves,
          capacity: shape.capacity,
          stratumCount: shape.stratumCount,
          provenance: getView('provenance', 'uint32x4'),
          waveStatus: getView('waveStatus', 'uint32x4'),
          strata: getView('strata', 'uint32'),
          mask: getView('mask', 'uint32'),
          frameIds: hasFrameIds ? getView('frameIds', 'uint32') : undefined,
          inclusionProbabilities: hasProbabilities
            ? getView('inclusionProbabilities', 'float32')
            : undefined,
          output: {
            sourceRows: getView('sourceRows'),
            strata: getView('selectedStrata'),
            inclusionProbabilities: getView('selectedProbabilities'),
            status: {
              count: getView('count'),
              requiredCount: getView('requiredCount'),
              overflow: getView('overflow'),
              complete: getView('complete'),
              unresolvedCount: getView('unresolvedCount'),
              inputIncomplete: getView('inputIncomplete')
            }
          }
        })
    });
  }
}
