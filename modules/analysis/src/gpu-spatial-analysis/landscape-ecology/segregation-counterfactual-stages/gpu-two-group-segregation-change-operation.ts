// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {validateOption} from '../../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUSegregationChange,
  GPU_SEGREGATION_CHANGE_MAXIMUM_SCALES,
  GPU_SEGREGATION_CHANGE_MAXIMUM_UNITS,
  type GPUSegregationChangeProps
} from '../../segregation-change/gpu-segregation-change';
import {
  getGPUSegregationChangeValueCount,
  type GPUSegregationChangeScope
} from '../../segregation-change/segregation-change-layout';
import {getGPUSegregationParameterValues} from '../../segregation/segregation-parameters';

export type TwoGroupSegregationChangeScale = {
  offsets: string;
  neighbors: string;
  weights: string;
  status?: {overflow?: string; candidateOverflow?: string};
};

export type TwoGroupSegregationChangeOperationProps = Pick<
  GPUSegregationChangeProps,
  | 'id'
  | 'spatialForm'
  | 'selfWeight'
  | 'atkinsonInequalityAversion'
  | 'scope'
  | 'supportId'
  | 'counterfactualMethod'
> & {
  /** Packed float32x2 names in baseline, composition-only, spatial-only, final order. */
  populations: readonly [string, string, string, string];
  unitCount: number;
  /** Logical float32 parameter vector. Its layout is that of GPUSegregationChange. */
  parameters?: string;
  /** Logical CSR port names; null is an aspatial scale. Defaults to one aspatial scale. */
  scales?: readonly (TwoGroupSegregationChangeScale | null)[];
  output: {
    indices: string;
    validity: string;
    decomposition: string;
    status: {complete: string};
  };
};

const CHANGE_SCOPES = [
  'global',
  'localEnvironment',
  'localEntropy',
  'localDissimilarity',
  'localTheil'
] as const satisfies readonly GPUSegregationChangeScope[];

/**
 * Runs GPUSegregationChange's deterministic decomposition on generated or caller-supplied
 * two-group tables. The graph views are reinterpreted over their existing buffers, including
 * their byte offsets. The operation accepts the same scopes and spatial forms as the contributor.
 */
export class GPUTwoGroupSegregationChangeOperation extends GPUContributorOperation {
  constructor(props: TwoGroupSegregationChangeOperationProps) {
    const {
      id = 'segregation-change',
      unitCount,
      scope = 'global',
      supportId,
      counterfactualMethod,
      spatialForm,
      selfWeight,
      atkinsonInequalityAversion,
      parameters,
      scales: suppliedScales = [null],
      populations,
      output
    } = props;
    validateCapacity(id, 'unitCount', unitCount, 1, GPU_SEGREGATION_CHANGE_MAXIMUM_UNITS);
    validateOption(id, 'scope', scope, CHANGE_SCOPES);
    validateRequirement(
      id,
      Array.isArray(populations) && populations.length === 4,
      'populations must have four entries'
    );
    validateRequirement(
      id,
      typeof supportId === 'string' && supportId.trim().length > 0,
      'supportId must be a nonempty string'
    );
    validateRequirement(
      id,
      typeof counterfactualMethod === 'string' && counterfactualMethod.trim().length > 0,
      'counterfactualMethod must be a nonempty string'
    );
    validateRequirement(
      id,
      spatialForm === undefined ||
        spatialForm === 'environment' ||
        spatialForm === 'smoothed-population',
      'spatialForm must be environment or smoothed-population'
    );
    getGPUSegregationParameterValues({selfWeight, atkinsonInequalityAversion}, id);
    validateRequirement(
      id,
      Array.isArray(suppliedScales),
      'scales must be an array of CSR ports or null'
    );
    validateCapacity(
      id,
      'scales.length',
      suppliedScales.length,
      1,
      GPU_SEGREGATION_CHANGE_MAXIMUM_SCALES
    );
    const outputStatus = output?.status;
    validateRequirement(
      id,
      outputStatus !== null && typeof outputStatus === 'object',
      'output.status must contain complete'
    );
    const {complete} = captureWritableStatusFields(
      id,
      outputStatus,
      ['complete'],
      'output.status',
      'resource-names'
    );

    const [baseline, compositionOnly, spatialOnly, final] = populations;
    const inputs: Record<string, string> = {baseline, compositionOnly, spatialOnly, final};
    if (parameters !== undefined) inputs['parameters'] = parameters;
    const scales = Array.from(
      suppliedScales,
      (scale: TwoGroupSegregationChangeScale | null, scaleIndex) => {
        if (scale === null) return null;
        const prefix = `scales[${scaleIndex}]`;
        validateRequirement(id, typeof scale === 'object', `${prefix} must be CSR ports or null`);
        const fields = captureConstructionFields(scale, [
          'offsets',
          'neighbors',
          'weights',
          'status'
        ]);
        validateRequirement(
          id,
          fields.status === undefined ||
            (fields.status !== null && typeof fields.status === 'object'),
          `${prefix}.status must contain only overflow and candidateOverflow loss flags`
        );
        const status =
          fields.status &&
          captureWritableStatusFields(
            id,
            fields.status,
            ['overflow', 'candidateOverflow'],
            `${prefix}.status`,
            'resource-names'
          );
        const overflow = status?.overflow;
        const candidateOverflow = status?.candidateOverflow;
        const ports = {
          offsets: `${prefix}.offsets`,
          neighbors: `${prefix}.neighbors`,
          weights: `${prefix}.weights`,
          overflow: overflow === undefined ? undefined : `${prefix}.status.overflow`,
          candidateOverflow:
            candidateOverflow === undefined ? undefined : `${prefix}.status.candidateOverflow`
        };
        inputs[ports.offsets] = fields.offsets;
        inputs[ports.neighbors] = fields.neighbors;
        inputs[ports.weights] = fields.weights;
        if (ports.overflow !== undefined && overflow !== undefined)
          inputs[ports.overflow] = overflow;
        if (ports.candidateOverflow !== undefined && candidateOverflow !== undefined)
          inputs[ports.candidateOverflow] = candidateOverflow;
        return ports;
      }
    );
    const valueCount = getGPUSegregationChangeValueCount(scope, unitCount, 2, scales.length);
    super({
      id,
      inputs,
      outputs: {
        indices: {value: output.indices, format: 'float32', length: 4 * valueCount},
        validity: {value: output.validity, format: 'uint32', length: 4 * valueCount},
        decomposition: {value: output.decomposition, format: 'float32x4', length: valueCount},
        complete: {value: complete, format: 'uint32', length: 1}
      },
      createContributor(getView) {
        const populationViews = (
          ['baseline', 'compositionOnly', 'spatialOnly', 'final'] as const
        ).map(port => {
          const view = getView(port, 'float32x2');
          validateSinglePackedView(view, ['float32x2'], `${id} ${port}`);
          validateViewLength(id, port, view, unitCount);
          return view;
        });
        const weights = scales.map(
          ports =>
            ports && {
              offsets: getView(ports.offsets, 'uint32'),
              neighbors: getView(ports.neighbors, 'uint32'),
              weights: getView(ports.weights, 'float32'),
              status: {
                overflow:
                  ports.overflow === undefined ? undefined : getView(ports.overflow, 'uint32'),
                candidateOverflow:
                  ports.candidateOverflow === undefined
                    ? undefined
                    : getView(ports.candidateOverflow, 'uint32')
              }
            }
        );
        const changeOutput = {
          indices: getView<'float32'>('indices'),
          validity: getView<'uint32'>('validity'),
          decomposition: getView<'float32x4'>('decomposition'),
          status: {complete: getView<'uint32'>('complete')}
        };
        const parameterView =
          parameters === undefined ? undefined : getView('parameters', 'float32');
        return {
          getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>) {
            const asPopulation = (view: GraphDataView<'float32x2'>) =>
              graph.createDataView(view.buffer, {
                format: 'float32',
                length: 2 * unitCount,
                byteOffset: view.byteOffset
              });
            return new GPUSegregationChange({
              id,
              groupCount: 2,
              populations: [
                asPopulation(populationViews[0]),
                asPopulation(populationViews[1]),
                asPopulation(populationViews[2]),
                asPopulation(populationViews[3])
              ],
              supportId,
              counterfactualMethod,
              scope,
              scales: weights,
              spatialForm,
              selfWeight,
              atkinsonInequalityAversion,
              parameters: parameterView,
              output: changeOutput
            }).getCommandNodes(graph);
          }
        };
      }
    });
  }
}
