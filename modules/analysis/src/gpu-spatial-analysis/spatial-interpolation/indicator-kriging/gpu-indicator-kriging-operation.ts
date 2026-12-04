// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUIndicatorKriging,
  resolveIndicatorKrigingSpatialContext,
  validateIndicatorKrigingNeighborCount,
  type GPUIndicatorKrigingProps
} from './gpu-indicator-kriging';
import {
  getIndicatorKrigingOutputLength,
  getIndicatorKrigingParameterValues,
  getIndicatorKrigingThresholdCount
} from './indicator-kriging-parameters';

/** Graph value names in place of the contributor's packed views. */
export type IndicatorKrigingOperationProps = Omit<
  GPUIndicatorKrigingProps,
  'positions' | 'observations' | 'mask' | 'queries' | 'output'
> & {
  positions: string;
  observations: string;
  mask?: string;
  queries: string;
  queryCount: number;
  output: {
    rawProbabilities: string;
    values: string;
    validity: string;
  };
};

/** Packed-vector operation form of GPUIndicatorKriging with declared query dimensions. */
export class GPUIndicatorKrigingOperation extends GPUContributorOperation {
  constructor(props: IndicatorKrigingOperationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'positions',
      'observations',
      'mask',
      'queries',
      'queryCount',
      'spatialContext',
      'thresholds',
      'covariance',
      'neighborCount',
      'output'
    ]);
    const {positions, observations, mask, queries, queryCount} = snapshot;
    const id = snapshot.id ?? 'indicator-kriging';
    validateRequirement(id, snapshot.output != null, 'output must name three graph values');
    const output = captureConstructionFields(snapshot.output, [
      'rawProbabilities',
      'values',
      'validity'
    ]);
    const thresholdCount = getIndicatorKrigingThresholdCount(
      id,
      snapshot.thresholds,
      snapshot.covariance
    );
    const thresholds = Array.from(snapshot.thresholds);
    const covariance = Array.from(snapshot.covariance, model =>
      model == null
        ? model
        : captureConstructionFields(model, ['model', 'range', 'sill', 'nugget', 'smoothness'])
    );
    getIndicatorKrigingParameterValues(id, thresholds, covariance);
    const neighborCount = validateIndicatorKrigingNeighborCount(id, snapshot.neighborCount);
    const length = getIndicatorKrigingOutputLength(id, queryCount, thresholdCount);
    const spatialContext = resolveIndicatorKrigingSpatialContext(id, snapshot.spatialContext);
    super({
      id,
      inputs: {positions, observations, queries, ...(mask === undefined ? {} : {mask})},
      outputs: {
        rawProbabilities: {value: output.rawProbabilities, format: 'float32', length},
        values: {value: output.values, format: 'float32', length},
        validity: {value: output.validity, format: 'uint32', length}
      },
      emptyOutputPorts: ['rawProbabilities', 'values', 'validity'],
      createContributor: getView => {
        const queryView = getView('queries', 'float32x2');
        validateViewLength(id, 'queries', queryView, queryCount);
        return new GPUIndicatorKriging({
          id,
          spatialContext,
          positions: getView('positions', 'float32x2'),
          observations: getView('observations', 'float32'),
          mask: mask === undefined ? undefined : getView('mask', 'uint32'),
          queries: queryView,
          thresholds,
          covariance,
          neighborCount,
          output: {
            rawProbabilities: getView('rawProbabilities', 'float32'),
            values: getView('values', 'float32'),
            validity: getView('validity', 'uint32')
          }
        });
      }
    });
  }
}
