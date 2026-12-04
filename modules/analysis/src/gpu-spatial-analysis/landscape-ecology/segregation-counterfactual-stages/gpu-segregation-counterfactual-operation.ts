// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {GPUSegregationCounterfactualTables} from './gpu-segregation-counterfactual-tables';
import {
  SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT,
  validateSegregationCounterfactualMethod,
  type SegregationCounterfactualMethod
} from './segregation-counterfactual-parameters';

export type SegregationCounterfactualOperationProps = {
  id?: string;
  baseline: string;
  final: string;
  unitCount: number;
  method: SegregationCounterfactualMethod;
  output: {compositionOnly: string; spatialOnly: string; validity: string};
};

/** Generates both two-group replacement tables as logical values for later mixed-graph stages. */
export class GPUSegregationCounterfactualOperation extends GPUContributorOperation {
  constructor(props: SegregationCounterfactualOperationProps) {
    const {id = 'segregation-counterfactual', baseline, final, unitCount, method, output} = props;
    validateCapacity(id, 'unitCount', unitCount, 1, SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT);
    validateSegregationCounterfactualMethod(id, method);
    validateRequirement(
      id,
      output != null,
      'output must contain the population and validity names'
    );
    super({
      id,
      inputs: {baseline, final},
      outputs: {
        compositionOnly: {value: output.compositionOnly, format: 'float32x2', length: unitCount},
        spatialOnly: {value: output.spatialOnly, format: 'float32x2', length: unitCount},
        validity: {value: output.validity, format: 'uint32', length: 2}
      },
      createContributor(getView) {
        const baselineView = getView('baseline', 'float32x2');
        validateViewLength(id, 'baseline', baselineView, unitCount);
        return new GPUSegregationCounterfactualTables({
          id,
          baseline: baselineView,
          final: getView('final', 'float32x2'),
          method,
          output: {
            compositionOnly: getView<'float32x2'>('compositionOnly'),
            spatialOnly: getView<'float32x2'>('spatialOnly'),
            validity: getView<'uint32'>('validity')
          }
        });
      }
    });
  }
}
