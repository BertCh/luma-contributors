// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_PERMUTATION_IMPORTANCE_MAXIMUM_FEATURE_COUNT} from './permutation-importance-parameters';
import {
  type GPUPermutationImportancePredictor,
  validatePermutationImportanceView
} from './permutation-importance-predictor';

export type GPULinearPermutationImportancePredictorProps = {
  /** Per-frame float32 coefficients in feature order. */
  coefficients: GraphDataView<'float32'>;
  /** Per-frame single float32 intercept. */
  intercept: GraphDataView<'float32'>;
};

/** Adapts a linear regression model. A zero coefficient removes its feature from the dot product. */
export function createLinearPermutationImportancePredictor(
  props: GPULinearPermutationImportancePredictorProps
): GPUPermutationImportancePredictor {
  const inputViews = captureConstructionFields(props, ['coefficients', 'intercept']);
  const {coefficients, intercept} = inputViews;
  const predictor: GPUPermutationImportancePredictor = {
    inputViews,
    estimatedCommandNodeCount: 1,
    validateShape({id, featureCount}) {
      validatePermutationImportanceView(
        id,
        'predictor.coefficients',
        coefficients,
        'float32',
        featureCount
      );
      validatePermutationImportanceView(id, 'predictor.intercept', intercept, 'float32', 1);
    },
    getCommandNodes(graph, {id, features, predictions, rowCount, featureCount}) {
      return [
        createWGSLKernelNode(graph, {
          id,
          operation: 'GPUPermutationImportance',
          variant: 'linear-prediction',
          invocationCount: rowCount,
          bindings: [
            getWGSLKernelBinding('features', features),
            getWGSLKernelBinding('coefficients', coefficients),
            getWGSLKernelBinding('intercept', intercept),
            getWGSLKernelBinding('predictions', predictions, 'read_write')
          ],
          declarations: `${COMPENSATED_SUM_WGSL}
override ROW_COUNT: u32;
override FEATURE_COUNT: u32;`,
          constants: {ROW_COUNT: rowCount, FEATURE_COUNT: featureCount},
          body: /* wgsl */ `var prediction = vec2<f32>(intercept[interceptOffset], 0.0);
  // One bounded dot product per row, with coefficients in feature order.
  for (var featureIndex = 0u; featureIndex < ${GPU_PERMUTATION_IMPORTANCE_MAXIMUM_FEATURE_COUNT}u; featureIndex++) {
    if (featureIndex == FEATURE_COUNT) { break; }
    let coefficient = coefficients[coefficientsOffset + featureIndex];
    if (coefficient != 0.0) {
      let term = coefficient * features[featuresOffset + featureIndex * ROW_COUNT + index];
      addCompensated(&prediction, term);
    }
  }
  predictions[predictionsOffset + index] = getCompensated(prediction);`
        })
      ];
    }
  };
  return Object.freeze(predictor);
}
