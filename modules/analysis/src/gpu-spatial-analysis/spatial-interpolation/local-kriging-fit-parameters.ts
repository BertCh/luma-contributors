// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUCoregionalizationFitProps} from '../../dataframe-analysis/pair-statistics/gpu-coregionalization-fit';
import {
  getGPULocalKrigingParameterLength,
  MAXIMUM_PREDICTION_COVARIANCE_MODEL_CODE
} from './prediction-covariance';

/** The fit parameters, fitted matrices and usability flags needed for resident prediction. */
export type LocalKrigingCoregionalizationFit<
  FloatPort = GraphDataView<'float32'>,
  StatusPort = GraphDataView<'uint32'>
> = Pick<GPUCoregionalizationFitProps, 'variableCount' | 'structureCount'> & {
  parameters: FloatPort;
  output: {
    matrices: FloatPort;
    status: {validity: StatusPort; converged: StatusPort; iterationLimitReached: StatusPort};
  };
};

/** @internal Select only the fields prediction consumes and keep the live ports by identity. */
export function snapshotLocalKrigingCoregionalizationFit<FloatPort, StatusPort>(
  id: string,
  fit: LocalKrigingCoregionalizationFit<FloatPort, StatusPort>
): LocalKrigingCoregionalizationFit<FloatPort, StatusPort> {
  validateRequirement(
    id,
    Boolean(fit) && typeof fit === 'object',
    'coregionalizationFit must be a fit port'
  );
  const snapshot = captureConstructionFields(fit, [
    'variableCount',
    'structureCount',
    'parameters',
    'output'
  ]);
  validateRequirement(
    id,
    Boolean(snapshot.output) && typeof snapshot.output === 'object',
    'coregionalizationFit.output must provide matrices and status'
  );
  const output = captureConstructionFields(snapshot.output, ['matrices', 'status']);
  validateRequirement(
    id,
    Boolean(output.status) && typeof output.status === 'object',
    'coregionalizationFit.output.status must provide validity, converged and iterationLimitReached'
  );
  const status = captureConstructionFields(output.status, [
    'validity',
    'converged',
    'iterationLimitReached'
  ]);
  return Object.freeze({...snapshot, output: Object.freeze({...output, status})});
}

/**
 * Adapt fit parameters `[tolerance, structures...]` and structure-major matrices in one bounded
 * dispatch. Its parameter buffer is shared across all query chunks and owned by the graph.
 * @internal
 */
export function createLocalKrigingFitParameterNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  fit: LocalKrigingCoregionalizationFit
) {
  const {variableCount, structureCount} = fit;
  const matrixStride = variableCount ** 2;
  const coefficientOffset = 4 + 4 * structureCount;
  const parameters = createTransientView(
    graph,
    `${id}-fit-covariance`,
    'float32',
    getGPULocalKrigingParameterLength(structureCount, variableCount)
  );
  const {validity, converged, iterationLimitReached} = fit.output.status;
  const node = createWGSLKernelNode(graph, {
    id: `${id}-fit-parameters`,
    operation: 'GPULocalKriging',
    variant: 'fit-parameters',
    // The GPULocalKriging constructor matches the fit dimensions to the validated extended layout:
    // GPU_LOCAL_KRIGING_EXTENDED_MAXIMUM_STRUCTURE_COUNT = 8 and
    // GPU_LOCAL_KRIGING_EXTENDED_MAXIMUM_VARIABLE_COUNT = 8.
    // contract-allow: single-invocation Visits at most 8 structures with 64 matrix entries each.
    invocationCount: 1,
    bindings: [
      {name: 'fitParameters', view: fit.parameters, type: 'f32', access: 'read'},
      {name: 'matrices', view: fit.output.matrices, type: 'f32', access: 'read'},
      {name: 'validity', view: validity, type: 'u32', access: 'read'},
      {name: 'converged', view: converged, type: 'u32', access: 'read'},
      {name: 'iterationLimitReached', view: iterationLimitReached, type: 'u32', access: 'read'},
      {name: 'predictionParameters', view: parameters, type: 'f32', access: 'read_write'}
    ],
    declarations: `${IS_FINITE_VALUE_WGSL}
const STRUCTURE_COUNT: u32 = ${structureCount}u;
const MATRIX_STRIDE: u32 = ${matrixStride}u;
const COEFFICIENT_OFFSET: u32 = ${coefficientOffset}u;`,
    body: `// A zero header makes every query reject the fit, even on replay after a valid fit.
predictionParameters[predictionParametersOffset] = 0.0;
if (validity[validityOffset] != 1u || converged[convergedOffset] != 1u ||
    iterationLimitReached[iterationLimitReachedOffset] != 0u) { return; }
var covarianceScale = 0.0;
for (var structure = 0u; structure < STRUCTURE_COUNT; structure++) {
  let fitBase = fitParametersOffset + 1u + 4u * structure;
  let predictionBase = predictionParametersOffset + 4u + 4u * structure;
  let modelCode = fitParameters[fitBase];
  let nugget = fitParameters[fitBase + 1u];
  let sill = fitParameters[fitBase + 2u];
  let range = fitParameters[fitBase + 3u];
  let totalSill = nugget + sill;
  if (!(modelCode >= 0.0 && modelCode <= ${MAXIMUM_PREDICTION_COVARIANCE_MODEL_CODE}.0 &&
        floor(modelCode) == modelCode) ||
      !(nugget >= 0.0 && sill >= 0.0 && totalSill > 0.0 && isFiniteValue(totalSill)) ||
      !(range > 0.0 && isFiniteValue(range))) { return; }
  predictionParameters[predictionBase] = modelCode;
  predictionParameters[predictionBase + 1u] = nugget;
  predictionParameters[predictionBase + 2u] = sill;
  predictionParameters[predictionBase + 3u] = range;
  var maximumCoefficient = 0.0;
  for (var entry = 0u; entry < MATRIX_STRIDE; entry++) {
    let coefficientIndex = structure * MATRIX_STRIDE + entry;
    let coefficient = matrices[matricesOffset + coefficientIndex];
    if (!isFiniteValue(coefficient)) { return; }
    maximumCoefficient = max(maximumCoefficient, abs(coefficient));
    predictionParameters[predictionParametersOffset + COEFFICIENT_OFFSET + coefficientIndex] = coefficient;
  }
  let structureScale = totalSill * maximumCoefficient;
  if (!isFiniteValue(structureScale)) { return; }
  covarianceScale = max(covarianceScale, structureScale);
}
predictionParameters[predictionParametersOffset + 1u] = 0.0;
predictionParameters[predictionParametersOffset + 2u] = 0.0;
predictionParameters[predictionParametersOffset + 3u] = 0.0;
predictionParameters[predictionParametersOffset] = select(covarianceScale, 1.0, covarianceScale == 0.0);`
  });
  return {parameters, node};
}
