// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUOrdinaryLeastSquaresModelResult,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ADJUSTED_R_SQUARED,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ROW_COUNT,
  GPUOrdinaryLeastSquares,
  type GPUOrdinaryLeastSquaresReadback
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapDataset} from '../../session';
import {asNumber, formatNumber} from '../statistics-input';
import type {ToolRun} from '../types';
import type {ColumnGraph} from './column-graph';
import {createModelStorage, type packModel} from './gs-2-model';
import {getPreservedFieldSummary} from './gv-7-precision';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

export const LINEAR_CONTRIBUTOR = 'GPUOrdinaryLeastSquares';

export function addLinearFit(
  context: ColumnGraph,
  packed: ReturnType<typeof packModel>,
  predictorCount: number
) {
  const {float, unsigned} = createModelStorage(context);
  const rowCount = packed.response.length;
  const coefficientCount = predictorCount + 1;
  const coefficients = float('coefficients', coefficientCount);
  const standardErrors = float('standard-errors', coefficientCount);
  const tStatistics = float('t-statistics', coefficientCount);
  const summary = float('model-summary', GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH);
  const status = unsigned('model-code');
  const residuals = float('residuals', rowCount);
  const fitted = float('fitted', rowCount);
  const predictions = float('predictions', rowCount);
  const fit = new GPUOrdinaryLeastSquares({
    predictorCount,
    predictors: float('predictors', packed.predictors).view,
    response: float('response', packed.response).view,
    output: {
      coefficients: coefficients.view,
      standardErrors: standardErrors.view,
      tStatistics: tStatistics.view,
      summary: summary.view,
      status: {code: status.view},
      residuals: residuals.view,
      fitted: fitted.view,
      predictions: predictions.view
    }
  });
  // The refined scalar slope avoids the two rounding steps in the Cholesky backsolve.
  context.graph.add({getCommandNodes: graph => fit.getCommandNodes(graph, true)});
  return {
    coefficients,
    standardErrors,
    tStatistics,
    summary,
    status,
    residuals,
    fitted,
    predictions
  };
}

type LinearResult = GPUOrdinaryLeastSquaresReadback & {
  residuals: Float32Array;
  fitted: Float32Array;
  predictions: Float32Array;
};

export async function readLinearFit(
  {signal}: ToolRun,
  output: ReturnType<typeof addLinearFit>,
  completeCount: number
): Promise<LinearResult> {
  const status = await readUint32Buffer(output.status.buffer, signal, 1);
  checkStatusWord(
    status,
    'WebGPU ordinary least squares (choose the CPU engine or include more complete rows and independent predictors)'
  );
  const [coefficients, standardErrors, tStatistics, summary, residuals, fitted, predictions] =
    await Promise.all(
      [
        output.coefficients,
        output.standardErrors,
        output.tStatistics,
        output.summary,
        output.residuals,
        output.fitted,
        output.predictions
      ].map(({buffer, view}) => readFloat32Buffer(buffer, signal, view.length))
    );
  if (summary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ROW_COUNT] !== completeCount)
    throw new Error('WebGPU ordinary least squares returned an unexpected row count.');
  return {
    status,
    coefficients,
    standardErrors,
    tStatistics,
    summary,
    residuals,
    fitted,
    predictions
  };
}

export type SpatialDiagnosis = {
  statistic: number | null;
  permutation: number | null;
  count: number;
  detail: string;
};

export function assembleLinearFit(
  {layer, rows, values}: ToolRun,
  names: readonly string[],
  result: LinearResult,
  contributors: readonly string[],
  spatial?: SpatialDiagnosis
): MapDataset {
  const model = getGPUOrdinaryLeastSquaresModelResult(result, {predictorNames: names});
  if (!Number.isFinite(model.rSquared))
    throw new Error('Choose a response with variation on complete rows.');
  const adjusted = result.summary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ADJUSTED_R_SQUARED];
  const summary = [
    {label: 'Fitted rows', value: formatNumber(model.rowCount)},
    {label: 'R²', value: formatNumber(model.rSquared)},
    {label: 'Adjusted R²', value: formatNumber(adjusted)},
    {label: 'AICc', value: formatNumber(model.correctedAkaikeInformationCriterion)},
    {label: 'Condition number', value: formatNumber(model.conditioning?.conditionNumber)},
    {label: 'Jarque–Bera p', value: formatNumber(model.tests['jarqueBera'].pValue)},
    {label: 'Breusch–Pagan p', value: formatNumber(model.tests['breuschPagan'].pValue)},
    {label: 'Koenker–Bassett p', value: formatNumber(model.tests['koenkerBassett'].pValue)}
  ];
  if (spatial)
    summary.push(
      {label: 'Residual Moran’s I', value: formatNumber(spatial.statistic)},
      {label: 'Permutation p', value: formatNumber(spatial.permutation)},
      {label: 'Connected residuals', value: formatNumber(spatial.count)}
    );
  const response = values['response'];
  const field = 'Residual · ' + response;
  const fittedField = 'Fitted · ' + response;
  const predictionField = 'Prediction · ' + response;
  const spatialFields = spatial
    ? {
        'Residual Moran’s I': spatial.statistic,
        'Residual Moran permutation p': spatial.permutation
      }
    : {};
  return {
    name: 'Regression · ' + values['response'],
    source:
      layer.name +
      ' · Ordinary least squares with intercept on ' +
      model.rowCount +
      ' complete rows. ' +
      values['response'] +
      ' explained by ' +
      names.join(', ') +
      '. R² ' +
      formatNumber(model.rSquared) +
      '.' +
      (model.status.illConditioned ? ' Ill-conditioned fit. Check for collinearity.' : '') +
      (spatial ? ' ' + spatial.detail : '') +
      ' WebGPU ran ' +
      contributors.join(', ') +
      '.',
    summary: [
      ...summary,
      ...(getPreservedFieldSummary(layer, [
        field,
        fittedField,
        predictionField,
        'Model R²',
        ...Object.keys(spatialFields)
      ]) ?? [])
    ],
    table: model.coefficients.map(coefficient => ({
      Term: coefficient.name,
      Estimate: asNumber(coefficient.estimate),
      'Std. error': asNumber(coefficient.standardError),
      't statistic': asNumber(coefficient.statistic),
      'Two-sided p': asNumber(coefficient.pValue)
    })),
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      return {
        ...feature,
        properties: {
          ...feature.properties,
          [field]: asNumber(result.residuals[index]),
          [fittedField]: asNumber(result.fitted[index]),
          [predictionField]: asNumber(result.predictions[index]),
          'Model R²': model.rSquared,
          ...spatialFields
        }
      };
    }),
    style: {field, method: 'symmetric', palette: 'Diverging'}
  };
}
