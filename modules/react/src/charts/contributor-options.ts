// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialAnalysisDataKind} from '@luma-contributors/analysis/catalog';
import {
  OUTPUT_PLANS,
  getContributorChartPlan,
  getContributorFieldView,
  type ChartContributor,
  type ContributorChartType
} from './contributor-plan';
import fields from './contributor-fields.json';

export {
  CONTRIBUTOR_CHART_TYPES,
  getContributorColumnView,
  type ContributorChartType
} from './contributor-plan';

export type ContributorChartOption = {
  measure: string;
  view: ContributorChartType;
} & (
  | {source: 'suggestion'}
  | {source: 'kind'; kind: GPUSpatialAnalysisDataKind}
  | {source: 'field' | 'status'; field: string}
  | {source: 'relationship'; field: string; xField: string; view: 'scatter'}
);

const FIELDS: Record<string, Record<string, readonly string[]>> = {
  ...fields,
  '@luma-contributors/acoustics/wave-simulation': {
    GPUWaveEquationOperation: ['current', 'previous'],
    GPUWaveEquation1D: ['current', 'previous'],
    GPUWaveEquation2D: ['current', 'previous'],
    GPUWaveEquation3D: ['current', 'previous']
  },
  '@luma-contributors/acoustics/signal-processing': {
    GPUSpectrogram: ['magnitudes'],
    GPUSpectrogramOperation: ['magnitudes']
  },
  '@luma-contributors/acoustics/gpu-synthesis': {
    GPUMimoConvolver: ['outputs'],
    GPUModalBank: ['output', 'state'],
    GPUSynthesisEngine: ['getOutputBuffer()'],
    GPUMembraneBank: ['output', 'displacement'],
    GPUStiffStringBank: ['output', 'displacement']
  }
};

// Offer these comparisons only when both fields are declared on this contributor.
// Hosts must explicitly confirm row alignment before any two arrays are paired.
const COMPARISONS = [
  ['cleanObservations', 'observations'],
  ['steps.stepSize', 'steps.relativeError'],
  ['steps.stepSize', 'steps.taylorRemainder'],
  ['jacobianDotProduct', 'adjointDotProduct'],
  ['slope', 'hillshade'],
  ['u', 'v'],
  ['mean', 'standardDeviation'],
  ['mean', 'variance'],
  ['featureAreas', 'pointCount'],
  ['pointCount', 'densities'],
  ['minimum', 'maximum'],
  ['lengths', 'volumes'],
  ['flowCounts', 'flowWeights'],
  ['fitted', 'residuals'],
  ['fitted', 'hatDiagonal'],
  ['hatDiagonal', 'residuals'],
  ['coefficients', 'standardErrors'],
  ['coefficients', 'tStatistics'],
  ['meanDistances', 'semivariances'],
  ['meanDistances', 'robustSemivariances'],
  ['semivariances', 'robustSemivariances'],
  ['pairCounts', 'semivariances'],
  ['crossValidationPrediction', 'crossValidationVariance'],
  ['values', 'variance'],
  ['zScores', 'spatialLag'],
  ['localI', 'pValues'],
  ['zScores', 'pValues'],
  ['neighborCounts', 'localI'],
  ['pValues', 'adjustedPValues'],
  ['pseudoPValues', 'adjustedPValues'],
  ['closeness', 'betweenness'],
  ['closeness', 'harmonicCloseness'],
  ['cumulative', 'gravity'],
  ['degree.output', 'inDegree.output'],
  ['filledElevation', 'accumulation'],
  ['pilotDensities', 'pointBandwidths'],
  ['previous', 'current'],
  ['counts', 'probabilities'],
  ['counts', 'weightSums'],
  ['eigenvalues', 'explainedVarianceRatio'],
  ['distances', 'weights'],
  ['rainfall', 'snowfall'],
  ['actualVaporPressure', 'vaporPressureDeficit'],
  ['correlations', 'pValues'],
  ['coreDistances', 'reachabilityDistances']
] as const;

/** The first item preserves the original default. Field paths describe potential outputs
 * across modes, not a promise that a particular execution materialized them. */
export function getContributorChartOptions(operator: ChartContributor): ContributorChartOption[] {
  const options: ContributorChartOption[] = [
    {source: 'suggestion', ...getContributorChartPlan(operator)}
  ];
  const declared = FIELDS[operator.package]?.[operator.exportName] ?? [];
  const paths = new Set(declared);
  for (const field of declared) {
    const status = /(?:^|\.)status\./.test(field);
    options.push({
      source: status ? 'status' : 'field',
      field,
      measure: field,
      view: getContributorFieldView(operator, field)
    });
  }
  // Nested recipe products and intermediates can have independent row domains.
  const prefixes = new Set(declared.map(field => field.slice(0, field.lastIndexOf('.') + 1)));
  prefixes.add('');
  for (const prefix of prefixes) {
    for (const [horizontal, vertical] of COMPARISONS) {
      const xField = prefix + horizontal;
      const field = prefix + vertical;
      if (paths.has(field) && paths.has(xField))
        options.push({
          source: 'relationship',
          view: 'scatter',
          field,
          xField,
          measure: field + ' vs ' + xField
        });
    }
  }
  if ('outputs' in operator) {
    for (const kind of new Set(operator.outputs))
      options.push({source: 'kind', kind, ...OUTPUT_PLANS[kind]});
    for (const name of new Set(operator.status === 'unknown' ? [] : operator.status)) {
      const field = 'status.' + name;
      if (!paths.has(field) && !paths.has(name))
        options.push({
          source: 'status',
          field,
          measure: field,
          view: getContributorFieldView(operator, field)
        });
    }
  }
  return options;
}
