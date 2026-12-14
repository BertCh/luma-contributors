// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  calculateRates,
  checkRates,
  checkVariable,
  getColumn,
  getHostObservations,
  getLocalPatternField,
  getPermutations,
  getRateFields,
  packLogExposure,
  packObservations
} from './statistics-input';
import type {ProcessingTool, ToolField, ToolInput, ToolValues} from './types';

const GROUP = 'Spatial statistics';
const FIELD: ToolField = {type: 'numeric', key: 'field', label: 'Variable'};
const NEIGHBOR_DESCRIPTION =
  'Rook edges and queen vertices match exactly after polygon coordinates are rounded to float32. The tool reports distinct vertices that round to the same point.';
const NEIGHBORS: ToolField = {
  type: 'select',
  key: 'criterion',
  label: 'Neighbors',
  default: 'queen',
  options: [
    {value: 'queen', label: 'Queen · shared vertices'},
    {value: 'rook', label: 'Rook · shared edges'}
  ],
  hint: 'Matches float32 boundary coordinates exactly on filtered polygons.'
};
const SHUFFLES = [99, 499, 999].map(value => ({
  value: String(value),
  label: value + ' permutations'
}));
const PERMUTATIONS: ToolField = {
  type: 'select',
  key: 'permutations',
  label: 'Inference',
  default: '99',
  options: SHUFFLES,
  hint: 'Two-sided randomization with seed 1. More draws improve probability resolution.'
};
const LOCAL_FIELDS: ToolField[] = [
  NEIGHBORS,
  {
    ...PERMUTATIONS,
    default: '999',
    options: [{value: '0', label: 'Analytic · 4+ neighbors'}, ...SHUFFLES],
    hint: 'Conditional permutations use seed 1 and require at least one valid neighbor. Islands remain untested.'
  },
  {
    type: 'select',
    key: 'correction',
    label: 'Multiple testing',
    default: 'BH',
    options: [
      {value: 'BH', label: 'Benjamini–Hochberg'},
      {value: 'Bonferroni', label: 'Bonferroni'},
      {value: 'Raw', label: 'No correction'}
    ]
  },
  {
    type: 'select',
    key: 'alpha',
    label: 'Significance threshold',
    default: '0.05',
    options: [
      {value: '0.01', label: '1%'},
      {value: '0.05', label: '5%'},
      {value: '0.1', label: '10%'}
    ]
  }
];
const RATE_FIELDS: ToolField[] = [
  {
    type: 'numeric',
    key: 'cases',
    label: 'Event count',
    hint: 'Use counts of observed events.'
  },
  {
    type: 'numeric',
    key: 'population',
    label: 'Population at risk',
    hint: 'Missing pairs and zero populations are excluded.'
  },
  {
    type: 'select',
    key: 'scale',
    label: 'Report rates per',
    default: '1000',
    options: [
      {value: '1', label: '1 person'},
      {value: '100', label: '100 people'},
      {value: '1000', label: '1,000 people'},
      {value: '100000', label: '100,000 people'}
    ]
  }
];
const ORDER: ToolField = {
  type: 'number',
  key: 'order',
  label: 'Neighbor order',
  default: 1,
  min: 1,
  max: 6,
  step: 1,
  hint: 'Order 2 includes neighbors of neighbors, excluding immediate neighbors and the original area.'
};
const MODEL_FIELDS: ToolField[] = [
  {type: 'numeric', key: 'response', label: 'Response'},
  {type: 'numeric', key: 'predictor', label: 'Predictor'},
  {type: 'numeric', key: 'second', label: 'Second predictor', optional: true},
  {type: 'numeric', key: 'third', label: 'Third predictor', optional: true}
];

function requirePair({layer, rows}: ToolInput) {
  let count = 0;
  for (const column of layer.columns) {
    if (rows.some(row => Number.isFinite(column.values[row]))) count++;
    if (count === 2) return undefined;
  }
  return 'Include two numeric fields in the selected rows.';
}

function requireVariable(
  minimum: number,
  precision: 'float32' | 'host' = 'float32',
  binary = false
) {
  return ({layer, rows}: ToolInput) => {
    for (const column of layer.columns) {
      let count = 0;
      let first = 0;
      let varies = false;
      for (const row of rows) {
        const value = precision === 'host' ? column.values[row] : Math.fround(column.values[row]);
        if (!Number.isFinite(value)) continue;
        if (binary && value !== 0 && value !== 1) {
          count = 0;
          break;
        }
        if (!count) first = value;
        varies ||= value !== first;
        count++;
        if (!binary && count >= minimum && varies) return undefined;
      }
      if (count >= minimum && varies) return undefined;
    }
    return binary
      ? 'Include a field with both 0 and 1 outcomes.'
      : 'Include at least ' + minimum + ' varying, finite observations in one field.';
  };
}

function checkModel(input: ToolInput, values: ToolValues, poisson = false) {
  const fields = [
    values['response'],
    values['predictor'],
    values['second'],
    values['third']
  ].filter(Boolean);
  if (new Set(fields).size !== fields.length)
    return 'Choose distinct response and predictor fields.';
  const columns = fields.map(field => getColumn(input, field));
  const exposure = poisson && values['exposure'] ? getColumn(input, values['exposure']) : undefined;
  const complete = input.rows.filter(
    row =>
      columns.every(column => Number.isFinite(Math.fround(column[row]))) &&
      (!exposure || Number.isFinite(packLogExposure(exposure[row])))
  );
  if (complete.length <= fields.length) return 'Include more complete rows or remove a predictor.';
  if (poisson && !complete.some(row => columns[0][row] > 0))
    return 'Include at least one event on complete rows.';
  if (
    (poisson ? columns.slice(1) : columns).some(
      column => !complete.some(row => Math.fround(column[row]) !== Math.fround(column[complete[0]]))
    )
  )
    return poisson
      ? 'All predictors must vary on complete rows at float32 precision.'
      : 'All variables must vary on complete rows at float32 precision.';
  return undefined;
}

function checkOutcome(input: ToolInput, values: ToolValues, binary: boolean) {
  const response = getColumn(input, values['response']);
  if (
    input.rows.some(
      row =>
        Number.isFinite(response[row]) &&
        (!Number.isInteger(response[row]) ||
          response[row] < 0 ||
          response[row] > (binary ? 1 : 2 ** 24))
    )
  )
    return binary
      ? 'Choose a response coded 0 or 1.'
      : 'Use whole event counts between 0 and 16,777,216.';
  if (!binary) {
    for (const key of ['predictor', 'second', 'third']) {
      if (!values[key]) continue;
      const predictor = getColumn(input, values[key]);
      if (
        input.rows.some(
          row => Number.isFinite(predictor[row]) && Math.abs(Math.fround(predictor[row])) > 1024
        )
      )
        return 'Standardize predictors with absolute values above 1,024 before fitting.';
    }
    if (values['exposure']) {
      const exposure = getColumn(input, values['exposure']);
      if (
        input.rows.some(
          row =>
            Number.isFinite(exposure[row]) &&
            (exposure[row] <= 0 || Math.abs(packLogExposure(exposure[row])) > 20)
        )
      )
        return 'Choose a positive exposure whose natural logarithm is between −20 and 20.';
    }
  }
  return checkModel(input, values, !binary);
}

function getLocalOutputFields(metric: string, values: ToolValues) {
  return [
    metric,
    'Pattern (BH 5%)',
    getLocalPatternField(String(values['correction'] ?? 'BH'), Number(values['alpha'] ?? 0.05)),
    'p-value',
    'BH adjusted p',
    'Selected p',
    'Neighbors'
  ];
}

function getRegressionOutputFields(values: ToolValues) {
  return [
    'Residual · ' + values['response'],
    'Fitted · ' + values['response'],
    'Prediction · ' + values['response'],
    'Model R²'
  ];
}

const AREA_OPTIONS = {group: GROUP, kinds: ['polygon'] as const};
const LOCAL_OPTIONS = {
  ...AREA_OPTIONS,
  minimumRows: 5,
  check: requireVariable(5),
  engine: 'WebGPU' as const,
  fields: [FIELD, ...LOCAL_FIELDS],
  output: 'Statistic, neighbor count, probabilities and pattern classes'
};

type StatisticsTool = ProcessingTool & {outputFields: (values: ToolValues) => readonly string[]};

const statisticsToolDefinitions: StatisticsTool[] = [
  {
    ...LOCAL_OPTIONS,
    id: 'local-moran',
    name: 'Local Moran’s I',
    question: 'Where do similar values cluster, and which areas are outliers?',
    description:
      'Compare each value with its neighbors using equal weights. Classify high and low clusters and outliers. Reads five 32-bit values per polygon.',
    contributors: ['GPULocalMoran', 'GPULocalPermutationTest', 'GPUMultipleTestingAdjustment'],
    templates: ['cluster-and-outlier-map'],
    outputFields: values => getLocalOutputFields('Local Moran’s I', values),
    validate: (input, values) => checkVariable(packObservations(input, values['field']), 5),
    run: async input => (await import('./statistics-gpu')).runSpatialTest(input, 'local')
  },
  {
    ...LOCAL_OPTIONS,
    id: 'getis-ord',
    name: 'Getis-Ord Gi*',
    question: 'Where are significant hot and cold spots among polygons?',
    description:
      'Compare each polygon and its neighbors with the overall distribution. The focal value and neighbor mean receive equal weight. Reads four 32-bit values per polygon.',
    contributors: ['GPUHotSpotAnalysis', 'GPULocalPermutationTest', 'GPUMultipleTestingAdjustment'],
    outputFields: values => getLocalOutputFields('Gi* z-score', values),
    validate: (input, values) =>
      checkVariable(packObservations(input, values['field']), 5, getPermutations(values, 999) > 0),
    run: async input => (await import('./statistics-gpu')).runSpatialTest(input, 'hot')
  },
  {
    ...AREA_OPTIONS,
    id: 'global-spatial',
    name: 'Global Moran’s I and Geary’s C',
    question: 'Do neighboring areas tend to have similar values overall?',
    description:
      'Test spatial autocorrelation with row-standardized weights, excluding islands and missing observations. Reads a 96-byte summary. The map retains the input values.',
    output: 'Global statistics and two-sided analytic probabilities',
    engine: 'WebGPU',
    fields: [FIELD, NEIGHBORS],
    minimumRows: 4,
    contributors: ['GPUGlobalSpatialStatistics'],
    check: requireVariable(4),
    outputFields: () => [
      'Global Moran’s I',
      'Global Geary’s C',
      'Global Moran p (randomization)',
      'Global Geary p (randomization)'
    ],
    validate: (input, values) => checkVariable(packObservations(input, values['field']), 4),
    run: async input => (await import('./statistics-gpu')).runSpatialTest(input, 'global')
  },
  {
    id: 'rate-smoothing',
    name: 'Empirical Bayes rates',
    group: GROUP,
    question: 'How do rates compare after accounting for small populations?',
    description:
      'Shrink unstable rates toward the pooled rate. The global prior variance is clamped to zero when counts show no excess variation.',
    output: 'Smoothed and raw rates, local weights and expected events',
    engine: 'CPU',
    fields: RATE_FIELDS,
    minimumRows: 2,
    check: requirePair,
    contributors: ['GPUEmpiricalBayesRates'],
    outputFields: getRateFields,
    validate: (input, values) => checkRates(input, values, 2),
    run: input => calculateRates(input)
  },
  {
    id: 'excess-risk',
    name: 'Excess risk',
    group: GROUP,
    question: 'Where are observed event counts above expectation?',
    description:
      'Divide observed counts by expected counts using the pooled rate. A ratio above one indicates more events than expected. This is descriptive.',
    output: 'Observed to expected ratio and expected events',
    engine: 'CPU',
    fields: RATE_FIELDS,
    minimumRows: 2,
    check: requirePair,
    contributors: ['addExcessRiskRecipe', 'GPUEmpiricalBayesRates'],
    templates: ['excess-risk'],
    outputFields: getRateFields,
    validate: (input, values) => checkRates(input, values, 2),
    run: input => calculateRates(input, true)
  },
  {
    ...LOCAL_OPTIONS,
    id: 'rate-clusters',
    name: 'Rate cluster map',
    question: 'Where do unusually high or low rates cluster?',
    description:
      'Smooth rates with global empirical Bayes, then test the smoothed rates using local Moran’s I.',
    output: 'Raw rates, smoothed rates, local statistics and patterns',
    fields: [...RATE_FIELDS, ...LOCAL_FIELDS],
    check: requirePair,
    contributors: [
      'GPUEmpiricalBayesRates',
      'GPULocalMoran',
      'GPULocalPermutationTest',
      'GPUMultipleTestingAdjustment'
    ],
    templates: ['rate-cluster-map'],
    outputFields: values => [
      ...getRateFields(values),
      ...getLocalOutputFields('Local Moran’s I', values)
    ],
    validate: (input, values) => checkRates(input, values, 5),
    run: async input => (await import('./statistics-gpu')).runSpatialTest(input, 'rate')
  },
  {
    ...AREA_OPTIONS,
    id: 'contiguity-lag',
    name: 'Contiguity lag',
    question: 'How does each area compare with its neighbors?',
    description:
      'Calculate the mean of adjacent areas at exactly the selected order. Missing observations and islands receive no estimate.',
    output: 'Neighbor mean, deviation and link count',
    engine: 'CPU',
    fields: [FIELD, NEIGHBORS, ORDER],
    minimumRows: 2,
    contributors: ['GPUContiguityWeights', 'GPUSpatialWeightsAlgebra'],
    outputFields: values => [
      'Order ' + Number(values['order'] ?? 1) + ' mean · ' + values['field'],
      'Difference from neighbors',
      'Neighbors at order'
    ],
    run: async input => (await import('./statistics-model')).runContiguityLag(input)
  },
  {
    ...AREA_OPTIONS,
    id: 'correlogram',
    name: 'Contiguity correlogram',
    question: 'At what neighborhood scale does association fade?',
    description:
      'Compare global Moran’s I across exact neighbor orders. Exclude missing endpoints and islands separately for each order. Probabilities are unadjusted across orders.',
    output: 'Statistics by order and a first-order mean map',
    engine: 'CPU',
    fields: [FIELD, NEIGHBORS, {...ORDER, label: 'Maximum order', default: 3}, PERMUTATIONS],
    minimumRows: 3,
    contributors: ['addContiguityOrderCorrelogramRecipe', 'GPUSpatialWeightsAlgebra'],
    check: requireVariable(3, 'host'),
    templates: ['contiguity-correlogram'],
    outputFields: values => [
      'First-order mean · ' + values['field'],
      ...[1, 2, 3, 4, 5, 6]
        .filter(order => order <= Number(values['order'] ?? 3))
        .map(order => 'Moran’s I · order ' + order)
    ],
    validate: (input, values) => checkVariable(getHostObservations(input, values['field']), 3),
    run: async input => (await import('./statistics-model')).runCorrelogram(input)
  },
  {
    group: GROUP,
    id: 'regression',
    name: 'Linear regression',
    question: 'Which attributes explain variation in an outcome?',
    description:
      'Fit ordinary least squares with an intercept and up to three predictors. Complete rows train the model. Predict where only the response is missing.',
    output: 'Residual map, predictions, fit diagnostics and coefficient table',
    engine: 'CPU',
    fields: MODEL_FIELDS,
    minimumRows: 3,
    check: requirePair,
    contributors: ['GPUOrdinaryLeastSquares'],
    outputFields: getRegressionOutputFields,
    validate: (input, values) => checkModel(input, values),
    run: async input => (await import('./statistics-model')).runRegression(input, false)
  },
  {
    group: GROUP,
    id: 'poisson-regression',
    name: 'Poisson regression',
    question: 'How do event counts vary with exposure and local conditions?',
    description:
      'Fit a log-link count model on complete rows. An optional population or time at risk enters as a log offset. Standardize predictors outside ±1,024.',
    output: 'Fitted count map, raw residuals and coefficients',
    engine: 'CPU',
    fields: [
      {...MODEL_FIELDS[0], label: 'Event count'},
      ...MODEL_FIELDS.slice(1),
      {
        key: 'exposure',
        type: 'numeric',
        label: 'Exposure',
        optional: true,
        hint: 'Positive values in original units. The model takes the natural logarithm.'
      }
    ],
    minimumRows: 3,
    check: requirePair,
    contributors: ['GPUGlobalPoissonGLM'],
    outputFields: values => ['Fitted count · ' + values['response'], 'Poisson residual'],
    validate: (input, values) => checkOutcome(input, values, false),
    run: async input => (await import('./statistics-model')).runOutcomeModel(input, false)
  },
  {
    group: GROUP,
    id: 'probit-regression',
    name: 'Binary probit regression',
    question: 'Where is an observed outcome more likely?',
    description:
      'Fit a binary outcome with a standard normal link on complete rows. Both outcomes must be represented without perfect separation.',
    output: 'Probability map, residuals and coefficient standard errors',
    engine: 'CPU',
    fields: [{...MODEL_FIELDS[0], label: 'Outcome (0 or 1)'}, ...MODEL_FIELDS.slice(1)],
    minimumRows: 3,
    check: input => requirePair(input) ?? requireVariable(3, 'float32', true)(input),
    contributors: ['GPUProbitRegression'],
    outputFields: values => ['Probability · ' + values['response'], 'Probit residual'],
    validate: (input, values) => checkOutcome(input, values, true),
    run: async input => (await import('./statistics-model')).runOutcomeModel(input, true)
  },
  {
    ...AREA_OPTIONS,
    id: 'spatial-regression',
    name: 'Regression with spatial diagnostics',
    question: 'Do unexplained differences cluster in space?',
    description:
      'Fit ordinary least squares on complete rows. Check the residuals for spatial association with an exploratory Moran test against shuffled residuals.',
    output: 'Residual map, coefficients, model diagnostics and residual Moran’s I',
    engine: 'CPU',
    fields: [...MODEL_FIELDS, NEIGHBORS, PERMUTATIONS],
    minimumRows: 4,
    check: requirePair,
    contributors: ['addSpatialRegressionRecipe', 'GPUOrdinaryLeastSquares'],
    templates: ['regression-with-diagnostics'],
    outputFields: values => [
      ...getRegressionOutputFields(values),
      'Residual Moran’s I',
      'Residual Moran permutation p'
    ],
    validate: (input, values) => checkModel(input, values),
    run: async input => (await import('./statistics-model')).runRegression(input, true)
  }
];

export const statisticsTools: ProcessingTool[] = statisticsToolDefinitions.map(
  ({outputFields, ...tool}) => {
    function checkOutputFields({layer}: ToolInput, values: ToolValues) {
      const conflict = outputFields(values).find(field => layer.keys.includes(field));
      if (conflict !== undefined)
        return layer.name + ' already has the “' + conflict + '” field. Choose a layer without it.';
      return undefined;
    }
    return {
      ...tool,
      description: tool.fields.includes(NEIGHBORS)
        ? tool.description + ' ' + NEIGHBOR_DESCRIPTION
        : tool.description,
      validate: (input, values) =>
        checkOutputFields(input, values) ?? tool.validate?.(input, values),
      run: input => {
        input.signal.throwIfAborted();
        const issue = checkOutputFields(input, input.values);
        if (issue) throw new Error(issue);
        return tool.run(input);
      }
    };
  }
);
