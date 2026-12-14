// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUAnalysisOperator,
  queryGPUAnalysisOperators
} from '@luma-contributors/analysis/catalog';
import type {
  GPUNetworkAnalyticsColumnsProps,
  GPUNetworkCentralityOutput
} from '@luma-contributors/analysis/gpu-network';
import type {GPURasterOpticalFlowOutput} from '@luma-contributors/analysis/raster-analysis';
import {getContributorChartOptions} from '@luma-contributors/react/charts/catalog';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import {
  ContributorCharts,
  getContributorChartPlan,
  readContributorSeries,
  type ChartContributor,
  type ContributorSeries
} from '../src/charts';
import {getCategoryShares, getLargestMagnitudes} from '../src/charts/contributor-data';
import {CONTRIBUTOR_CHART_TYPES} from '../src/charts/contributor-plan';
import {ContributorInspector} from '../src/workbench';
import {ResultCharts} from '../src/workbench/result-charts';

import fields from '../src/charts/contributor-fields.json';

const density = getGPUAnalysisOperator('GPUKernelDensity')!;

function render(series: ContributorSeries, operator: ChartContributor = density) {
  return renderToStaticMarkup(createElement(ContributorCharts, {operator, series: [series]}));
}

test('every qualified catalog entry has a chart that renders without a device', () => {
  const operators = queryGPUAnalysisOperators({includeHelpers: true});
  expect(operators.length).toBeGreaterThan(1000);
  const identities = new Set<string>();
  for (const operator of operators) {
    const identity = operator.package + ':' + operator.exportName;
    identities.add(identity);
    const {measure} = getContributorChartPlan(operator);
    const markup = render({label: measure, values: Float32Array.of(1, NaN, 3, 1)}, operator);
    expect(markup, identity).toContain(operator.exportName + ' results');
    expect(markup, identity).toContain('3 valid · 1 missing');
    expect(markup, identity).not.toMatch(/NaN|Infinity/);
  }
  expect(identities.size).toBe(operators.length);
});

test('selects domain measures and handles contributors without numeric outputs', () => {
  for (const [name, view] of [
    ['GPUDBSCAN', 'categories'],
    ['GPULocalMoran', 'categories'],
    ['GPUHotSpotAnalysis', 'histogram'],
    ['GPUNetworkCentrality', 'rank'],
    ['GPUNetworkIsochrones', 'cumulative'],
    ['GPUPointCloudFeatures', 'box'],
    ['GPUVariogram', 'profile'],
    ['GPUSpatialJoinPrepared', 'profile']
  ])
    expect(getContributorChartPlan(getGPUAnalysisOperator(name)!).view, name).toBe(view);
  for (const [entry, exportName] of [
    ['wave-simulation', 'GPUWaveEquationOperation'],
    ['signal-processing', 'GPUSpectrogramOperation'],
    ['gpu-synthesis', 'GPUSynthesisEngine'],
    ['wave-simulation', 'GPUWaveEquation1D'],
    ['wave-simulation', 'GPUWaveEquation2D'],
    ['wave-simulation', 'GPUWaveEquation3D'],
    ['signal-processing', 'GPUSpectrogram'],
    ['gpu-synthesis', 'GPUMimoConvolver'],
    ['gpu-synthesis', 'GPUModalBank'],
    ['gpu-synthesis', 'GPUMembraneBank'],
    ['gpu-synthesis', 'GPUStiffStringBank']
  ]) {
    const operator = {package: `@luma-contributors/acoustics/${entry}`, exportName} as const;
    expect(getContributorChartOptions(operator).some(option => option.source === 'field')).toBe(
      true
    );
    expect(render({label: 'Signal', values: [0, -1, 0, 1]}, operator)).toContain('Inspect row');
  }
});

test('covers every package-qualified contract, logical output and status across all modes', () => {
  const operators = queryGPUAnalysisOperators({includeHelpers: true});
  const groups: Record<string, Record<string, readonly string[]>> = fields;
  const identities = Object.entries(fields).flatMap(([entry, group]) =>
    Object.keys(group).map(name => entry + ':' + name)
  );
  expect(identities.sort()).toEqual(
    operators.map(operator => operator.package + ':' + operator.exportName).sort()
  );
  const views = new Set<string>();
  for (const operator of operators) {
    const options = getContributorChartOptions(operator);
    const identity = operator.package + ':' + operator.exportName;
    expect(options[0], identity).toMatchObject(getContributorChartPlan(operator));
    expect(
      options.filter(option => option.source === 'kind').map(option => option.kind),
      identity
    ).toEqual([...new Set(operator.outputs)]);
    const paths = new Set(
      options.flatMap(option =>
        option.source === 'field' || option.source === 'status' ? [option.field] : []
      )
    );
    const declared = new Set(groups[operator.package][operator.exportName]);
    if (operator.status !== 'unknown')
      for (const status of operator.status)
        if (!declared.has(status)) declared.add('status.' + status);
    expect(paths, identity).toEqual(declared);
    for (const option of options) {
      views.add(option.view);
      expect(option.measure.length, identity).toBeGreaterThan(0);
      if (option.source === 'relationship') {
        expect(paths.has(option.xField) && paths.has(option.field), identity).toBe(true);
      }
    }
  }
  expect(views).toEqual(new Set(Object.keys(CONTRIBUTOR_CHART_TYPES)));
});

test('offers output-specific charts for nested, optional, paired and rectangular results', () => {
  const get = (name: string) => getContributorChartOptions(getGPUAnalysisOperator(name)!);
  for (const [name, field, view] of [
    ['GPULocalMoran', 'localI', 'histogram'],
    ['GPULocalMoran', 'quadrants', 'categories'],
    ['GPULocalMoran', 'adjustedPValues', 'cumulative'],
    ['GPULocalMoran', 'neighborCounts', 'rank'],
    ['GPUTransitionMatrix', 'probabilities', 'matrix'],
    ['GPUOrdinaryLeastSquares', 'residuals', 'box'],
    ['GPUVariogram', 'semivariances', 'profile'],
    ['GPUTerrainFlow', 'flowDirections', 'categories'],
    ['GPURasterDailyVaporPressure', 'vaporPressureDeficit', 'histogram'],
    ['GPUNetworkAccessibility', 'gravity', 'histogram'],
    ['addStreetProfilesRecipe', 'outputs.profiles', 'profile']
  ])
    expect(get(name), name).toContainEqual(expect.objectContaining({field, view}));
  expect(get('GPURasterOpticalFlow')).toContainEqual(
    expect.objectContaining({field: 'flow.v', xField: 'flow.u', view: 'scatter'})
  );
  expect(get('GPUKriging')).toContainEqual(
    expect.objectContaining({field: 'variance', xField: 'values', view: 'scatter'})
  );
  const recipes = queryGPUAnalysisOperators({includeHelpers: true}).filter(
    operator => operator.exportName === 'addVisibilityGraphRecipe'
  );
  for (const recipe of recipes)
    expect(
      getContributorChartOptions(recipe).some(option => option.measure === 'outputs.betweenness')
    ).toBe(recipe.package.endsWith('/gpu-network'));
  expect(render({label: 'Groups', field: 'quadrants', values: [0, 1, 1]})).toContain(
    '2 categories'
  );
  expect(render({label: 'Groups', field: 'quadrants', view: 'box', values: [0, 1, 1]})).toContain(
    'Median'
  );
  expect(
    render({label: 'Fit', view: 'scatter', values: [1, 2], xValues: [1], xLabel: 'Input'})
  ).toContain('one X value');
});

test('recommends Quantile LISA classes and indexes the optional network output views', () => {
  const quantileOptions = getContributorChartOptions(getGPUAnalysisOperator('GPUQuantileLISA')!);
  expect(quantileOptions[0]).toEqual({
    source: 'suggestion',
    view: 'categories',
    measure: 'Significance classes'
  });
  expect(quantileOptions).toContainEqual(
    expect.objectContaining({source: 'field', field: 'classes', view: 'categories'})
  );
  expect(quantileOptions).not.toContainEqual(expect.objectContaining({field: 'quadrants'}));

  type Degree = NonNullable<GPUNetworkAnalyticsColumnsProps['degree']>;
  type Components = NonNullable<GPUNetworkAnalyticsColumnsProps['components']>;
  const degreeFields = [
    'output',
    'normalized',
    'extent'
  ] as const satisfies readonly (keyof Degree)[];
  const componentOutput = 'output' satisfies keyof Components;
  const componentSetting = 'maximumIterations' satisfies keyof Components;
  const componentStatus = 'converged' satisfies keyof NonNullable<Components['status']>;
  const analyticsOptions = getContributorChartOptions(
    getGPUAnalysisOperator('GPUNetworkAnalyticsColumns')!
  );
  for (const path of [
    'degree',
    'inDegree'
  ] as const satisfies readonly (keyof GPUNetworkAnalyticsColumnsProps)[]) {
    for (const field of degreeFields) {
      expect(analyticsOptions).toContainEqual(
        expect.objectContaining({source: 'field', field: `${path}.${field}`})
      );
    }
  }
  expect(analyticsOptions).toContainEqual(
    expect.objectContaining({
      source: 'relationship',
      field: 'inDegree.output',
      xField: 'degree.output'
    })
  );
  expect(analyticsOptions).toContainEqual(
    expect.objectContaining({source: 'field', field: `components.${componentOutput}`})
  );
  expect(analyticsOptions).toContainEqual(
    expect.objectContaining({source: 'status', field: `components.status.${componentStatus}`})
  );
  expect(analyticsOptions).not.toContainEqual(
    expect.objectContaining({field: `components.${componentSetting}`})
  );

  type Flow = NonNullable<GPURasterOpticalFlowOutput['flow']>;
  const horizontal = 'u' satisfies keyof Flow;
  const vertical = 'v' satisfies keyof Flow;
  expect(
    getContributorChartOptions(getGPUAnalysisOperator('GPURasterOpticalFlow')!)
  ).toContainEqual(
    expect.objectContaining({field: `flow.${vertical}`, xField: `flow.${horizontal}`})
  );
});

test('the centrality field list matches the public output names independently of the index', () => {
  const outputNames = {
    betweenness: true,
    edgeBetweenness: true,
    closeness: true,
    harmonicCloseness: true,
    reachedCounts: true
  } satisfies Record<Exclude<keyof GPUNetworkCentralityOutput, 'status'>, true>;
  const options = getContributorChartOptions(getGPUAnalysisOperator('GPUNetworkCentrality')!);
  expect(
    options.flatMap(option => (option.source === 'field' ? [option.field] : [])).sort()
  ).toEqual(Object.keys(outputNames).sort());
});

test('counts category codes without averaging them and preserves ties and missing row indices', () => {
  const series = {
    label: 'Cluster',
    values: [NaN, 7, 7, 0, 1, 2, 3, 4, 5, 6, 8, 9],
    categories: {7: 'Seven'}
  };
  const {rows, total, distinct} = getCategoryShares(series);
  expect(rows[0]).toEqual({label: 'Seven', count: 2});
  expect(rows.at(-1)).toEqual({label: 'Other (2)', count: 2});
  expect([total, distinct]).toEqual([11, 10]);
  expect(render(series)).not.toContain('Median');
  expect(getLargestMagnitudes([NaN, -3, 2, 3, Infinity])).toEqual([
    {index: 1, value: -3},
    {index: 3, value: 3},
    {index: 2, value: 2}
  ]);
});

test('offers comparisons for aligned series with an empty string row group', () => {
  const series = [
    {label: 'Errors', values: [1, 2, 3], rowGroup: ''},
    {label: 'Fitted', values: [4, 5, 6], rowGroup: ''}
  ];
  const markup = renderToStaticMarkup(
    createElement(ContributorCharts, {operator: density, series})
  );
  expect(markup).toContain('<option value="scatter">Relationship</option>');
});

test('describes partial results, ties, missing rows, constant values and extreme ranges', () => {
  expect(render({label: 'Sample', values: [3, 3], totalCount: 800})).toContain('First 2 of 800');
  expect(render({label: 'Absent', values: [NaN, Infinity]})).toContain('No finite values');
  expect(render({label: 'Constant', values: [3, 3]})).not.toMatch(/NaN|Infinity/);
  expect(render({label: 'Ties', values: [2, 2, 4, 7]})).toContain('50.0% at or below');
  expect(
    render({
      label: 'Temperature',
      view: 'profile',
      values: [-Number.MAX_VALUE, NaN, Number.MAX_VALUE]
    })
  ).not.toMatch(/NaN|Infinity/);
  expect(render({label: 'Matrix', view: 'matrix', columns: 2, values: [0, 1, 2]})).toContain(
    'complete rows'
  );
  expect(render({label: 'Matrix', view: 'matrix', columns: 2, values: [0, 1, 2, 3]})).toContain(
    'Inspect cell'
  );
  expect(
    render({
      label: 'Response',
      view: 'scatter',
      values: [1, 2, 3],
      xLabel: 'Input',
      xValues: [0, NaN, 1]
    })
  ).toContain('Input');
});

test('public charts use logical sample counts and reject oversized samples', () => {
  const column = {label: 'Sample', values: [3, 4], totalCount: 100};
  const complete = render({...column, validCount: 2});
  expect(complete).toContain('2 valid');
  expect(complete).not.toContain('First 2 of 100 rows');
  expect(render({...column, validCount: 3})).toContain('First 2 of 3 rows');
  for (const validCount of [1, 2.5, Infinity]) {
    const invalid = render({...column, validCount});
    expect(invalid).toContain('Sample: the chart needs a valid row count');
    expect(invalid).not.toContain('luma-contributor-charts');
  }
});

test('the inspector can show supplied columns before any live execution', () => {
  const markup = renderToStaticMarkup(
    createElement(ContributorInspector, {
      operator: density,
      onNavigate: () => {},
      presentation: {title: 'Density', chartSeries: [{label: 'Recorded result', values: [1, 3, 4]}]}
    })
  );
  expect(markup).toContain('Recorded result');
  expect(markup).toContain('Plot a column');
  expect(markup).not.toContain('Capture chart snapshot');
});

test('invalid NaN matrix dimensions still render the dimensions alert', () => {
  expect(render({label: 'Matrix', view: 'matrix', columns: NaN, values: [1, 2, 3, 4]})).toContain(
    'complete rows and a positive integer column count'
  );
});

test('explicit buffer inspection respects offsets, stride, missing codes, ownership and revisions', async () => {
  let current = true;
  const release = vi.fn();
  const owner = {retain: () => release, isCurrent: () => current};
  const words = new Uint32Array([88, 3, 88, 0xffffffff, 88, 7, 88]);
  const buffer = {
    byteLength: words.byteLength,
    readAsync: vi.fn(
      async (offset = 0, length = words.byteLength) => new Uint8Array(words.buffer, offset, length)
    )
  };
  const column = {
    label: 'Codes',
    buffer,
    format: 'uint32',
    byteOffset: 4,
    byteStride: 8,
    count: 3,
    noDataValue: 0xffffffff
  } as const;
  const snapshot = await readContributorSeries(owner, column);
  expect(buffer.readAsync).toHaveBeenCalledWith(4, 20);
  words.fill(0);
  expect(snapshot.values).toEqual(Float64Array.of(3, NaN, 7));
  expect(release).toHaveBeenCalledTimes(1);
  await expect(readContributorSeries(owner, {...column, count: 4})).rejects.toThrow('word-aligned');
  const pending = readContributorSeries(owner, column);
  current = false;
  await expect(pending).rejects.toThrow('no longer current');
  expect(release).toHaveBeenCalledTimes(2);
  await expect(readContributorSeries(owner, column)).rejects.toThrow('no longer current');
  expect(buffer.readAsync).toHaveBeenCalledTimes(2);
});

test.each([
  ['float32', Float32Array.of(-9999.9, 1, 2), -9999.9],
  ['sint32', Int32Array.of(-2147483648, 1, 2), -2147483648]
] as const)('masks %s sentinels in the source precision', async (format, words, noDataValue) => {
  const bytes = new Uint8Array(words.buffer);
  const result = await readContributorSeries(
    {retain: () => () => {}},
    {
      label: 'Values',
      buffer: {byteLength: bytes.byteLength, readAsync: async () => bytes},
      count: words.length,
      format,
      noDataValue
    }
  );
  expect(result.values).toEqual(Float64Array.of(NaN, 1, 2));
  expect(result.validCount).toBe(3);
});

test.each([
  ['GPUNetworkIsochrones', 'recorded presentation'],
  ['GPUNetworkIsochrones', 'live frame'],
  ['GPUIsobands', 'recorded presentation'],
  ['GPUIsobands', 'live frame']
] as const)('requires a logical band count for %s in a %s and uses it instead of capacity', (exportName, source) => {
  const operator = getGPUAnalysisOperator(exportName)!;
  const frame = {picture: null, ready: true, values: {}, onChange: () => {}};
  const renderResult = (series: ContributorSeries) =>
    renderToStaticMarkup(
      source === 'live frame'
        ? createElement(ResultCharts, {operator, frame, series: [series]})
        : createElement(ContributorInspector, {
            operator,
            onNavigate: () => {},
            presentation: {title: 'Bands', chartSeries: [series]}
          })
    );
  const column = {
    field: 'raster.output.triangleBands',
    label: 'Bands',
    values: [1, 2, 3, 0],
    totalCount: 20000
  };
  for (const invalid of [undefined, -1, 3, 3.5, Infinity]) {
    const markup = renderResult({...column, validCount: invalid});
    expect(markup).toContain('valid row count');
    expect(markup).not.toContain('20000 rows');
  }
  expect(renderResult({...column, values: [1, 2, 3], validCount: 5})).toContain(
    'First 3 of 5 rows'
  );
  expect(renderResult({...column, values: [], validCount: 0})).toContain('No finite values');
});
