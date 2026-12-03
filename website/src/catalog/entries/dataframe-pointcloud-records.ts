// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Catalog group: tables, point clouds, geospatial buffers and computation records. Table statistics,
// classification, joins and variograms; point clouds; datum and buffer helpers; computation records
// and snapshots. Every example assumes `graph` is a GPUCommandGraph, `device` a luma Device and the
// named views were created on the graph.

import type {CatalogEntry} from '../schema';

export const entries: CatalogEntry[] = [
  {
    id: 'column-profile',
    symbol: 'GPUColumnProfile',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Column Profile',
    summary:
      'One fused pass gives count, nulls, moments, histogram, distinct estimate and top categories per column.',
    explanation:
      'Best for a dataset statistics panel that recomputes every frame as filters change. Up to 16 columns share one mask; distinct counts use HyperLogLog and categories come from dictionary codes.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['data-engineering', 'spatial-statistics'],
    params: [
      {
        name: 'columns',
        type: 'readonly GPUColumnProfileColumn[]',
        required: true,
        description: 'One to 16 numeric or category columns of one table.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows are profiled.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Optional per-frame histogram domains; NaN means automatic.'
      },
      {
        name: 'histogramBinCount',
        type: 'number',
        required: true,
        description: 'Equal-width histogram bins per column.'
      },
      {
        name: 'hyperLogLogPrecision',
        type: 'number',
        description: 'Registers per column are 2^p; higher is more exact.'
      },
      {name: 'topCategoryCount', type: 'number', description: 'Top-category slots per column.'}
    ],
    outputs: [
      {
        name: 'statistics',
        type: "GraphDataView<'float32'>",
        description: 'Minimum, maximum, mean, variance and more, per column.'
      },
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        description: 'Valid and null counts per column.'
      },
      {
        name: 'histograms',
        type: "GraphDataView<'uint32'>",
        description: 'Histogram bins per column.'
      },
      {
        name: 'topCategories',
        type: "GraphDataView<'uint32'>",
        description: 'Most frequent category codes and their counts.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUColumnProfile} from '@luma-contributors/analysis/dataframe-analysis';

// fare, vendorCodes, mask, statistics, counts, histograms: views on graph
graph.add(new GPUColumnProfile({
  columns: [
    {values: fare},
    {values: vendorCodes, kind: 'category', categoryCount: 500}
  ],
  mask,
  histogramBinCount: 64,
  topCategoryCount: 10,
  output: {statistics, counts, histograms}
}));`,
    preview: {
      kind: 'histogram',
      seed: 9101,
      caption: 'Per-column histogram and summary, recomputed on the GPU.'
    },
    related: ['column-quantiles', 'group-statistics', 'variable-standardization'],
    lensScenario: 'gpu-dataframe.column-profile',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'column-quantiles',
    symbol: 'GPUColumnQuantiles',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Column Quantiles',
    summary:
      'Exact quantiles of a float32 column by radix selection, plus a percentile-range filter mask.',
    explanation:
      'Best for exact medians, quartiles and trimmed ranges that stay on the GPU. There is no sort and no readback, so brushing a percentile range is a parameter write.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize', 'classify'],
    domains: ['data-engineering', 'spatial-statistics'],
    params: [
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed float32 column.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Probabilities and filter range from getGPUColumnQuantilesParameterValues.'
      },
      {
        name: 'quantileCount',
        type: 'number',
        required: true,
        description: 'Number of probability slots (1 to 64), compile-time.'
      }
    ],
    outputs: [
      {
        name: 'quantiles',
        type: "GraphDataView<'float32'>",
        description: 'One value per requested probability.'
      },
      {name: 'validCount', type: "GraphDataView<'uint32'>", description: 'Rows that took part.'},
      {
        name: 'outputMask',
        type: "GraphDataView<'uint32'>",
        description: 'Rows inside the percentile filter range.'
      },
      {
        name: 'filterBounds',
        type: "GraphDataView<'float32'>",
        description: 'Lower and upper value of the filter range.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUColumnQuantiles, getGPUColumnQuantilesParameterLength, getGPUColumnQuantilesParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// values, quantiles, validCount, outputMask: views on graph
const parameters = new GPUParameterBuffer(device, {id: 'q', format: 'float32',
  length: getGPUColumnQuantilesParameterLength(3)});
graph.add(new GPUColumnQuantiles({
  values,
  quantileCount: 3,
  parameters: parameters.importToGraph(graph),
  output: {quantiles, validCount, outputMask}
}));
parameters.write(getGPUColumnQuantilesParameterValues({
  quantiles: [0.25, 0.5, 0.75],
  filterRange: [0.05, 0.95]
}));`,
    preview: {
      kind: 'histogram',
      seed: 9102,
      caption: 'Quartiles and a 5 to 95 percent filter band over one column.'
    },
    related: ['class-breaks', 'column-profile'],
    lensScenario: 'gpu-dataframe.column-quantiles',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'class-breaks',
    symbol: 'GPUClassBreaks',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Class Breaks',
    summary:
      'Choropleth class breaks on the GPU every frame: equal interval, quantile, natural breaks and more.',
    explanation:
      'Classifies a column for a map without reading data back and switches among compiled methods per frame.',
    interpretation: {
      summary:
        'The graph classifies a column for a map without reading data back. Switch among compiled methods per frame.',
      cautions: [
        {
          text: 'Approximate natural breaks returns zero classes for nonconstant ranges containing only zero and subnormal values.'
        },
        {
          text: 'The Kepler compute example can opt into a WebGPU worker for up to 16,384 packed finite Float32 values and 128 requested classes. Kepler resident palettes support 1–63 colors.'
        },
        {
          text: 'The worker returns interior thresholds using double-single scores. Float64 scoring can yield different cuts.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['classify'],
    domains: ['cartography', 'spatial-statistics'],
    params: [
      {
        name: 'values',
        type: "GraphDataView<'float32'> | GraphDataView<'uint32'> | GraphDataView<'sint32'>",
        required: true,
        description: 'Packed column to classify.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Method and class count from getGPUClassBreaksParameterValues.'
      },
      {
        name: 'maximumClassCount',
        type: 'number',
        required: true,
        description: 'Class capacity is 128 for tiled exact natural breaks alone and 64 otherwise.'
      },
      {
        name: 'methods',
        type: 'readonly GPUClassBreaksMethod[]',
        default: 'every method',
        description: 'Methods compiled into the graph.'
      },
      {
        name: 'naturalBreaksMode',
        type: "'exact' | 'monotone' | 'approximate'",
        default: "'approximate'",
        description: 'Natural breaks: approximate, monotone or exact.'
      },
      {
        name: 'naturalBreaksExactStorage',
        type: "'auto' | 'materialized' | 'recompute' | 'divide-and-conquer'",
        default: "'auto'",
        description: 'Selects interval storage for exact natural breaks.'
      }
    ],
    outputs: [
      {
        name: 'breaks',
        type: "GraphDataView<'float32'>",
        description: 'Class edges, classCount + 1 of them.'
      },
      {
        name: 'classCount',
        type: "GraphDataView<'uint32'>",
        description: 'Number of classes produced.'
      },
      {name: 'classCounts', type: "GraphDataView<'uint32'>", description: 'Rows per class.'}
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUClassBreaks, getGPUClassBreaksParameterLength, getGPUClassBreaksParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// values, breaks, classCount, classCounts: views on graph
const parameters = new GPUParameterBuffer(device, {
  id: 'breaks', format: 'float32', length: getGPUClassBreaksParameterLength(7)
});
graph.add(new GPUClassBreaks({
  values, maximumClassCount: 7,
  parameters: parameters.importToGraph(graph),
  output: {breaks, classCount, classCounts}
}));
parameters.write(getGPUClassBreaksParameterValues({method: 'natural-breaks', classCount: 5}, 7));`,
    preview: {
      kind: 'classification',
      seed: 9103,
      caption: 'Five natural-breaks classes over a skewed column.'
    },
    related: ['column-quantiles', 'color-scale', 'bivariate-classification', 'class-assignment'],
    lensScenario: 'gpu-dataframe.class-breaks',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'color-scale',
    symbol: 'GPUColorScale',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Color Scale',
    summary:
      'Maps a column to RGBA with linear, log, threshold or ordinal scales, all chosen per frame.',
    explanation:
      'Colors features from data on the GPU. Scale type, domain and palette are data, so animating a legend never rebuilds the graph.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['classify'],
    domains: ['cartography'],
    params: [
      {
        name: 'values',
        type: "GraphDataView<'float32'> | GraphDataView<'uint32'> | GraphDataView<'sint32'>",
        required: true,
        description: 'Packed values to color.'
      },
      {
        name: 'domain',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Monotonic scale domain, for example class breaks.'
      },
      {
        name: 'palette',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed rgba8 palette.'
      },
      {
        name: 'classCount',
        type: "GraphDataView<'uint32'>",
        description: 'Optional one-row view with the active class count.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Scale settings from getGPUColorScaleParameterValues.'
      },
      {
        name: 'maximumDomainCount',
        type: 'number',
        required: true,
        description: 'Largest active domain length, compile-time.'
      },
      {
        name: 'maximumPaletteCount',
        type: 'number',
        required: true,
        description: 'Largest active palette length, compile-time.'
      }
    ],
    outputs: [
      {name: 'colors', type: "GraphDataView<'uint32'>", description: 'Packed rgba8 color per row.'},
      {name: 'classIndices', type: "GraphDataView<'uint32'>", description: 'Class index per row.'},
      {name: 'classCounts', type: "GraphDataView<'uint32'>", description: 'Rows per class.'}
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUColorScale, getGPUColorScaleParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// values, breaks, classCount, palette, colors: views on graph
const scale = new GPUParameterBuffer(device, {id: 'scale', format: 'float32', length: 9});
graph.add(new GPUColorScale({
  values, domain: breaks, classCount, palette,
  parameters: scale.importToGraph(graph),
  maximumDomainCount: 10, maximumPaletteCount: 9,
  output: {colors}
}));
scale.write(getGPUColorScaleParameterValues({scale: 'threshold', domainCount: 8, paletteCount: 9}));`,
    preview: {
      kind: 'classification',
      seed: 9104,
      caption: 'A threshold palette applied to a column.'
    },
    related: ['class-breaks', 'scalar-scale', 'bivariate-classification'],
    lensScenario: 'gpu-dataframe.color-scale',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'scalar-scale',
    symbol: 'GPUScalarScale',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Scalar Scale',
    summary:
      'Maps a column to a numeric range, such as radius or width, with source-aligned output and no readback.',
    explanation:
      'Drives size, width or elevation from data. It mirrors native scale semantics (linear, log, point) and keeps invalid rows flagged instead of compacting them.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['classify'],
    domains: ['cartography'],
    params: [
      {
        name: 'values',
        type: "GraphDataView<'uint32'> | GraphDataView<'float32'>",
        required: true,
        description: 'Scalar float32 values, or uint32 category codes for point scales.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description:
          'Optional per-row mask shaped like values; zero writes nullValue with validity 0.'
      },
      {
        name: 'domain',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Endpoint pair, or ordered domain entries for point scales.'
      },
      {
        name: 'range',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Output endpoints.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Scale type and settings from getGPUScalarScaleParameterValues.'
      },
      {
        name: 'maximumDomainCount',
        type: 'number',
        required: true,
        description: 'Domain capacity, 2 to 256.'
      }
    ],
    outputs: [
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        description: 'Scaled value per source row.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'Optional validity per source row.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUScalarScale, getGPUScalarScaleParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// values, domain, range, widths: views on graph
const scale = new GPUParameterBuffer(device, {id: 'scale', format: 'float32', length: 4});
graph.add(new GPUScalarScale({
  values, domain, range,
  parameters: scale.importToGraph(graph),
  maximumDomainCount: 2,
  output: {values: widths}
}));
scale.write(getGPUScalarScaleParameterValues({scale: 'linear', domainCount: 2}));`,
    preview: {kind: 'classification', seed: 9105, caption: 'Values mapped to a radius range.'},
    related: ['color-scale', 'class-breaks'],
    lensScenario: 'gpu-dataframe.scalar-scale',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'bivariate-classification',
    symbol: 'GPUBivariateClassification',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Bivariate Classification',
    summary: 'Classifies two columns into an n by n grid and colors rows from a bivariate palette.',
    explanation:
      'Best for bivariate choropleths, such as income against transit access. Each axis has its own breaks; an optional third column fades the alpha.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['classify'],
    domains: ['cartography', 'demographics'],
    params: [
      {
        name: 'valuesX',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed float32 X value per row.'
      },
      {
        name: 'valuesY',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed float32 Y value per row.'
      },
      {
        name: 'breaksX',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'X class edges.'
      },
      {
        name: 'breaksY',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Y class edges.'
      },
      {
        name: 'palette',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Row-major rgba8 palette, y class by x class.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Class counts from getGPUBivariateClassificationParameterValues.'
      },
      {
        name: 'maximumClassCount',
        type: 'number',
        required: true,
        description: 'Largest class count per axis, 1 to 16.'
      },
      {
        name: 'alphaValues',
        type: "GraphDataView<'float32'>",
        description: 'Optional value-by-alpha variable.'
      }
    ],
    outputs: [
      {
        name: 'classIds',
        type: "GraphDataView<'uint32'>",
        description: 'Combined class id per row.'
      },
      {name: 'colors', type: "GraphDataView<'uint32'>", description: 'Packed rgba8 color per row.'},
      {name: 'classCounts', type: "GraphDataView<'uint32'>", description: 'Rows per class cell.'}
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUBivariateClassification, getGPUBivariateClassificationParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// valuesX, valuesY, breaksX, breaksY, palette, colors: views on graph
const classes = new GPUParameterBuffer(device, {id: 'bivariate', format: 'float32', length: 8});
graph.add(new GPUBivariateClassification({
  valuesX, valuesY, breaksX, breaksY, palette,
  parameters: classes.importToGraph(graph),
  maximumClassCount: 3,
  output: {colors}
}));
classes.write(getGPUBivariateClassificationParameterValues({classCountX: 3, classCountY: 3}));`,
    preview: {kind: 'classification', seed: 9106, caption: 'A 3 by 3 bivariate class grid.'},
    related: ['class-breaks', 'color-scale'],
    lensScenario: 'gpu-dataframe.bivariate-classification',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'variable-standardization',
    symbol: 'GPUVariableStandardization',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Variable Standardization',
    summary:
      'Z-score, deviation, MAD, range-adjust and range-standardize recipes for a float32 column.',
    explanation:
      'Puts variables on a common scale before clustering, scoring or regression. Reductions span the whole column; masked and non-finite rows become NaN.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering', 'spatial-statistics'],
    params: [
      {
        name: 'values',
        type: "Column<'float32'>",
        required: true,
        description: 'Packed scalar float32 column, a single chunk.'
      },
      {name: 'mask', type: "Column<'uint32'>", description: 'Nonzero includes the row.'},
      {
        name: 'method',
        type: 'GPUVariableStandardizationMethod',
        required: true,
        description: 'z-score, deviation-from-mean, mad, range-adjust or range-standardize.'
      },
      {
        name: 'variance',
        type: "'sample' | 'population'",
        default: "'sample'",
        description: 'Z-score convention.'
      },
      {
        name: 'output',
        type: "Column<'float32'>",
        required: true,
        description: 'Caller-owned float32 output of the same length.'
      }
    ],
    outputs: [
      {
        name: 'output',
        type: "Column<'float32'>",
        description: 'Standardized value per row; excluded rows are NaN.'
      }
    ],
    example: `import {GPUVariableStandardization} from '@luma-contributors/analysis/dataframe-analysis';

// values, output: float32 columns of the same length
graph.add(new GPUVariableStandardization({
  values, method: 'z-score', variance: 'sample', output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'histogram', seed: 9107, caption: 'A skewed column recentered and rescaled.'},
    related: ['composite-score', 'column-profile'],
    lensScenario: 'gpu-dataframe.variable-standardization',
    reference: 'api/variable-standardization',
    maturity: 'stable'
  },
  {
    id: 'composite-score',
    symbol: 'GPUCompositeScore',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Composite Score',
    summary:
      'Builds one index per row from several indicators with scaling, weights, directions and PCA.',
    explanation:
      'Builds vulnerability, deprivation or suitability indices. Scale indicators, flip higher-is-worse directions and combine them by weighted sum, geometric mean or principal component. Nonzero weights need a float32 magnitude of at least 2^-100.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['demographics', 'urban'],
    params: [
      {
        name: 'indicators',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Row-major float32, row * indicatorCount + column.'
      },
      {
        name: 'indicatorCount',
        type: 'number',
        required: true,
        description: 'Number of indicators, 1 to 16.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Scaler, aggregation, weights and directions.'
      },
      {
        name: 'enableRank',
        type: 'boolean',
        description: 'Compiles the sorts behind the rank scaler.'
      },
      {
        name: 'enablePrincipalComponent',
        type: 'boolean',
        description: 'Compiles the PCA behind the principal-component score.'
      }
    ],
    outputs: [
      {name: 'score', type: "GraphDataView<'float32'>", description: 'Composite score per row.'},
      {
        name: 'columnStatistics',
        type: "GraphDataView<'float32'>",
        description: 'Per-indicator statistics.'
      },
      {
        name: 'loadings',
        type: "GraphDataView<'float32'>",
        description: 'Principal component loadings.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUCompositeScore, GPU_COMPOSITE_SCORE_PARAMETER_LENGTH, getGPUCompositeScoreParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// indicators (rows * 4 float32), score: views on graph
const parameters = new GPUParameterBuffer(device, {id: 'composite', format: 'float32',
  length: GPU_COMPOSITE_SCORE_PARAMETER_LENGTH});
graph.add(new GPUCompositeScore({
  indicators, indicatorCount: 4, enableRank: true,
  parameters: parameters.importToGraph(graph),
  output: {score}
}));
parameters.write(getGPUCompositeScoreParameterValues({
  scaler: 'rank', aggregation: 'weighted-sum',
  weights: [1, 2, 0.5, 1], directions: [1, -1, 1, 1]
}));`,
    preview: {
      kind: 'classification',
      seed: 9108,
      caption: 'Four indicators folded into one index per cell.'
    },
    related: ['variable-standardization', 'inequality', 'class-breaks'],
    lensScenario: 'gpu-dataframe.composite-score',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'pareto-ranking',
    symbol: 'GPUParetoRanking',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Pareto Ranking',
    summary: 'Ranks candidates into Pareto fronts and counts wins across objective weight vectors.',
    explanation:
      'Compare candidate sites when improving one objective can worsen another. A bounded front budget can leave eligible rows unranked. Tiny crowding distances can report NaN when float32 intermediates underflow.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['urban', 'ecology'],
    params: [
      {
        name: 'objectives',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed row-major objective values for 1–1024 candidates.'
      },
      {
        name: 'objectiveCount',
        type: 'number',
        required: true,
        description: 'Number of objectives, 1–16.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Nonzero includes the row if its objectives are all finite.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed directions and nonnegative weights, writable on replay.'
      },
      {
        name: 'weightVectorCount',
        type: 'number',
        required: true,
        description: 'Number of weight vectors, 1–64.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: 'min(rowCount, 64)',
        description: 'Maximum number of fronts to peel, 0–1024.'
      }
    ],
    outputs: [
      {
        name: 'rank',
        type: "GraphDataView<'uint32'>",
        description: 'Zero-based front rank, or 0xffffffff for excluded or unresolved rows.'
      },
      {
        name: 'crowdingDistance',
        type: "GraphDataView<'float32'>",
        description: 'Within-front crowding, with infinity at front boundaries.'
      },
      {
        name: 'dominanceCount',
        type: "GraphDataView<'uint32'>",
        description: 'Number of eligible candidates that originally dominated this row.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'Eligibility flag per row, including rows left unresolved.'
      },
      {
        name: 'bestRows',
        type: "GraphDataView<'uint32'>",
        description: 'Winning row per weight vector, with ties by lowest row index.'
      },
      {
        name: 'bestFraction',
        type: "GraphDataView<'float32'>",
        description: 'Fraction of all weight vectors won by each row.'
      },
      {
        name: 'status',
        type: 'GPUParetoRankingStatus',
        description: 'Five scalar views for completed fronts, convergence and row counts.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUParetoRanking, getGPUParetoRankingParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// objectives: a packed float32 view of cost and benefit for each candidate
// output: caller-owned views for rank, crowding, winners and status
const values = getGPUParetoRankingParameterValues({
  directions: ['minimize', 'maximize'], weights: [[1, 0], [0, 1], [1, 1]]
});
const parameters = new GPUParameterBuffer(device, {
  id: 'pareto-parameters', format: 'float32', length: values.length, values
});
graph.add(new GPUParetoRanking({
  objectives, objectiveCount: 2, weightVectorCount: 3, maximumIterations: 8,
  parameters: parameters.importToGraph(graph), output
}));`,
    preview: {
      kind: 'points',
      seed: 9120,
      caption: 'Illustrative candidates colored by front, with halos for weighted wins.'
    },
    related: ['composite-score', 'variable-standardization'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'segregation-change',
    symbol: 'GPUSegregationChange',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Segregation Change and Permutation Inference',
    summary: 'Attributes changes in segregation indices to composition and spatial redistribution.',
    explanation:
      'Supply four aligned population tables to compare global or local indices across the two replacement orders. Optional paired label exchanges or pooled row permutations test the observed change under different exchangeability assumptions. Undefined endpoints or draws withhold the affected p-value.',
    dataTypes: {input: ['table', 'spatial-weights'], output: ['table']},
    useCases: ['measure', 'detect-change'],
    domains: ['urban', 'demographics', 'spatial-statistics'],
    params: [
      {
        name: 'populations',
        type: "readonly [GraphDataView<'float32'>, GraphDataView<'float32'>, GraphDataView<'float32'>, GraphDataView<'float32'>]",
        required: true,
        description: 'Baseline, composition-only, spatial-only and final count tables.'
      },
      {
        name: 'groupCount',
        type: 'number',
        required: true,
        description: 'Number of group columns in each table, from 2 to 16.'
      },
      {
        name: 'supportId',
        type: 'string',
        required: true,
        description: 'Identifies the shared unit support.'
      },
      {
        name: 'counterfactualMethod',
        type: 'string',
        required: true,
        description: 'Identifies the construction of the two counterfactuals.'
      },
      {
        name: 'scope',
        type: 'GPUSegregationChangeScope',
        default: "'global'",
        description: 'Selects the global table or one local table.'
      },
      {
        name: 'scales',
        type: 'readonly (GPUSpatialWeights | null)[]',
        default: '[null]',
        description: 'Optional CSR scales on the same support. Null means aspatial.'
      },
      {
        name: 'selfWeight',
        type: 'number',
        default: '1',
        description: 'Weight of each unit in its own spatial environment.'
      },
      {
        name: 'randomization',
        type: 'GPUSegregationChangeRandomization',
        description: 'Optional paired or pooled null with up to 128 draws.'
      }
    ],
    outputs: [
      {
        name: 'indices',
        type: "GraphDataView<'float32'>",
        description: 'Selected segregation values for each scenario and scale.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One per defined scenario value.'
      },
      {
        name: 'decomposition',
        type: "GraphDataView<'float32x4'>",
        description: 'Observed change, composition effect, spatial effect and residual.'
      },
      {
        name: 'randomization',
        type: 'GPUSegregationChangeRandomizationOutput',
        description: 'Optional null draws, two-sided Monte Carlo p-values and tail counts.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'One if all requested decomposition and inference values are finite.'
      },
      {
        name: 'status.approximation',
        type: "GraphDataView<'uint32'>",
        description: 'One when Monte Carlo inference is requested.'
      }
    ],
    example: `import {
  GPUSegregationChange, getGPUSegregationChangeValueCount
} from '@luma-contributors/analysis/gpu-spatial-analysis';

const valueCount = getGPUSegregationChangeValueCount('global', unitCount, 2);
// Import four aligned population views, indices and validity of length 4 * valueCount,
// decomposition of length valueCount, and one uint32 complete word on graph.
graph.add(new GPUSegregationChange({
  populations: [baseline, compositionOnly, spatialOnly, finalPopulation],
  groupCount: 2,
  supportId: 'tracts-2020',
  counterfactualMethod: 'supplied-tables',
  output: {indices, validity, decomposition, status: {complete}}
}));`,
    preview: {
      kind: 'histogram',
      seed: 7,
      caption: 'Shapley contributions to dissimilarity and eight illustrative null draws.'
    },
    related: ['segregation-indices', 'segregation-decomposition-recipe'],
    reference: 'api/gpu-spatial-analysis/landscape-ecology',
    maturity: 'experimental'
  },
  {
    id: 'sensitivity-indices',
    symbol: 'GPUSensitivityIndices',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Global Sensitivity Indices',
    summary: 'Estimates Sobol indices and Morris elementary effects for model responses.',
    explanation:
      'Use independently sampled inputs to find which parameters influence a scalar response or each raster cell. Sobol estimates include optional bootstrap intervals, and Morris screens for large or variable effects. Constant response columns and extreme float32 moments can invalidate Sobol estimates.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'summarize'],
    domains: ['spatial-statistics', 'data-engineering'],
    params: [
      {
        name: 'method',
        type: "'sobol' | 'morris'",
        required: true,
        description: 'Selects variance-based indices or one-at-a-time effects.'
      },
      {
        name: 'modelOutputs',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed sample-major model responses in design row order.'
      },
      {
        name: 'parameterCount',
        type: 'number',
        required: true,
        description: 'Number of uncertain parameters, from 1 to 64.'
      },
      {
        name: 'columnCount',
        type: 'number',
        required: true,
        description: 'Response columns per sample, one for a scalar model.'
      },
      {
        name: 'baseSampleCount',
        type: 'number',
        description: 'Sobol only. Number of base rows in the Saltelli design.'
      },
      {
        name: 'resampleCount',
        type: 'number',
        description: 'Sobol only. Zero for point estimates or 2–256 for bootstrap intervals.'
      },
      {
        name: 'trajectoryCount',
        type: 'number',
        description: 'Morris only. Number of trajectories in the design.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'> | GraphDataView<'float32'>",
        required: true,
        description: 'Two uint32 seed words for Sobol or one float32 normalized step for Morris.'
      }
    ],
    outputs: [
      {
        name: 'firstOrder / totalOrder',
        type: "GraphDataView<'float32'>",
        description: 'Sobol indices for each parameter and response column.'
      },
      {
        name: 'firstOrderConfidence / totalOrderConfidence',
        type: "GraphDataView<'float32'>",
        description: 'Sobol 95% bootstrap half-widths. NaN if disabled or unusable.'
      },
      {
        name: 'confidenceValidity',
        type: "GraphDataView<'uint32'>",
        description: 'One when the Sobol confidence half-widths are usable.'
      },
      {
        name: 'mu / muStar / sigma',
        type: "GraphDataView<'float32'>",
        description: 'Morris signed mean, mean absolute effect and sample standard deviation.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One flag per parameter and response column for usable estimates.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'One when every requested statistic is usable.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  createGPUSensitivitySaltelliDesign, getGPUSensitivitySobolParameterValues, GPUSensitivityIndices
} from '@luma-contributors/analysis/dataframe-analysis';

const seed = [189, 77] as const;
const design = createGPUSensitivitySaltelliDesign({
  bounds: [[0, 1], [0, 1]], baseSampleCount: 512, seed
});
// Evaluate each design row in order and import the float32 responses as modelOutputs.
// Import caller-owned Sobol result views as output.
const parameters = new GPUParameterBuffer(device, {
  id: 'bootstrap-seed', format: 'uint32', length: 2,
  values: getGPUSensitivitySobolParameterValues(seed)
});
graph.add(new GPUSensitivityIndices({
  method: 'sobol', baseSampleCount: design.baseSampleCount,
  parameterCount: design.parameterCount, columnCount: 1, resampleCount: 32,
  modelOutputs, parameters: parameters.importToGraph(graph), output
}));`,
    preview: {
      kind: 'histogram',
      seed: 189,
      caption: 'Ishigami total-order Sobol indices and 95% bootstrap half-widths.'
    },
    related: ['pareto-ranking', 'ensemble-reliability', 'weighted-overlay'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'inequality',
    symbol: 'GPUInequality',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Inequality Indices',
    summary:
      'Per-zone Gini, Theil, Atkinson, Hoover and Palma indices and the Lorenz curve from a value column.',
    explanation:
      'Compares how unevenly income or access is distributed within each zone, with optional population weights. The Palma ratio uses top and bottom population shares in (0, 1] that stay positive after float32 packing.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['demographics', 'urban'],
    params: [
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Non-negative float32 values, such as incomes.'
      },
      {
        name: 'zoneIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'uint32 zone per row.'
      },
      {name: 'zoneCount', type: 'number', required: true, description: 'Number of zones.'},
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Optional float32 population weights.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Atkinson epsilon and Palma shares.'
      },
      {name: 'lorenzKnotCount', type: 'number', description: 'Lorenz curve knots per zone.'}
    ],
    outputs: [
      {name: 'gini', type: "GraphDataView<'float32'>", description: 'Gini index per zone.'},
      {name: 'theilT', type: "GraphDataView<'float32'>", description: 'Theil T index per zone.'},
      {name: 'palma', type: "GraphDataView<'float32'>", description: 'Palma ratio per zone.'},
      {
        name: 'lorenzKnots',
        type: "GraphDataView<'float32'>",
        description: 'Lorenz curve knots per zone.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUInequality, GPU_INEQUALITY_PARAMETER_LENGTH, getGPUInequalityParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// incomes, zoneIds, gini, lorenzKnots: views on graph
const parameters = new GPUParameterBuffer(device, {id: 'inequality', format: 'float32',
  length: GPU_INEQUALITY_PARAMETER_LENGTH});
graph.add(new GPUInequality({
  values: incomes, zoneIds, zoneCount: 120, lorenzKnotCount: 32,
  parameters: parameters.importToGraph(graph),
  output: {gini, lorenzKnots}
}));
parameters.write(getGPUInequalityParameterValues({epsilon: 1}));`,
    preview: {kind: 'histogram', seed: 9109, caption: 'Lorenz curves and Gini per zone.'},
    related: ['composite-score', 'group-statistics'],
    lensScenario: 'gpu-dataframe.inequality',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'group-statistics',
    symbol: 'GPUGroupStatistics',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Group Statistics',
    summary:
      'Groups rows by a 32- or 64-bit key and computes moments, median, percentiles and mode per group.',
    explanation:
      'Best for a group-by that never leaves the GPU, such as stats per tract or per category. Results land in a capacity-bounded table with an overflow flag.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering', 'spatial-statistics'],
    params: [
      {
        name: 'keys',
        type: "GraphDataView<'uint32'> | GraphDataView<'uint32x2'>",
        required: true,
        description: 'uint32 or uint32x2 (64-bit) group key per row.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'},
      {name: 'keyCount', type: 'number', description: 'Dense mode: number of keys.'},
      {
        name: 'columns',
        type: 'readonly GPUGroupStatisticsColumn[]',
        required: true,
        description: 'Zero to four value columns with their statistics.'
      },
      {
        name: 'variance',
        type: "'sample' | 'population'",
        default: "'sample'",
        description: 'Variance convention.'
      },
      {
        name: 'probabilities',
        type: "GraphDataView<'float32'>",
        description: 'Per-frame quantile fractions in [0, 1].'
      },
      {name: 'sumScale', type: 'number', description: 'Scale of the fixedPointSum words.'}
    ],
    outputs: [
      {name: 'keys', type: "GraphDataView<'uint32'>", description: 'Distinct group keys.'},
      {name: 'rowCount', type: "GraphDataView<'uint32'>", description: 'Rows per group.'},
      {
        name: 'status',
        type: 'GPUCompactOutput status',
        description: 'Group count and overflow flag.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUGroupStatistics} from '@luma-contributors/analysis/dataframe-analysis';

// keys, fare, groupKeys, groupCounts, validCount, mean, median, status: views on graph
graph.add(new GPUGroupStatistics({
  keys,
  columns: [{
    values: fare,
    statistics: ['count', 'mean', 'median'],
    output: {validCount, mean, median}
  }],
  variance: 'sample',
  output: {keys: groupKeys, rowCount: groupCounts, status}
}));`,
    preview: {kind: 'histogram', seed: 9110, caption: 'Mean and spread per group.'},
    related: ['column-profile', 'key-join', 'temporal-reduction'],
    lensScenario: 'gpu-dataframe.group-statistics',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'progressive-aggregation',
    symbol: 'GPUProgressiveAggregation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Progressive aggregation',
    summary: 'Refines grouped counts, sums, means and histograms as sampled row batches arrive.',
    explanation:
      'Send consecutive batches of one uniform random permutation with dense keys and bounded values to refine full-population estimates. Error bounds apply jointly to totals and to means of observed groups. Any invalid row invalidates the stream, and a complete census has zero sampling error.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'keys',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Dense group key per row in this batch.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Finite value in the declared range per row.'
      },
      {
        name: 'populationRowCount',
        type: 'number',
        required: true,
        description: 'Total rows in the permutation, at most 16,777,216.'
      },
      {
        name: 'groupCount',
        type: 'number',
        required: true,
        description: 'Number of dense keys, at most 1,048,576.'
      },
      {
        name: 'binCount',
        type: 'number',
        required: true,
        description: 'Up to 256 bins per group and 4,194,304 group-by-bin cells.'
      },
      {
        name: 'rowOffset',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One mutable word for the start of this batch in the permutation.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Immutable packed confidence and bin edges for values within ±2^64.'
      },
      {
        name: 'state',
        type: 'GPUProgressiveAggregationState',
        required: true,
        description: 'Caller-owned counters and exact sums, initially zero.'
      }
    ],
    moreRequired: ['rowOrder'],
    outputs: [
      {
        name: 'count / sum / mean',
        type: "GraphDataView<'float32'>",
        description: 'Full-population estimates per group. Unseen means are NaN.'
      },
      {
        name: 'countErrorBound / sumErrorBound / meanErrorBound',
        type: "GraphDataView<'float32'>",
        description: 'Absolute radii for count, sum and available means.'
      },
      {
        name: 'histogram / histogramErrorBound',
        type: "GraphDataView<'float32'>",
        description: 'Estimated bin counts and absolute radii in group-major order.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for each group with an available mean.'
      },
      {
        name: 'rowCount',
        type: "GraphDataView<'uint32'>",
        description: 'Accepted rows counted so far.'
      },
      {
        name: 'coverage',
        type: "GraphDataView<'float32'>",
        description: 'Fraction of the declared population counted.'
      },
      {
        name: 'status',
        type: 'GPUProgressiveAggregationStatus',
        description: 'One-word complete, approximation and invalidCount views.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUProgressiveAggregation, getGPUProgressiveAggregationBatchParameterValues, getGPUProgressiveAggregationParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// keys and values are consecutive rows of a uniform random permutation.
// state is zeroed for the first batch. All views belong to graph.
const binCount = 8;
const settings = getGPUProgressiveAggregationParameterValues({
  valueRange: [-4, 4], confidence: 0.95, binCount
});
const offsets = getGPUProgressiveAggregationBatchParameterValues(
  startRow, keys.length, populationRowCount
);
const parameters = new GPUParameterBuffer(device, {
  id: 'progressive-settings', format: 'uint32', length: settings.length, values: settings
});
const rowOffset = new GPUParameterBuffer(device, {
  id: 'progressive-row-offset', format: 'uint32', length: 1, values: offsets
});
graph.add(new GPUProgressiveAggregation({
  keys, values, populationRowCount, groupCount, binCount, state, output,
  rowOrder: 'uniform-random', parameters: parameters.importToGraph(graph),
  rowOffset: rowOffset.importToGraph(graph)
}));`,
    preview: {
      kind: 'histogram',
      seed: 9128,
      caption: 'Synthetic groups with estimated bin counts, 95% bounds and a census line.'
    },
    related: ['group-statistics', 'column-profile', 'ensemble-fold'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'permutation-importance',
    symbol: 'GPUPermutationImportance',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Permutation Feature Importance',
    summary: 'Measures how shuffling each feature changes a fitted model’s prediction loss.',
    explanation:
      'Shuffle each feature across all rows or within supplied spatial blocks, then re-score the same fitted model. Positive importance means higher loss after shuffling. Extreme float32 losses can be marked invalid near underflow or overflow.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['measure', 'model'],
    domains: ['data-engineering', 'spatial-statistics'],
    params: [
      {
        name: 'features',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed column-major features, one value per row and feature.'
      },
      {
        name: 'targets',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One observed value or integer class index per row.'
      },
      {
        name: 'predictor',
        type: 'GPUPermutationImportancePredictor',
        required: true,
        description: 'Fitted graph predictor. Linear and forest adapters are available.'
      },
      {
        name: 'blockIds',
        type: "GraphDataView<'uint32'>",
        description: 'Shuffle within these blocks. Rows with ID 0xffffffff stay fixed.'
      },
      {
        name: 'repeatCount',
        type: 'number',
        required: true,
        description: 'Permutations per feature, from 1 to 64.'
      },
      {
        name: 'metric',
        type: 'GPUPermutationImportanceMetric',
        required: true,
        description: 'Use mse, mae or accuracy, which reports the classification error rate.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed two-word seed, writable on replay.'
      },
      {
        name: 'featureCount',
        type: 'number',
        required: true,
        description: 'Input columns, from 1 to 256.'
      }
    ],
    moreRequired: ['rowCount'],
    outputs: [
      {
        name: 'baselineScore',
        type: "GraphDataView<'float32'>",
        description: 'One loss on unpermuted features.'
      },
      {
        name: 'mean',
        type: "GraphDataView<'float32'>",
        description: 'Mean increase in loss for each feature.'
      },
      {
        name: 'standardDeviation',
        type: "GraphDataView<'float32'>",
        description: 'Population standard deviation of the per-repeat loss increases.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One per feature, 1 when its baseline and all repeats were usable.'
      },
      {
        name: 'status',
        type: 'GPUPermutationImportanceOutput status',
        description: 'One uint32 complete flag for the baseline and all features.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUPermutationImportance,
  createLinearPermutationImportancePredictor,
  getGPUPermutationImportanceParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';

// features, targets, coefficients, intercept, blockIds and output are graph views.
const predictor = createLinearPermutationImportancePredictor({coefficients, intercept});
const seed = new GPUParameterBuffer(device, {
  id: 'importance-seed', format: 'uint32', length: 2,
  values: getGPUPermutationImportanceParameterValues([17, 29])
});
graph.add(new GPUPermutationImportance({
  features, targets, predictor, blockIds, output,
  rowCount: 512, featureCount: 3, repeatCount: 8, metric: 'mse',
  parameters: seed.importToGraph(graph)
}));`,
    preview: {
      kind: 'histogram',
      seed: 9111,
      caption: 'Illustrative linear model. Within-block shuffling preserves the Block feature.'
    },
    related: ['composite-score', 'variable-standardization'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'counter-random-stream',
    symbol: 'GPUCounterRandomStream',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Counter-based random stream',
    summary: 'Generates replayable uniform, normal and exponential draws for simulation.',
    explanation:
      'Use stable scenario, cell, step and draw IDs to replay samples in any order. Reuse the same keys and seed for paired ensemble comparisons. A different seed or scenario key produces a different set of draws.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['simulate'],
    domains: ['data-engineering', 'spatial-statistics'],
    params: [
      {
        name: 'keys',
        type: "GraphDataView<'uint32x4'>",
        required: true,
        description: 'One (scenario, cell, step, draw) address per sample.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One seed word, writable between runs.'
      },
      {
        name: 'output',
        type: 'GPUCounterRandomStreamOutput',
        required: true,
        description: 'Caller-owned views for four sample columns and two status words.'
      },
      {
        name: 'workgroupSize',
        type: 'number',
        default: '64',
        description: 'A device-supported power of two from 2 through 256.'
      }
    ],
    outputs: [
      {name: 'uint32', type: "GraphDataView<'uint32'>", description: 'First Philox word.'},
      {name: 'uniform', type: "GraphDataView<'float32'>", description: 'Uniform draw in [0, 1).'},
      {name: 'normal', type: "GraphDataView<'float32'>", description: 'Standard normal draw.'},
      {
        name: 'exponential',
        type: "GraphDataView<'float32'>",
        description: 'Unit-rate exponential draw.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'One when every requested row was written.'
      },
      {
        name: 'status.approximation',
        type: "GraphDataView<'uint32'>",
        description: 'One for the fixed-point transforms in a nonempty batch.'
      }
    ],
    example: `import {GPUCounterRandomStream, GPUParameterBuffer,
  getGPUCounterRandomStreamParameterValues} from '@luma-contributors/analysis/analysis-core';

const seed = new GPUParameterBuffer(device, {
  id: 'seed', format: 'uint32', length: 1,
  values: getGPUCounterRandomStreamParameterValues(42)
});
// keys, the four sample columns and both status words are views on graph.
graph.add(new GPUCounterRandomStream({
  keys, parameters: seed.importToGraph(graph),
  output: {uint32, uniform, normal, exponential, status: {complete, approximation}}
}));`,
    preview: {kind: 'regression', caption: 'Each point pairs a uniform and a normal draw.'},
    related: ['ensemble-fold', 'ensemble-scores'],
    reference: 'api/analysis-core/fitting-kernels',
    maturity: 'experimental'
  },
  {
    id: 'adaptive-time-step',
    symbol: 'GPUAdaptiveTimeStep',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Adaptive Time Step',
    summary: 'Advances a scalar field on a periodic line with adaptive timestep control.',
    explanation:
      'Use this for periodic scalar advection at a constant signed rate. A rejected trial restores the field and any retry uses half the duration. First-order upwind advection smooths sharp fronts.',
    interpretation: {
      summary:
        'The field contains the last accepted state. Nonzero duration slots show the accepted steps.',
      cautions: [
        {text: 'The absolute tolerance applies to one trial’s embedded local error.'},
        {
          text: 'At nonzero rate, a half-Courant number below the smallest normal float32 stops the run and clears validity.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['simulate'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'initialValues',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed scalar values for 1 to 1,048,576 cells on a uniform periodic line.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Four float32 controls packed by getGPUAdaptiveTimeStepParameterValues.'
      },
      {
        name: 'maximumSteps',
        type: 'number',
        required: true,
        description: 'Requested accepted steps and duration slots, from 1 to 256.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Scheduled trial slots, from 0 to 256. Rejected trials use slots too.'
      },
      {
        name: 'maximumRetries',
        type: 'number',
        default: '8',
        description: 'Retries after a step’s first failed error test, from 0 to 8.'
      },
      {
        name: 'output',
        type: 'GPUAdaptiveTimeStepOutput',
        required: true,
        description: 'Distinct buffers for the field, duration history and each status word.'
      }
    ],
    outputs: [
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        description: 'Last accepted field, or the original field before any acceptance.'
      },
      {
        name: 'acceptedTimeSteps',
        type: "GraphDataView<'float32'>",
        description: 'Accepted durations in seconds, with unused slots zeroed.'
      },
      {
        name: 'status',
        type: 'GPUAdaptiveTimeStepStatus',
        description: 'Accepted and rejected counts, convergence, limit flags and validity.'
      }
    ],
    example: `import {GPUAdaptiveTimeStep, GPUParameterBuffer,
  GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,
  getGPUAdaptiveTimeStepParameterValues} from '@luma-contributors/analysis/analysis-core';

const controls = new GPUParameterBuffer(device, {
  id: 'advection-controls', format: 'float32', length: GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,
  values: getGPUAdaptiveTimeStepParameterValues({
    cellCrossingRate: 8, maximumTimeStep: 0.1, errorTolerance: 0.045
  })
});
// initialValues and output contain distinct caller-owned graph views.
graph.add(new GPUAdaptiveTimeStep({
  initialValues, parameters: controls.importToGraph(graph),
  maximumSteps: 16, maximumIterations: 40, output
}));`,
    preview: {
      kind: 'time-series',
      caption: 'Periodic pulse before and after advection, with accepted durations below.'
    },
    related: ['raster-tracer-transport', 'terrain-surface-runoff'],
    reference: 'api/analysis-core/fitting-kernels',
    maturity: 'experimental'
  },
  {
    id: 'active-set',
    symbol: 'GPUActiveSet',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Active-set compaction',
    summary: 'Turns selected rows into a stable, bounded list for GPU dispatch.',
    explanation:
      'Use a packed mask to select cells or particles. Read the retained count before consuming the ascending IDs and check overflow for a dropped suffix. An optional indirect record sizes dispatch from the retained count.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['index'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Up to 1,048,576 rows. Any nonzero word selects the source row.'
      },
      {
        name: 'output',
        type: 'GPUActiveSetOutput',
        required: true,
        description: 'Set compact capacity with output.ids.length, from 0 to 1,048,576.'
      },
      {
        name: 'workgroupSize',
        type: 'number',
        default: '64',
        description: 'Indirect consumer size, a device-supported power of two from 2 to 256.'
      }
    ],
    outputs: [
      {
        name: 'ids',
        type: "GraphDataView<'uint32'>",
        description: 'Read only the first status.count ascending source indices.'
      },
      {
        name: 'status.count',
        type: "GraphDataView<'uint32'>",
        description: 'Retained row count.'
      },
      {
        name: 'status.requiredCount',
        type: "GraphDataView<'uint32'>",
        description: 'Optional total selected before clamping.'
      },
      {
        name: 'status.overflow',
        type: "GraphDataView<'uint32'>",
        description: 'One when the ID capacity drops selected rows.'
      }
    ],
    example: `import {GPUActiveSet} from '@luma-contributors/analysis/analysis-core';

const activeSet = new GPUActiveSet({
  mask,
  workgroupSize: 64,
  output: {ids, status: {count, requiredCount, overflow}}
});
graph.add(activeSet);

const dispatch = activeSet.getDispatch(graph);
graph.add(dispatch.updateNode);
// Use dispatch.condition on a consumer with 64 lanes per workgroup.
// Declare its condition.buffer as indirect and guard index < count.`,
    preview: {kind: 'raster', caption: 'Colors identify workgroups consuming retained mask rows.'},
    related: ['active-set-propagation'],
    reference: 'api/analysis-core/active-sets',
    maturity: 'experimental'
  },
  {
    id: 'active-set-propagation',
    symbol: 'GPUActiveSetPropagation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Active-set grid propagation',
    summary:
      'Records when each eligible grid cell activates and how many cell visits each route uses.',
    explanation:
      'Two distinct orthogonal neighbors must activate before a cell joins the next frontier. Choose sparse, adaptive or whole-grid dispatch to compare logical cell visits at identical arrivals. The grid uses index adjacency and the budget can leave a pending frontier.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain', 'table']},
    useCases: ['simulate'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'grid',
        type: '{width: number; height: number}',
        required: true,
        description: 'Shape of the row-major grid, with 1 to 1,048,576 cells.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One word per cell. Nonzero makes the cell eligible.'
      },
      {
        name: 'seedMask',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One word per cell. Nonzero seeds an eligible cell at round zero.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Construction-time budget of 0 to 1,024 frontier expansions.'
      },
      {
        name: 'dispatchMode',
        type: 'GPUActiveSetPropagationDispatchMode',
        default: 'active-set',
        description: 'Adaptive uses whole-grid dispatch at two-thirds frontier occupancy.'
      },
      {
        name: 'output',
        type: 'GPUActiveSetPropagationOutput',
        required: true,
        description: 'Arrival grid, optional round counts and six one-word status views.'
      }
    ],
    outputs: [
      {
        name: 'arrivalIterations',
        type: "GraphDataView<'uint32'>",
        description: 'Seed 0, one-based arrival round, or 0xffffffff if blocked or unreached.'
      },
      {
        name: 'activeCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Optional frontier size per budgeted round, zero after exhaustion.'
      },
      {
        name: 'status.iterationCount',
        type: "GraphDataView<'uint32'>",
        description: 'Number of nonempty frontiers expanded.'
      },
      {
        name: 'status.converged',
        type: "GraphDataView<'uint32'>",
        description: 'One when the final frontier is empty.'
      },
      {
        name: 'status.iterationLimitReached',
        type: "GraphDataView<'uint32'>",
        description: 'One when the budget leaves a pending frontier.'
      },
      {
        name: 'status.activeCellCount',
        type: "GraphDataView<'uint32'>",
        description: 'Distinct frontier cells expanded.'
      },
      {
        name: 'status.processedCellCount',
        type: "GraphDataView<'uint32'>",
        description: 'Logical cell invocations before padding, excluding setup and control.'
      },
      {
        name: 'status.wholeGridIterationCount',
        type: "GraphDataView<'uint32'>",
        description: 'Number of rounds dispatched across the whole grid.'
      }
    ],
    example: `import {GPUActiveSetPropagation} from '@luma-contributors/analysis/analysis-core';

graph.add(new GPUActiveSetPropagation({
  grid: {width: 39, height: 25},
  mask,
  seedMask,
  maximumIterations: 12,
  dispatchMode: 'adaptive',
  output: {
    arrivalIterations,
    activeCounts,
    status: {iterationCount, converged, iterationLimitReached,
      activeCellCount, processedCellCount, wholeGridIterationCount}
  }
}));`,
    preview: {kind: 'raster', caption: 'Arrival rounds from two orthogonal seed edges.'},
    related: ['active-set'],
    reference: 'api/analysis-core/active-sets',
    maturity: 'experimental'
  },
  {
    id: 'scenario-ensemble',
    symbol: 'GPUScenarioEnsemble',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Scenario Ensemble',
    summary: 'Runs counterfactual model scenarios and summarizes their scalar results per cell.',
    explanation:
      'Supply a GPU model and aligned scenario states, then reuse one compiled forward program across batches. Read per-scenario values and fold summaries such as means, strict exceedance rates and histogram percentiles.',
    dataTypes: {input: ['table', 'raster'], output: ['table', 'raster']},
    useCases: ['simulate', 'summarize'],
    domains: ['data-engineering', 'hydrology'],
    params: [
      {
        name: 'scenarioCount',
        type: 'number',
        required: true,
        description: 'Live scenarios, bounded by the graph command budget and fold.'
      },
      {
        name: 'cellCount',
        type: 'number',
        required: true,
        description: 'Aligned scalar cells in each scenario.'
      },
      {
        name: 'scenariosPerBatch',
        type: 'number',
        default: '1',
        description: 'Fixed number of packed scenario lanes per forward batch.'
      },
      {
        name: 'batches',
        type: 'readonly GPUScenarioEnsembleBatch[]',
        required: true,
        description: 'Caller-owned parameter and initial-state buffers for each batch.'
      },
      {
        name: 'seed',
        type: 'Buffer',
        required: true,
        description: 'Shared uint32 seed for replayable counter-based sampling.'
      },
      {
        name: 'addModelNodes',
        type: 'GPUScenarioEnsembleModel',
        required: true,
        description: 'Caller adapter that returns commands and writes every live cell.'
      },
      {
        name: 'maximumModelCommandNodes',
        type: 'number',
        required: true,
        description: 'Upper bound on adapter commands scheduled per batch.'
      },
      {
        name: 'fold',
        type: 'GPUScenarioEnsembleFold',
        required: true,
        description: 'Packed settings, optional percentile queries and fixed-size scratch.'
      }
    ],
    moreRequired: ['device', 'parameterCount'],
    outputs: [
      {
        name: 'values',
        type: 'readonly Buffer[]',
        description: 'One float32 buffer per batch, laid out by scenario lane then cell.'
      },
      {
        name: 'validity',
        type: 'readonly Buffer[]',
        description: 'Optional uint32 masks with the values layout. Nonzero keeps the cell.'
      },
      {
        name: 'summary',
        type: 'GPUScenarioEnsembleSummary',
        description: 'Per-cell moments, optional threshold and percentile maps, and fold status.'
      }
    ],
    example: `import {GPUScenarioEnsemble} from '@luma-contributors/analysis/analysis-core';
import type {GPUScenarioEnsembleProps} from '@luma-contributors/analysis/analysis-core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

// Prepare packed buffers and an adapter that writes each live lane and cell.
function addScenarios(graph: GPUCommandGraph, props: GPUScenarioEnsembleProps) {
  const ensemble = new GPUScenarioEnsemble(props);
  graph.add(ensemble);
  return ensemble;
}
// Update seed, parameters or fold queries between submissions of the compiled graph.`,
    preview: {
      kind: 'raster',
      seed: 8041,
      caption: 'Percentile and exceedance maps from 11 synthetic flood scenarios.'
    },
    related: ['ensemble-fold', 'counter-random-stream', 'ensemble-reliability'],
    reference: 'api/analysis-core/fitting-kernels',
    maturity: 'experimental'
  },
  {
    id: 'certified-decision',
    symbol: 'GPUCertifiedDecision',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Certified float32 decisions',
    summary:
      'Certifies orientation, incircle and threshold signs and flags uncertain rows for CPU recheck.',
    explanation:
      'Use it to filter a batch of planar predicates or bounded comparisons. Inexact coordinate encodings, out-of-range values and ambiguous signs go to CPU recheck. Threshold bounds must include upstream and conversion error.',
    interpretation: {
      summary:
        'Two colors mark certified signs. A third marks overlapping bounds queued for CPU recheck.',
      cautions: [
        {text: 'Read the live ID prefix. Overflow means some uncertain rows lack retained IDs.'}
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['classify', 'relate'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'kind',
        type: 'GPUCertifiedDecisionKind',
        required: true,
        description: 'Orientation, incircle or threshold.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        default: 'native planar',
        description: 'Native or projected planar context for geometry.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed words, including threshold and estimateError in threshold mode.'
      },
      {
        name: 'output',
        type: 'GPUCertifiedDecisionOutput',
        required: true,
        description: 'Caller-owned decisions, fallback IDs and status views.'
      }
    ],
    outputs: [
      {
        name: 'decisions',
        type: "GraphDataView<'sint32'>",
        description: 'One code per source row. Signed certificates are −1 and +1, uncertainty is 2.'
      },
      {
        name: 'uncertain.ids',
        type: "GraphDataView<'uint32'>",
        description: 'Retained uncertain source row indices in ascending order.'
      },
      {
        name: 'uncertain.status.count',
        type: "GraphDataView<'uint32'>",
        description: 'Number of retained uncertain row IDs.'
      },
      {
        name: 'uncertain.status.requiredCount',
        type: "GraphDataView<'uint32'>",
        description: 'Total uncertain row count before truncation.'
      },
      {
        name: 'uncertain.status.overflow',
        type: "GraphDataView<'uint32'>",
        description: 'One when capacity omitted an uncertain row ID.'
      },
      {
        name: 'status.unresolvedCount',
        type: "GraphDataView<'uint32'>",
        description: 'Total rows requiring CPU recheck, including omitted IDs.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'One when every source row already has a certified sign.'
      }
    ],
    example: `import {GPUCertifiedDecision, GPUParameterBuffer,
  getGPUCertifiedDecisionParameterValues} from '@luma-contributors/analysis/analysis-core';

const words = getGPUCertifiedDecisionParameterValues(
  'threshold', Float32Array.of(2, 1, 0.25, 0.125));
const parameters = new GPUParameterBuffer(device, {
  id: 'certified-threshold-parameters', format: 'uint32', length: words.length, values: words
});
// output supplies caller-owned graph views.
graph.add(new GPUCertifiedDecision({
  kind: 'threshold', parameters: parameters.importToGraph(graph), output
}));`,
    preview: {
      kind: 'classification',
      caption: 'Synthetic estimates and the band queued for CPU recheck.'
    },
    reference: 'api/analysis-core/certified-decision',
    maturity: 'experimental'
  },
  {
    id: 'multilevel-monte-carlo',
    symbol: 'GPUMultilevelMonteCarlo',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Multilevel Monte Carlo',
    summary:
      'Estimates the mean payoff of the finest model from coupled simulations at several fidelities.',
    explanation:
      'Use a cheaper model and coupled corrections to estimate a fine-model mean. Pilot variances and model costs set the production budgets for a sampling MSE target. With an exact coarse mean, two models can use a control variate.',
    dataTypes: {input: [], output: ['table']},
    useCases: ['simulate', 'summarize'],
    domains: ['data-engineering', 'spatial-statistics'],
    interpretation: {
      summary:
        'Compare the production sampling MSE with the target and check validity before using the mean.',
      cautions: [
        {text: 'Pilot noise and path caps affect the achieved sampling MSE.'},
        {text: 'Sampling MSE describes uncertainty about the supplied finest-model mean.'},
        {text: 'A control variate requires the exact coarse expectation.'},
        {text: 'Extreme payoffs can overflow float32 moments. Subnormal corrections can be lost.'}
      ]
    },
    params: [
      {
        name: 'method',
        type: 'GPUMultilevelMonteCarloMethod',
        default: "'multilevel'",
        description: 'Coupled adjacent differences or a two-fidelity control variate.'
      },
      {
        name: 'levelCount',
        type: 'number',
        required: true,
        description: '1–8 levels, or 2 for a control variate.'
      },
      {
        name: 'pilotSampleCount',
        type: 'number',
        required: true,
        description: '2–262,144 pilot paths per term. Control fitting needs at least 4.'
      },
      {
        name: 'maximumSampleCount',
        type: 'number',
        required: true,
        description: '2–262,144 fresh production paths as a cap per term.'
      },
      {
        name: 'modelWGSL',
        type: 'string',
        required: true,
        description: 'Trusted WGSL evaluating one bounded scalar payoff per path and level.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed seed, scenario offset, targetMSE, coarse mean and model costs.'
      },
      {
        name: 'modelParameters',
        type: "GraphDataView<'float32'>",
        description: 'Optional read-only model scalars for the WGSL function.'
      },
      {
        name: 'output',
        type: 'GPUMultilevelMonteCarloOutput',
        required: true,
        description: 'Caller-owned term, summary and status views.'
      }
    ],
    outputs: [
      {
        name: 'estimate',
        type: "GraphDataView<'float32'>",
        description: 'One estimate of the finest-model mean.'
      },
      {
        name: 'estimatedMSE',
        type: "GraphDataView<'float32'>",
        description: 'Production sampling MSE, in squared payoff units.'
      },
      {name: 'mean', type: "GraphDataView<'float32'>", description: 'Production mean per term.'},
      {
        name: 'variance / pilotVariance',
        type: "GraphDataView<'float32'>",
        description: 'Production and pilot sample variances per term, each with divisor N - 1.'
      },
      {
        name: 'sampleCount',
        type: "GraphDataView<'uint32'>",
        description: 'Attempted production paths per term.'
      },
      {
        name: 'estimatedCost',
        type: "GraphDataView<'float32'>",
        description: 'Modeled cost of pilot and production evaluations.'
      },
      {
        name: 'controlCoefficient',
        type: "GraphDataView<'float32'>",
        description: 'Fitted control coefficient, or zero in multilevel mode.'
      },
      {
        name: 'validity / status',
        type: "GraphDataView<'uint32'> / GPUMultilevelMonteCarloOutput['status']",
        description: 'Usability, invalid path count and approximation flag.'
      }
    ],
    example: `import {GPUMultilevelMonteCarlo, GPUParameterBuffer,
  getGPUMultilevelMonteCarloParameterValues} from '@luma-contributors/analysis/analysis-core';

const modelWGSL = \`
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let draw = counterRandomUniform(multilevelMonteCarloRandomKey(key, 0u, 0u));
  return f32(level) + (1.0 + 0.25 * f32(level)) * draw;
}\`;
const settings = new GPUParameterBuffer(device, {
  id: 'monte-carlo-settings', format: 'uint32', length: 6,
  values: getGPUMultilevelMonteCarloParameterValues({seed: 42, targetMSE: 0.002, costs: [1, 8]})
});
// output contains caller-owned term and summary views on graph.
graph.add(new GPUMultilevelMonteCarlo({
  levelCount: 2, pilotSampleCount: 131, maximumSampleCount: 2048,
  modelWGSL, parameters: settings.importToGraph(graph), output
}));`,
    preview: {
      kind: 'histogram',
      seed: 1202,
      caption: 'Production path budgets for three synthetic fidelity terms.'
    },
    related: ['counter-random-stream', 'ensemble-fold', 'ensemble-scores'],
    reference: 'api/analysis-core/fitting-kernels',
    maturity: 'experimental'
  },
  {
    id: 'inverse-problem-testing',
    symbol: 'FiniteDifferenceGradientCheck',
    kind: 'class',
    importPath: '@luma-contributors/analysis/testing/inverse-problem',
    title: 'Inverse-problem gradient check',
    summary: 'Checks a supplied gradient against a sweep of central differences.',
    explanation:
      'Compare a CPU or GPU gradient with differences of the same scalar objective. The step sweep reports Taylor order and flags asymmetry or loss of readback resolution. TwinExperiment and AdjointDotProductCheck cover parameter recovery and adjoint identities.',
    interpretation: {
      summary:
        'Use the error curve to see where the supplied gradient agrees with finite differences.',
      cautions: [
        {
          text: 'Entirely flat readbacks require an explicit constant-objective assumption. A stencil is unusable if weighting erases both one-sided contributions by underflow.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'objective',
        type: '(parameters: Float64Array) => number | PromiseLike<number>',
        required: true,
        description: 'Returns one objective value at the supplied parameter vector.'
      },
      {
        name: 'gradient',
        type: 'InverseProblemVectorOperator',
        required: true,
        description: 'Returns a gradient of the same objective at the supplied vector.'
      },
      {
        name: 'parameters',
        type: 'ArrayLike<number>',
        required: true,
        description: 'Parameter vector at which to compare gradients, up to 64 values.'
      },
      {
        name: 'absoluteTolerance',
        type: 'number',
        required: true,
        description: 'Absolute allowance in the per-coordinate comparison.'
      },
      {
        name: 'relativeTolerance',
        type: 'number',
        required: true,
        description: 'Additional allowance proportional to the gradient scale.'
      },
      {
        name: 'minimumStepSize',
        type: 'number',
        default: '1e-5',
        description: 'Finest base step before coordinate scaling.'
      },
      {
        name: 'maximumStepSize',
        type: 'number',
        default: '0.1',
        description: 'Coarsest base step before coordinate scaling.'
      },
      {
        name: 'stepSizeCount',
        type: 'number',
        default: '9',
        description: 'Number of log-spaced steps, from 2 to 32.'
      }
    ],
    outputs: [
      {
        name: 'gradient',
        type: 'Float64Array',
        description: 'Supplied gradient copied by the check.'
      },
      {
        name: 'steps',
        type: 'readonly FiniteDifferenceGradientCheckStep[]',
        description: 'Relative errors, Taylor remainders, observed orders and validity per step.'
      },
      {
        name: 'bestRelativeError',
        type: 'number | null',
        description: 'Smallest relative error across usable steps.'
      },
      {
        name: 'bestStepSize',
        type: 'number | null',
        description: 'Finest step among those with the smallest relative error.'
      },
      {
        name: 'status',
        type: 'FiniteDifferenceGradientCheckResult["status"]',
        description: 'Completeness, validity, asymmetry, noise and pass flags.'
      }
    ],
    example: `import {FiniteDifferenceGradientCheck} from '@luma-contributors/analysis/testing/inverse-problem';

const report = await new FiniteDifferenceGradientCheck({
  parameters: [1.25, -0.5],
  objective: ([first, second]) =>
    ((2 * first - second + 1.25) ** 2 + (-first + 3 * second - 2.5) ** 2) / 2,
  gradient: ([first, second]) => [
    5 * first - 5 * second + 5,
    -5 * first + 10 * second - 8.75
  ],
  absoluteTolerance: 1e-10,
  relativeTolerance: 1e-10,
  minimumStepSize: 0.03125,
  maximumStepSize: 0.5
}).run();`,
    preview: {
      kind: 'regression',
      caption: 'Log step size versus log Taylor remainder for a GPU gradient.'
    },
    reference: 'api/analysis-core/fitting-kernels',
    maturity: 'experimental'
  },
  {
    id: 'ensemble-fold',
    symbol: 'GPUEnsembleFold',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Ensemble Fold',
    summary:
      'Summarizes aligned raster or table scenarios into per-cell statistics and exceedance maps.',
    explanation:
      'Use it to summarize many forecasts on one grid as they arrive. Fold each scenario into persistent GPU state, then finalize to get moments, probabilities and approximate percentiles.',
    dataTypes: {input: ['table', 'raster'], output: ['table', 'raster']},
    useCases: ['summarize'],
    domains: ['data-engineering', 'hydrology'],
    params: [
      {
        name: 'phase',
        type: "'reset' | 'fold' | 'finalize'",
        required: true,
        description: 'Clear state, accumulate one scenario, or publish the current summary.'
      },
      {
        name: 'configuration',
        type: 'GPUEnsembleFoldConfiguration',
        required: true,
        description: 'Shared cell, bin and threshold counts and scenario budget.'
      },
      {
        name: 'state',
        type: 'GPUEnsembleFoldState',
        required: true,
        description: 'Caller-owned persistent uint32 views shared by the three phases.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        description: 'Reset only. Packed histogram, moment and threshold settings.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        description: 'Fold only. One aligned scenario value per cell.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Fold only. Nonzero keeps the cell.'
      },
      {
        name: 'percentileParameters',
        type: "GraphDataView<'uint32'>",
        description: 'Finalize only. Up to 16 packed percentile queries.'
      },
      {
        name: 'output',
        type: 'GPUEnsembleFoldOutput',
        description: 'Finalize only. Caller-owned statistics and status destinations.'
      }
    ],
    outputs: [
      {
        name: 'validCount, validity',
        type: "GraphDataView<'uint32'>",
        description: 'Valid observations per cell and a flag for a nonzero count.'
      },
      {
        name: 'minimum, maximum',
        type: "GraphDataView<'float32'>",
        description: 'Observed extrema per cell.'
      },
      {
        name: 'mean',
        type: "GraphDataView<'float32'>",
        description: 'Mean per cell. NaN when any valid sample is outside moment coverage.'
      },
      {
        name: 'variance, standardDeviation',
        type: "GraphDataView<'float32'>",
        description: 'Population variance and standard deviation per cell.'
      },
      {
        name: 'exceedanceProbability',
        type: "GraphDataView<'float32'>",
        description: 'Threshold-major strict exceedance fractions over accepted scenarios.'
      },
      {
        name: 'percentiles',
        type: "GraphDataView<'float32'>",
        description: 'Query-major histogram percentile estimates.'
      },
      {
        name: 'status',
        type: 'GPUEnsembleFoldStatus',
        description: 'Accepted scenario count, budget, completeness and approximation flags.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUEnsembleFold, getGPUEnsembleFoldParameterValues, getGPUEnsembleFoldStateLengths} from '@luma-contributors/analysis/dataframe-analysis';

const configuration = {cellCount: 512, binCount: 32, thresholdCount: 1, maximumIterations: 2};
const lengths = getGPUEnsembleFoldStateLengths(configuration);
// Import packed uint32 state views on graph using lengths. Import scenarioValues and output too.
const settings = getGPUEnsembleFoldParameterValues(configuration, {
  histogramRange: [0, 100], momentUnitExponent: -8,
  thresholds: [{name: 'heavy rain', value: 45}]
});
const resetParameters = new GPUParameterBuffer(device, {
  id: 'ensemble-settings', format: 'uint32', length: settings.length, values: settings
});
graph.add(new GPUEnsembleFold({
  id: 'reset', phase: 'reset', configuration, state, parameters: resetParameters.importToGraph(graph)
}));
scenarioValues.forEach((values, index) => graph.add(new GPUEnsembleFold({
  id: 'fold-' + index, phase: 'fold', configuration, state, values
})));
graph.add(new GPUEnsembleFold({id: 'finalize', phase: 'finalize', configuration, state, output}));`,
    preview: {
      kind: 'raster',
      seed: 9103,
      caption: 'Percentiles and exceedances of synthetic rainfall.'
    },
    related: ['ensemble-scores', 'column-quantiles', 'temporal-reduction'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'ensemble-reliability',
    symbol: 'GPUEnsembleReliability',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Ensemble Reliability',
    summary:
      'Checks ensemble forecast calibration, dispersion and skill against matched observations.',
    explanation:
      'Use it to see whether forecast probabilities match observed frequencies and whether spread tracks error. Rank counts, a uniformity test and continuous ranked probability scores describe other aspects of calibration.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'summarize'],
    domains: ['data-engineering', 'hydrology'],
    params: [
      {
        name: 'ensemble',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed forecasts at member * cellCount + cell.'
      },
      {
        name: 'observations',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One matched observation per cell.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional selection. A nonzero value includes the cell.'
      },
      {
        name: 'memberCount',
        type: 'number',
        required: true,
        description: 'Ensemble members from 2 to 128.'
      },
      {
        name: 'cellCount',
        type: 'number',
        required: true,
        description: 'Matched cells from 1 to 1,048,576, subject to storage binding limits.'
      },
      {
        name: 'spreadBinCount',
        type: 'number',
        required: true,
        description: 'Spread–skill bins from 1 to 64.'
      },
      {
        name: 'probabilityBinCount',
        type: 'number',
        required: true,
        description: 'Equal-width probability bins from 1 to 64.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed threshold, spreadBinWidth, significance and seed.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'validity, rankHistogram',
        type: "GraphDataView<'uint32'>",
        description: 'Per-cell validity and a count per observation rank.'
      },
      {
        name: 'mean, standardDeviation',
        type: "GraphDataView<'float32'>",
        description: 'Per-cell ensemble mean and population standard deviation.'
      },
      {
        name: 'empiricalCRPS, gaussianCRPS',
        type: "GraphDataView<'float32'>",
        description: 'Per-cell scores under the ensemble and its fitted normal distribution.'
      },
      {
        name: 'spreadSkill',
        type: "GPUEnsembleReliabilityOutput['spreadSkill']",
        description: 'Cell count, RMS spread and ensemble-mean RMSE per spread bin.'
      },
      {
        name: 'reliability',
        type: "GPUEnsembleReliabilityOutput['reliability']",
        description: 'Cell count, mean forecast probability and observed frequency per bin.'
      },
      {
        name: 'chiSquareStatistic, pValue',
        type: "GraphDataView<'float32'>",
        description: 'One row each for the Pearson statistic and upper-tail probability.'
      },
      {
        name: 'status',
        type: 'GPUEnsembleReliabilityStatus',
        description: 'Accepted and invalid counts, completeness, approximation and verdict.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUEnsembleReliability, getGPUEnsembleReliabilityParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// ensemble (8 * 1024 rows), observations (1024 rows) and output are packed views on graph.
const settings = getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 0.3});
const parameters = new GPUParameterBuffer(device, {
  id: 'reliability-settings', format: 'uint32', length: settings.length, values: settings
});
graph.add(new GPUEnsembleReliability({
  ensemble, observations, memberCount: 8, cellCount: 1024, spreadBinCount: 6,
  probabilityBinCount: 8, parameters: parameters.importToGraph(graph), output
}));`,
    preview: {
      kind: 'regression',
      seed: 2471,
      caption: 'Exceedance reliability and spread–skill for eight synthetic forecast members.'
    },
    related: ['ensemble-fold', 'ensemble-scores'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'spatial-interaction-glm',
    symbol: 'GPUSpatialInteractionGLM',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Spatial interaction count regression',
    summary:
      'Fits Poisson or fixed-dispersion negative binomial models to origin–destination counts.',
    explanation:
      'Estimate expected flows from up to eight covariates in a full-rank design of independent cells. A converged fit reports model-based coefficient standard errors conditional on the supplied dispersion. Use the gravity model for exact marginal balancing.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model'],
    domains: ['transport', 'spatial-statistics'],
    params: [
      {
        name: 'flows',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One nonnegative integral count per explicit flow cell.'
      },
      {
        name: 'covariateCount',
        type: 'number',
        required: true,
        description: 'One to eight design columns, excluding the intercept.'
      },
      {
        name: 'covariates',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Design in cell order, with each observed value in [-1024, 1024].'
      },
      {
        name: 'family',
        type: 'SpatialInteractionGLMFamily',
        default: "'poisson'",
        description: 'Poisson or negative binomial with fixed NB2 dispersion.'
      },
      {
        name: 'offset',
        type: "GraphDataView<'float32'>",
        description: 'Known log-mean contribution per cell, such as log exposure.'
      },
      {
        name: 'pairState',
        type: "GraphDataView<'uint32'>",
        default: 'All observed',
        description: '0 structural zero, 1 observed, 2 missing.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Two packed values for tolerance and dispersion.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'Fisher-scoring budget from 0 to 128 rounds.'
      }
    ],
    outputs: [
      {
        name: 'predictions',
        type: "GraphDataView<'float32'>",
        description: 'Expected count per flow cell.'
      },
      {
        name: 'coefficients',
        type: "GraphDataView<'float32'>",
        description: 'Intercept followed by slopes in design column order.'
      },
      {
        name: 'coefficientStandardErrors',
        type: "GraphDataView<'float32'>",
        description: 'Model-based standard errors, available after convergence.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable fit, including an iterate at the budget limit.'
      },
      {
        name: 'status',
        type: 'GPUSpatialInteractionGLMStatus',
        description: 'Cell admission counts, iteration count, convergence and budget status.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSpatialInteractionGLM, getGPUSpatialInteractionGLMParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';

const family = 'negative-binomial';
const settings = getGPUSpatialInteractionGLMParameterValues(family, {dispersion: 0.5});
const parameters = new GPUParameterBuffer(device, {
  id: 'flow-model-settings', format: 'float32', length: settings.length, values: settings
});
// flows, covariates and output are packed views on graph.
graph.add(new GPUSpatialInteractionGLM({
  family, flows, covariateCount: 2, covariates,
  parameters: parameters.importToGraph(graph), output
}));`,
    preview: {
      kind: 'regression',
      seed: 529,
      caption: 'Observed counts and fitted means for four synthetic flow cells.'
    },
    related: ['spatial-interaction'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'key-join',
    symbol: 'GPUKeyLookup',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Key Lookup',
    summary: 'Looks up each left row in a right table by 32- or 64-bit key, entirely on the GPU.',
    explanation:
      'Attaches attributes by id, such as census fields onto features. Gather copies the first match; aggregates reduce all matches (count, sum, mean, minimum, maximum).',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['relate'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'leftKeys',
        type: "GraphDataView<'uint32'> | GraphDataView<'uint32x2'>",
        required: true,
        description: 'uint32 or uint32x2 keys of the left table.'
      },
      {
        name: 'rightKeys',
        type: "GraphDataView<'uint32'> | GraphDataView<'uint32x2'>",
        required: true,
        description: 'Right keys in the same format.'
      },
      {name: 'leftMask', type: "GraphDataView<'uint32'>", description: 'Zero rows never match.'},
      {name: 'rightMask', type: "GraphDataView<'uint32'>", description: 'Zero rows are ignored.'},
      {
        name: 'compactMatchedLeftRows',
        type: 'boolean',
        description:
          'Also publish compact matched left row indices in output.rows. Defaults to false.'
      },
      {
        name: 'gather',
        type: 'readonly GPUKeyLookupGather[]',
        description: '1:1 right columns copied to the left (first match).'
      },
      {
        name: 'aggregates',
        type: 'readonly GPUKeyLookupAggregate[]',
        description: '1:n aggregates over all matching right rows.'
      }
    ],
    outputs: [
      {
        name: 'matched',
        type: "GraphDataView<'uint32'>",
        description: 'Left rows that found a match.'
      },
      {
        name: 'rightRows',
        type: "GraphDataView<'uint32'>",
        description: 'Matching right row per left row.'
      },
      {
        name: 'matchCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Number of right matches per left row.'
      }
    ],
    example: `import {GPUKeyLookup} from '@luma-contributors/analysis/dataframe-analysis';

// leftKeys, rightKeys, rightPopulation, rightIncome, leftPopulation, leftIncomeSum,
// matched, rightRows, matchCounts: views on graph
graph.add(new GPUKeyLookup({
  leftKeys, rightKeys, compactMatchedLeftRows: false,
  gather: [{column: rightPopulation, output: leftPopulation}],
  aggregates: [{operation: 'sum', column: rightIncome, output: leftIncomeSum}],
  output: {matched, rightRows, matchCounts}
}));`,
    preview: {
      kind: 'pipeline',
      seed: 9111,
      caption: 'Right-table columns gathered onto left rows by key.'
    },
    related: ['group-statistics', 'transfer-mask', 'point-in-polygon-join'],
    lensScenario: 'gpu-dataframe.key-join',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'as-of-join',
    symbol: 'GPUAsOfJoin',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Ordered As-of Join',
    summary: 'Finds the latest eligible right timestamp at or before each left timestamp on the GPU.',
    explanation:
      'Use shared-unit float32 ticks or signed Int64 words, with optional groups and inclusive tolerance. Sort eligible right times within each group; the last eligible duplicate wins. Keep each side within 2,147,483,616 rows and device buffer and binding limits.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['relate'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'leftTimestamps',
        type: "GraphDataView<'float32' | 'uint32x2'>",
        required: true,
        description: 'Relative float32 ticks or signed Int64 words, low word first.'
      },
      {
        name: 'rightTimestamps',
        type: "GraphDataView<'float32' | 'uint32x2'>",
        required: true,
        description: 'Same format and epoch as the left. Sort eligible times within each group.'
      },
      {
        name: 'leftGroupIds',
        type: "GraphDataView<'uint32'>",
        description: 'Supply together with rightGroupIds. 0xffffffff denotes a missing group.'
      },
      {
        name: 'rightGroupIds',
        type: "GraphDataView<'uint32'>",
        description: 'Matching group IDs for right rows. Groups can interleave.'
      },
      {
        name: 'leftMask',
        type: "GraphDataView<'uint32'>",
        description: 'Zero marks excluded left rows, including null Int64 times.'
      },
      {
        name: 'rightMask',
        type: "GraphDataView<'uint32'>",
        description: 'Zero marks excluded right rows, including null Int64 times.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32' | 'uint32'>",
        description: 'Inclusive tolerance. Use one float32 or two uint32 words. Omit for no limit.'
      },
      {
        name: 'temporalContext',
        type: 'GPUTemporalContext',
        description: 'Common encoding, time unit and epoch for both inputs.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'rightRows',
        type: "GraphDataView<'uint32'>",
        description: 'Original right view row for each left row, or 0xffffffff for a miss.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a match, zero for a miss.'
      },
      {
        name: 'leftIds',
        type: "GraphDataView<'uint32'>",
        description: 'Optional copy of leftSourceIds, including excluded and unmatched rows.'
      },
      {
        name: 'rightIds',
        type: "GraphDataView<'uint32'>",
        description: 'Optional matched rightSourceIds, or 0xffffffff on a miss.'
      },
      {
        name: 'status.count',
        type: "GraphDataView<'uint32'>",
        description: 'Number of left rows written, including misses.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUAsOfJoin, getGPUAsOfJoinParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// The inputs use float32 ticks. Eligible right rows are sorted within each group.
const tolerance = new GPUParameterBuffer(device, {id: 'tolerance', format: 'float32', length: 1});
graph.add(new GPUAsOfJoin({
  leftTimestamps, rightTimestamps, leftGroupIds, rightGroupIds,
  parameters: tolerance.importToGraph(graph),
  output: {rightRows, validity, status: {count}}
}));
tolerance.write(getGPUAsOfJoinParameterValues(2));`,
    preview: {
      kind: 'time-series',
      seed: 9112,
      caption: 'Links connect lower query dots to earlier or equal upper timestamps.'
    },
    related: ['key-join', 'time-window-filter'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'calendar-buckets',
    symbol: 'GPUCalendarBuckets',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Calendar Buckets',
    summary:
      'Decodes epoch-millisecond timestamps into year, month, hour, weekday, ISO week and more.',
    explanation:
      'Buckets events by hour of day or weekday with no CPU date math. Exact Int64 words, per-row UTC offsets or a time-zone table keep local time right.',
    dataTypes: {input: ['time-series'], output: ['table']},
    useCases: ['summarize'],
    domains: ['urban', 'data-engineering'],
    params: [
      {
        name: 'timestamps',
        type: "GraphDataView<'uint32x2'>",
        required: true,
        description: 'Epoch milliseconds as Int64 word pairs.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Zero makes the row invalid.'},
      {
        name: 'utcOffsets',
        type: "GraphDataView<'sint32'>",
        description: 'Optional UTC offset in minutes per row.'
      },
      {
        name: 'timeZone',
        type: 'GPUCalendarBucketsTimeZone',
        description: 'Optional time zone transition table.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'sint32'>",
        required: true,
        description: 'UTC offset and week start from getGPUCalendarBucketsParameterValues.'
      }
    ],
    outputs: [
      {name: 'hour', type: "GraphDataView<'uint32'>", description: 'Hour of day per row.'},
      {name: 'weekday', type: "GraphDataView<'uint32'>", description: 'Weekday per row.'},
      {name: 'month', type: "GraphDataView<'uint32'>", description: 'Month per row.'},
      {
        name: 'hourWeekdayCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Rows per hour and weekday cell.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUCalendarBuckets, getGPUCalendarBucketsParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// timestamps (uint32x2 Int64 words from getInt64TimeWords), hour, weekday: views on graph
const parameters = new GPUParameterBuffer(device, {id: 'calendar', format: 'sint32', length: 2});
graph.add(new GPUCalendarBuckets({
  timestamps,
  parameters: parameters.importToGraph(graph),
  output: {hour, weekday}
}));
// UTC-5, weeks start on Monday
parameters.write(getGPUCalendarBucketsParameterValues(-300, 0));`,
    preview: {
      kind: 'time-series',
      seed: 9112,
      caption: 'Events folded into hour and weekday cells.'
    },
    related: ['temporal-reduction', 'time-window-filter'],
    lensScenario: 'gpu-dataframe.calendar-buckets',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'time-window-filter',
    symbol: 'GPUTimeWindowFilter',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Time Window Filter',
    summary:
      'Filters timestamped rows or intervals against a per-frame window and publishes compact ids and fade weights.',
    explanation:
      'Scrubs a timeline over events or trails. Endpoints must pack exactly in the chosen time encoding, and positive fades must pack to at least 2^-126. Sorted instants support logarithmic boundary lookup.',
    dataTypes: {input: ['time-series', 'trajectories'], output: ['table']},
    useCases: ['summarize', 'find-patterns'],
    domains: ['urban', 'data-engineering'],
    params: [
      {
        name: 'timestamps',
        type: 'Float32Rows | GPUInt64TimeWordRows',
        required: true,
        description: 'Row times, or interval start times.'
      },
      {
        name: 'endTimestamps',
        type: 'Float32Rows | GPUInt64TimeWordRows',
        description: 'Optional interval end times.'
      },
      {
        name: 'window',
        type: "GraphDataView<'uint32'> | GraphDataView<'float32'>",
        required: true,
        description: 'Per-frame window from getGPUTimeWindowFilterParameterValues.'
      },
      {
        name: 'sourceIds',
        type: 'GPUUint32Rows',
        description: 'Optional caller identities aligned with source rows; requires output.ids.'
      },
      {name: 'trackIds', type: 'GPUUint32Rows', description: 'Optional dense track id per row.'},
      {
        name: 'sorted',
        type: 'boolean',
        default: 'false',
        description: 'Rows are sorted by time: one contiguous range.'
      },
      {
        name: 'validateOrder',
        type: 'boolean',
        default: 'false',
        description: 'Sorted mode only: verify the order.'
      }
    ],
    outputs: [
      {
        name: 'rows',
        type: "GraphDataView<'uint32'>",
        description: 'Accepted source-row indices, compacted.'
      },
      {
        name: 'ids',
        type: "GraphDataView<'uint32'>",
        description: 'Caller identities from sourceIds; capacity matches rows.'
      },
      {
        name: 'status',
        type: 'GPUCompactOutput status',
        description: 'Count and overflow flag; can drive an indirect draw.'
      },
      {name: 'outputMask', type: 'GPUUint32Rows', description: 'Optional per-row accept mask.'},
      {name: 'fadeWeights', type: 'Float32Rows', description: 'Optional fade weight per row.'}
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUTimeWindowFilter, getGPUTimeWindowFilterParameterValues, GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH} from '@luma-contributors/analysis/dataframe-analysis';

// timestamps, rows, status: views on graph
const window = new GPUParameterBuffer(device, {id: 'window', format: 'float32',
  length: GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH});
graph.add(new GPUTimeWindowFilter({
  timestamps, window: window.importToGraph(graph),
  output: {rows, status}
}));
const compiled = await graph.compileAsync();
// every frame
window.write(getGPUTimeWindowFilterParameterValues({start: now - 60, end: now}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'time-series',
      seed: 9113,
      caption: 'A moving window selecting events on a timeline.'
    },
    related: ['temporal-reduction', 'calendar-buckets'],
    lensScenario: 'gpu-dataframe.time-window-filter',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'streaming-window',
    symbol: 'GPUStreamingWindowAggregation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Streaming Window Aggregation',
    summary:
      'Maintains grouped counts, sums and extrema for signed integer or float32 observations over a moving time window.',
    explanation:
      'Submit signed 32-bit or float32 observations with Int64 times to a forward-moving inclusive window. Float32 sums and sums of squares are rounded once, with unmasked nonfinite observations counted and skipped. A future row, exhausted capacity or float32 sum overflow preserves the last committed results.',
    dataTypes: {input: ['time-series', 'table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering', 'urban'],
    params: [
      {
        name: 'timestamps',
        type: "GraphDataView<'uint32x2'>",
        required: true,
        description: 'Group-major Int64 timestamps, low word first.'
      },
      {
        name: 'values',
        type: "GraphDataView<'sint32'> | GraphDataView<'float32'>",
        required: true,
        description: 'Signed 32-bit or float32 observations aligned with timestamps.'
      },
      {
        name: 'batchRowCounts',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Active batch prefix lengths, one per group.'
      },
      {
        name: 'batchRowCapacity',
        type: 'number',
        required: true,
        description: 'Batch stride for each group, from 1 to 256 rows.'
      },
      {
        name: 'residentRowCapacity',
        type: 'number',
        required: true,
        description: 'Maximum retained rows per group, from 1 to 256.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed inclusive start, end and reset flag, writable on replay.'
      },
      {
        name: 'state',
        type: 'GPUStreamingWindowAggregationState',
        required: true,
        description: 'Caller-owned persistent rows, summaries and last committed window.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'A zero word skips its observation.'
      }
    ],
    moreRequired: ['groupCount', 'temporalContext'],
    outputs: [
      {name: 'count', type: "GraphDataView<'uint32'>", description: 'Retained rows per group.'},
      {
        name: 'sum',
        type: "GraphDataView<'uint32x3'> | GraphDataView<'float32'>",
        description: 'Signed 96-bit integer sum, low word first, or a once-rounded float32 sum.'
      },
      {
        name: 'sumOfSquares',
        type: "GraphDataView<'uint32x3'> | GraphDataView<'float32'>",
        description: 'Unsigned 96-bit or once-rounded float32 sum of squares per group.'
      },
      {
        name: 'minimum',
        type: "GraphDataView<'sint32'> | GraphDataView<'float32'>",
        description: 'Smallest retained value in the observation format.'
      },
      {
        name: 'maximum',
        type: "GraphDataView<'sint32'> | GraphDataView<'float32'>",
        description: 'Largest retained value in the observation format.'
      },
      {name: 'validity', type: "GraphDataView<'uint32'>", description: 'One for a nonempty group.'},
      {
        name: 'status',
        type: 'GPUStreamingWindowAggregationStatus | GPUStreamingWindowAggregationFloatStatus',
        description: 'Float32 adds invalidCount and sumOverflow to the shared status flags.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUStreamingWindowAggregation,
  GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH,
  getGPUStreamingWindowAggregationParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';

// Batch, state and output views belong to graph. Clear state.window word 4 first.
const window = new GPUParameterBuffer(device, {
  id: 'window', format: 'uint32', length: GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH
});
graph.add(new GPUStreamingWindowAggregation({
  groupCount: 8, batchRowCapacity: 12, residentRowCapacity: 24,
  temporalContext: {encoding: 'int64-words', unit: 'second', epoch: 'unix', axis: {kind: 'irregular'}},
  timestamps, values, batchRowCounts, state, output,
  parameters: window.importToGraph(graph)
}));
const compiled = await graph.compileAsync();
window.write(getGPUStreamingWindowAggregationParameterValues({start: 0n, end: 3600n, reset: true}));
const encoder = device.createCommandEncoder();
compiled.encode(encoder, {parameters: undefined});
device.submit(encoder.finish());`,
    preview: {
      kind: 'time-series',
      seed: 9116,
      caption: 'Two batches of synthetic sensor readings with counts by group.'
    },
    related: ['time-window-filter', 'temporal-reduction', 'group-statistics'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'temporal-reduction',
    symbol: 'GPUTemporalReduction',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Temporal Reduction',
    summary:
      'Reduces timestamped rows to per-cell, per-time-bucket minimum, maximum, first, last and count.',
    explanation:
      'Use it so a scrubbing view draws one feature per cell and bucket rather than every event. Bucket origin and width are per-frame parameters.',
    dataTypes: {input: ['time-series', 'cells'], output: ['table']},
    useCases: ['summarize'],
    domains: ['urban', 'data-engineering'],
    params: [
      {
        name: 'cellIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'uint32 cell index per row.'
      },
      {
        name: 'timestamps',
        type: "GraphDataView<'float32'> | GraphDataView<'uint32x2'>",
        required: true,
        description: 'Relative float32 times, or exact Int64 words.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Float32 value per row.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'},
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'> | GraphDataView<'float32'>",
        required: true,
        description: 'Bucket origin and width.'
      },
      {
        name: 'cellCount',
        type: 'number',
        required: true,
        description: 'Number of cells, compile-time.'
      },
      {
        name: 'bucketCount',
        type: 'number',
        required: true,
        description: 'Coarse time buckets per cell, compile-time.'
      },
      {name: 'sorted', type: 'boolean', default: 'false', description: 'Rows are sorted by time.'}
    ],
    outputs: [
      {
        name: 'validCount',
        type: "GraphDataView<'uint32'>",
        description: 'Accepted rows per cell and bucket, excluding NaN values.'
      },
      {
        name: 'minimum',
        type: "GraphDataView<'float32'>",
        description: 'Minimum value per cell and bucket.'
      },
      {
        name: 'maximum',
        type: "GraphDataView<'float32'>",
        description: 'Maximum value per cell and bucket.'
      },
      {
        name: 'first',
        type: "GraphDataView<'float32'>",
        description: 'First value per cell and bucket.'
      },
      {
        name: 'last',
        type: "GraphDataView<'float32'>",
        description: 'Last value per cell and bucket.'
      },
      {
        name: 'occupiedSlots',
        type: 'GPUCompactOutput',
        description: 'Occupied slot ids (cell * bucketCount + bucket) and count.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUTemporalReduction, getGPUTemporalReductionParameterValues, GPU_TEMPORAL_REDUCTION_PARAMETER_LENGTH} from '@luma-contributors/analysis/dataframe-analysis';

// cellIds, timestamps, values, validCount, minimum, maximum, first, last, occupiedSlots: views on graph
const buckets = new GPUParameterBuffer(device, {id: 'buckets', format: 'float32',
  length: GPU_TEMPORAL_REDUCTION_PARAMETER_LENGTH});
graph.add(new GPUTemporalReduction({
  cellIds, timestamps, values, cellCount: 500, bucketCount: 24,
  parameters: buckets.importToGraph(graph),
  output: {validCount, minimum, maximum, first, last, occupiedSlots}
}));
buckets.write(getGPUTemporalReductionParameterValues(originTime, 3600));`,
    preview: {kind: 'time-series', seed: 9114, caption: 'Hourly min and max per cell.'},
    related: ['time-window-filter', 'calendar-buckets', 'group-statistics', 'cell-aggregation'],
    lensScenario: 'gpu-dataframe.temporal-reduction',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'ripley-k',
    symbol: 'GPURipley',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: "Ripley's K and L",
    summary:
      "Ripley's K, Besag's L and the pair-correlation function of a point pattern, with edge correction.",
    explanation:
      'Tests whether points cluster or repel across distance scales. One deterministic pass counts pairs per radius inside a rectangle or polygon window.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['find-patterns', 'model'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Coordinate and metric descriptor of positions.'
      },
      {
        name: 'studyWindow',
        type: 'GPUStudyWindow',
        default: "'rectangle'",
        description: "Study window: 'rectangle' or a prepared polygon."
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed planar points, one row per event.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Bounds, maximumDistance, edgeCorrection and seed.'
      },
      {
        name: 'gridSize',
        type: 'readonly [number, number]',
        required: true,
        description: 'Maximum [columns, rows] of the neighbor-search lattice.'
      },
      {name: 'radiusCount', type: 'number', required: true, description: 'Number of radii.'},
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'}
    ],
    outputs: [
      {name: 'k', type: "GraphDataView<'float32'>", description: 'Ripley K per radius.'},
      {name: 'l', type: "GraphDataView<'float32'>", description: "Besag's L per radius."},
      {name: 'lMinusR', type: "GraphDataView<'float32'>", description: 'L(r) minus r per radius.'},
      {
        name: 'pairCorrelation',
        type: "GraphDataView<'float32'>",
        description: 'Annulus pair-correlation per radius.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURipley, GPU_RIPLEY_PARAMETER_LENGTH, getGPURipleyParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// positions (float32x2), k, lMinusR: views on graph
const parameters = new GPUParameterBuffer(device, {id: 'ripley', format: 'float32',
  length: GPU_RIPLEY_PARAMETER_LENGTH});
graph.add(new GPURipley({
  positions, gridSize: [64, 64], radiusCount: 40,
  parameters: parameters.importToGraph(graph),
  output: {k, lMinusR}
}));
parameters.write(getGPURipleyParameterValues({
  bounds: [0, 0, 1000, 1000], maximumDistance: 250, edgeCorrection: 'isotropic'
}));`,
    preview: {
      kind: 'point-clusters',
      seed: 9115,
      caption: 'Clustered points and the K curve above random.'
    },
    related: [
      'ripley-envelope',
      'ripley-distance-functions',
      'point-pattern-indices',
      'point-pattern-envelope'
    ],
    lensScenario: 'gpu-dataframe.ripley',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'ripley-envelope',
    symbol: 'GPURipleyEnvelope',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: "Ripley's Envelope",
    summary: 'Monte Carlo complete-spatial-randomness envelopes for K, L or L(r) minus r.',
    explanation:
      'Judges whether an observed Ripley curve leaves what random patterns produce. Simulations run on the GPU in the same window; pointwise and global bands come back with the theoretical curve.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['model', 'find-patterns'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {
        name: 'studyWindow',
        type: 'GPUStudyWindow',
        default: "'rectangle'",
        description: "Study window: 'rectangle' or a prepared polygon."
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed planar points, one row per event.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Same 8-element layout as the observed GPURipley.'
      },
      {
        name: 'gridSize',
        type: 'readonly [number, number]',
        required: true,
        description: 'Maximum [columns, rows] of the neighbor-search lattice.'
      },
      {
        name: 'radiusCount',
        type: 'number',
        required: true,
        description: 'Must equal the observed radiusCount.'
      },
      {
        name: 'simulationCount',
        type: 'number',
        required: true,
        description: 'Number of CSR simulations, 2 * rank to 199.'
      },
      {
        name: 'rank',
        type: 'number',
        description: 'Which sorted simulated value bounds the envelope.'
      },
      {
        name: 'statistic',
        type: 'GPURipleyEnvelopeStatistic',
        description: 'Scale of the reported envelopes.'
      }
    ],
    outputs: [
      {
        name: 'lower',
        type: "GraphDataView<'float32'>",
        description: 'Pointwise lower envelope per radius.'
      },
      {
        name: 'upper',
        type: "GraphDataView<'float32'>",
        description: 'Pointwise upper envelope per radius.'
      },
      {
        name: 'globalLower',
        type: "GraphDataView<'float32'>",
        description: 'Global lower envelope.'
      },
      {
        name: 'globalUpper',
        type: "GraphDataView<'float32'>",
        description: 'Global upper envelope.'
      },
      {name: 'theoretical', type: "GraphDataView<'float32'>", description: 'Theoretical CSR curve.'}
    ],
    example: `import {GPURipleyEnvelope} from '@luma-contributors/analysis/dataframe-analysis';

// positions, parameters (as for GPURipley), lower, upper, theoretical: views on graph
graph.add(new GPURipleyEnvelope({
  positions, parameters, gridSize: [64, 64], radiusCount: 40,
  simulationCount: 99, rank: 5, statistic: 'l-minus-r',
  output: {lower, upper, theoretical}
}));`,
    preview: {
      kind: 'regression',
      seed: 9116,
      caption: 'An observed curve against a simulated random band.'
    },
    related: ['ripley-k', 'point-pattern-envelope'],
    lensScenario: 'gpu-dataframe.ripley-envelope',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'ripley-distance-functions',
    symbol: 'GPURipleyDistanceFunctions',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'G, F and J Functions',
    summary:
      'Nearest-neighbor G, empty-space F and J = (1 - G) / (1 - F) of a point pattern in a window.',
    explanation:
      'Complements K when you care about gaps and nearest neighbors. J below 1 suggests clustering and above 1 regularity.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['find-patterns', 'model'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {
        name: 'studyWindow',
        type: 'GPUStudyWindow',
        default: "'rectangle'",
        description: "Study window: 'rectangle' or a prepared polygon."
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed planar points, one row per event.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Bounds, maximumDistance and edgeCorrection.'
      },
      {
        name: 'gridSize',
        type: 'readonly [number, number]',
        required: true,
        description: 'Maximum [columns, rows] of the neighbor-search lattice.'
      },
      {
        name: 'referenceGrid',
        type: 'readonly [number, number]',
        required: true,
        description: '[columns, rows] of the reference location lattice for F.'
      },
      {name: 'radiusCount', type: 'number', required: true, description: 'Number of radii.'},
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'}
    ],
    outputs: [
      {
        name: 'g',
        type: "GraphDataView<'float32'>",
        description: 'Nearest-neighbor function per radius.'
      },
      {
        name: 'f',
        type: "GraphDataView<'float32'>",
        description: 'Empty-space function per radius.'
      },
      {name: 'j', type: "GraphDataView<'float32'>", description: 'J function per radius.'},
      {name: 'radii', type: "GraphDataView<'float32'>", description: 'Radius of each row.'}
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURipleyDistanceFunctions, GPU_RIPLEY_DISTANCE_FUNCTIONS_PARAMETER_LENGTH, getGPURipleyDistanceFunctionsParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// positions, g, f, j: views on graph
const parameters = new GPUParameterBuffer(device, {id: 'gfj', format: 'float32',
  length: GPU_RIPLEY_DISTANCE_FUNCTIONS_PARAMETER_LENGTH});
graph.add(new GPURipleyDistanceFunctions({
  positions, gridSize: [64, 64], referenceGrid: [32, 32], radiusCount: 40,
  parameters: parameters.importToGraph(graph),
  output: {g, f, j}
}));
parameters.write(getGPURipleyDistanceFunctionsParameterValues({
  bounds: [0, 0, 1000, 1000], maximumDistance: 100
}));`,
    preview: {kind: 'points', seed: 9117, caption: 'Nearest-neighbor and empty-space distances.'},
    related: ['ripley-k', 'point-pattern-indices'],
    lensScenario: 'gpu-dataframe.ripley-distance-functions',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'point-pattern-indices',
    symbol: 'GPUPointPatternIndices',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Point Pattern Indices',
    summary:
      'Clark-Evans nearest-neighbor index and quadrat-count dispersion tests for a point pattern.',
    explanation:
      'Best for a quick yes-or-no on clustering versus randomness. Clark-Evans compares mean nearest-neighbor distance with random; the quadrat test compares cell counts with Poisson.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['find-patterns', 'model'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {
        name: 'studyWindow',
        type: 'GPUStudyWindow',
        default: "'rectangle'",
        description: "Study window: 'rectangle' or a prepared polygon."
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed planar points, one row per event.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Bounds, indexCellSizeHint, correction and analyticAlternative.'
      },
      {
        name: 'gridSize',
        type: 'readonly [number, number]',
        required: true,
        description: 'Maximum [columns, rows] of the neighbor-search lattice.'
      },
      {
        name: 'quadratGrid',
        type: 'readonly [number, number]',
        description: '[columns, rows] of the quadrat tiling.'
      },
      {
        name: 'quadratSamples',
        type: 'number',
        default: '16',
        description: 'Midpoint samples per quadrat axis.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'}
    ],
    outputs: [
      {
        name: 'clarkEvans',
        type: "GraphDataView<'float32'>",
        description: 'Clark-Evans statistics.'
      },
      {
        name: 'nearestNeighborDistances',
        type: "GraphDataView<'float32'>",
        description: 'Nearest-neighbor distance per point.'
      },
      {name: 'quadratCounts', type: "GraphDataView<'uint32'>", description: 'Points per quadrat.'}
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUPointPatternIndices, GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH, getGPUPointPatternIndicesParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// positions, clarkEvans, quadratCounts: views on graph
const parameters = new GPUParameterBuffer(device, {id: 'indices', format: 'float32',
  length: GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH});
graph.add(new GPUPointPatternIndices({
  positions, gridSize: [64, 64], quadratGrid: [8, 8],
  parameters: parameters.importToGraph(graph),
  output: {clarkEvans, quadratCounts}
}));
parameters.write(getGPUPointPatternIndicesParameterValues({
  bounds: [0, 0, 1000, 1000], indexCellSizeHint: 200
}));`,
    preview: {
      kind: 'points',
      seed: 9118,
      caption: 'Nearest-neighbor links and an 8 by 8 quadrat grid.'
    },
    related: ['ripley-k', 'ripley-distance-functions'],
    lensScenario: 'gpu-dataframe.point-pattern-indices',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'marked-point-statistics',
    symbol: 'GPUMarkedPointStatistics',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Marked Point Statistics',
    summary:
      'Cross-type K and L, inhomogeneous K and annular pair and mark correlation on a rectangle.',
    explanation:
      'Best when points carry a type or a mark, such as two species or trees with sizes. It tests whether types attract each other or whether marks are spatially correlated.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['find-patterns', 'model'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed planar points, one row per event.'
      },
      {name: 'types', type: "GraphDataView<'uint32'>", description: 'Optional uint32 categories.'},
      {
        name: 'typePair',
        type: 'readonly [number, number]',
        description: 'The two types compared in the cross-type statistic.'
      },
      {
        name: 'marks',
        type: "GraphDataView<'float32'>",
        description: 'Optional finite scalar mark per point.'
      },
      {
        name: 'intensities',
        type: "GraphDataView<'float32'>",
        description: 'Optional positive point intensity.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Bounds, maximumRadius and minimum intensity.'
      },
      {name: 'radiusCount', type: 'number', required: true, description: 'Number of radii.'},
      {
        name: 'edgeCorrection',
        type: "'none' | 'translation'",
        default: "'translation'",
        description: 'Rectangle translation correction or none.'
      }
    ],
    outputs: [
      {
        name: 'statistics',
        type: "GraphDataView<'float32'>",
        description: 'Four statistics per radius.'
      },
      {
        name: 'pairCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Pairs counted per radius.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Per radius: 0 valid, 1 invalid, 2 nonfinite.'
      }
    ],
    example: `import {GPUMarkedPointStatistics} from '@luma-contributors/analysis/dataframe-analysis';

// positions, types, parameters, statistics, pairCounts, status: views on graph
graph.add(new GPUMarkedPointStatistics({
  positions, types, typePair: [0, 1],
  parameters, radiusCount: 32,
  output: {statistics, pairCounts, status}
}));`,
    preview: {
      kind: 'point-clusters',
      seed: 9119,
      caption: 'Two point types and their cross-K curve.'
    },
    related: ['ripley-k', 'point-pattern-indices', 'inhomogeneous-point-pattern'],
    lensScenario: 'gpu-dataframe.marked-point-statistics',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'variogram',
    symbol: 'GPUVariogram',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Empirical Variogram',
    summary:
      'Empirical semivariogram of point values, optionally directional, from one deterministic pair pass.',
    explanation:
      'Shows how similarity decays with distance before kriging. Pairs fall into equal-width lag bins, optionally split by direction sector, with robust and fixed-point accumulation.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['model', 'interpolate'],
    domains: ['spatial-statistics', 'hydrology', 'ecology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed planar points, one row per event.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed observed value per row.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Bounds, maximumDistance and sectorOffsetRadians.'
      },
      {
        name: 'gridSize',
        type: 'readonly [number, number]',
        required: true,
        description: 'Maximum [columns, rows] of the neighbor-search lattice.'
      },
      {
        name: 'lagCount',
        type: 'number',
        required: true,
        description: 'Equal-width lag bins over [0, maximumDistance].'
      },
      {name: 'directionCount', type: 'number', description: 'Direction sectors over [0, pi).'},
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'}
    ],
    outputs: [
      {
        name: 'semivariances',
        type: "GraphDataView<'float32'>",
        description: 'Semivariance per lag bin.'
      },
      {name: 'pairCounts', type: "GraphDataView<'uint32'>", description: 'Pairs per lag bin.'},
      {
        name: 'meanDistances',
        type: "GraphDataView<'float32'>",
        description: 'Mean pair distance per lag bin.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUVariogram, GPU_VARIOGRAM_PARAMETER_LENGTH, getGPUVariogramParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// positions (float32x2), values, semivariances, pairCounts, meanDistances: views on graph
const parameters = new GPUParameterBuffer(device, {id: 'variogram', format: 'float32',
  length: GPU_VARIOGRAM_PARAMETER_LENGTH});
graph.add(new GPUVariogram({
  positions, values, gridSize: [64, 64], lagCount: 24, directionCount: 4,
  parameters: parameters.importToGraph(graph),
  output: {semivariances, pairCounts, meanDistances}
}));
parameters.write(getGPUVariogramParameterValues({bounds: [0, 0, 1000, 1000], maximumDistance: 500}));`,
    preview: {
      kind: 'regression',
      seed: 9120,
      caption: 'Semivariance rising with lag distance to a sill.'
    },
    related: ['variogram-model-fit', 'cross-variogram', 'space-time-variogram', 'kriging'],
    lensScenario: 'gpu-dataframe.variogram',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'variogram-model-fit',
    symbol: 'GPUVariogramModelFit',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Variogram Model Fit',
    summary:
      'Fits spherical, exponential or Gaussian models to empirical semivariances entirely on the GPU.',
    explanation:
      'Turns an empirical variogram into nugget, sill and range for kriging without a CPU fit. It searches a log-range ladder with golden-section refinement and weights bins by Cressie, pairs or none.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'interpolate'],
    domains: ['spatial-statistics', 'hydrology'],
    params: [
      {
        name: 'distances',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Mean distance per lag bin.'
      },
      {
        name: 'semivariances',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Empirical semivariance per lag bin.'
      },
      {
        name: 'pairCounts',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Pairs per lag bin.'
      },
      {
        name: 'models',
        type: 'readonly VariogramModelType[]',
        description: 'Candidate models; output row order follows this.'
      },
      {
        name: 'weighting',
        type: 'VariogramModelWeighting',
        description: 'Least-squares weighting: cressie, pairs or none.'
      },
      {name: 'rangeSteps', type: 'number', description: 'Steps of the log-range ladder.'},
      {
        name: 'maximumIterations',
        type: 'number',
        description: 'Golden-section refinement iterations.'
      }
    ],
    outputs: [
      {
        name: 'parameters',
        type: "GraphDataView<'float32x4'>",
        description: 'Nugget, partial sill, effective range, residual per model.'
      },
      {
        name: 'diagnostics',
        type: "GraphDataView<'float32x4'>",
        description: 'Usable bins, squared residual, AIC, bracket per model.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: '0 converged, 1 few bins, 2 numeric failure, 3 boundary.'
      }
    ],
    example: `import {GPUVariogramModelFit} from '@luma-contributors/analysis/dataframe-analysis';

// distances, semivariances, pairCounts: GPUVariogram output views; fit: output views
graph.add(new GPUVariogramModelFit({
  distances: meanDistances, semivariances, pairCounts,
  models: ['spherical', 'exponential', 'gaussian'],
  weighting: 'cressie',
  output: {parameters, diagnostics, status}
}));`,
    preview: {
      kind: 'regression',
      seed: 9121,
      caption: 'Three candidate models fitted to the same bins.'
    },
    related: ['variogram', 'cross-variogram', 'kriging'],
    lensScenario: 'gpu-dataframe.variogram-model-fit',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'cross-variogram',
    symbol: 'GPUCrossVariogram',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Cross Variogram',
    summary: 'Pair accumulation of (x_i - x_j)(y_i - y_j) / 2 between two variables at each lag.',
    explanation:
      'Shows how two variables co-vary with distance, for cokriging. Without secondValues it reduces to the ordinary Matheron semivariogram.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['model', 'interpolate'],
    domains: ['spatial-statistics', 'hydrology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed float32x2 point positions.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'First variable.'
      },
      {
        name: 'secondValues',
        type: "GraphDataView<'float32'>",
        default: 'values',
        description: 'Second variable for the cross semivariogram.'
      },
      {
        name: 'times',
        type: "GraphDataView<'float32'>",
        description: 'Optional times for a space-time lag.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: '[maximumDistance, maximumTimeLag], positive and finite.'
      },
      {name: 'lagCount', type: 'number', required: true, description: 'Spatial lag bins.'},
      {name: 'temporalLagCount', type: 'number', description: 'Temporal lag bins.'}
    ],
    outputs: [
      {
        name: 'semivariances',
        type: "GraphDataView<'float32'>",
        description: 'Cross semivariance per lag.'
      },
      {name: 'pairCounts', type: "GraphDataView<'uint32'>", description: 'Pairs per lag.'},
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Per lag: 0 valid, 1 empty, 2 nonfinite.'
      }
    ],
    example: `import {GPUCrossVariogram} from '@luma-contributors/analysis/dataframe-analysis';

// positions, ozone, pm25, parameters, semivariances, pairCounts, status: views on graph
graph.add(new GPUCrossVariogram({
  positions, values: ozone, secondValues: pm25,
  parameters, lagCount: 20,
  output: {semivariances, pairCounts, status}
}));`,
    preview: {kind: 'regression', seed: 9122, caption: 'Two variables co-varying with distance.'},
    related: ['variogram', 'space-time-variogram', 'variogram-model-fit'],
    lensScenario: 'gpu-dataframe.cross-variogram',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'space-time-variogram',
    symbol: 'GPUSpaceTimeVariogram',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Space-Time Variogram',
    summary: 'Semivariance across both spatial and temporal lags of timestamped point values.',
    explanation:
      'Checks whether similarity decays with distance and with time before space-time kriging. Output is a spatial by temporal lag grid.',
    dataTypes: {input: ['points', 'time-series'], output: ['table']},
    useCases: ['model', 'interpolate'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed float32x2 point positions.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Observed value per row.'
      },
      {
        name: 'times',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Observation time per row.'
      },
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: '[maximumDistance, maximumTimeLag], positive and finite.'
      },
      {name: 'lagCount', type: 'number', required: true, description: 'Spatial lag bins.'},
      {name: 'temporalLagCount', type: 'number', required: true, description: 'Temporal lag bins.'}
    ],
    moreRequired: ['gridSize'],
    outputs: [
      {
        name: 'semivariances',
        type: "GraphDataView<'float32'>",
        description: 'Semivariance per spatial and temporal lag.'
      },
      {
        name: 'pairCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Pairs per spatial and temporal lag.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Per lag: 0 valid, 1 empty, 2 nonfinite.'
      }
    ],
    example: `import {GPUSpaceTimeVariogram} from '@luma-contributors/analysis/dataframe-analysis';

// positions, values, times, parameters, semivariances, pairCounts, status: views on graph
graph.add(new GPUSpaceTimeVariogram({
  positions, values, times, parameters,
  lagCount: 16, temporalLagCount: 8,
  output: {semivariances, pairCounts, status}
}));`,
    preview: {
      kind: 'density-surface',
      seed: 9123,
      caption: 'Semivariance over space lag by time lag.'
    },
    related: ['variogram', 'cross-variogram', 'variogram-model-fit'],
    lensScenario: 'gpu-dataframe.space-time-variogram',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'spatial-correlogram',
    symbol: 'GPUSpatialCorrelogram',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Spatial Correlogram',
    summary:
      "Global Moran's I at a ladder of distance bands, with analytic z-scores, in one pair pass.",
    explanation:
      'Finds the distance at which spatial autocorrelation fades, and so pick a neighborhood scale. Bands are cumulative or annular; peakBands flags the strongest.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['find-patterns', 'model'],
    domains: ['spatial-statistics', 'demographics'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed planar points, one row per event.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed analysis value per row.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Bounds, maximumDistance and varianceAssumption.'
      },
      {
        name: 'gridSize',
        type: 'readonly [number, number]',
        required: true,
        description: 'Maximum [columns, rows] of the neighbor-search lattice.'
      },
      {
        name: 'bandCount',
        type: 'number',
        required: true,
        description: 'Number of distance bands, 1 to 64.'
      },
      {name: 'bandMode', type: 'GPUSpatialCorrelogramBandMode', description: 'Band layout.'},
      {name: 'mask', type: "GraphDataView<'uint32'>", description: 'Nonzero rows take part.'}
    ],
    outputs: [
      {name: 'moransI', type: "GraphDataView<'float32'>", description: "Moran's I per band."},
      {
        name: 'zScores',
        type: "GraphDataView<'float32'>",
        description: 'Analytic z-score per band.'
      },
      {name: 'pValues', type: "GraphDataView<'float32'>", description: 'p-value per band.'},
      {name: 'pairCounts', type: "GraphDataView<'uint32'>", description: 'Pairs per band.'}
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUSpatialCorrelogram, GPU_SPATIAL_CORRELOGRAM_PARAMETER_LENGTH, getGPUSpatialCorrelogramParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// positions, values, moransI, zScores: views on graph
const parameters = new GPUParameterBuffer(device, {id: 'correlogram', format: 'float32',
  length: GPU_SPATIAL_CORRELOGRAM_PARAMETER_LENGTH});
graph.add(new GPUSpatialCorrelogram({
  positions, values, gridSize: [64, 64], bandCount: 12,
  parameters: parameters.importToGraph(graph),
  output: {moransI, zScores}
}));
parameters.write(getGPUSpatialCorrelogramParameterValues({
  bounds: [0, 0, 1000, 1000], maximumDistance: 600
}));`,
    preview: {kind: 'histogram', seed: 9124, caption: "Moran's I falling across distance bands."},
    related: ['variogram', 'global-spatial-statistics'],
    lensScenario: 'gpu-dataframe.spatial-correlogram',
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-neighborhoods',
    symbol: 'GPUPointCloudNeighborhoods',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Neighborhoods',
    summary:
      'Exact 3D radius neighborhoods with nearest-k capacity, optional grid acceleration and observable truncation.',
    explanation:
      'Count all neighbors within the inclusive radius and retain up to 64 nearest neighbors per query, or 256 with cooperative-wide. All three indexed strategies accept both finite float32 endpoints within the half-open grid.',
    interpretation: {
      summary:
        'The count includes every neighbor within the inclusive radius. The retained list holds up to 64 nearest neighbors per query, or 256 with `cooperative-wide`.',
      cautions: [
        {text: 'Existing shape and filtering consumers accept up to 64 slots per query.'},
        {
          text: 'All three indexed strategies accept both finite float32 endpoints within the half-open grid. Queries below its origin report invalid-query status when supplied.'
        },
        {
          text: 'The grid allows up to 2^24 cells per axis and 4,294,967,294 total cells, subject to storage binding limits.'
        },
        {text: 'Without a grid, work is limited to 2^27 query-point pairs.'}
      ]
    },
    dataTypes: {input: ['point-cloud'], output: ['table']},
    useCases: ['index', 'relate'],
    domains: ['three-d'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed float32x3 Cartesian positions.'
      },
      {
        name: 'queryRows',
        type: "GraphDataView<'uint32'>",
        description: 'Optional owned query rows into positions.'
      },
      {
        name: 'radius',
        type: 'number',
        required: true,
        description: 'Inclusive Euclidean 3D search radius.'
      },
      {
        name: 'capacity',
        type: 'number',
        description: 'Retains up to 64 rows, or 256 in cooperative-wide. Inferred from slots.'
      },
      {
        name: 'strategy',
        type: "'serial' | 'cooperative' | 'cooperative-wide'",
        default: "'serial'",
        description: 'Execution strategy and retained-neighbor limit.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudNeighborhoodsOutput',
        required: true,
        description: 'Caller-owned indices, squaredDistances and counts, with optional status.'
      }
    ],
    outputs: [
      {
        name: 'indices',
        type: "GraphDataView<'uint32'>",
        description: 'N * capacity neighbor ids, nearest first.'
      },
      {
        name: 'squaredDistances',
        type: "GraphDataView<'float32'>",
        description: 'N * capacity squared distances.'
      },
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        description: 'Neighbors within radius per point; above capacity means truncated.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Optional bits: 1 invalid query, 2 truncated, 4 unsupported radius.'
      }
    ],
    example: `import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';

// positions (float32x3 in a local frame), indices, squaredDistances, counts: views on graph
graph.add(new GPUPointCloudNeighborhoods({
  positions, radius: 5, capacity: 8,
  output: {indices, squaredDistances, counts}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'point-cloud',
      seed: 9125,
      caption: 'Radius neighbors found around each lidar point.'
    },
    related: [
      'pointcloud-features',
      'pointcloud-statistical-filter',
      'pointcloud-local-positions',
      'neighbor-search'
    ],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-features',
    symbol: 'GPUPointCloudFeatures',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Features',
    summary:
      'Normals, eigenvalues and linearity, planarity and scattering from 3D neighborhoods via covariance and Jacobi.',
    explanation:
      'Separates ground, walls, poles and vegetation. It builds a population covariance per neighborhood and solves its eigenvectors with a bounded Jacobi sweep.',
    dataTypes: {input: ['point-cloud'], output: ['table']},
    useCases: ['measure', 'find-patterns'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed float32x3 positions.'
      },
      {
        name: 'indices',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Neighbor ids from GPUPointCloudNeighborhoods.'
      },
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Neighbor counts from GPUPointCloudNeighborhoods.'
      },
      {
        name: 'capacity',
        type: 'number',
        required: true,
        description: 'Neighbor capacity of the input.'
      },
      {
        name: 'viewpoint',
        type: 'readonly [number, number, number]',
        default: 'nonnegative z',
        description: 'Orient normals toward this point.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudFeaturesOutput',
        required: true,
        description: 'Caller-owned normals, eigenvalues, shapes and status.'
      }
    ],
    outputs: [
      {name: 'normals', type: "GraphDataView<'float32x3'>", description: 'Unit normals.'},
      {
        name: 'eigenvalues',
        type: "GraphDataView<'float32x3'>",
        description: 'Descending eigenvalues of the covariance.'
      },
      {
        name: 'shapes',
        type: "GraphDataView<'float32x3'>",
        description: 'Linearity, planarity, scattering.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Bit 1 degenerate, bit 2 truncated, bit 4 eigensolve bound.'
      }
    ],
    example: `import {GPUPointCloudNeighborhoods, GPUPointCloudFeatures} from '@luma-contributors/analysis/pointcloud-analysis';

// positions, indices, squaredDistances, counts, normals, eigenvalues, shapes, status: views on graph
graph.add(new GPUPointCloudNeighborhoods({
  positions, radius: 5, capacity: 8, output: {indices, squaredDistances, counts}
}));
graph.add(new GPUPointCloudFeatures({
  positions, indices, counts, capacity: 8,
  output: {normals, eigenvalues, shapes, status}
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9126,
      caption: 'Points colored by planarity and normal direction.'
    },
    related: ['pointcloud-neighborhoods', 'pointcloud-statistical-filter'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-normal-orientation',
    symbol: 'GPUPointCloudNormalOrientation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Normal Orientation',
    summary:
      'Orients fitted point normals consistently along a spanning forest of supplied neighbors.',
    explanation:
      'Use after fitting normals to propagate signs along low-angle links. Each tree keeps the input sign of its smallest point row. Disconnected groups orient independently unless supplied edges join them.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed fitted axes in source point row order.'
      },
      {
        name: 'neighbors',
        type: "GPUPointCloudNormalOrientationProps['neighbors']",
        required: true,
        description: 'Fixed-stride neighbor lists in source order, with capacity 1–64.'
      },
      {
        name: 'euclideanTreeEdges',
        type: "GraphDataView<'uint32x2'>",
        description: 'Caller-supplied Euclidean tree edges between tangent-plane centers.'
      },
      {
        name: 'featureStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Optional fit status for each input normal.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: 'ceil(log2(max(1, pointCount)))',
        description: 'Merge budget from 0 to 30 rounds.'
      }
    ],
    outputs: [
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        description: 'Oriented vectors with their original magnitudes.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for each usable normal, including in a partial forest.'
      },
      {
        name: 'componentRows',
        type: "GraphDataView<'uint32'>",
        description: 'Smallest source row of each current tree, or 0xffffffff if invalid.'
      },
      {
        name: 'status',
        type: 'GPUPointCloudNormalOrientationStatus',
        description: 'Convergence, iteration budget, truncation and input-loss diagnostics.'
      }
    ],
    example: `import {GPUPointCloudNormalOrientation} from '@luma-contributors/analysis/pointcloud-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// graph owns the packed normals, indices and counts in source point order.
const pointCount = normals.length;
const word = (name: string) => createTransientView(graph, name, 'uint32', 1);
graph.add(new GPUPointCloudNormalOrientation({
  normals,
  neighbors: {indices, counts, capacity: 8},
  output: {
    normals: createTransientView(graph, 'oriented', 'float32x3', pointCount),
    validity: createTransientView(graph, 'validity', 'uint32', pointCount),
    componentRows: createTransientView(graph, 'component-rows', 'uint32', pointCount),
    status: {
      complete: word('complete'),
      converged: word('converged'),
      iterationCount: word('iteration-count'),
      iterationLimitReached: word('iteration-limit-reached'),
      candidateOverflow: word('candidate-overflow'),
      inputIncomplete: word('input-incomplete')
    }
  }
}));`,
    preview: {
      kind: 'point-cloud',
      caption: 'Oriented normals on a synthetic surface, with one color per tree.'
    },
    related: ['pointcloud-features', 'pointcloud-neighborhoods'],
    reference: 'api/pointcloud-analysis',
    maturity: 'experimental'
  },
  {
    id: 'pointcloud-statistical-filter',
    symbol: 'GPUPointCloudStatisticalFilter',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Statistical Outlier Filter',
    summary:
      'Flags points whose mean neighbor distance exceeds the cloud mean by k standard deviations.',
    explanation:
      'Drops noise before surfacing or registration and keeps the original row order. Partitions can share one cutoff and support certificate pooled from disjoint owned rows. Rounding can change classifications near the resident cutoff.',
    dataTypes: {input: ['point-cloud'], output: ['point-cloud']},
    useCases: ['transform', 'find-patterns'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'squaredDistances',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Squared distances from GPUPointCloudNeighborhoods.'
      },
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Neighbor counts from GPUPointCloudNeighborhoods.'
      },
      {
        name: 'partitionedThreshold',
        type: 'GPUPointCloudStatisticalFilterPartitionedThreshold',
        description: 'Shared float32 cutoff and uint32 completeness certificate.'
      },
      {
        name: 'capacity',
        type: 'number',
        description: 'Retained slots per query, 1–64. Inferred for nonempty queries.'
      },
      {
        name: 'standardDeviations',
        type: 'number',
        default: '2',
        description: 'Threshold in standard deviations above the mean.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudStatisticalFilterOutput',
        required: true,
        description: 'Caller-owned meanDistances and original-row validity flags.'
      }
    ],
    outputs: [
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One inlier flag per original row.'
      },
      {
        name: 'meanDistances',
        type: "GraphDataView<'float32'>",
        description: 'Mean neighbor distance per point.'
      },
      {
        name: 'thresholdComplete',
        type: "GraphDataView<'uint32'>",
        description: 'Optional one-row flag for usable cutoff and complete support.'
      }
    ],
    example: `import {GPUPointCloudNeighborhoods, GPUPointCloudStatisticalFilter} from '@luma-contributors/analysis/pointcloud-analysis';

// positions, indices, squaredDistances, counts, meanDistances, validity: views on graph
graph.add(new GPUPointCloudNeighborhoods({
  positions, radius: 2, capacity: 16, output: {indices, squaredDistances, counts}
}));
graph.add(new GPUPointCloudStatisticalFilter({
  squaredDistances, counts, capacity: 16,
  standardDeviations: 2, output: {meanDistances, validity}
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9127,
      caption: 'Sparse noise points rejected from a dense cloud.'
    },
    related: ['pointcloud-neighborhoods', 'pointcloud-voxel-merge'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-voxel-centroids',
    symbol: 'GPUPointCloudVoxelCentroids',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Voxel Centroids',
    summary: 'Computes the mean XYZ, point population and minimum source row in each voxel.',
    explanation:
      'Reduce packed Cartesian returns on a dense, half-open voxel grid. The voxel edge is limited to 2^127 divided by the next power of two at or above the largest grid dimension. Float32 rounding, subnormal flushing and device storage limits apply.',
    interpretation: {
      summary:
        'A positive count identifies an occupied voxel. Check status.complete before using the grid.',
      cautions: [{text: 'Use identical grids when reducing disjoint parts for a voxel merge.'}]
    },
    dataTypes: {input: ['point-cloud'], output: ['point-cloud', 'table']},
    useCases: ['summarize', 'transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed local XYZ coordinates in common linear units.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional source-row mask. Nonzero rows are eligible.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Four float32 words containing origin X/Y/Z and voxelSize.'
      },
      {
        name: 'gridSize',
        type: 'readonly [number, number, number]',
        required: true,
        description: 'Dense X, Y and Z voxel dimensions. X varies fastest.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudVoxelCentroidsOutput',
        required: true,
        description: 'Caller-owned dense outputs and one completeness word.'
      }
    ],
    outputs: [
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        description: 'Exact count of eligible points per voxel. Zero marks an empty voxel.'
      },
      {
        name: 'centroids',
        type: "GraphDataView<'float32x3'>",
        description: 'Arithmetic mean XYZ per voxel. Empty voxels hold [0, 0, 0].'
      },
      {
        name: 'representatives',
        type: "GraphDataView<'uint32'>",
        description: 'Minimum original source row, or 0xffffffff for an empty voxel.'
      },
      {
        name: 'status',
        type: "{complete: GraphDataView<'uint32'>}",
        description: 'One complete word. Invalid parameters clear it and empty the grid.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUPointCloudVoxelCentroidsParameterValues,
  GPUPointCloudVoxelCentroids,
  GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH
} from '@luma-contributors/analysis/pointcloud-analysis';

const gridParameters = new GPUParameterBuffer(device, {
  id: 'voxel-grid', format: 'float32', length: GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH
});
gridParameters.write(getGPUPointCloudVoxelCentroidsParameterValues({voxelSize: 2}));
// counts, centroids and representatives have 4096 rows. complete has one.
graph.add(new GPUPointCloudVoxelCentroids({
  positions, gridSize: [32, 32, 4],
  parameters: gridParameters.importToGraph(graph),
  output: {counts, centroids, representatives, status: {complete}}
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9134,
      caption: 'GPU voxel centroids in plan view, colored by point population.'
    },
    related: ['pointcloud-voxel-merge', 'pointcloud-rasterize'],
    reference: 'api/pointcloud-analysis',
    maturity: 'experimental'
  },
  {
    id: 'pointcloud-voxel-merge',
    symbol: 'GPUPointCloudVoxelMerge',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Voxel Merge',
    summary:
      'Merges per-tile voxel counts, centroids and representatives with associative sufficient statistics.',
    explanation:
      'Combine reductions of disjoint owned rows on an identical voxel grid. Exclude halo replicas before reducing each part. A supplied part completeness word other than one flags every output voxel.',
    dataTypes: {input: ['point-cloud'], output: ['point-cloud']},
    useCases: ['summarize', 'transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'partitionPolicy',
        type: "'disjoint-owned-rows'",
        required: true,
        description: "Must be 'disjoint-owned-rows'; the caller certifies it."
      },
      {
        name: 'parts',
        type: "GPUPointCloudVoxelMergeProps['parts']",
        required: true,
        description: 'Disjoint part reductions with optional attribute and status.complete.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudVoxelMergeOutput',
        required: true,
        description: 'Counts, centroids, representatives, status and optional attribute.'
      }
    ],
    outputs: [
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        description: 'Points per voxel across all parts.'
      },
      {
        name: 'centroids',
        type: "GraphDataView<'float32x3'>",
        description: 'Arithmetic mean position per voxel.'
      },
      {
        name: 'representatives',
        type: "GraphDataView<'uint32'>",
        description: 'Representative original id per voxel.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Bits: 1 count overflow, 2 representative overflow, 4 incomplete input.'
      }
    ],
    example: `import {GPUPointCloudVoxelMerge} from '@luma-contributors/analysis/pointcloud-analysis';

// each part: {counts, centroids, representatives, sourceRowOffset} from one tile
graph.add(new GPUPointCloudVoxelMerge({
  partitionPolicy: 'disjoint-owned-rows',
  parts: [{...tileA, sourceRowOffset: 0}, {...tileB, sourceRowOffset: 500000}],
  output: {counts, centroids, representatives, status}
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9128,
      caption: 'Tile-wise voxel centroids merged into one grid.'
    },
    related: [
      'pointcloud-voxel-centroids',
      'pointcloud-statistical-filter',
      'pointcloud-neighborhoods'
    ],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-surfaces',
    symbol: 'GPUPointCloudSurfaces',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Surfaces',
    summary:
      'Cell-minimum terrain (DTM), cell-maximum surface (DSM) and canopy height from classified points.',
    explanation:
      'Rasterizes a classified lidar cloud on a planar grid. Terrain is the minimum ground-class elevation per cell, surface the maximum of all points, and coverage tells you which cells are supported.',
    dataTypes: {input: ['point-cloud'], output: ['terrain', 'raster']},
    useCases: ['transform', 'measure'],
    domains: ['three-d', 'remote-sensing', 'hydrology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed float32x3 positions.'
      },
      {
        name: 'classifications',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'uint32 class per point.'
      },
      {name: 'groundClass', type: 'number', default: '2', description: 'Class counted as ground.'},
      {
        name: 'grid',
        type: 'PointCloudRasterGrid',
        required: true,
        description: '{origin, cellSize, width, height} planar grid.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudSurfacesOutput',
        required: true,
        description: 'Caller-owned terrain, surface, canopy and coverage rasters.'
      }
    ],
    outputs: [
      {
        name: 'terrain',
        type: "GraphDataView<'float32'>",
        description: 'DTM per cell; zero if unsupported.'
      },
      {name: 'surface', type: "GraphDataView<'float32'>", description: 'DSM per cell.'},
      {name: 'canopy', type: "GraphDataView<'float32'>", description: 'Canopy height per cell.'},
      {name: 'coverage', type: "GraphDataView<'uint32'>", description: 'Support bits per cell.'}
    ],
    example: `import {GPUPointCloudSurfaces} from '@luma-contributors/analysis/pointcloud-analysis';

// positions, classes, terrain, surface, canopy, coverage: views on graph
graph.add(new GPUPointCloudSurfaces({
  positions, classifications: classes,
  grid: {origin: [0, 0], cellSize: 1, width: 256, height: 256},
  output: {terrain, surface, canopy, coverage}
}));`,
    preview: {
      kind: 'terrain',
      seed: 9129,
      caption: 'Ground and canopy surfaces rasterized from points.'
    },
    related: ['pointcloud-height', 'pointcloud-ground', 'pointcloud-smrf'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-height',
    symbol: 'GPUPointCloudHeight',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Height Above Ground',
    summary: 'Signed height above terrain using cell, bilinear or inverse-distance sampling.',
    explanation:
      'Normalizes a cloud to terrain so trees, buildings and cars share one baseline. Sampling is cell-constant by default, with optional bilinear or inverse-distance interpolation.',
    dataTypes: {input: ['point-cloud', 'terrain'], output: ['point-cloud']},
    useCases: ['measure', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed float32x3 positions.'
      },
      {
        name: 'grid',
        type: 'PointCloudRasterGrid',
        required: true,
        description: '{origin, cellSize, width, height} planar grid.'
      },
      {
        name: 'terrain',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Terrain elevation per cell.'
      },
      {
        name: 'coverage',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Nonzero cells are supported.'
      },
      {
        name: 'coverageBit',
        type: 'number',
        default: 'any nonzero',
        description: 'Bit to test; use 2 with GPUPointCloudSurfaces.'
      },
      {
        name: 'interpolation',
        type: "{method: 'bilinear'} | {method: 'idw'; radius: number; power?: number; minimumSupport?: number}",
        description: 'Bilinear or IDW sampling instead of cell-constant.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudHeightOutput',
        required: true,
        description: 'Caller-owned signed heights and per-point status.'
      }
    ],
    outputs: [
      {
        name: 'heights',
        type: "GraphDataView<'float32'>",
        description: 'Height above terrain per point.'
      },
      {name: 'status', type: "GraphDataView<'uint32'>", description: 'Validity code per point.'}
    ],
    example: `import {GPUPointCloudHeight} from '@luma-contributors/analysis/pointcloud-analysis';

// positions, terrain, coverage (from GPUPointCloudSurfaces), heights, status: views on graph
graph.add(new GPUPointCloudHeight({
  positions,
  grid: {origin: [0, 0], cellSize: 1, width: 256, height: 256},
  terrain, coverage, coverageBit: 2,
  output: {heights, status}
}));`,
    preview: {
      kind: 'terrain',
      seed: 9130,
      caption: 'Point heights measured up from the terrain grid.'
    },
    related: ['pointcloud-surfaces', 'pointcloud-ground'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-ground-height',
    symbol: 'GPUPointCloudGroundHeight',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Height Over Scattered Ground',
    summary:
      'Measures signed point heights above scattered ground, with optional geoid correction.',
    explanation:
      'Use nearest-site sampling or piecewise-linear Delaunay interpolation in a common planar frame. Delaunay queries need a certified containing triangle. A caller-supplied geoid grid can reconcile the datums wherever all required bilinear taps are valid.',
    dataTypes: {input: ['point-cloud', 'terrain'], output: ['point-cloud']},
    useCases: ['measure', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed query XYZ in the same planar frame as groundPositions.'
      },
      {
        name: 'groundPositions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed ground XYZ. Up to 1,048,576 nearest or 2,048 Delaunay rows.'
      },
      {
        name: 'method',
        type: "'nearest' | 'delaunay'",
        required: true,
        description: 'Nearest ground site or barycentric height inside the Delaunay hull.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Nonzero ground rows qualify when all XYZ components are finite.'
      },
      {
        name: 'maximumNodeVisits',
        type: 'number',
        default: 'min(tree node count, 4096)',
        description: 'Traversal budget per query. Exhaustion leaves the query invalid.'
      },
      {
        name: 'geoid',
        type: 'GPUPointCloudGeoid',
        description: 'Optional undulation grid, sampling coordinates and datum conversion.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Native planar coordinate frame shared by ground and query positions.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudGroundHeightOutput',
        required: true,
        description: 'Caller-owned packed result views with one row per query.'
      }
    ],
    outputs: [
      {
        name: 'heights',
        type: "GraphDataView<'float32'>",
        description: 'Signed height, or zero for an invalid query.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable height, zero otherwise.'
      },
      {
        name: 'pointStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Per-query code for support, arithmetic limits or search exhaustion.'
      }
    ],
    example: `import {GPUPointCloudGroundHeight} from '@luma-contributors/analysis/pointcloud-analysis';

// All input and output views belong to graph.
graph.add(new GPUPointCloudGroundHeight({
  positions,
  groundPositions,
  method: 'delaunay',
  output: {heights, validity, pointStatus}
}));`,
    preview: {
      kind: 'terrain',
      seed: 9131,
      caption: 'Signed heights over scattered ground with an illustrative geoid grid.'
    },
    related: ['pointcloud-height', 'pointcloud-ground', 'delaunay-tessellation'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-rasterize',
    symbol: 'GPUPointCloudRasterize',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Rasterization',
    summary: 'Turns a point cloud into count, extrema, mean, standard deviation and IDW rasters.',
    explanation:
      'Map elevations or another point attribute onto an affine grid. In radius mode, all bands use points strictly inside each cell’s search circle, including exterior points within reach. Bin mode uses half-open pixels and returns the first admitted value for IDW.',
    dataTypes: {input: ['point-cloud', 'table'], output: ['raster', 'terrain']},
    useCases: ['summarize', 'interpolate'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed planar XY and Z. Z supplies the statistic by default.'
      },
      {
        name: 'grid',
        type: 'GPUPointCloudRasterizeGrid',
        required: true,
        description: 'Output dimensions and affine, with area or point pixels.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        description: 'Aligned point attribute to rasterize in place of Z.'
      },
      {
        name: 'mode',
        type: "'radius' | 'bin'",
        default: "'radius'",
        description: 'Circular support around each centre, or its half-open pixel bin.'
      },
      {
        name: 'radius',
        type: 'number',
        default: 'longer pixel diagonal',
        description: 'Strict radius in planar units, reaching at most 16 cells per axis.'
      },
      {
        name: 'power',
        type: 'number',
        default: '1',
        description: 'Positive normal float32 IDW exponent through 8.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Replay radius, power, empty value and XY origin from seven words.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudRasterizeOutput',
        required: true,
        description: 'Disjoint raster destination views and optional completeness word.'
      }
    ],
    outputs: [
      {
        name: 'pointCount',
        type: "GraphDataView<'uint32'>",
        description: 'Exact number of admitted points per cell.'
      },
      {name: 'minimum', type: "GraphDataView<'float32'>", description: 'Smallest value per cell.'},
      {name: 'maximum', type: "GraphDataView<'float32'>", description: 'Largest value per cell.'},
      {name: 'mean', type: "GraphDataView<'float32'>", description: 'Arithmetic mean per cell.'},
      {
        name: 'standardDeviation',
        type: "GraphDataView<'float32'>",
        description: 'Population standard deviation with divisor pointCount.'
      },
      {
        name: 'idw',
        type: "GraphDataView<'float32'>",
        description: 'Inverse-distance-weighted value. An exact centre hit takes precedence.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One where a cell has support, zero where it is empty.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'Optional word certifying usable settings and complete accumulation.'
      }
    ],
    example: `import {GPUPointCloudRasterize} from '@luma-contributors/analysis/pointcloud-analysis';

// positions and the output fields below are caller-owned views on graph.
graph.add(new GPUPointCloudRasterize({
  positions,
  grid: {width: 64, height: 48, affine: [1, 0, -32, 0, -1, 24], pixelInterpretation: 'area'},
  radius: 2.75,
  power: 2,
  output: {pointCount, minimum, maximum, mean, standardDeviation, idw, validity}
}));`,
    preview: {
      kind: 'raster',
      seed: 9138,
      caption: 'Nearby synthetic point elevations form an inverse-distance-weighted raster.'
    },
    related: ['pointcloud-surfaces', 'pointcloud-height', 'point-density'],
    reference: 'api/pointcloud-analysis',
    maturity: 'experimental'
  },
  {
    id: 'pointcloud-ground',
    symbol: 'GPUPointCloudGround',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Progressive Ground Filter',
    summary:
      'Bounded progressive morphological filter that classifies ground points over growing square windows.',
    explanation:
      'Best for a quick ground classification from a cell-minimum surface. Each stage opens the surface with a larger window and rejects points that rise above a slope-based threshold; it is a PMF, not SMRF. A resident parameters view supplies one threshold per radius.',
    dataTypes: {input: ['point-cloud'], output: ['point-cloud']},
    useCases: ['classify', 'transform'],
    domains: ['three-d', 'remote-sensing', 'hydrology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed float32x3 positions.'
      },
      {
        name: 'classifications',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Original uint32 classes.'
      },
      {
        name: 'grid',
        type: 'PointCloudRasterGrid',
        required: true,
        description: '{origin, cellSize, width, height} planar grid.'
      },
      {
        name: 'minimumSurface',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Minimum elevation per occupied cell.'
      },
      {
        name: 'radii',
        type: 'readonly number[]',
        required: true,
        description: 'Strictly increasing window radii in cells, 1 to 32.'
      },
      {
        name: 'initialThreshold',
        type: 'number',
        required: false,
        description: 'Starting elevation threshold, required without parameters.'
      },
      {
        name: 'slope',
        type: 'number',
        required: false,
        description: 'Terrain slope, required without parameters.'
      },
      {
        name: 'maximumThreshold',
        type: 'number',
        required: false,
        description: 'Upper threshold limit, required without parameters.'
      }
    ],
    moreRequired: ['coverage'],
    outputs: [
      {name: 'groundMask', type: "GraphDataView<'uint32'>", description: 'Ground flag per point.'},
      {
        name: 'outputClassifications',
        type: "GraphDataView<'uint32'>",
        description: 'Ground becomes LAS class 2; others keep or become 1.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Bit 1 unsupported, bit 2 incomplete window.'
      }
    ],
    example: `import {GPUPointCloudGround} from '@luma-contributors/analysis/pointcloud-analysis';

// positions, classes, minimum, coverage, groundMask, outputClasses, status: views on graph
graph.add(new GPUPointCloudGround({
  positions, classifications: classes,
  grid: {origin: [0, 0], cellSize: 1, width: 256, height: 256},
  minimumSurface: minimum, coverage,
  radii: [1, 2, 4], initialThreshold: 0.2, slope: 0.1, maximumThreshold: 1,
  output: {groundMask, outputClassifications: outputClasses, status}
}));`,
    preview: {
      kind: 'terrain',
      seed: 9131,
      caption: 'Ground points separated from canopy and buildings.'
    },
    related: ['pointcloud-smrf', 'pointcloud-surfaces', 'pointcloud-height'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-smrf',
    symbol: 'GPUPointCloudSMRF',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'SMRF Ground Filter',
    summary:
      'Simple morphological filter following the PDAL SMRF stages to classify ground points.',
    explanation:
      'Best for production-style ground classification of airborne lidar. It runs diamond openings, low-outlier and net-cut steps and inpaints a provisional terrain before thresholding points.',
    dataTypes: {input: ['point-cloud'], output: ['point-cloud', 'terrain']},
    useCases: ['classify', 'transform'],
    domains: ['three-d', 'remote-sensing', 'hydrology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed float32x3 positions.'
      },
      {
        name: 'classifications',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Original uint32 classes.'
      },
      {
        name: 'grid',
        type: 'PointCloudRasterGrid',
        required: true,
        description: '{origin, cellSize, width, height} planar grid.'
      },
      {name: 'slope', type: 'number', description: 'Terrain slope tolerance.'},
      {
        name: 'window',
        type: 'number',
        default: '18 * cellSize',
        description: 'Maximum physical window radius.'
      },
      {name: 'threshold', type: 'number', description: 'Elevation threshold above the surface.'},
      {name: 'cut', type: 'number', description: 'Net-cut spacing; zero disables.'},
      {
        name: 'output',
        type: 'GPUPointCloudSMRFOutput',
        required: true,
        description: 'Caller-owned groundSurface, groundMask, outputClassifications and status.'
      }
    ],
    outputs: [
      {
        name: 'groundSurface',
        type: "GraphDataView<'float32'>",
        description: 'Provisional inpainted terrain per cell.'
      },
      {name: 'groundMask', type: "GraphDataView<'uint32'>", description: 'Ground flag per point.'},
      {
        name: 'outputClassifications',
        type: "GraphDataView<'uint32'>",
        description: 'Updated classes per point.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: '0 valid, 1 outside, 2 no anchors, 4 excluded, 8 inpainted.'
      }
    ],
    example: `import {GPUPointCloudSMRF} from '@luma-contributors/analysis/pointcloud-analysis';

// positions, classes, groundSurface, groundMask, outputClasses, status: views on graph
graph.add(new GPUPointCloudSMRF({
  positions, classifications: classes,
  grid: {origin: [0, 0], cellSize: 1, width: 256, height: 256},
  slope: 0.15, threshold: 0.5, window: 16,
  output: {groundSurface, groundMask, outputClassifications: outputClasses, status}
}));`,
    preview: {kind: 'terrain', seed: 9132, caption: 'SMRF ground surface under a vegetated cloud.'},
    related: ['pointcloud-ground', 'pointcloud-surfaces', 'pointcloud-height'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-cloth-ground',
    symbol: 'GPUPointCloudClothGround',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Cloth Ground Filter',
    summary: 'Classifies point-cloud ground returns and reports convergence or sweep budget exhaustion.',
    explanation:
      'Relaxes a four-neighbor cloth over inverted cell minima and compares each return with its containing cell. Packed planar XYZ needs calibrated positive-up Z with magnitude at most 2^120 and finite float32 XY offsets. Steep slopes, gaps, low outliers and float32 resolution can affect labels, and real-scene calibration remains open.',
    dataTypes: {input: ['point-cloud'], output: ['point-cloud', 'terrain']},
    useCases: ['classify', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed XYZ with at most 1,431,655,743 rows before device binding limits.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'An aligned mask that excludes zero rows.'
      },
      {
        name: 'grid',
        type: "Pick<PointCloudRasterGrid, 'width' | 'height' | 'rowDirection'>",
        required: true,
        description: 'Fixed dimensions and row order. Axes ≤ 2^24 cells and total ≤ 2^32 − 2.'
      },
      {
        name: 'gridParameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Four float32 words for the live XY origin and positive square-cell size.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Four words for gravityStep, stiffness, convergenceTolerance and threshold.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '128',
        description: 'Sweep budget from 0 to 256. Exhaustion leaves labels provisional.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudClothGroundOutput',
        required: true,
        description: 'Caller-owned cell, source-row and scalar views. Device binding limits apply.'
      }
    ],
    outputs: [
      {
        name: 'groundSurface',
        type: "GraphDataView<'float32'>",
        description: 'One terrain height per cell in the input datum.'
      },
      {
        name: 'groundMask',
        type: "GraphDataView<'uint32'>",
        description: 'One flag per source row. The containing-cell threshold is inclusive.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One flag per source row admitted and classified, even on budget exit.'
      },
      {
        name: 'status',
        type: 'GPUPointCloudClothGroundStatus',
        description: 'Five scalar views for completeness, convergence, sweeps, budget and estimate.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUPointCloudClothGroundParameterValues, getGPUPointCloudGridParameterValues,
  GPUPointCloudClothGround, GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH,
  GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH
} from '@luma-contributors/analysis/pointcloud-analysis';

const clothParameters = new GPUParameterBuffer(device, {
  id: 'cloth', format: 'float32', length: GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH,
  values: getGPUPointCloudClothGroundParameterValues({threshold: 0.5})
});
const gridParameters = new GPUParameterBuffer(device, {
  id: 'cloth-grid', format: 'float32', length: GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH,
  values: getGPUPointCloudGridParameterValues({origin: [0, 0], cellSize: 1})
});
// groundSurface has 1024 rows. groundMask and validity align with positions.
// Supply all five one-word status views on the same graph.
graph.add(new GPUPointCloudClothGround({
  positions, grid: {width: 32, height: 32},
  gridParameters: gridParameters.importToGraph(graph),
  parameters: clothParameters.importToGraph(graph),
  output: {groundSurface, groundMask, validity, status: {
    complete, converged, iterationCount, iterationLimitReached, approximation
  }}
}));`,
    preview: {
      kind: 'terrain',
      seed: 15105,
      caption: 'Cloth terrain and labels on a synthetic slope with a roof.'
    },
    related: ['pointcloud-smrf', 'pointcloud-ground', 'pointcloud-ground-height'],
    reference: 'api/pointcloud-analysis',
    maturity: 'experimental'
  },
  {
    id: 'pointcloud-icp',
    symbol: 'GPUPointCloudICP',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud ICP',
    summary:
      'Aligns two point clouds with rigid ICP, with options for partial overlap and coarse initialization.',
    explanation:
      'Matches nearest points within an inclusive cutoff and refines a rigid pose with point-to-point, point-to-plane or generalized ICP in 1–100 iterations. Generalized ICP fits a covariance-weighted residual and supports optional Huber or Tukey weights. The optional target grid accepts both finite float32 endpoints.',
    interpretation: {
      summary:
        'The rigid fit uses 1–100 point-to-point, point-to-plane or generalized iterations and depends on the conditioning of the float32 positions.',
      cautions: [
        {
          text: 'The optional half-open target grid accepts both finite float32 endpoints and accounts for cancellation in the inclusive distance cutoff.'
        },
        {
          text: 'The grid allows up to 2^24 cells per axis and 4,294,967,294 total cells, subject to storage binding limits.'
        },
        {text: 'Without a grid, work is limited to 2^27 source-target pairs.'},
        {
          text: 'For partial overlap, fit a fixed fraction of source rows with unweighted point-to-point ICP, or use Huber or Tukey weights on the ordinary route.'
        },
        {text: 'The optional sampled pose search can miss overlap or select an ambiguous pose.'},
        {
          text: 'Generalized ICP uses up to 100 scratch bytes per source row and supports at most 16,777,216 source rows and 715,827,872 target rows, subject to device limits.'
        }
      ]
    },
    dataTypes: {input: ['point-cloud'], output: ['table']},
    useCases: ['detect-change', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'source',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed float32x3 positions to move.'
      },
      {
        name: 'target',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed float32x3 positions to match.'
      },
      {
        name: 'maximumDistance',
        type: 'number',
        required: true,
        description: 'Correspondences farther than this are rejected.'
      },
      {
        name: 'metric',
        type: "'point-to-point' | 'point-to-plane' | 'generalized'",
        default: "'point-to-point'",
        description: 'Point-to-plane needs normals. Generalized ICP needs both covariance views.'
      },
      {
        name: 'sourceCovariance',
        type: "GraphDataView<'float32'>",
        description: 'Six covariance words per source point, ordered xx, xy, xz, yy, yz, zz.'
      },
      {
        name: 'targetCovariance',
        type: "GraphDataView<'float32'>",
        description: 'Six covariance words per target point, ordered as in sourceCovariance.'
      },
      {name: 'maximumIterations', type: 'number', description: 'Iteration budget.'},
      {
        name: 'output',
        type: 'GPUPointCloudICPOutput',
        required: true,
        description: 'Caller-owned transform, history, inlierMask and status.'
      }
    ],
    outputs: [
      {
        name: 'transform',
        type: "GraphDataView<'float32'>",
        description: 'Column-major 4x4 rigid transform, source to target.'
      },
      {
        name: 'history',
        type: "GraphDataView<'float32x3'>",
        description: 'Per iteration: inliers, RMSE, translation step.'
      },
      {
        name: 'inlierMask',
        type: "GraphDataView<'uint32'>",
        description: 'Final correspondence flags per source point.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Codes 0–4 report fit status. Code 5 reports invalid covariance.'
      },
      {
        name: 'globalAlignment',
        type: "{ status: { approximation: GraphDataView<'uint32'>; }; }",
        description: 'One uint32 approximation row. 1 if the search is enabled, including fallback.'
      }
    ],
    example: `import {GPUPointCloudICP} from '@luma-contributors/analysis/pointcloud-analysis';

// source, target (shared local frame), transform, history, inlierMask, status: views on graph
graph.add(new GPUPointCloudICP({
  source, target, maximumDistance: 1, maximumIterations: 20,
  output: {transform, history, inlierMask, status}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'point-cloud', seed: 9133, caption: 'Two scans converging onto each other.'},
    related: ['pointcloud-change', 'pointcloud-local-positions'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'absolute-pose-consensus',
    symbol: 'GPUAbsolutePoseConsensus',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Absolute pose consensus',
    summary: 'Fits camera pose or a proper rigid transform from paired points with outliers.',
    explanation:
      'Use it when each 3D point has a corresponding pixel or another 3D point. The GPU samples poses, ranks them by truncated residual cost and refines the best consensus. P3P uses known intrinsics, while DLT can estimate a common focal multiplier.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['relate', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'mode',
        type: "'p3p' | 'dlt' | 'rigid'",
        required: true,
        description: 'Known intrinsics, estimated focal scale, or 3D rigid alignment.'
      },
      {
        name: 'source',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Source positions in a local right-handed Cartesian frame.'
      },
      {
        name: 'target',
        type: "GraphDataView<'float32x2'> | GraphDataView<'float32x3'>",
        required: true,
        description: 'Corresponding pixels for cameras or points for rigid fitting.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'One word per pair. Nonzero includes the pair.'
      },
      {
        name: 'hypothesisCount',
        type: 'number',
        required: true,
        description: 'Fixed number of draws. Use more when outliers are common.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '24',
        description: 'Total local and final refinement attempts. Zero skips refinement.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed inlierThreshold, camera intrinsics, random key and tolerances.'
      },
      {
        name: 'output',
        type: 'GPUAbsolutePoseConsensusOutput',
        required: true,
        description: 'Caller-owned transform, inlier flags, counts, cost, validity and status.'
      }
    ],
    outputs: [
      {
        name: 'transform',
        type: "GraphDataView<'float32'>",
        description: '13 words for rotation rows, translation and a common focal scale.'
      },
      {
        name: 'inliers',
        type: "GraphDataView<'uint32'>",
        description: 'One flag per correspondence.'
      },
      {
        name: 'inlierCount',
        type: "GraphDataView<'uint32'>",
        description: 'Exact count of inlier correspondences.'
      },
      {
        name: 'truncatedCost',
        type: "GraphDataView<'float32'>",
        description: 'Sum of squared residuals truncated at the squared inlier threshold.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable pose, zero if the solve failed.'
      },
      {
        name: 'status',
        type: 'GPUAbsolutePoseConsensusOutput["status"]',
        description: 'Refinement attempts, convergence and budget exhaustion.'
      },
      {
        name: 'hypotheses',
        type: 'GPUAbsolutePoseHypothesisOutput',
        description: 'Optional raw transforms, scores and sampled row IDs.'
      }
    ],
    example: `import {
  GPUAbsolutePoseConsensus, getGPUAbsolutePoseConsensusParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';

// source, target and output fields are views on graph.
// parameters is an 11-word uint32 GPUParameterBuffer.
parameters.write(getGPUAbsolutePoseConsensusParameterValues('p3p', {
  camera: {focalLengthX: 660, focalLengthY: 720, principalPointX: 317, principalPointY: 191},
  inlierThreshold: 3, correspondenceCount: source.length, seed: 416
}));
graph.add(new GPUAbsolutePoseConsensus({
  mode: 'p3p', source, target, parameters: parameters.importToGraph(graph),
  hypothesisCount: 96, output
}));`,
    preview: {
      kind: 'points',
      seed: 416,
      caption: 'Synthetic camera matches. Blue marks the fit, orange marks rejected pixels.'
    },
    related: ['pointcloud-icp', 'skyline-camera-pose', 'image-feature-match'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'pointcloud-change',
    symbol: 'GPUPointCloudChange',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Change (M3C2)',
    summary:
      'M3C2-style signed change along normals with confidence bounds, roughness and registration error.',
    explanation:
      'Measures erosion, deformation or growth between two aligned scans. For each core point it compares cylindrical neighborhoods along the normal and reports the displacement with a 95 percent detection bound.',
    dataTypes: {input: ['point-cloud'], output: ['table']},
    useCases: ['detect-change', 'measure'],
    domains: ['three-d', 'remote-sensing', 'hydrology'],
    params: [
      {
        name: 'reference',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Earlier cloud, float32x3.'
      },
      {
        name: 'comparison',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Later cloud, float32x3.'
      },
      {
        name: 'cores',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Core points where change is measured.'
      },
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Unit normal per core point.'
      },
      {
        name: 'alignment',
        type: "'already-aligned' | { transform: GraphDataView<'float32'>; }",
        required: true,
        description: "'already-aligned' or a comparison-to-reference transform."
      },
      {name: 'radius', type: 'number', required: true, description: 'Cylinder radius.'},
      {
        name: 'halfDepth',
        type: 'number',
        required: true,
        description: 'Cylinder half-length along the normal.'
      },
      {
        name: 'registrationError',
        type: 'number',
        description: 'Registration uncertainty added to the bound.'
      }
    ],
    outputs: [
      {
        name: 'changes',
        type: "GraphDataView<'float32x3'>",
        description: 'Signed change, lower bound, upper bound.'
      },
      {
        name: 'roughness',
        type: "GraphDataView<'float32x3'>",
        description: 'Reference roughness, comparison roughness, pooled.'
      },
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        description: 'Reference and comparison point counts per core.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: '0 valid, 1 invalid core, 2 low support.'
      }
    ],
    example: `import {GPUPointCloudChange} from '@luma-contributors/analysis/pointcloud-analysis';

// reference, comparison, cores, normals, changes, roughness, counts, status: views on graph
graph.add(new GPUPointCloudChange({
  reference, comparison, cores, normals, alignment: 'already-aligned',
  radius: 1, halfDepth: 2, registrationError: 0.02,
  output: {changes, roughness, counts, status}
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9134,
      caption: 'Signed change colored along surface normals.'
    },
    related: ['pointcloud-icp', 'pointcloud-features', 'pointcloud-local-positions'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-local-positions',
    symbol: 'makePointCloudLocalPositions',
    kind: 'function',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Local Origin Positions',
    summary:
      'Float32 positions relative to a float64 origin, so projected coordinates keep millimetre precision.',
    explanation:
      'Best before uploading any cloud with large coordinates. Absolute float32 eastings lose about 6 cm at 1e6 m; subtracting a shared origin in float64 first avoids it, and every cloud compared together needs the same origin.',
    dataTypes: {input: ['point-cloud'], output: ['point-cloud']},
    useCases: ['transform'],
    domains: ['three-d', 'data-engineering'],
    params: [
      {
        name: 'positions',
        type: 'ArrayLike<number>',
        required: true,
        description: 'Interleaved xyz coordinates in any ArrayLike<number>.'
      },
      {
        name: 'origin',
        type: 'readonly [number, number, number]',
        required: true,
        description: 'Shared [x, y, z] origin, subtracted in float64.'
      }
    ],
    outputs: [
      {
        name: 'local',
        type: 'Float32Array',
        description: 'Interleaved xyz positions relative to origin.'
      }
    ],
    example: `import {getPointCloudLocalOrigin, makePointCloudLocalPositions} from '@luma-contributors/analysis/pointcloud-analysis';

// absolute: Float64Array of interleaved projected x, y, z
const origin = getPointCloudLocalOrigin(absolute);
const local = makePointCloudLocalPositions(absolute, origin);
// upload local as float32x3; add origin back when reading results`,
    preview: {
      kind: 'point-cloud',
      seed: 9135,
      caption: 'A far-from-origin cloud recentered for float32.'
    },
    related: ['pointcloud-icp', 'pointcloud-change', 'pointcloud-neighborhoods'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'representation-descriptor',
    symbol: 'validateGPURepresentationDescriptor',
    kind: 'function',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Representation Layout Validation',
    summary:
      'Checks declared formats, strides, empty values and coordinate metadata at a converter boundary.',
    explanation:
      'Declare which bytes and coordinates a caller-owned representation uses. ' +
      'Supply graph views to check their formats, strides and row widths before running a converter.',
    interpretation: {
      summary:
        'A successful call certifies the metadata checks for that declaration and optional view map.',
      cautions: [{text: 'Check live values, completeness and compatibility in the converter.'}]
    },
    dataTypes: {input: [], output: []},
    useCases: ['transform'],
    domains: ['data-engineering', 'three-d'],
    params: [
      {name: 'id', type: 'string', required: true, description: 'Contributor ID used in errors.'},
      {
        name: 'descriptor',
        type: 'GPURepresentationDescriptor',
        required: true,
        description: 'Representation kind, coordinate frame, optional grid and fields.'
      },
      {
        name: 'views',
        type: "Readonly<Record<string, Pick<GraphDataView, 'format' | 'byteStride' | 'rowByteLength'>>>",
        description: 'Optional layout metadata from caller-owned graph views, keyed by field.'
      }
    ],
    moreRequired: ['descriptor.kind', 'descriptor.frame', 'descriptor.fields'],
    outputs: [
      {
        name: 'return',
        type: 'void',
        description: 'Returns on success and throws on invalid metadata.'
      }
    ],
    example: `import {validateGPURepresentationDescriptor} from '@luma-contributors/analysis/analysis-core';

validateGPURepresentationDescriptor('sample-centres', {
  kind: 'point-cloud',
  frame: {id: 'sample-scene', axes: ['x', 'y', 'z'], units: ['native', 'native', 'native']},
  fields: {
    positions: {format: 'float32x3', byteStride: 12, rowDomain: 'points', unit: 'native',
      empty: {kind: 'validity', field: 'validity', invalidValue: NaN}},
    validity: {format: 'uint32', byteStride: 4, rowDomain: 'points', unit: 'flag',
      empty: {kind: 'none'}}
  }
});`,
    preview: {
      kind: 'point-cloud',
      caption: 'Synthetic splat centres and GPU point slots after a layout check.'
    },
    related: ['splat-to-point-cloud', 'pointcloud-local-positions', 'representation-error'],
    reference: 'api/analysis-catalog',
    maturity: 'stable'
  },
  {
    id: 'lidar-noise',
    symbol: 'GPULidarNoiseModel',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'LiDAR Noise Model',
    summary: 'Simulates range jitter, dropout and multiple LiDAR returns from clean sub-ray hits.',
    explanation:
      'Use after a clean ray pass to model sensor response. The beam aperture selects sub-rays, and nearby clean hits form a return before seeded range error and dropout are applied. The scene shows a synthetic slatted screen in front of a wall.',
    dataTypes: {input: ['table'], output: ['point-cloud']},
    useCases: ['simulate'],
    domains: ['three-d'],
    params: [
      {
        name: 'pulseIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Stable unique ID per pulse for seeded draws.'
      },
      {
        name: 'directions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Nominal scene-frame direction per pulse.'
      },
      {
        name: 'ranges',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Clean sub-ray ranges in pulse-major order. NaN marks a miss.'
      },
      {
        name: 'sampleAttributes',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Incidence cosine, reflectance and off-axis angle per sub-ray.'
      },
      {
        name: 'subRayCount',
        type: 'number',
        required: true,
        description: 'Equally weighted sub-rays per pulse, from 1 through 32.'
      },
      {
        name: 'maximumReturns',
        type: 'number',
        required: true,
        description: 'Return cap per pulse, at most 8 and no more than subRayCount.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed seed, aperture, range error, dropout and scanner origin.'
      },
      {
        name: 'output',
        type: 'GPULidarNoiseModelOutput',
        required: true,
        description: 'Packed return views of equal capacity and separate status words.'
      }
    ],
    outputs: [
      {name: 'ids', type: "GraphDataView<'uint32'>", description: 'Pulse ID for each return.'},
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Scene positions on nominal pulse axes at the noisy ranges.'
      },
      {
        name: 'ranges',
        type: "GraphDataView<'float32'>",
        description: 'Noisy range per return in local units.'
      },
      {
        name: 'intensities',
        type: "GraphDataView<'float32'>",
        description: 'Relative received intensity per return at the clean ranges.'
      },
      {
        name: 'sourcePulseRows',
        type: "GraphDataView<'uint32'>",
        description: 'Zero-based source pulse row per return.'
      },
      {
        name: 'returnNumbers',
        type: "GraphDataView<'uint32'>",
        description: 'One-based return order per pulse, ranked by clean range.'
      },
      {
        name: 'status',
        type: 'GPULidarNoiseModelStatus',
        description: 'Live and required counts, overflow, completeness and approximation.'
      }
    ],
    example: `import {
  getGPULidarNoiseParameterValues,
  GPULidarNoiseModel
} from '@luma-contributors/analysis/pointcloud-analysis';

// calibration is a GPUParameterBuffer<'uint32'> with 11 words.
calibration.write(getGPULidarNoiseParameterValues({
  seed: 37, beamHalfAngleRadians: 0.002, rangeSigmaIntercept: 0.01
}));
// Input and output views are allocated on graph.
graph.add(new GPULidarNoiseModel({
  pulseIds, directions, ranges: cleanRanges, sampleAttributes,
  subRayCount: 9, maximumReturns: 2, parameters: calibration.importToGraph(graph),
  output: {ids, positions, ranges, intensities, sourcePulseRows, returnNumbers, status}
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9136,
      caption: 'Clean wall and slats in grey, noisy returns colored by echo number.'
    },
    related: ['splat-simulate-lidar', 'pointcloud-statistical-filter'],
    reference: 'api/pointcloud-analysis',
    maturity: 'experimental'
  },
  {
    id: 'datum-grid-transform',
    symbol: 'GPUDatumGridTransform',
    kind: 'class',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'Datum Grid Transform',
    summary:
      'Bilinear horizontal and vertical datum shifts, with optional velocity corrections and tile paging.',
    explanation:
      'The first grid covering a point wins. With a velocity plane, the correction evolves at a constant rate from its reference epoch. A missing first-priority tile marks the row for retry with a new working set.',
    dataTypes: {input: ['points'], output: ['points']},
    useCases: ['transform'],
    domains: ['cartography', 'three-d'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'float32x3: longitude, latitude (degrees), height.'
      },
      {
        name: 'samples',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'float32x3 shifts: longitude, latitude, height.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Zero marks nodata.'
      },
      {
        name: 'grids',
        type: 'readonly GPUDatumGrid[]',
        required: true,
        description: 'Ordered regular grids; the first covering grid wins.'
      },
      {
        name: 'operation',
        type: "'horizontal' | 'vertical' | 'combined'",
        required: true,
        description: "'horizontal', 'vertical' or 'combined'."
      },
      {name: 'direction', type: "'forward' | 'inverse'", description: "'forward' or 'inverse'."},
      {name: 'maximumIterations', type: 'number', description: 'Inverse iteration bound.'},
      {
        name: 'epochParameters',
        type: "GraphDataView<'float32'>",
        description: 'Two target-epoch words in decimal years, required with velocity grids.'
      }
    ],
    outputs: [
      {name: 'positions', type: "GraphDataView<'float32x3'>", description: 'Shifted positions.'},
      {
        name: 'positionsLow',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional residual words keeping sub-float32 detail.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Row status bits. Code 16 marks a missing first-priority tile.'
      }
    ],
    example: `import {GPUDatumGridTransform} from '@luma-contributors/analysis/geospatial-analysis';

// positions, samples, mask, shiftedPositions, statusWords: views on graph
graph.add(new GPUDatumGridTransform({
  positions, samples, mask,
  grids: [{width: 65, height: 31, sampleOffset: 0, origin: [-96, 35.5], spacing: [0.25, 0.25]}],
  operation: 'horizontal', direction: 'forward',
  output: {positions: shiftedPositions, status: statusWords}
}));`,
    preview: {
      kind: 'raster',
      seed: 9136,
      caption: 'Magnified NAD27–NAD83 shifts across the Midwest, colored by distance.'
    },
    related: ['local-frame-projection'],
    reference: 'api/geospatial',
    maturity: 'stable'
  },
  {
    id: 'point-buffer',
    symbol: 'GPUPointBuffer',
    kind: 'class',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'Point Buffer',
    summary:
      'Generates inscribed circle vertices around points, in geographic or planar coordinates.',
    explanation:
      'Draws radius circles around many points with a per-frame radius. Geographic offsets are degrees you add to float64 centers, so small radii keep precision.',
    dataTypes: {input: ['points'], output: ['polygons']},
    useCases: ['transform'],
    domains: ['cartography', 'urban'],
    params: [
      {
        name: 'points',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'float32x2 centers: degrees or planar units.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Radius from getGPUPointBufferParameterValues.'
      },
      {
        name: 'offsets',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'float32x2 ring vertex offsets, verticesPerRing per point.'
      },
      {
        name: 'verticesPerRing',
        type: 'number',
        required: true,
        description: 'Vertices per ring, at least 3.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        required: true,
        description: 'Native planar or great-circle metre context.'
      }
    ],
    outputs: [
      {
        name: 'offsets',
        type: "GraphDataView<'float32x2'>",
        description: 'Vertex offsets from each center.'
      }
    ],
    example: `import {GPUPointBuffer, getGPUPointBufferParameterValues} from '@luma-contributors/analysis/geospatial-analysis';

// points, parameters, offsets: views on graph
graph.add(new GPUPointBuffer({
  points, parameters, offsets,
  verticesPerRing: 32, spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
}));
// 250 m radius
const radiusValues = getGPUPointBufferParameterValues(250);`,
    preview: {kind: 'buffers', seed: 9137, caption: 'Circles of one radius around every point.'},
    related: ['buffer-selection', 'buffer-surface'],
    reference: 'api/geospatial',
    maturity: 'stable'
  },
  {
    id: 'computation-recorder',
    symbol: 'GPUComputationRecorder',
    kind: 'class',
    importPath: '@luma-contributors/analysis/computation-record',
    title: 'Computation Recorder',
    summary:
      'Records a command graph under construction, with scopes, nodes and sources, for a computation record.',
    explanation:
      'Captures what a graph does so it can be drawn and replayed on the lens pages. Wrap node creation in withSynchronousScope and describe the compiled graph afterwards.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'sourceText',
        type: 'boolean',
        description: 'Keep full source text on recorded sources.'
      }
    ],
    outputs: [
      {
        name: 'recorder',
        type: 'GPUComputationRecorder',
        description: 'Pass to describeGPUCommandGraph to get graph input.'
      }
    ],
    example: `import {GPUComputationRecorder, createGPUComputationRecord, describeGPUCommandGraph, getGPUComputationAdapter} from '@luma-contributors/analysis/computation-record';

const recorder = new GPUComputationRecorder({sourceText: true});
recorder.withSynchronousScope({namespace: 'solve', op: 'relax'}, () => {
  // add the real nodes here: recorder.addNode(graph, node)
});
const compiled = await graph.compileAsync();
const record = createGPUComputationRecord({
  id: 'relaxation', adapter: getGPUComputationAdapter(device, 'portable'),
  domains: ['gpu-core'], graphs: [describeGPUCommandGraph(compiled, {recorder})]
});`,
    preview: {
      kind: 'pipeline',
      seed: 9138,
      caption: 'Nodes of a command graph captured as they are added.'
    },
    related: ['computation-record', 'snapshot-tap', 'snapshot-arena'],
    reference: 'api/computation-record',
    maturity: 'stable'
  },
  {
    id: 'computation-record',
    symbol: 'createGPUComputationRecord',
    kind: 'function',
    importPath: '@luma-contributors/analysis/computation-record',
    title: 'Computation Record',
    summary:
      'Assembles a portable record of graphs, sources, formulas and decisions, deduplicating sources by id.',
    explanation:
      'Publishes a reproducible description of a run: which graphs ran on which adapter, with which data version and seed. Validate it with validateGPUComputationRecord before sharing.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering'],
    params: [
      {name: 'id', type: 'string', required: true, description: 'Record id.'},
      {
        name: 'adapter',
        type: 'GPUComputationAdapter',
        required: true,
        description: 'Adapter description from getGPUComputationAdapter.'
      },
      {
        name: 'domains',
        type: 'readonly string[]',
        required: true,
        description: 'Domains the computation belongs to.'
      },
      {
        name: 'graphs',
        type: 'readonly GPUComputationGraphInput[]',
        required: true,
        description: 'Graph descriptions from describeGPUCommandGraph.'
      },
      {
        name: 'parameters',
        type: 'GPUComputationAttributes',
        description: 'All per-frame scalar settings, included in deterministic run identity.'
      },
      {
        name: 'implementationRevision',
        type: 'string',
        default: "'analysis-2026-12-01-release-1'",
        description: 'Comparison revision; advance it after implementation correctness fixes.'
      },
      {
        name: 'executionId',
        type: 'string',
        default: 'fresh UUID',
        description: 'Unique execution identity; set explicitly for reproducible fixtures.'
      },
      {name: 'seed', type: 'string | number', description: 'Random seed of the run.'}
    ],
    outputs: [
      {name: 'schema, id', type: 'string', description: 'Schema identifier and record id.'},
      {
        name: 'runId',
        type: 'string',
        description: 'Comparison identity including parameters and implementation revision.'
      },
      {
        name: 'executionId',
        type: 'string',
        description: 'Execution identity; copy to every metrics/captures sidecar.'
      },
      {name: 'createdAt', type: 'string', description: 'ISO 8601 creation time.'},
      {
        name: 'adapter',
        type: 'GPUComputationAdapter',
        description: 'Adapter that ran the computation.'
      },
      {name: 'domains', type: 'readonly string[]', description: 'Domain packs of the record.'},
      {
        name: 'graphs',
        type: 'readonly GPUComputationGraph[]',
        description: 'Graph forms, intent to encoded.'
      },
      {
        name: 'axes, refs, decisions, choices, workflow',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {createGPUComputationRecord, describeGPUCommandGraph, getGPUComputationAdapter, validateGPUComputationRecord} from '@luma-contributors/analysis/computation-record';

const record = createGPUComputationRecord({
  id: 'relaxation',
  adapter: getGPUComputationAdapter(device, 'portable'),
  domains: ['gpu-core'],
  graphs: [describeGPUCommandGraph(compiled, {recorder})],
  datasetVersion: 'example-v1',
  seed: 42
});
const report = validateGPUComputationRecord(record);`,
    preview: {
      kind: 'pipeline',
      seed: 9139,
      caption: 'A graph, its adapter and its data version in one record.'
    },
    related: ['computation-recorder', 'computation-metrics', 'computation-captures'],
    reference: 'api/computation-record',
    maturity: 'stable'
  },
  {
    id: 'computation-metrics',
    symbol: 'createGPUComputationMetrics',
    kind: 'function',
    importPath: '@luma-contributors/analysis/computation-record',
    title: 'Computation Metrics',
    summary:
      'Builds per-node nanosecond timing relative to the earliest GPU begin, plus counters and series.',
    explanation:
      'Attaches GPU and CPU timings to a record so a lens page can animate the run. Timestamps disable pass coalescing, which the encoding flags record.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['measure'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'runId',
        type: 'string',
        required: true,
        description: 'Comparison id shared with the record.'
      },
      {
        name: 'executionId',
        type: 'string',
        description: 'Copy record.executionId; omit only for legacy /1 sidecars.'
      },
      {name: 'graph', type: 'string', required: true, description: 'Id of the timed graph.'},
      {
        name: 'timing',
        type: 'GPUComputationTimingInput',
        required: true,
        description: 'Per-node CPU encode and GPU begin and end times.'
      },
      {
        name: 'encoding',
        type: 'GPUComputationEncodingFlags',
        required: true,
        description: 'Flags: coalesced, timestamped, taps, lensTwin.'
      },
      {name: 'adapter', type: 'GPUComputationAdapter', description: 'Adapter description.'},
      {
        name: 'series',
        type: 'readonly GPUComputationSeries[]',
        description: 'Optional per-iteration series.'
      },
      {
        name: 'counters',
        type: 'Readonly<Record<string, Readonly<Record<string, number>>>>',
        description: 'Optional counters per node.'
      }
    ],
    outputs: [
      {name: 'schema', type: 'string', description: 'Schema identifier.'},
      {name: 'runId', type: 'string', description: 'Run the metrics measure.'},
      {name: 'executionId', type: 'string', description: 'Execution the metrics measure.'},
      {name: 'graph', type: 'string', description: 'Id of the measured graph.'},
      {name: 'timebase', type: '"ns" | "ms"', description: 'Unit of GPU begin and end times.'},
      {
        name: 'adapter',
        type: 'GPUComputationAdapter',
        description: 'Optional adapter description.'
      },
      {
        name: 'encoding',
        type: 'GPUComputationEncodingFlags',
        description: 'Observer effects in force.'
      },
      {
        name: 'nodes',
        type: 'Record<string, GPUComputationNodeMetrics>',
        description: 'Timings and counters keyed by node id.'
      }
    ],
    example: `import {createGPUComputationMetrics} from '@luma-contributors/analysis/computation-record';

const metrics = createGPUComputationMetrics({
  runId: record.runId,
  executionId: record.executionId,
  graph: 'compiled',
  encoding: {coalesced: false, timestamped: true, taps: 0, lensTwin: true},
  timing: {nodes: [{
    id: 'init', cpuEncodeTimeMilliseconds: 0.1,
    gpuBeginNanoseconds: 2000, gpuEndNanoseconds: 9000
  }]}
});`,
    preview: {
      kind: 'time-series',
      seed: 9140,
      caption: 'Node durations laid out along a GPU timeline.'
    },
    related: ['computation-record', 'computation-captures'],
    reference: 'api/computation-record',
    maturity: 'stable'
  },
  {
    id: 'computation-captures',
    symbol: 'createGPUComputationCaptures',
    kind: 'function',
    importPath: '@luma-contributors/analysis/computation-record',
    title: 'Computation Captures',
    summary:
      'Builds the captures sidecar of a record: snapshots, stamps and replays, with empty arrays filled in.',
    explanation:
      'Bundles readback frames with the comparison and execution ids. Validate both ids with validateGPUComputationSidecars to reject captures from an earlier execution.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'runId',
        type: 'string',
        required: true,
        description: 'Comparison id shared with the record.'
      },
      {
        name: 'executionId',
        type: 'string',
        description: 'Copy record.executionId; omit only for legacy /1 sidecars.'
      },
      {
        name: 'snapshots',
        type: 'readonly GPUComputationCapture[]',
        description: 'Captured resource frames.'
      },
      {
        name: 'stamps',
        type: 'readonly GPUComputationCapture[]',
        description: 'Captured timestamps.'
      },
      {
        name: 'replays',
        type: 'readonly GPUComputationCapture[]',
        description: 'Captured replay frames.'
      }
    ],
    outputs: [
      {name: 'schema', type: 'string', description: 'Schema identifier.'},
      {name: 'runId', type: 'string', description: 'Run the captures belong to.'},
      {name: 'executionId', type: 'string', description: 'Execution the captures belong to.'},
      {
        name: 'snapshots',
        type: 'readonly GPUComputationCapture[]',
        description: 'Resource copies at taps and steps.'
      },
      {
        name: 'stamps',
        type: 'readonly GPUComputationCapture[]',
        description: 'Per-datum stamps such as settle round.'
      },
      {
        name: 'replays',
        type: 'readonly GPUComputationCapture[]',
        description: 'GPU replays of folded state.'
      }
    ],
    example: `import {createGPUComputationCaptures, validateGPUComputationSidecars} from '@luma-contributors/analysis/computation-record';

// snapshots: captures read back from a GPUSnapshotArena
const captures = createGPUComputationCaptures({runId: record.runId, executionId: record.executionId, snapshots});
const report = validateGPUComputationSidecars(record, {captures});`,
    preview: {
      kind: 'pipeline',
      seed: 9141,
      caption: 'Snapshot frames attached to the run they came from.'
    },
    related: ['computation-record', 'snapshot-arena', 'snapshot-tap'],
    reference: 'api/computation-record',
    maturity: 'stable'
  },
  {
    id: 'snapshot-arena',
    symbol: 'GPUSnapshotArena',
    kind: 'class',
    importPath: '@luma-contributors/analysis/computation-record',
    title: 'Snapshot Arena',
    summary: 'A bounded readback buffer that collects snapshot frames and maps once.',
    explanation:
      'Observes intermediate state of a graph without stalling it per frame. Slots name what is copied; capacity bounds how many frames fit before one mapped read.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering'],
    params: [
      {name: 'id', type: 'string', description: 'Arena id.'},
      {
        name: 'slots',
        type: 'readonly GPUSnapshotSlot[]',
        required: true,
        description: 'Named slots: name, byteLength and elementType.'
      },
      {name: 'capacity', type: 'number', required: true, description: 'Maximum number of frames.'},
      {name: 'maximumByteLength', type: 'number', description: 'Optional cap on the buffer size.'}
    ],
    outputs: [
      {name: 'frames', type: 'GPUSnapshotFrame[]', description: 'Frames read back after the run.'}
    ],
    example: `import {GPUSnapshotArena, GPUSnapshotTap} from '@luma-contributors/analysis/computation-record';

const arena = new GPUSnapshotArena(device, {
  id: 'residual',
  slots: [{name: 'residual', byteLength: 4096, elementType: 'f32'}],
  capacity: 8
});
graph.add(new GPUSnapshotTap({
  id: 'tap-residual', arena, views: {residual: residualView}, afterNode: 'relax'
}));`,
    preview: {
      kind: 'pipeline',
      seed: 9142,
      caption: 'Frames collected in one buffer along a graph.'
    },
    related: ['snapshot-tap', 'computation-captures'],
    reference: 'api/computation-record',
    maturity: 'stable'
  },
  {
    id: 'snapshot-tap',
    symbol: 'GPUSnapshotTap',
    kind: 'class',
    importPath: '@luma-contributors/analysis/computation-record',
    title: 'Snapshot Tap',
    summary:
      'A copy node that snapshots views of a graph into an arena at a chosen point in the sequence.',
    explanation:
      'Watches a value evolve across iterations, such as a residual. Place it after a node, give it views, and each encoding adds one frame to the arena.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'id',
        type: 'string',
        required: true,
        description: 'Node id; also the default frame label.'
      },
      {
        name: 'arena',
        type: 'GPUSnapshotArena',
        required: true,
        description: 'Arena receiving one frame per encoding.'
      },
      {
        name: 'views',
        type: 'Readonly<Record<string, GraphDataView | GraphBufferHandle>>',
        required: true,
        description:
          'Views/buffers keyed by arena slots; slots in range and offsets 4-byte aligned.'
      },
      {name: 'afterNode', type: 'string', description: 'Node the observation follows.'},
      {name: 'label', type: 'string', description: 'Frame description.'},
      {
        name: 'iteration',
        type: 'number',
        default: 'frame index',
        description: 'Frame iteration coordinate.'
      },
      {
        name: 'recorder',
        type: 'GPUComputationRecorder',
        description: 'Records the tap in a computation record.'
      }
    ],
    outputs: [
      {
        name: 'frame',
        type: 'GPUSnapshotFrame',
        description: 'One frame per encoding, in the arena.'
      }
    ],
    example: `import {GPUSnapshotArena, GPUSnapshotTap} from '@luma-contributors/analysis/computation-record';

// arena: GPUSnapshotArena; residualView: view on graph
graph.add(new GPUSnapshotTap({
  id: 'tap-residual',
  arena,
  views: {residual: residualView},
  afterNode: 'relax',
  label: 'residual after relax',
  recorder
}));`,
    preview: {
      kind: 'pipeline',
      seed: 9143,
      caption: 'A tap copying a view between two graph nodes.'
    },
    related: ['snapshot-arena', 'computation-recorder', 'computation-captures'],
    reference: 'api/computation-record',
    maturity: 'stable'
  },
  {
    id: 'gpu-crossfilter-mask',
    symbol: 'GPUCrossfilterMaskBackend',
    kind: 'class',
    importPath: '@luma-contributors/lenses/computation-views',
    title: 'GPU crossfilter mask',
    summary: 'Resolve linked range selections into a GPU-resident mask.',
    explanation:
      'Combine range or all-row clauses for a linked view, with optional directed transfers into the destination key space. Ranges use packed scalar columns and explicit key lists produce an unknown result. Consume the caller-owned mask in queue order without a readback.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['relate'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'keySpaces',
        type: 'Readonly<Record<KeySpaceId, number>>',
        required: true,
        description: 'Fixed row counts for the bound key spaces.'
      },
      {
        name: 'views',
        type: 'readonly GPUSelectionViewBinding[]',
        required: true,
        description: 'Dedicated graphs, scalar clauses, transfers and persistent outputs.'
      }
    ],
    outputs: [
      {
        name: 'mask',
        type: "Extract<GPUSelectionMaskResolutionResult, {status: 'ok'}>['mask']",
        description: 'On success, mask.buffer contains one flag per destination key.'
      },
      {
        name: 'status',
        type: "'ok' | 'empty' | 'unknown'",
        description: 'Whether the request resolved, had no applicable clauses or could not run.'
      }
    ],
    example: `import {
  GPUCrossfilterMaskBackend, LadderCoordinator
} from '@luma-contributors/lenses/computation-views';

// graph is a dedicated WebGPU graph; values and output are imported packed views.
const maskBackend = new GPUCrossfilterMaskBackend({
  keySpaces: {rows: output.length},
  views: [{
    selectionId: 'filter', viewId: 'plot', keySpace: 'rows', graph, output,
    clauses: [{source: 'brush', keySpace: 'rows', field: 'value', input: values}]
  }]
});
const coordinator = new LadderCoordinator({maskBackend});
coordinator.registerKeySpace('rows', output.length);
coordinator.addClause('filter', {
  source: 'brush', keySpace: 'rows', label: 'Value brush',
  predicate: {kind: 'range', field: 'value', range: [10, 25]}
});
const result = coordinator.resolveMask('filter', 'rows', {
  viewId: 'plot', keyCount: output.length
});
if (result.status === 'ok') drawMask(result.mask.buffer);`,
    preview: {
      kind: 'points',
      seed: 9161,
      caption: 'Bright points meet both range clauses in the GPU selection.'
    },
    related: ['transfer-mask', 'key-join'],
    reference: 'api/computation-views',
    maturity: 'experimental'
  },
  {
    id: 'transfer-mask',
    symbol: 'GPUTransferMask',
    kind: 'class',
    importPath: '@luma-contributors/analysis/computation-record',
    title: 'Transfer Mask',
    summary: 'Clears and scatters a selection mask across a GPU-resident index or CSR relation.',
    explanation:
      'Carries a selection from one table to another, such as picked tracts to their parcels. Mode any marks reached targets; count tallies selected incoming entries.',
    dataTypes: {input: ['table', 'spatial-weights'], output: ['table']},
    useCases: ['relate'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'id',
        type: 'string',
        required: true,
        description: 'Prefix for the clear and scatter node ids.'
      },
      {
        name: 'source',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'uint32 flags over the source key space.'
      },
      {
        name: 'relation',
        type: 'GPUTransferMaskRelation',
        required: true,
        description: "Index {layout: 'index', targets} or CSR {layout: 'csr', offsets, neighbors}."
      },
      {
        name: 'target',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'uint32 output over the target key space; cleared first.'
      },
      {
        name: 'mode',
        type: "'any' | 'count'",
        description: "'any' writes one; 'count' counts incoming selected entries."
      },
      {
        name: 'recorder',
        type: 'GPUComputationRecorder',
        description: 'Annotates the nodes for a computation record.'
      }
    ],
    outputs: [
      {
        name: 'target',
        type: "GraphDataView<'uint32'>",
        description: 'Selection flags or counts per target key.'
      }
    ],
    example: `import {GPUTransferMask} from '@luma-contributors/analysis/computation-record';

// parcelFlags, tractsOfParcel, tractFlags: uint32 views on graph
graph.add(new GPUTransferMask({
  id: 'carry-selection',
  source: parcelFlags,
  relation: {layout: 'index', targets: tractsOfParcel},
  target: tractFlags,
  mode: 'any'
}));`,
    preview: {
      kind: 'pipeline',
      seed: 9144,
      caption: 'A selection carried across a relation to another table.'
    },
    related: ['key-join', 'snapshot-tap'],
    reference: 'api/computation-record',
    maturity: 'stable'
  }
];
