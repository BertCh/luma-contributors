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
    id: 'area-adjusted-accuracy',
    symbol: 'GPUAreaAdjustedAccuracy',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Stratified Area-Adjusted Accuracy',
    summary:
      'Estimates class areas and overall accuracy with uncertainty from stratified confusion counts.',
    explanation:
      'Use independent simple random samples of equal-area units within strata and negligible sampling fractions, with 1–64 strata, 1–64 classes and up to 2²⁴ unweighted observations per stratum. Float32 estimates use compensated area sums and unclipped normal-approximation 95% intervals, with positive areas in [2⁻¹⁶, 2⁶⁴]. An unusable stratum or zero total area withholds the estimates, and a positive-area singleton withholds uncertainty.',
    interpretation: {
      summary:
        'Each confusion cell estimates a share of total area. Reference rows sum to class proportions and the diagonal sums to overall accuracy.',
      cautions: [
        {text: 'Clustered and unequal-probability samples require a different variance estimator.'},
        {
          text: 'At the shape caps, scratch is about 1.02 MiB and a dispatch uses at most seven storage bindings.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['remote-sensing', 'spatial-statistics'],
    params: [
      {
        name: 'strata',
        type: 'readonly GPUAreaAdjustedAccuracyStratum[]',
        required: true,
        description:
          'Packed unweighted confusion matrix and optional agreement evidence per stratum.'
      },
      {
        name: 'mappedAreas',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'External area per stratum in one unit. Zero area requires an empty stratum.'
      },
      {
        name: 'output',
        type: 'GPUAreaAdjustedAccuracyOutput',
        required: true,
        description: 'Caller-owned exact-length estimate, validity and status views.'
      }
    ],
    outputs: [
      {
        name: 'areaProportions',
        type: "GraphDataView<'float32'>",
        description: 'Joint area proportions with reference rows and mapped columns.'
      },
      {
        name: 'classProportions',
        type: "GraphDataView<'float32x4'>",
        description: 'Per reference class: proportion, standard error and lower and upper bounds.'
      },
      {
        name: 'classAreas',
        type: "GraphDataView<'float32x4'>",
        description:
          'Per reference class: area, standard error and bounds in the supplied area unit.'
      },
      {
        name: 'overallAccuracy',
        type: "GraphDataView<'float32x4'>",
        description: 'Area share with matching labels, standard error and confidence bounds.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One word with separate flags for point estimates and uncertainty.'
      },
      {
        name: 'status',
        type: 'GPUAreaAdjustedAccuracyStatus',
        description: 'Completeness, unusable stratum count, source loss and interval availability.'
      }
    ],
    example: `import {GPUAreaAdjustedAccuracy} from '@luma-contributors/analysis/dataframe-analysis';

// firstCounts, secondCounts: packed 2 × 2 unweighted confusion count views
// mappedAreas: float32 view of the two areas in a common unit
// output: caller-owned estimate, validity and status views
graph.add(new GPUAreaAdjustedAccuracy({
  strata: [
    {classOrder: [17, 4], confusionMatrix: firstCounts},
    {classOrder: [17, 4], confusionMatrix: secondCounts}
  ],
  mappedAreas,
  output
}));`,
    preview: {
      kind: 'classification',
      seed: 9137,
      caption: 'Weighted cells and class area intervals from two synthetic survey strata.'
    },
    related: ['bivariate-classification', 'ensemble-reliability'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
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
    id: 'column-correlation',
    symbol: 'GPUColumnCorrelation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Column Correlation',
    summary: 'Computes Pearson correlations and valid observation counts for each pair of columns.',
    explanation:
      'Each pair uses its own common finite, unmasked rows, so the matrix can be indefinite. A constant column on that support or fewer than two common rows yields NaN. Subnormal normalized values and scatter terms can flush to zero.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['data-engineering', 'spatial-statistics'],
    params: [
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed row-major values for 0–1,048,576 rows, within device binding limits.'
      },
      {
        name: 'columnCount',
        type: 'number',
        required: true,
        description: 'Number of columns, from 1 to 16.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional mask in the same layout as values. Zero excludes the cell.'
      }
    ],
    outputs: [
      {
        name: 'correlation',
        type: "GraphDataView<'float32'>",
        description: 'Square row-major Pearson matrix. Undefined entries are NaN.'
      },
      {
        name: 'pairCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Exact count of common valid rows for each pair, including undefined entries.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for each defined coefficient, zero otherwise.'
      }
    ],
    example: `import {GPUColumnCorrelation} from '@luma-contributors/analysis/dataframe-analysis';

// values and mask hold four cells per row; each output view holds 16 entries.
graph.add(new GPUColumnCorrelation({
  values, columnCount: 4, mask,
  output: {correlation, pairCounts, validity}
}));`,
    preview: {
      kind: 'raster',
      seed: 9122,
      caption: 'Synthetic column pairs with different valid rows and one constant column.'
    },
    related: ['column-pca', 'column-profile'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'column-pca',
    symbol: 'GPUColumnPCA',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Column Principal Components',
    summary: 'Fits covariance PCA on complete rows and returns scores aligned to the input table.',
    explanation:
      'A row participates when all its cells are finite and unmasked. Covariance and selected eigenvalues must fit float32, and centering uses fixed-point totals. Check fit completeness before using scores because extreme variance ratios can leave a finite iterate uncertified.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['data-engineering', 'spatial-statistics'],
    params: [
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed row-major values for 0–1,048,576 rows, within device binding limits.'
      },
      {
        name: 'columnCount',
        type: 'number',
        required: true,
        description: 'Number of columns, from 1 to 16.'
      },
      {
        name: 'componentCount',
        type: 'number',
        required: true,
        description: 'Number of leading components, from 1 to columnCount.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional cell mask. A zero in any column excludes the row.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '24',
        description: 'Maximum number of cyclic Jacobi sweeps, from 0 to 32.'
      }
    ],
    outputs: [
      {
        name: 'covariance',
        type: "GraphDataView<'float32'>",
        description: 'Symmetric row-major complete-case sample covariance.'
      },
      {
        name: 'mean',
        type: "GraphDataView<'float32'>",
        description: 'Mean for each column over the complete rows.'
      },
      {
        name: 'eigenvalues / explainedVarianceRatio',
        type: "GraphDataView<'float32'>",
        description:
          'Leading variances and their fractions of the total. Ratios are zero if constant.'
      },
      {
        name: 'loadings',
        type: "GraphDataView<'float32'>",
        description: 'Unit eigenvectors in component-major order.'
      },
      {
        name: 'scores',
        type: "GraphDataView<'float32' | 'float32x2' | 'float32x3' | 'float32x4'>",
        description: 'Row-aligned projections. Excluded rows carry NaN scores.'
      },
      {
        name: 'validity / sourceRows',
        type: "GraphDataView<'uint32'>",
        description: 'A usable-row flag and a zero-based source index for every row.'
      },
      {
        name: 'validCount',
        type: "GraphDataView<'uint32'>",
        description: 'One word counting the rows complete across all input columns.'
      },
      {
        name: 'status',
        type: 'GPUColumnPCAStatus',
        description: 'Scalar fit validity, certificate, convergence, sweep count and limit flag.'
      }
    ],
    example: `import {GPUColumnPCA} from '@luma-contributors/analysis/dataframe-analysis';

// values: four float32 cells per row. scores: a float32x2 view with one slot per row.
// The remaining names are caller-owned fit, row and scalar status destinations.
graph.add(new GPUColumnPCA({
  values, columnCount: 4, componentCount: 2, mask,
  output: {
    covariance, mean, eigenvalues, loadings, explainedVarianceRatio,
    scores, validity, sourceRows, validCount, status
  }
}));`,
    preview: {
      kind: 'raster',
      seed: 9123,
      caption: 'Component scores by source row. Blank slots mark excluded observations.'
    },
    related: ['column-correlation', 'composite-score', 'k-means-clustering'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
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
    id: 'minimum-count-suppression',
    symbol: 'GPUMinimumCountSuppression',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Minimum-count suppression',
    summary: 'Publishes grouped values that meet a minimum distinct-person count.',
    explanation:
      'Gate a resident flow or cell aggregate before release or before drawing dots. Repeated contributions from one person count once per group, and a count equal to the threshold passes. The output carries separate states for absent, invalid, suppressed and published values.',
    interpretation: {
      summary:
        'Read validity alongside the released value. A published zero remains valid, and the other three states carry zero payloads.',
      cautions: [
        {
          text: 'Align group rows to the current source table and match its contribution eligibility.'
        },
        {
          text: 'At most 16,777,216 contribution rows and 16,777,216 group rows. Each packed view and transient must fit the device storage binding limit. The largest shaders use eight storage bindings.'
        },
        {
          text: 'The unsigned threshold can range from 1 to 4,294,967,295. A zero threshold or malformed included contribution invalidates all present rows.'
        },
        {
          text: 'Only exact retained rows may publish after final truncation with the opt-in policy. Whole-table completeness remains clear, and pair, candidate or sum loss still invalidates the present rows.'
        },
        {
          text: 'This rule covers primary suppression. Noise, sensitivity bounds, complementary suppression and formal privacy accounting remain open.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'values',
        type: "GraphDataView<'float32' | 'uint32' | 'uint32x2'>",
        required: true,
        description: 'Packed aggregate value per group, including any compact tail.'
      },
      {
        name: 'groupRows',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Current zero-based group row per contribution.'
      },
      {
        name: 'personIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Stable person ID per contribution. The word 0xffffffff is reserved.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Nonzero includes the contribution. Match source eligibility.'
      },
      {
        name: 'aggregateValidity',
        type: "GraphDataView<'uint32'>",
        description: 'Per-group validity. Zero marks an invalid aggregate.'
      },
      {
        name: 'sourceStatus',
        type: 'GPUMinimumCountSuppressionSourceStatus',
        description: 'Compact live count and completeness or loss evidence from the producer.'
      },
      {
        name: 'sourceOverflowPolicy',
        type: "'withhold' | 'retain-exact-rows'",
        default: 'withhold',
        description: 'Can retain exact rows after final truncation with the required loss evidence.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One mutable word packed by getGPUMinimumCountSuppressionParameters.'
      }
    ],
    outputs: [
      {
        name: 'values',
        type: "GraphDataView<'float32' | 'uint32' | 'uint32x2'>",
        description: 'Same format and group order as the input. Withheld rows receive zero.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for each published value, including a genuine zero.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Per group. 0 absent, 1 invalid, 2 suppressed, 3 published.'
      },
      {
        name: 'status',
        type: "GPUMinimumCountSuppressionOutput['status']",
        description: 'Scalar complete, invalidCount and optional source overflow.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUMinimumCountSuppression} from '@luma-contributors/analysis/dataframe-analysis';

// Group rows, person IDs and eligibility align with values for this submission.
const threshold = new GPUParameterBuffer(device, {
  id: 'publication-threshold', format: 'uint32', length: 1
});
const publication = new GPUMinimumCountSuppression({
  values, groupRows, personIds, mask, aggregateValidity, geometryMask, sourceStatus,
  parameters: threshold.importToGraph(graph), output
});
graph.add(publication);
const submit = publication.createRecordedSubmission(graph.compile(), threshold);
const record = submit({
  minimumPersonCount: 3,
  encodeOptions: {parameters: undefined},
  record: {id: 'public-table', domains: ['dataframe-analysis']}
});`,
    preview: {
      kind: 'classification',
      seed: 9129,
      caption: 'Synthetic groups show their publication states and released values.'
    },
    related: ['group-statistics', 'flow-aggregation', 'dot-density'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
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
    id: 'classification-agreement',
    symbol: 'GPUClassificationAgreement',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Classification Agreement',
    summary: 'Compares shared class labels and reports a confusion matrix and agreement scores.',
    explanation:
      'Pair label columns by row or compare packed, co-registered label bands with identity calibration. Up to 64 classes and 16,777,216 pairs fit subject to device limits. Positive sample weights span [2⁻³², 2³²], with float32 sums and scores and explicit validity for zero denominators.',
    dataTypes: {input: ['table', 'raster', 'terrain'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      {
        name: 'classOrder',
        type: 'readonly number[]',
        required: true,
        description: 'One to 64 unique integer labels, in output order.'
      },
      {
        name: 'columns',
        type: "GPUClassificationAgreementProps['columns']",
        description: 'Paired packed label columns with optional masks. Choose this or rasterPair.'
      },
      {
        name: 'rasterPair',
        type: "GPUClassificationAgreementProps['rasterPair']",
        description: 'Two packed label bands on a shared grid. Choose this or columns.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional shared row filter. Nonzero rows are eligible.'
      },
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Positive weights in [2⁻³², 2³²]. Zero excludes a pair. Omit for unit mass.'
      }
    ],
    outputs: [
      {
        name: 'confusionMatrix',
        type: "GraphDataView<'float32'>",
        description: 'Reference rows by prediction columns, both in classOrder.'
      },
      {
        name: 'support',
        type: "GraphDataView<'float32'>",
        description: 'Reference weight summed per class.'
      },
      {
        name: 'precision, recall, f1, intersectionOverUnion',
        type: "GraphDataView<'float32'>",
        description: 'One value per class in each view. Zero when undefined.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'Per-class bit flags marking which scores have valid denominators.'
      },
      {
        name: 'overallAccuracy, kappa',
        type: "GraphDataView<'float32'>",
        description: 'One scalar per view. Kappa is zero when undefined.'
      },
      {
        name: 'status',
        type: 'GPUClassificationAgreementStatus',
        description: 'Accepted and invalid row counts, completeness and global score code.'
      }
    ],
    example: `import {GPUClassificationAgreement} from '@luma-contributors/analysis/dataframe-analysis';

// Labels, weights and the caller-owned output use packed views on graph.
graph.add(new GPUClassificationAgreement({
  classOrder: [17, 4, 92],
  columns: {
    referenceLabels: {values: referenceLabels},
    predictedLabels: {values: predictedLabels}
  },
  weights,
  output
}));`,
    preview: {
      kind: 'raster',
      seed: 9174,
      caption: 'Synthetic pairs. Rows are reference classes and columns are predictions.'
    },
    related: ['region-partition-evaluation', 'raster-embedding-few-shot-classifier'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'forest-training',
    symbol: 'GPUForestTraining',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Histogram Forest Training',
    summary:
      'Fits a bagged classification forest on fixed feature bins and writes a resident inference model.',
    explanation:
      'Train with supplied bootstrap rows or seed words, using exact Gini split search and learned missing directions. The limits are 1,048,576 rows, 32 features, 32 bins plus missing, 32 classes, 64 trees, 2,048 draws per tree and depth 8. The dense frontier is limited to 4,194,304 uint32 words and device storage limits also apply.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'classify'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'featureBins',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Feature-major bin IDs. Codes at or above binCount are missing.'
      },
      {
        name: 'binEdges',
        type: "GraphDataView<'float32'>",
        description: 'Optional lower-inclusive boundaries per feature for inference on raw values.'
      },
      {
        name: 'labels',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One zero-based class index per training row.'
      },
      {
        name: 'bootstrapRows',
        type: "GraphDataView<'uint32'>",
        description: 'Tree-major row draws. Repeated draws count. Supply these or seed words.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        description: 'Two Philox key words for seeded draws. Omit with explicit bootstrap rows.'
      },
      {
        name: 'rowCount',
        type: 'number',
        required: true,
        description: 'Training rows, from 1 to 1,048,576.'
      },
      {
        name: 'featureCount',
        type: 'number',
        required: true,
        description: 'Binned input features, from 1 to 32.'
      },
      {
        name: 'maximumDepth',
        type: 'number',
        required: true,
        description: 'Maximum split depth, from 0 to 8.'
      }
    ],
    moreRequired: ['binCount', 'outputCount', 'treeCount', 'bootstrapRowCount'],
    outputs: [
      {
        name: 'nodes',
        type: "GraphDataView<'uint32'>",
        description: 'Six inference words per reserved heap slot.'
      },
      {
        name: 'trees',
        type: "GraphDataView<'uint32'>",
        description: 'Four words per tree. A rejected draw empties its tree range.'
      },
      {
        name: 'leafValues',
        type: "GraphDataView<'float32'>",
        description: 'Class probabilities in node-major order.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Inference multiplier and base scores, one plus the class count.'
      },
      {
        name: 'status',
        type: 'GPUForestTrainingOutput status',
        description: 'One uint32 per field, complete and invalidCount.'
      }
    ],
    example: `import {GPUForestInference, GPUForestTraining} from '@luma-contributors/analysis/dataframe-analysis';

// All views belong to graph. Allocate 120 node slots, eight tree records,
// 240 leaf values, three inference parameters and one word per status field.
const modelViews = {nodes, trees, leafValues, parameters: inferenceParameters};
const trainer = new GPUForestTraining({
  rowCount: 512, featureCount: 4, binCount: 16, outputCount: 2,
  treeCount: 8, maximumDepth: 3, bootstrapRowCount: 512,
  featureBins, labels, bootstrapRows,
  output: {...modelViews, status: {complete, invalidCount}}
});
graph.add(trainer);
graph.add(new GPUForestInference({
  ...modelViews, model: trainer.model, rowCount: queryRowCount,
  featureLayout: 'feature-major', features: queryBins,
  output: {predictions, validity}
}));`,
    preview: {
      kind: 'classification',
      seed: 9129,
      caption: 'Synthetic training labels on the left, forest predictions on the right.'
    },
    related: ['permutation-importance', 'group-statistics'],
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
    summary:
      'Finds the latest eligible right timestamp at or before each left timestamp on the GPU.',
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
    id: 'embedding-mixture',
    symbol: 'GPUEmbeddingMixture',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Diagonal Gaussian Mixture',
    summary:
      'Fits a diagonal Gaussian mixture to embedding rows and reports labels and component probabilities.',
    explanation:
      'Start from caller-supplied component weights, means and variances. Each usable embedding gets a label and posterior probabilities, and the fitted model is available for reuse.',
    interpretation: {
      summary:
        'Inspect how strongly each embedding belongs to the fitted components and whether the fit converged within its update budget.',
      cautions: [
        {text: 'The fit is local to one supplied diagonal model and uses float32 arithmetic.'},
        {text: 'At most 65,536 rows, 128 dimensions, 16 components and 64 updates are allowed.'},
        {text: 'Rows × dimensions × components must stay within 16,777,216 terms per sweep.'},
        {
          text: 'The longest declaration has 648 command nodes. Views and scratch must fit device limits.'
        },
        {
          text: 'Initial means and usable values have magnitude at most 2^30. Initial weights are zero or in [2^-120, 1], with at least one positive weight.'
        },
        {
          text: 'Regularization ranges from 2^-32 to 2^60 in squared feature units. Zero tolerance disables early stopping.'
        },
        {
          text: 'Valid budget exits can be unconverged. Components at or below 2^-24 effective mass retain their mean and variance and receive zero weight on update.'
        },
        {text: 'Masked and invalid rows have a missing label and all-zero responsibilities.'},
        {text: 'In extreme tails, distinct scores within float32 spacing can be unresolved.'}
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['find-patterns', 'model'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      {
        name: 'rowCount',
        type: 'number',
        required: true,
        description: 'Source rows, from 1 to 65,536.'
      },
      {
        name: 'dimensions',
        type: 'number',
        required: true,
        description: 'Embedding width, from 1 to 128.'
      },
      {
        name: 'componentCount',
        type: 'number',
        required: true,
        description: 'Components, from 1 to 16.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '16',
        description: 'EM updates, from 0 to 64. Zero evaluates only the supplied model.'
      },
      {
        name: 'vectors',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed row-major values, each with magnitude at most 2^30.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'One word per row. Zero skips the row before numeric validation.'
      },
      {
        name: 'initialVariance',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Component-major diagonal variances in [2^-32, 2^63].'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Two runtime values, regularization and mean log-likelihood tolerance.'
      }
    ],
    moreRequired: ['initialWeights', 'initialMeans', 'output'],
    outputs: [
      {
        name: 'labels',
        type: "GraphDataView<'uint32'>",
        description: 'Best component per row, or 0xffffffff when missing.'
      },
      {
        name: 'responsibilities',
        type: "GraphDataView<'float32'>",
        description: 'Posterior probabilities, indexed by row then component.'
      },
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Fitted weights in supplied component order.'
      },
      {
        name: 'means',
        type: "GraphDataView<'float32'>",
        description: 'Fitted means, indexed by component then dimension.'
      },
      {
        name: 'variance',
        type: "GraphDataView<'float32'>",
        description: 'Fitted diagonal variances, in the same layout as means.'
      },
      {
        name: 'logLikelihood',
        type: "GraphDataView<'float32'>",
        description: 'Total natural log likelihood over usable rows.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One word for a usable model.'
      },
      {
        name: 'status',
        type: 'GPUEmbeddingMixtureStatus',
        description: 'Scalar invalid rows, empty components and stopping diagnostics.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUEmbeddingMixture, getGPUEmbeddingMixtureParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

// Prepare two-dimensional vectors and two initial components as packed views.
// Allocate separate output views, including one-word validity and five status fields.
const settings = new GPUParameterBuffer(device, {
  id: 'mixture-settings', format: 'float32', length: 2,
  values: getGPUEmbeddingMixtureParameterValues({regularization: 0.125, tolerance: 1e-4})
});
graph.add(new GPUEmbeddingMixture({
  rowCount: vectors.length / 2, dimensions: 2, componentCount: 2, maximumIterations: 3,
  vectors, mask, initialWeights, initialMeans, initialVariance,
  parameters: settings.importToGraph(graph), output
}));`,
    preview: {
      kind: 'point-clusters',
      seed: 8313,
      caption: 'Color shows the probability of component 1 for each synthetic embedding.'
    },
    related: ['raster-embedding-kmeans', 'raster-embedding-covariance'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'partition-windows',
    symbol: 'GPUPartitionWindows',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Ordered Partition Windows',
    summary:
      'Adds rank, lag, lead and inclusive running totals to unsorted rows in their original order.',
    explanation:
      'Use a packed table of up to 1,048,576 rows with float32 observations and float32 or signed Int64 times. Totals use an inclusive ROWS frame with up to 20 merge passes and two 44-byte-per-row prefix buffers. Each dispatch uses at most eight storage bindings, subject to device limits.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize', 'relate'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'partitionIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Partition ID per row. The 0xffffffff sentinel forms the null partition.'
      },
      {
        name: 'timestamps',
        type: "GraphDataView<'float32' | 'uint32x2'>",
        required: true,
        description: 'Relative ticks or signed Int64 words, low word first. Nulls sort last.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One observation per original row. Nonfinite values become null.'
      },
      {
        name: 'timestampValidity',
        type: "GraphDataView<'uint32'>",
        description: 'Zero marks a null time. Null times within a partition share a rank.'
      },
      {
        name: 'observationValidity',
        type: "GraphDataView<'uint32'>",
        description: 'Zero marks a null observation and preserves its offset position.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        default: '[1, 1]',
        description: 'Two words for lagOffset and leadOffset. Zero selects the current row.'
      },
      {
        name: 'temporalContext',
        type: 'GPUTemporalContext',
        description: 'Time-axis metadata compatible with the timestamp encoding.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'rank',
        type: "GraphDataView<'uint32'>",
        description: 'One-based timestamp rank with gaps within each partition.'
      },
      {
        name: 'lag',
        type: "GraphDataView<'float32'>",
        description: 'Earlier observation. Ties follow original row order. NaN for nulls.'
      },
      {
        name: 'lead',
        type: "GraphDataView<'float32'>",
        description: 'Later observation. Ties follow original row order. NaN for nulls.'
      },
      {
        name: 'sum',
        type: "GraphDataView<'float32'>",
        description: 'Exact prefix rounded once. NaN for all-null prefixes, infinity on overflow.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32x3'>",
        description: 'One for a finite result and zero otherwise, in lag, lead, sum order.'
      },
      {
        name: 'status.count',
        type: "GraphDataView<'uint32'>",
        description: 'One word containing the number of original rows, including nulls.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUPartitionWindows, getGPUPartitionWindowParameterValues} from '@luma-contributors/analysis/dataframe-analysis';

const offsets = new GPUParameterBuffer(device, {id: 'window-offsets', format: 'uint32', length: 2});
graph.add(new GPUPartitionWindows({
  partitionIds, timestamps, values,
  parameters: offsets.importToGraph(graph),
  output: {rank, lag, lead, sum, validity, status: {count}}
}));
offsets.write(getGPUPartitionWindowParameterValues(1, 2));`,
    preview: {
      kind: 'time-series',
      seed: 9113,
      caption: 'Synthetic rows in input order. Muted bars show inputs. Dots show lag and lead.'
    },
    related: ['as-of-join', 'streaming-window', 'time-window-filter'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'interval-overlap',
    symbol: 'GPUIntervalOverlapJoin',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Exact-Time Interval Overlap Join',
    summary:
      'Pairs overlapping half-open signed Int64 intervals from two unsorted tables on the GPU.',
    explanation:
      'Use two endpoints per row in a shared time unit and epoch. Each side can hold up to 16,777,215 rows, with up to 1,073,741,823 pair slots subject to device buffer and binding limits. Short outputs retain a deterministic prefix and requiredCount saturates at 0xffffffff.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['relate'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'leftStarts',
        type: "GraphDataView<'uint32x2'>",
        required: true,
        description: 'Inclusive left starts as signed Int64 words, low word first.'
      },
      {
        name: 'leftEnds',
        type: "GraphDataView<'uint32x2'>",
        required: true,
        description: 'Exclusive left ends in the same layout and row order as leftStarts.'
      },
      {
        name: 'rightStarts',
        type: "GraphDataView<'uint32x2'>",
        required: true,
        description: 'Inclusive right starts with the same encoding, unit and epoch.'
      },
      {
        name: 'rightEnds',
        type: "GraphDataView<'uint32x2'>",
        required: true,
        description: 'Exclusive right ends in the same layout and row order as rightStarts.'
      },
      {
        name: 'leftMask',
        type: "GraphDataView<'uint32'>",
        description: 'Zero excludes a left row, including a row with a missing endpoint.'
      },
      {
        name: 'rightMask',
        type: "GraphDataView<'uint32'>",
        description: 'Zero excludes a right row, including a row with a missing endpoint.'
      },
      {
        name: 'leftSourceIds',
        type: "GraphDataView<'uint32'>",
        description: 'Opaque left identities. Supply with output.leftIds.'
      },
      {
        name: 'rightSourceIds',
        type: "GraphDataView<'uint32'>",
        description: 'Opaque right identities. Supply with output.rightIds.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'leftRows',
        type: "GraphDataView<'uint32'>",
        description: 'Original left row per pair, valid below status.count.'
      },
      {
        name: 'rightRows',
        type: "GraphDataView<'uint32'>",
        description: 'Original right row per pair, with capacity matching leftRows.'
      },
      {
        name: 'leftIds',
        type: "GraphDataView<'uint32'>",
        description: 'Optional left source identity per pair.'
      },
      {
        name: 'rightIds',
        type: "GraphDataView<'uint32'>",
        description: 'Optional right source identity per pair.'
      },
      {
        name: 'status.count',
        type: "GraphDataView<'uint32'>",
        description: 'Number of pairs written. Capacity zero still counts eligible pairs.'
      },
      {
        name: 'status.requiredCount',
        type: "GraphDataView<'uint32'>",
        description: 'Eligible pair count before truncation, capped at 0xffffffff.'
      },
      {
        name: 'status.overflow, status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'Flags for insufficient capacity and full output, respectively.'
      },
      {
        name: 'status.maskedCount, status.emptyCount, status.invalidCount',
        type: "GraphDataView<'uint32'>",
        description: 'Counts of masked, zero-length and reversed rows across both tables.'
      }
    ],
    example: `import {GPUIntervalOverlapJoin} from '@luma-contributors/analysis/dataframe-analysis';

// Endpoints are uint32x2 views. Masks skip rows with missing endpoints.
// Pair views share a capacity, and each status view is one uint32 row.
graph.add(new GPUIntervalOverlapJoin({
  leftStarts, leftEnds, rightStarts, rightEnds, leftMask, rightMask,
  output: {
    leftRows, rightRows,
    status: {count, requiredCount, overflow, complete, maskedCount, emptyCount, invalidCount}
  }
}));`,
    preview: {
      kind: 'time-series',
      seed: 9112,
      caption: 'Links pair upper and lower intervals at the midpoint of their shared ticks.'
    },
    related: ['as-of-join', 'key-join', 'time-window-filter'],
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
    id: 'station-stack',
    symbol: 'addStationStackRecipe',
    kind: 'recipe',
    importPath: '@luma-contributors/analysis/raster-analysis',
    title: 'Station time-series stack',
    summary: 'Bins exact-time station readings and optionally rolls and projects the dense result.',
    explanation:
      'Caller-assigned ordinals set station order and fixed periods are half-open. Empty bins stay missing, and trailing windows require every period. All views are single bindings, with 12 scratch bytes per bin for the mean or separate 8-byte-per-row and 8-byte-per-bin bindings plus an occupancy scan for endpoints.',
    interpretation: {
      summary:
        'Each station-period slot has a value, validity flag and accepted observation count.',
      cautions: [
        {text: 'Duplicate means quantize by bin magnitude and count.'},
        {
          text: 'Rolling uses a signed 96-bit sum and rounds the retained mean once. Above a nonzero exponent span of 63, each sample can round by up to half the accumulator unit.'
        },
        {text: 'Co-bound output ranges must meet device alignment and storage access rules.'}
      ]
    },
    dataTypes: {input: ['time-series', 'table'], output: ['time-series', 'table']},
    useCases: ['transform', 'summarize'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'stationIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One zero-based station ordinal per observation.'
      },
      {
        name: 'stationCount',
        type: 'number',
        required: true,
        description: 'Declared stations, at least one, including stations with no readings.'
      },
      {
        name: 'timestamps',
        type: "GraphDataView<'uint32x2'>",
        required: true,
        description: 'Signed Int64 Unix-epoch ticks, low word then high word.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One reading per row. Selected nonfinite readings are rejected.'
      },
      {
        name: 'periodAxis',
        type: 'GPUPeriodIndexFixedPeriods',
        required: true,
        description: 'Fixed half-open periods with exact positive width below 2^63 ticks.'
      },
      {
        name: 'duplicateObservations',
        type: "'mean' | 'first' | 'last'",
        default: "'mean'",
        description: 'Per-bin fixed-point mean, or exact-time endpoint with lowest-row ties.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Nonzero selects a row. Masked rows contribute zero to invalidCount.'
      },
      {
        name: 'rollingMean',
        type: 'GPUStationStackRollingMean',
        description: 'Full windows of 1–128 periods, with at most 256 periods on the axis.'
      }
    ],
    moreRequired: ['temporalContext', 'output'],
    outputs: [
      {
        name: 'contributors',
        type: "GPUStationStackResult['contributors']",
        description: 'Contributors added to the graph in declaration order.'
      },
      {
        name: 'outputs',
        type: "GPUStationStackResult['outputs']",
        description:
          'Dense values, validity and counts, source slots, and optional rolling results.'
      },
      {
        name: 'intermediates',
        type: "GPUStationStackResult['intermediates']",
        description: 'Graph-owned period index per source row.'
      },
      {
        name: 'status',
        type: "GPUStationStackResult['status']",
        description: 'Row-mapper invalid count for rejected selected observations.'
      }
    ],
    example: `import {addStationStackRecipe} from '@luma-contributors/analysis/raster-analysis';

// Views are allocated on graph for two stations and 24 periods.
const stack = addStationStackRecipe(graph, {
  stationIds, timestamps, values, stationCount: 2,
  temporalContext: {
    encoding: 'int64-words', unit: 'second', epoch: 'unix', axis: {kind: 'irregular'}
  },
  periodAxis: {kind: 'fixed', origin: 0n, width: 3600n, count: 24},
  output: {values: denseValues, validity, validCount, rowSlots, status: {invalidCount}},
  rollingMean: {
    windowLength: 3, values: rollingValues,
    rows: {values: rowMeans, validity: rowMeanValidity}
  }
});`,
    preview: {
      kind: 'time-series',
      caption: 'Binned synthetic readings above, trailing means below.'
    },
    related: ['period-index', 'value-cube', 'rolling-mean', 'station-stack-to-rows'],
    reference: 'api/gpu-raster/raster-time-series',
    maturity: 'experimental'
  },
  {
    id: 'station-stack-lag-difference',
    symbol: 'GPUStationStackLagDifference',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Station lag and difference',
    summary: 'Finds each station’s earlier value and subtracts it from the current value.',
    explanation:
      'Lag counts periods, including gaps, within each station. Packed views fit single bindings. A lag equal to the period count is all missing, and a missing or overflowing difference has validity zero even when the lag is usable.',
    dataTypes: {input: ['time-series', 'table'], output: ['time-series', 'table']},
    useCases: ['detect-change', 'transform'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'stationCount',
        type: 'number',
        required: true,
        description: 'Number of contiguous station series, at least one.'
      },
      {
        name: 'periodCount',
        type: 'number',
        required: true,
        description: 'Periods per station, at least one.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed station-major values, stationCount × periodCount rows.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One lag word in periods. Use the packer for the range [1, periodCount].'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional packed dense mask aligned with values.'
      }
    ],
    outputs: [
      {
        name: 'lag',
        type: "GraphDataView<'float32'>",
        description: 'Earlier value within the station, or NaN.'
      },
      {
        name: 'difference',
        type: "GraphDataView<'float32'>",
        description: 'Current minus lag, or NaN for missing inputs or float32 overflow.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One flag per difference. The lag can be usable on its own.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUStationStackLagDifference, getGPUStationStackLagParameterValues,
  GPU_STATION_STACK_LAG_PARAMETER_LENGTH
} from '@luma-contributors/analysis/dataframe-analysis';

const parameters = new GPUParameterBuffer(device, {
  id: 'station-lag', format: 'uint32', length: GPU_STATION_STACK_LAG_PARAMETER_LENGTH
});
// Allocate dense views for stationCount * periodCount on graph.
graph.add(new GPUStationStackLagDifference({
  stationCount, periodCount, values, mask,
  parameters: parameters.importToGraph(graph),
  output: {lag, difference, validity}
}));
parameters.write(getGPUStationStackLagParameterValues(2, periodCount));`,
    preview: {kind: 'time-series', caption: 'Period differences in the lower panel.'},
    related: ['station-stack', 'station-stack-to-rows', 'rolling-mean'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
  },
  {
    id: 'station-stack-to-rows',
    symbol: 'GPUStationStackToRows',
    kind: 'class',
    importPath: '@luma-contributors/analysis/dataframe-analysis',
    title: 'Station stack to source rows',
    summary: 'Projects one dense station-stack result back to the original observation order.',
    explanation:
      'Use the source-row slot map from the station stack. Duplicates read the same result, and masked, nonfinite or out-of-range results produce NaN and validity zero. All views use single packed bindings.',
    dataTypes: {input: ['time-series', 'table'], output: ['table']},
    useCases: ['transform'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One packed dense result aligned with the station periods.'
      },
      {
        name: 'rowSlots',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One dense slot index per original row, with 0xffffffff for excluded rows.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional dense validity mask. Zero excludes the slot.'
      }
    ],
    outputs: [
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        description: 'One projected value per original row.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One validity flag per original row.'
      }
    ],
    example: `import {GPUStationStackToRows} from '@luma-contributors/analysis/dataframe-analysis';

// rowSlots comes from stack.outputs. Allocate rowValues and rowValidity per source row.
graph.add(new GPUStationStackToRows({
  values: denseResult, mask: denseValidity, rowSlots,
  output: {values: rowValues, validity: rowValidity}
}));`,
    preview: {
      kind: 'time-series',
      caption: 'A strip of results in the original observation order.'
    },
    related: ['station-stack', 'station-stack-lag-difference'],
    reference: 'api/gpu-dataframe-analysis',
    maturity: 'experimental'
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
    id: 'pointcloud-plane-segmentation',
    symbol: 'GPUPointCloudPlaneSegmentation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Plane Segmentation',
    summary:
      'Finds one supported plane in packed XYZ with seeded sampling, distance scoring and optional normal agreement.',
    explanation:
      'Extract candidates for a roof, facade or ground plane from a local Cartesian cloud. The highest-support sampled triangle supplies the plane, with residual sum of squares and proposal order breaking ties. Use the named GPUPointCloudPlaneSegmentationOperation form to wire graph values by name.',
    interpretation: {
      summary:
        'Read validity before using the plane. The count gives the live prefix of ascending source rows. The full support is available even at zero output capacity.',
      cautions: [
        {
          text: 'One infinite plane, with up to 131,072 input rows and output slots, and 1–256 proposals (128 by default). The largest shape tests 33,554,432 proposal-row pairs, with score and membership bindings up to 4 MiB each. Device binding limits apply.'
        },
        {
          text: 'A finite proposal batch can miss a stronger plane. Float32 decisions can vary near cutoffs and near ties. Evaluate residuals relative to the sampled anchor and use a cutoff on the scale of those residuals.'
        },
        {
          text: 'Use one linear unit on all XYZ axes. Rows with nonfinite positions or coordinate magnitude above 2^120 are excluded. Supplied normals require finite components and maximum magnitude in [2^-60, 2^120]. Nonzero normalStatus words exclude rows.'
        },
        {
          text: 'The zero-degree angle checks exact proportionality of the triangle area direction and the row normal. Proposals with edge scale below 2^-60 or doubled area at most 10^-6 times the squared edge scale are degenerate.'
        },
        {
          text: 'Outcome code 0 marks a valid plane, 1 marks degeneracy, 2 marks insufficient support and 3 marks invalid runtime parameters. The proposal-budget flags are independent.'
        }
      ]
    },
    dataTypes: {input: ['point-cloud'], output: ['table']},
    useCases: ['classify', 'measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed local Cartesian XYZ in source order.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'One word per source row. Zero excludes the row.'
      },
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        description: 'Source-aligned normals. Agreement ignores magnitude and orientation.'
      },
      {
        name: 'normalStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Optional row status from GPUPointCloudFeatures. Requires normals.'
      },
      {
        name: 'distanceThreshold',
        type: 'number',
        default: '0.1',
        description: 'Inclusive orthogonal distance cutoff in XYZ units, from 2^-60 to 2^24.'
      },
      {
        name: 'maximumNormalAngleDegrees',
        type: 'number',
        default: '30',
        description: 'Inclusive unoriented cutoff from 0 to 90 degrees. Requires normals when set.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '128',
        description: 'Fixed proposal budget from 1 to 256.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        description: 'Three packed uint32 words override the literal seed and cutoffs.'
      }
    ],
    outputs: [
      {
        name: 'sourceRows',
        type: "GraphDataView<'uint32'>",
        description: 'Ascending input row indices, up to the caller’s capacity.'
      },
      {
        name: 'coefficients',
        type: "GraphDataView<'float32x4'>",
        description: 'Unit normal and offset in one row, or NaNs when invalid.'
      },
      {
        name: 'anchor',
        type: "GraphDataView<'float32x3'>",
        description: 'Sampled XYZ for reproducing orthogonal residuals.'
      },
      {
        name: 'rootMeanSquareError',
        type: "GraphDataView<'float32'>",
        description: 'Anchored RMS residual over full support, or NaN when invalid.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable plane, even when source rows overflow.'
      },
      {
        name: 'status',
        type: 'GPUPointCloudPlaneSegmentationStatus',
        description: 'Written count, full support, overflow, proposal budget and outcome code.'
      }
    ],
    example: `import {GPUPointCloudPlaneSegmentation} from '@luma-contributors/analysis/pointcloud-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// positions is a packed float32x3 view of local XYZ.
const word = (name: string) => createTransientView(graph, name, 'uint32', 1);
graph.add(new GPUPointCloudPlaneSegmentation({
  positions,
  output: {
    sourceRows: createTransientView(graph, 'inlier-rows', 'uint32', positions.length),
    coefficients: createTransientView(graph, 'plane-coefficients', 'float32x4', 1),
    anchor: createTransientView(graph, 'plane-anchor', 'float32x3', 1),
    rootMeanSquareError: createTransientView(graph, 'plane-rms', 'float32', 1),
    validity: word('validity'),
    status: {
      count: word('count'), requiredCount: word('required-count'), overflow: word('overflow'),
      iterationCount: word('iteration-count'),
      converged: word('converged'),
      iterationLimitReached: word('iteration-limit-reached'),
      approximation: word('approximation'),
      code: word('code')
    }
  }
}));`,
    preview: {
      kind: 'point-cloud',
      caption: 'Highlighted inliers in a synthetic roof, wall and outlier cloud.'
    },
    related: ['pointcloud-features', 'pointcloud-neighborhoods', 'pointcloud-normal-orientation'],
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
    id: 'las-point-cloud',
    symbol: 'LASPointCloud',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'LAS Point Cloud Views',
    summary: 'Packs decoded LAS points and dimensions into local point-cloud storage views.',
    explanation:
      'Prepare one Cartesian LAS batch with common linear XYZ units and finite local float32 positions. Decode Arrow with fp64 or supply an already packed compatible mesh. Each column needs its own caller-owned view, and source rows are limited to 4,294,967,294.',
    dataTypes: {input: ['point-cloud', 'table'], output: ['point-cloud', 'table']},
    useCases: ['transform'],
    domains: ['three-d', 'data-engineering'],
    params: [
      {
        name: 'data',
        type: "Extract<LASPointCloudSource, {data: object}>['data']",
        description: 'Arrow POSITION is raw Int32 or scaled Float64, with optional LAS dimensions.'
      },
      {
        name: 'loaderData',
        type: "LASPointCloudSource['loaderData']",
        description: 'Raw XYZ need positive scales and finite offsets. CRS metadata is checked.'
      }
    ],
    outputs: [
      {
        name: 'frame',
        type: 'LASPointCloudFrame',
        description: 'Binary64 XYZ origin, spatial context and units.'
      },
      {
        name: 'data',
        type: 'LASPointCloudData',
        description: 'Packed local XYZ, source rows and available dimensions.'
      },
      {
        name: 'gpsTimeEncoding',
        type: "LASPointCloud['gpsTimeEncoding']",
        description: 'Header encoding for GPS time stored as low and high uint32 words.'
      }
    ],
    example: `import {LASColumnLoader} from '@loaders.gl/pointclouds/las/bundled';
import {LASPointCloud} from '@luma-contributors/analysis/pointcloud-analysis';

const source = LASColumnLoader.parseSync(bytes, {
  las: {shape: 'arrow', fp64: true, columns: ['classification']}
});
const cloud = new LASPointCloud(source, {
  spatialContext: {coordinateSpace: 'planar', metric: 'native',
    units: 'meters', axisMetersPerUnit: [1, 1, 1]}
});
// Supply distinct packed STORAGE | COPY_DST views with cloud.pointCount rows.
const views = cloud.addToGraph(graph, {positions, sourceRows, classifications});`,
    preview: {
      kind: 'terrain',
      caption: 'Synthetic LAS returns feed a local GPU terrain and surface grid.'
    },
    related: ['pointcloud-surfaces', 'pointcloud-features'],
    reference: 'api/pointcloud-analysis',
    maturity: 'partial'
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
      'Sorts classified returns by cell and reduces ground minima and surface maxima in parallel. Uses a local float32 grid with rounded or exact binning, bounded to 16,777,216 cells per axis and 4,294,967,294 total, subject to device limits. Canopy overflow writes zero and sets coverage mask 4.',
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
      {
        name: 'coverage',
        type: "GraphDataView<'uint32'>",
        description: 'Masks 1 (any finite return), 2 (ground), and 4 (canopy overflow).'
      }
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
    related: [
      'pointcloud-surfaces-operation',
      'pointcloud-height',
      'pointcloud-ground',
      'pointcloud-smrf'
    ],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-surfaces-operation',
    symbol: 'GPUPointCloudSurfaces',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Surfaces in a Graph',
    summary:
      'Connect classified point columns to named terrain, surface, canopy and coverage rasters.',
    explanation:
      'The graph form reduces equally long packed position and classification columns to per-cell extrema in local float32 coordinates. The grid is limited to 16,777,216 cells per axis and 4,294,967,294 total, subject to device limits. Named validity requires a fixed grid, and canopy overflow writes zero with coverage mask 4.',
    dataTypes: {input: ['point-cloud'], output: ['terrain', 'raster']},
    useCases: ['transform', 'measure'],
    domains: ['three-d', 'remote-sensing', 'hydrology'],
    params: [
      {
        name: 'positions',
        type: 'string',
        required: true,
        description: 'Graph value with one packed float32x3 row per point.'
      },
      {
        name: 'classifications',
        type: 'string',
        required: true,
        description: 'Graph value with one packed uint32 class per point.'
      },
      {
        name: 'grid',
        type: 'PointCloudRasterGrid',
        required: true,
        description: 'Local XY grid. Rows default south, with rounded or exact membership.'
      },
      {
        name: 'groundClass',
        type: 'number',
        default: '2',
        description: 'Class used for terrain when the parameters port is absent.'
      },
      {
        name: 'parameters',
        type: 'string',
        description: 'Named one-row uint32 vector for the ground class.'
      },
      {
        name: 'gridParameters',
        type: 'string',
        description: 'Four float32 rows for origin and cell size. Invalid geometry clears outputs.'
      },
      {
        name: 'output',
        type: "PointCloudSurfacesOperationProps['output']",
        required: true,
        description: 'Graph value names for the rasters and optional fixed-grid validity.'
      }
    ],
    outputs: [
      {name: 'terrain', type: "GPUVector<'float32'>", description: 'Ground minimum per cell.'},
      {
        name: 'surface',
        type: "GPUVector<'float32'>",
        description: 'Maximum finite elevation per cell.'
      },
      {
        name: 'canopy',
        type: "GPUVector<'float32'>",
        description: 'Surface minus terrain where valid.'
      },
      {
        name: 'coverage',
        type: "GPUVector<'uint32'>",
        description: 'Masks 1 (any finite return), 2 (ground), and 4 (canopy overflow).'
      }
    ],
    example: `import {GPUPointCloudSurfacesOperation} from '@luma-contributors/analysis/pointcloud-analysis';

// graph is a GPUGraph with inputs cloudXYZ and cloudClasses.
graph.add(new GPUPointCloudSurfacesOperation({
  positions: 'cloudXYZ',
  classifications: 'cloudClasses',
  grid: {origin: [10, -2], cellSize: 2, width: 3, height: 2},
  output: {terrain: 'terrain', surface: 'surface', canopy: 'canopy', coverage: 'coverage'}
}));`,
    preview: {
      kind: 'terrain',
      seed: 9129,
      caption: 'Canopy from classified returns. Probe a cell for its coverage.'
    },
    related: ['pointcloud-surfaces', 'pointcloud-height', 'pointcloud-ground'],
    reference: 'api/pointcloud-analysis',
    maturity: 'stable'
  },
  {
    id: 'pointcloud-tree-crowns',
    symbol: 'addPointCloudTreeCrownsRecipe',
    kind: 'recipe',
    importPath: '@luma-contributors/analysis/gpu-terrain',
    title: 'Individual Tree Crowns',
    summary: 'Finds treetops and assigns crown labels to raster cells and original lidar returns.',
    explanation:
      'Use classified local metre returns to build a canopy above cell-local ground. A four-connected FIFO watershed grows crowns from local summits on the smoothed canopy.',
    interpretation: {
      summary:
        'Labels identify the summit cell and stay stable if the compact tree table is truncated. The table reports summit locations, cell and return counts, and the maximum raw canopy height.',
      cautions: [
        {
          text: 'The FIFO reference route admits up to 16,384 square cells and uses device-limited packed point bindings within a 128 MiB position envelope.'
        },
        {
          text: 'Cell sizes range from 2⁻⁶⁰ through 2⁵⁴ metres. The maximum summit radius is 1–64 pixels, and the FIFO pop budget is 1 through the cell count.'
        },
        {
          text: 'A flat top can contain several local seeds. FIFO can fill a seeded component to its eligible boundary. lidR Dalponte growth also applies seed and region height tests.'
        },
        {
          text: 'A spent FIFO budget leaves marker-only labels. Inspect the completeness, radius-clamp and table-overflow words.'
        }
      ]
    },
    dataTypes: {input: ['point-cloud', 'table'], output: ['raster', 'terrain', 'table']},
    useCases: ['transform', 'measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed local planar XYZ in metres.'
      },
      {
        name: 'classifications',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One classification per original return.'
      },
      {
        name: 'groundClass',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One live ground class code for surface and point labeling.'
      },
      {
        name: 'grid',
        type: 'PointCloudRasterGrid',
        required: true,
        description: 'Fixed square metre cells and point-cloud row direction.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed minimumHeight, radius and minimumDrop in metres.'
      },
      {
        name: 'maximumRadiusPixels',
        type: 'number',
        default: '16',
        description: 'Summit radius ceiling in pixels, from 1 to 64.'
      },
      {
        name: 'maximumSteps',
        type: 'number',
        default: 'Grid cell count',
        description: 'Maximum FIFO pops, from 1 through the grid cell count.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudTreeCrownsOutput',
        required: true,
        description: 'Caller-owned raster, source-order point and compact tree destinations.'
      }
    ],
    outputs: [
      {
        name: 'outputs',
        type: 'GPUPointCloudTreeCrownsOutput',
        description: 'Crown and point labels, compact trees and qualification words.'
      },
      {
        name: 'intermediates',
        type: 'GPUPointCloudTreeCrownsRecipeResult["intermediates"]',
        description: 'Raster grid, raw and smoothed canopy, validity and summit markers.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'Status stages for canopy admission, summits, watershed and tree table.'
      },
      {
        name: 'contributors',
        type: 'GPUPointCloudTreeCrownsRecipeResult["contributors"]',
        description: 'Recipe contributors in declaration order.'
      },
      {
        name: 'estimatedCommandNodeCount',
        type: 'number',
        description: 'Upper bound on the number of graph command nodes.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  addPointCloudTreeCrownsRecipe, getGPUPointCloudTreeCrownsParameterValues,
  type GPUPointCloudTreeCrownsRecipeProps
} from '@luma-contributors/analysis/gpu-terrain';

function addCrowns(graph: GPUCommandGraph, inputs: Omit<GPUPointCloudTreeCrownsRecipeProps, 'parameters'>) {
  const values = getGPUPointCloudTreeCrownsParameterValues({minimumHeight: 2, radius: 1.25});
  const parameters = new GPUParameterBuffer(graph.device, {
    id: 'tree-crown-settings', format: 'float32', length: values.length, values
  });
  const result = addPointCloudTreeCrownsRecipe(graph, {
    ...inputs, parameters: parameters.importToGraph(graph, 'tree-crown-settings')
  });
  return {result, parameters};
}`,
    preview: {
      kind: 'raster',
      caption: 'Probe crown labels and return counts in a synthetic plot.'
    },
    related: ['pointcloud-surfaces', 'terrain-summits', 'watershed-segmentation'],
    reference: 'api/gpu-terrain/terrain-processing',
    maturity: 'experimental'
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
    id: 'pointcloud-plot-metrics',
    symbol: 'GPUPointCloudPlotMetrics',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Plot and Cell Metrics',
    summary:
      'Summarizes height percentiles, canopy cover, density and LAS return ratios by plot or cell.',
    explanation:
      'Supply cell bin rows or an overlap-preserving polygon membership matrix and explicit areas. Cover counts heights strictly above a threshold, and percentiles use type-7 interpolation. Return ratios divide by all admitted points, including points with unknown return numbers.',
    interpretation: {
      summary:
        'Read the dense rows in raster storage order or polygon feature order. Inspect completeness before using the metrics.',
      cautions: [
        {
          text: 'Up to 4,194,304 source or membership rows, counting the entire point × polygon matrix. Up to 1,048,576 groups and 1–32 probabilities. Cell affine and device binding limits apply.'
        },
        {
          text: 'Density above 2^127 and a nonzero subnormal percentile weight between distinct heights yield NaN. Empty groups have validity zero and NaN cover, percentiles and ratios.'
        },
        {
          text: 'Only LAS return numbers 1–15 have numerators. An absent return column yields NaN ratios.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'membership',
        type: 'GPUPointCloudPlotMembership',
        required: true,
        description: 'Cell bin rows or the join’s dense point-major polygon membership matrix.'
      },
      {
        name: 'elevations',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Source elevations in the same units and datum as the height threshold.'
      },
      {
        name: 'sourceRows',
        type: "GraphDataView<'uint32'>",
        description: 'Maps membership point rows to elevations, masks and return numbers.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'A zero source-aligned word excludes that point from every metric.'
      },
      {
        name: 'returnNumber',
        type: "GraphDataView<'uint32'>",
        description: 'Source-aligned LAS return numbers. Ordinals 1–15 add to a numerator.'
      },
      {
        name: 'areas',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Explicit area per group. Invalid areas yield NaN density.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed heightThreshold followed by 1–32 percentileProbabilities.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudPlotMetricsOutput',
        required: true,
        description: 'Caller-owned dense group destinations and one completeness word.'
      }
    ],
    outputs: [
      {
        name: 'pointCount',
        type: "GraphDataView<'uint32'>",
        description: 'Admitted point count per group.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'Zero for an empty group and one otherwise.'
      },
      {
        name: 'canopyCover',
        type: "GraphDataView<'float32'>",
        description: 'Fraction of admitted heights strictly above the threshold.'
      },
      {
        name: 'pointDensity',
        type: "GraphDataView<'float32'>",
        description: 'Admitted points per supplied area, up to 2^127.'
      },
      {
        name: 'heightPercentile',
        type: "GraphDataView<'float32'>",
        description: 'Group-major type-7 height quantiles in requested probability order.'
      },
      {
        name: 'returnRatio',
        type: "GraphDataView<'float32'>",
        description: 'Group-major fractions, one for each LAS return ordinal from 1 to 15.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'One when reduction and supplied upstream status indicate completeness.'
      }
    ],
    example: `import {GPUPointCloudPlotMetrics} from '@luma-contributors/analysis/pointcloud-analysis';

// cellRows and binComplete are resident outputs of the bin-mode rasterizer.
// parameters contains [heightThreshold, ...percentileProbabilities].
graph.add(new GPUPointCloudPlotMetrics({
  membership: {kind: 'cells', grid, cellRows, status: {complete: binComplete}},
  elevations,
  returnNumber,
  areas,
  parameters,
  output: {pointCount, validity, canopyCover, pointDensity, heightPercentile,
    returnRatio, status: {complete}}
}));`,
    preview: {
      kind: 'raster',
      seed: 3421,
      caption: 'Synthetic returns. Canopy cover on the left and height percentile on the right.'
    },
    related: ['pointcloud-rasterize', 'point-in-polygon-join'],
    reference: 'api/pointcloud-analysis',
    maturity: 'experimental'
  },
  {
    id: 'pointcloud-section',
    symbol: 'GPUPointCloudSection',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Point Cloud Section',
    summary:
      'Extracts point elevations, chainage and signed offsets inside a slab along a polyline.',
    explanation:
      'Use a local planar alignment to sample an elevation profile with inclusive round caps and earliest-segment ties. Supports up to 1,048,576 input points and output rows, 2–4096 vertices and 1–8,388,608 candidates, subject to device limits. XY must lie within ±2^40, half-width in [0, 2^62], and each nonzero leg needs a component step of at least 2^-63.',
    dataTypes: {input: ['point-cloud', 'lines', 'table'], output: ['table']},
    useCases: ['relate', 'measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed local XYZ rows. Nonfinite rows are excluded.'
      },
      {
        name: 'alignment',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Ordered XY vertices of one finite polyline, including repeated vertices.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Nonzero rows participate in the section.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Replayable [halfWidth] in native XY units.'
      },
      {
        name: 'candidateCapacity',
        type: 'number',
        required: true,
        description: 'Maximum number of point–segment bounding-box candidates.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudSectionOutput',
        required: true,
        description: 'Disjoint equal-capacity columns and six disjoint status words.'
      }
    ],
    outputs: [
      {
        name: 'ids',
        type: "GraphDataView<'uint32'>",
        description: 'Source rows in ascending order through status.count.'
      },
      {
        name: 'chainage',
        type: "GraphDataView<'float32'>",
        description: 'Distance along the polyline from its first vertex.'
      },
      {
        name: 'signedOffsets',
        type: "GraphDataView<'float32'>",
        description: 'Distance to the clamped foot, positive on the left and zero if collinear.'
      },
      {
        name: 'elevations',
        type: "GraphDataView<'float32'>",
        description: 'Source Z in its original units and datum.'
      },
      {
        name: 'status.count',
        type: "GraphDataView<'uint32'>",
        description: 'Size of the live compact prefix.'
      },
      {
        name: 'status.requiredCount',
        type: "GraphDataView<'uint32'>",
        description: 'Rows found before truncation, a lower bound after candidate loss.'
      },
      {
        name: 'status.overflow / status.candidateOverflow',
        type: "GraphDataView<'uint32'>",
        description: 'Output and candidate loss flags. Candidate loss can yield second-best feet.'
      },
      {
        name: 'validity / status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'Usable alignment and width, and a usable frame with no loss, respectively.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUPointCloudSectionParameterValues,
  GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH,
  GPUPointCloudSection
} from '@luma-contributors/analysis/gpu-spatial-analysis';

// positions, alignment and the output views belong to graph.
const settings = new GPUParameterBuffer(device, {
  id: 'section-settings',
  format: 'float32',
  length: GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH,
  values: getGPUPointCloudSectionParameterValues({halfWidth: 1})
});
graph.add(new GPUPointCloudSection({
  positions,
  alignment,
  parameters: settings.importToGraph(graph),
  candidateCapacity: 16384,
  output: {ids, chainage, signedOffsets, elevations, validity, status}
}));`,
    preview: {
      kind: 'points',
      seed: 9147,
      caption: 'A bent slab selects synthetic points for an elevation profile.'
    },
    related: ['linear-referencing', 'splat-elevation-profile', 'pointcloud-rasterize'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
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
    summary:
      'Classifies point-cloud ground returns and reports convergence or sweep budget exhaustion.',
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
    id: 'pointcloud-rule-classification',
    symbol: 'GPUPointCloudRuleClassification',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Building and Vegetation Rules',
    summary:
      'Assigns ground, building, vegetation and unknown labels from supplied lidar evidence.',
    explanation:
      'Uses source-aligned ground, planarity, height and return number with one compact plane result. Building wins when both rules match. Rows with missing required evidence are withheld, and usable unmatched rows remain unknown.',
    interpretation: {
      summary:
        'Adjust planarity thresholds to see which generated roof and canopy returns change classes.',
      cautions: [
        {text: 'The rules use one supplied plane, which can miss other roof faces.'},
        {
          text: 'A clipped plane can leave building membership unresolved. An uncertified cloth withholds both ground and non-ground labels.'
        },
        {
          text: 'Limits are 16,777,216 point rows and 131,072 compact plane slots before device limits. Seven threshold words must encode zero or normal float32 values.'
        },
        {
          text: 'The agreement recipe groups reference LAS vegetation classes 3–5 in a separate view. Threshold calibration across landscapes remains open.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['classify'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'returnNumber',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One LAS return number per source row. Non-ground values are 1–15.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional source-aligned selection. Zero excludes the return.'
      },
      {
        name: 'features',
        type: "GPUPointCloudRuleClassificationProps['features']",
        required: true,
        description: 'Packed shape and status views. Planarity is the middle shape component.'
      },
      {
        name: 'height',
        type: "GPUPointCloudRuleClassificationProps['height']",
        required: true,
        description: 'Source-aligned height above ground and its status.'
      },
      {
        name: 'ground',
        type: 'GPUPointCloudRuleClassificationGround',
        required: true,
        description: 'Ground or SMRF mask and status, or cloth mask, validity and certificate.'
      },
      {
        name: 'plane',
        type: 'GPUPointCloudRuleClassificationPlane',
        required: true,
        description: 'Ordered live source-row prefix, validity and plane search diagnostics.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Seven live thresholds for planarity, height, return number and plane support.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudRuleClassificationOutput',
        required: true,
        description: 'Caller-owned prediction, validity and scalar status views.'
      }
    ],
    outputs: [
      {
        name: 'classifications',
        type: "GraphDataView<'uint32'>",
        description: 'Unknown 1, ground 2, vegetation 5, building 6 or missing 0xffffffff.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable label, including unknown. Zero for a withheld label.'
      },
      {
        name: 'status',
        type: 'GPUPointCloudRuleClassificationStatus',
        description: 'Three words for completeness, invalid rows and incomplete input evidence.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUPointCloudRuleClassificationParameterValues, GPUPointCloudRuleClassification,
  GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/pointcloud-analysis';

const parameters = new GPUParameterBuffer(device, {
  id: 'rules', format: 'float32', length: GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH,
  values: getGPUPointCloudRuleClassificationParameterValues({
    minimumBuildingPlanarity: 0.5, minimumBuildingHeight: 2,
    maximumBuildingReturnNumber: 2, minimumPlaneSupport: 7,
    maximumVegetationPlanarity: 0.5, minimumVegetationHeight: 1,
    minimumVegetationReturnNumber: 2
  })
});
// Schedule the four evidence producers first and retain original row order.
graph.add(new GPUPointCloudRuleClassification({
  returnNumber, features, height, ground, plane,
  parameters: parameters.importToGraph(graph),
  output: {classifications, validity, status: {complete, invalidCount, inputIncomplete}}
}));`,
    preview: {
      kind: 'terrain',
      seed: 15106,
      caption: 'Building, vegetation, ground and unknown labels on generated returns.'
    },
    related: ['pointcloud-features', 'pointcloud-height', 'pointcloud-cloth-ground'],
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
    id: 'pointcloud-coordinate-views',
    symbol: 'GPUPointCloudCoordinateViews',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'Point Cloud Coordinate Views',
    summary:
      'Splits resident XYZ into packed XY and local elevations while keeping source rows aligned.',
    explanation:
      'Use packed XY for a polygon crop or raster lookup. XY and Z have independent validity, so a missing elevation can still have a crop match and raster sample. Every output has the same row count as the packed XYZ input.',
    interpretation: {
      summary: 'Read horizontal validity and elevation validity independently.',
      cautions: [
        {text: 'The 357,913,941-row address limit can be lower on a device.'},
        {text: 'Nonzero XY origin requires a compatible relative storage frame.'},
        {text: 'Linear longitude/latitude uses metric none and zero XY origin.'}
      ]
    },
    dataTypes: {input: ['point-cloud', 'table'], output: ['points', 'table']},
    useCases: ['transform', 'relate'],
    domains: ['three-d', 'data-engineering'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description:
          'One packed XYZ view in the input frame, already relative to the storage origin.'
      },
      {
        name: 'pointCount',
        type: "GraphDataView<'uint32'>",
        description: 'Optional one-row live prefix length. The full view is used by default.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional source-sized mask. Zero makes both XY and Z invalid.'
      },
      {
        name: 'origin',
        type: 'readonly [number, number, number]',
        description: 'Float64 storage origin, with Z in the original units and vertical datum.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Frozen XY frame metadata. Defaults to native planar.'
      },
      {
        name: 'output',
        type: 'GPUPointCloudCoordinateViewsOutput',
        required: true,
        description: 'Disjoint packed output ranges in caller-owned buffers separate from inputs.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Packed XY in the input frame. Invalid XY writes NaN to both components.'
      },
      {
        name: 'elevations',
        type: "GraphDataView<'float32'>",
        description: 'Local Z, or NaN when invalid.'
      },
      {
        name: 'sourceRows',
        type: "GraphDataView<'uint32'>",
        description: 'Zero-based input row in each output slot, including invalid slots.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for active, unmasked rows with finite XY.'
      },
      {
        name: 'elevationValidity',
        type: "GraphDataView<'uint32'>",
        description: 'One for active, unmasked rows with finite Z.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'One when the live prefix fits the source view, including an empty prefix.'
      }
    ],
    example: `import {GPUPointCloudCoordinateViews} from '@luma-contributors/analysis/pointcloud-analysis';

// The XYZ, optional inputs and output views belong to graph.
const split = new GPUPointCloudCoordinateViews({
  positions: xyz, pointCount, mask, origin, spatialContext,
  output: {positions: xy, elevations, sourceRows, validity, elevationValidity, status: {complete}}
});
graph.add(split);

// Pass split.output.positions to the polygon join and raster sampler.
// Use split.output.sourceRows to keep attributes aligned.`,
    preview: {
      kind: 'point-cloud',
      seed: 9135,
      caption: 'A synthetic triangle crop and 3 × 3 DEM lookup share the packed XY output.'
    },
    related: ['pointcloud-local-positions', 'point-in-polygon-join', 'raster-sampling'],
    reference: 'api/pointcloud-analysis',
    maturity: 'experimental'
  },
  {
    id: 'copc-page-octree',
    symbol: 'GPUCOPCPageOctree',
    kind: 'class',
    importPath: '@luma-contributors/analysis/pointcloud-analysis',
    title: 'COPC Page Octrees',
    summary:
      'Indexes immutable batches from selected COPC nodes in a shared local Cartesian frame.',
    explanation:
      'Use COPCPointCloudPages to decode caller-selected nodes through loaders.gl and retain their original node ordinals. Each page feeds its own additive luma.gl octree. Map the tree’s local point indices through the page source rows to recover original record identities.',
    interpretation: {
      summary:
        'Colors are the octree levels that own each return. Point to a return to see its original node and row.',
      cautions: [
        {
          text: 'Pages hold 1–65,536 rows. Loaders.gl may retain the full compressed node in memory, and its float32 tile offsets limit native precision.'
        },
        {
          text: 'Projected offsets require the loader’s matching inverse, with height-independent horizontal coordinates. Pages share the frame identity and XYZ storage origin resolved from the source.'
        },
        {
          text: 'Each page needs 1–65,536 node slots and a finite padded float32 cube. A complete tree covers its own page. Global mutable indexing and file export are separate work.'
        }
      ]
    },
    dataTypes: {input: ['point-cloud'], output: ['table']},
    useCases: ['index', 'transform'],
    domains: ['three-d', 'data-engineering'],
    params: [
      {
        name: 'page',
        type: 'COPCPointCloudPage',
        required: true,
        description: 'One decoded page, including its common frame and node ordinals.'
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'One immutable packed XYZ view uploaded from the page.'
      },
      {
        name: 'maximumDepth',
        type: 'number',
        default: '6',
        description: 'Subdivisions below the root, from 0 to 10.'
      },
      {
        name: 'nodePointLimit',
        type: 'number',
        default: '64',
        description: 'Maximum points sampled at a nonterminal node, from 1 to 65,536.'
      },
      {
        name: 'samplingLevels',
        type: 'number',
        default: '2',
        description: 'Log2 of the sampling cell count per axis, from 1 to 10.'
      },
      {
        name: 'output',
        type: 'GPUCOPCPageOctreeOutput',
        required: true,
        description: 'Point indices, eight words per node, and six scalar status views.'
      }
    ],
    outputs: [
      {
        name: 'pointIndices',
        type: "GraphDataView<'uint32'>",
        description: 'Page-local point rows in additive node-range order.'
      },
      {
        name: 'nodes',
        type: "GraphDataView<'uint32'>",
        description: 'Breadth-first octree records, eight words per node.'
      },
      {
        name: 'status',
        type: 'GPUCOPCPageOctreeStatus',
        description: 'Counts, overflow, invalid rows, page completeness and decode approximation.'
      }
    ],
    example: `import {COPCPointCloudPages, GPUCOPCPageOctree} from '@luma-contributors/analysis/pointcloud-analysis';

// source is a caller-owned COPCTileSource.
const pages = await COPCPointCloudPages.create({
  source, batchSize: 2048,
  spatialContext: {
    coordinateSpace: 'planar', metric: 'native', units: 'meters', axisMetersPerUnit: [1, 1, 1]
  }
});
const tile = await source.getRootTile();
for await (const page of pages.readNode(tile)) {
  // Allocate a graph and caller-owned input and output views for this page.
  const {graph, columns, output} = allocatePageGraph(page.cloud.pointCount);
  const {positions} = page.cloud.addToGraph(graph, columns);
  graph.add(new GPUCOPCPageOctree({page, positions, output}));
  // Submit this graph, check output.status.complete and release its resources.
}`,
    preview: {
      kind: 'point-cloud',
      seed: 9136,
      caption: 'A synthetic COPC file decoded into pages and colored by octree ownership.'
    },
    related: ['pointcloud-local-positions', 'pointcloud-neighborhoods'],
    reference: 'api/pointcloud-analysis',
    maturity: 'experimental'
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
    id: 'geoparquet-table',
    symbol: 'GPUGeoParquetTable',
    kind: 'class',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'GeoParquet Table',
    summary:
      'Decodes one framed GeoParquet row group into packed XY geometry and optional scalar columns.',
    explanation:
      'Materialize one geometry column from GPU-decodable Parquet pages. Output coordinates follow source axis order and features retain their row-group indices.',
    interpretation: {
      summary:
        'After execution, read point positions only in `[0, status.vertexCount)`, even when `status.complete` is 1.',
      cautions: [
        {
          text: 'Each table decodes one row group and one geometry column. Limits are 32 planned pages, 32 projected physical leaves, 1,048,576 rows or native slots, 64 MiB each for the upload and total planned decoded values, and 8,192 WKB bytes per feature. Device binding limits apply.'
        },
        {
          text: 'A native layout failure or a single rejected native feature suppresses all geometry and clears every geometry validity word in the group. WKB preserves accepted rows when another row is rejected.'
        },
        {
          text: 'For direct native input, verify the original Parquet footer schema before construction. Only the geometry root may be optional. Use canonical LIST nesting where applicable and required DOUBLE leaves for X and Y.'
        },
        {
          text: 'For file input, frameGeoParquetFile checks the footer schema. Forward rowGroup.nativeOffsetIndex when constructing the table from that row group. For direct input, set each flag to true if its leaf has an offset index. Omit the prop only when neither leaf is indexed.'
        },
        {
          text: 'On each native leaf, V2 pages and offset-indexed V1 pages must start at a feature boundary. An unindexed V1 page may continue a feature from a preceding V1 page when its final slot defines the continued ancestor.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['points', 'lines', 'polygons', 'table']},
    useCases: ['transform'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'pageBatch',
        type: 'GPUParquetEncodedPageBatchPlan',
        required: true,
        description: 'GPU decode plan for one framed row group.'
      },
      {
        name: 'nativeOffsetIndex',
        type: 'Readonly<{x: boolean; y: boolean}>',
        default: 'Both false',
        description: 'Offset-index presence for each native X and Y leaf in this row group.'
      },
      {
        name: 'inputBuffer',
        type: 'Buffer',
        required: true,
        description: 'Caller-owned immutable upload for the page plan.'
      },
      {
        name: 'geo',
        type: 'string',
        required: true,
        description: 'GeoParquet footer geometry metadata as JSON.'
      },
      {
        name: 'geometryColumn',
        type: 'string',
        default: 'Footer primary column',
        description: 'Geometry column to materialize.'
      },
      {
        name: 'rowCount',
        type: 'number',
        required: true,
        description: 'Source rows in the group, up to 1,048,576.'
      },
      {
        name: 'output',
        type: 'GPUGeoParquetTableOutput',
        required: true,
        description: 'Caller-owned destinations with rowCount + 1 feature offsets.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: "GPUGeoParquetTableOutput['geometry']",
        description: 'Packed float32 XY in source axis order, with offsets for the selected family.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for published geometry, including accepted empty geometry.'
      },
      {
        name: 'sourceFeatureRows',
        type: "GraphDataView<'uint32'>",
        description: 'Zero-based row-group indices, including null and empty features.'
      },
      {
        name: 'attributes',
        type: "GPUGeoParquetTableOutput['attributes']",
        description: 'Optional row-aligned INT32 or FLOAT columns, with validity and completeness.'
      },
      {
        name: 'status',
        type: "GPUGeoParquetTableOutput['status']",
        description: 'Completeness, invalid row count, layout validity and live geometry counts.'
      }
    ],
    example: `import {GPUGeoParquetTable, type GPUGeoParquetTableOutput} from '@luma-contributors/analysis/geospatial-analysis';
import {
  createGPUParquetEncodedPageBatchInputBuffer,
  planGPUParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';

// WKB point example. framedPages, geo and rowCount come from the caller's Parquet reader.
// For WKB, decodedWkbBytes sums page.values.decodedByteLength over the selected column's pages.
// Allocate at least Math.max(1, Math.floor(decodedWkbBytes / 16)) float32x2 slots in positionCapacity.
// Use distinct destination buffers on graph, with featureOffsets.length === rowCount + 1.
const output: GPUGeoParquetTableOutput = {
  geometry: {kind: 'points', positionCapacity, featureOffsets},
  validity, sourceFeatureRows,
  status: {complete, invalidCount, layoutInvalid, vertexCount}
};
const pageBatch = planGPUParquetEncodedPageBatch(framedPages, {requireGPU: true});
const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, pageBatch);
graph.add(new GPUGeoParquetTable({pageBatch, inputBuffer, geo, rowCount, output}));`,
    preview: {
      kind: 'points',
      caption: 'Synthetic survey points decoded from the selected WKB geometry column.'
    },
    related: ['datum-grid-transform', 'point-buffer'],
    reference: 'api/geospatial',
    maturity: 'experimental'
  },
  {
    id: 'tile-feature-merge',
    symbol: 'GPUTileFeatureMerge',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Vector Tile Footprint Merge',
    summary:
      'Removes tile buffers and dissolves decoded footprint fragments by stable provider, layer and feature ID.',
    explanation:
      'Prepare decoded polygons with TileFeatureMergePlan using declared tile cores and a common planar frame. Run one GPU dissolve per group. Explicit materialization returns native GeoArrow MultiPolygon rows with source attribution.',
    interpretation: {
      summary:
        'Read the batch completeness flag before using footprints as a reference. The raw polygon count is per group and materialization emits one row per nonempty group with complete overlay geometry.',
      cautions: [
        {
          text: 'Use a provider-guaranteed stable ID or explicitly select a stable property. Missing identity keeps fragments separate and increments unresolvedCount, including for collapsed or withheld groups.'
        },
        {
          text: 'The common snap cell must be a power of two from 2⁻¹⁰⁰ to 2⁷⁰ in normalized units. Clipped positions must be within 2²¹ cells of zero per axis. Buffered positions and core bounds must be within 2²⁴ cells.'
        },
        {
          text: 'Snap movement and unverified oblique edges clear completeness, including in a single uncut group. Either overlay overflow flag withholds the group geometry.'
        },
        {
          text: 'One plan accepts 4,096 tiles, 16,384 decoded features, 262,144 decoded ring positions and 262,144 clipped positions. Each group inherits overlay, device and caller destination limits.'
        }
      ]
    },
    dataTypes: {input: ['polygons'], output: ['polygons', 'lines']},
    useCases: ['transform'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'plan',
        type: 'TileFeatureMergePlan',
        required: true,
        description: 'Plan with normalized tile cores, stable identities and a shared snap cell.'
      },
      {
        name: 'groupIndex',
        type: 'number',
        required: true,
        description: 'Zero-based index of the group to dissolve.'
      },
      {
        name: 'capacity',
        type: 'GPUPolygonOverlayCapacity',
        required: true,
        description: 'Bounds for intersections and noded segments in the group.'
      },
      {
        name: 'output',
        type: 'GPUTileFeatureMergeOutput',
        required: true,
        description: 'Caller-owned geometry, boundary and one-row status views.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: "GPUTileFeatureMergeOutput['geometry']",
        description: 'Packed XY polygons and offsets, including holes.'
      },
      {
        name: 'boundary',
        type: "GPUTileFeatureMergeOutput['boundary']",
        description: 'Selected boundary segments, provenance and counts.'
      },
      {
        name: 'status',
        type: "GPUTileFeatureMergeOutput['status']",
        description: 'Raw polygon count and overflow flags for this group.'
      },
      {
        name: 'featureSources',
        type: "GPUTileFeatureMergeOutput['featureSources']",
        description: 'Optional representative boundary sources for raw polygons.'
      }
    ],
    example: `import {
  GPUTileFeatureMerge, materializeTileFeatureMerge
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {TileFeatureMergePlan} from '@luma-contributors/analysis/geospatial-analysis';

// tiles are decoded with core bounds, frame transforms and stable IDs.
// Allocate distinct overlay output views for each group using the documented capacities.
const plan = new TileFeatureMergePlan({tiles, spatialContext, vertexTolerance: 1 / 16});
const merges = plan.groups.map((_, groupIndex) => {
  const {capacity, output} = allocateOverlayOutput(graph, groupIndex);
  const merge = new GPUTileFeatureMerge(graph, {plan, groupIndex, capacity, output});
  graph.add(merge);
  return merge;
});
await submit(graph);
// resolveBuffer looks up each submitted destination buffer.
const {table, features, status} = await materializeTileFeatureMerge(plan, {merges, resolveBuffer});`,
    preview: {
      kind: 'polygons',
      caption: 'Two synthetic building tiles share a courtyard across the seam.'
    },
    related: ['geoparquet-table', 'polygon-overlay'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'prepare-geoarrow-geometry-port',
    symbol: 'prepareGeoArrowGeometryPort',
    kind: 'function',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'Prepare a GeoArrow Geometry Port',
    summary:
      'Packs a GeoArrow XY column into local float32 geometry with validity and source rows.',
    explanation:
      'Begin with a loaders.gl Arrow table containing one homogeneous point, line or polygon geometry column. Origin subtraction uses binary64 before float32 packing.',
    interpretation: {
      summary:
        'Validity distinguishes Arrow nulls from empty geometry. Precision reports the loss from packing.',
      cautions: [
        {text: 'Use planar-edge XY. Supply a native target encoding for WKB or WKT.'},
        {
          text: 'Native Float32 and Float64 layouts are checked per batch. Nulls are supported at the feature level.'
        },
        {
          text: 'Standard Arrow List limits the packed counts and offset terminals to 2,147,483,647. Host storage and the precision map grow with the input.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['points', 'lines', 'polygons', 'table']},
    useCases: ['transform'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'table',
        type: 'Table',
        required: true,
        description: 'Arrow table returned by the loader.'
      },
      {
        name: 'options.geometryColumn',
        type: 'string',
        description: 'Selects one declared geometry field.'
      },
      {
        name: 'options.encoding',
        type: 'GeoArrowPortEncoding',
        description: 'Native XY encoding required when converting WKB or WKT.'
      },
      {
        name: 'options.localOrigin',
        type: 'readonly [number, number]',
        description: 'Origin in source XY, defaulting to the frame origin or zero.'
      },
      {
        name: 'options.sourceRowOffset',
        type: 'number',
        default: '0',
        description: 'Absolute source index of the first supplied row.'
      },
      {
        name: 'options.precision',
        type: "'reject-loss' | 'allow-loss'",
        default: 'allow-loss',
        description: 'Refuses or reports rounding of relative ordinates.'
      },
      {
        name: 'options.maximumAbsoluteError',
        type: 'number',
        description: 'Maximum source ordinate error after storage and restoration.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: 'GeoArrowHostGeometryPort',
        description: 'Packed positions and zero-based geometry offsets.'
      },
      {name: 'encoding', type: 'GeoArrowPortEncoding', description: 'Selected native XY encoding.'},
      {
        name: 'frame',
        type: 'GeoArrowPortFrame',
        description: 'Local origin and source spatial metadata.'
      },
      {
        name: 'precision',
        type: 'GeoArrowPortPrecision',
        description: 'Rounding, collapsed positions and maximum ordinate errors.'
      },
      {
        name: 'sourceFeatureRows',
        type: 'Uint32Array',
        description: 'Absolute source indices in feature order.'
      },
      {
        name: 'validity',
        type: 'Uint32Array',
        description: 'Feature-aligned flags with zero for Arrow null.'
      }
    ],
    example: `import {prepareGeoArrowGeometryPort} from '@luma-contributors/analysis/geospatial-analysis';

// table is the Arrow result returned by a loaders.gl loader.
const prepared = prepareGeoArrowGeometryPort(table, {
  geometryColumn: 'geometry', localOrigin: [500000, 4600000], maximumAbsoluteError: 0.02
});`,
    preview: {
      kind: 'pipeline',
      caption: 'Illustration of one XY column packed around a local origin.'
    },
    related: ['upload-geoarrow-geometry-port', 'geoparquet-table'],
    reference: 'api/geospatial',
    maturity: 'experimental'
  },
  {
    id: 'upload-geoarrow-geometry-port',
    symbol: 'uploadGeoArrowGeometryPort',
    kind: 'function',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'Upload a GeoArrow Geometry Port',
    summary: 'Uploads prepared GeoArrow geometry and lineage as packed graph views.',
    explanation:
      'Use a caller-owned graph to connect a prepared point, line or polygon port to an analysis contributor. The published Arrow adapter uploads the packed arrays.',
    interpretation: {
      summary: 'Keep the backing buffers alive through all GPU submissions that use these views.',
      cautions: [
        {
          text: 'Every buffer must fit both the device buffer-size limit and the storage binding limit.'
        },
        {
          text: 'Apply validity and handle empty point tuples before passing positions to finite-only consumers.'
        }
      ]
    },
    dataTypes: {input: ['points', 'lines', 'polygons'], output: ['points', 'lines', 'polygons']},
    useCases: ['transform'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'geometry',
        type: 'GeoArrowHostGeometryPort',
        required: true,
        description: 'Prepared packed positions and offsets.'
      },
      {
        name: 'encoding',
        type: 'GeoArrowPortEncoding',
        required: true,
        description: 'Native geometry encoding of the prepared port.'
      },
      {
        name: 'frame',
        type: 'GeoArrowPortFrame',
        required: true,
        description: 'Frame and origin to snapshot with the graph inputs.'
      },
      {
        name: 'precision',
        type: 'GeoArrowPortPrecision',
        required: true,
        description: 'Precision diagnostics from host packing.'
      },
      {
        name: 'sourceFeatureRows',
        type: 'Uint32Array',
        required: true,
        description: 'One original index per feature.'
      },
      {
        name: 'validity',
        type: 'Uint32Array',
        required: true,
        description: 'One feature validity word per feature.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: 'GeoArrowResidentGeometryPort',
        description: 'Canonical packed point, line or polygon views.'
      },
      {
        name: 'encoding',
        type: 'GeoArrowPortEncoding',
        description: 'Native geometry encoding to carry across a round trip.'
      },
      {
        name: 'frame',
        type: 'GeoArrowPortFrame',
        description: 'Snapshot of the source frame and local origin.'
      },
      {
        name: 'precision',
        type: 'GeoArrowPortPrecision',
        description: 'Snapshot of the input precision diagnostics.'
      },
      {name: 'validity', type: "GraphDataView<'uint32'>", description: 'Feature validity view.'},
      {
        name: 'sourceFeatureRows',
        type: "GraphDataView<'uint32'>",
        description: 'Original feature row view.'
      },
      {
        name: 'buffers',
        type: 'ReadonlyMap<GraphBufferHandle, Buffer>',
        description: 'Physical buffers imported into the graph.'
      },
      {
        name: 'destroy',
        type: '() => void',
        description: 'Releases uploads after graph executions and GPU work finish.'
      }
    ],
    example: `import {prepareGeoArrowGeometryPort, uploadGeoArrowGeometryPort} from '@luma-contributors/analysis/geospatial-analysis';

const prepared = prepareGeoArrowGeometryPort(table, {geometryColumn: 'geometry'});
const upload = uploadGeoArrowGeometryPort(graph, prepared, 'source-geometry');
// Use upload.geometry and upload.validity in the graph and keep upload alive.
// Destroy graph executions and finish GPU work before upload.destroy().`,
    preview: {
      kind: 'pipeline',
      caption: 'Illustration of packed geometry and lineage imported into a graph.'
    },
    related: ['prepare-geoarrow-geometry-port', 'materialize-gpu-geoarrow-geometry-port'],
    reference: 'api/geospatial',
    maturity: 'experimental'
  },
  {
    id: 'materialize-geoarrow-geometry-port',
    symbol: 'materializeGeoArrowGeometryPort',
    kind: 'function',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'Materialize Host Geometry as GeoArrow',
    summary:
      'Writes live packed host geometry and feature lineage to a native Float64 XY Arrow table.',
    explanation:
      'Materialize a host readback for a loaders.gl writer. The adapter restores the local origin in binary64 and closes open polygon rings.',
    interpretation: {
      summary:
        'Check the live count, supplied producer evidence and the original packing diagnostics before exporting.',
      cautions: [
        {
          text: 'Uses signed 32-bit List offsets. Host work and memory grow with the live geometry.'
        },
        {
          text: 'A single encoding permits at most one part per valid feature. Feature validity distinguishes nulls from empties.'
        },
        {text: 'Distinct edge endpoints that collapse when restoring the origin are refused.'}
      ]
    },
    dataTypes: {input: ['points', 'lines', 'polygons', 'table'], output: ['table']},
    useCases: ['transform'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'geometry',
        type: 'GeoArrowHostGeometryPort',
        required: true,
        description: 'Host geometry arrays with packed XY and applicable offsets.'
      },
      {
        name: 'encoding',
        type: 'GeoArrowPortEncoding',
        description: 'Selects a compatible native single or multipart encoding.'
      },
      {
        name: 'frame',
        type: 'GeoArrowPortFrame',
        description: 'Source metadata and the origin to restore.'
      },
      {
        name: 'status',
        type: 'GeoArrowPortStatus',
        description: 'Optional live count and named producer status.'
      },
      {name: 'validity', type: 'Uint32Array', description: 'Feature-aligned flags for null rows.'},
      {
        name: 'sourceFeatureRows',
        type: 'Uint32Array',
        description: 'Optional original row index per live feature.'
      }
    ],
    outputs: [
      {
        name: 'table',
        type: 'Table',
        description: 'Native Float64 XY geometry and supplied lineage columns.'
      },
      {
        name: 'encoding',
        type: 'GeoArrowPortEncoding',
        description: 'Native encoding of the geometry field.'
      },
      {
        name: 'frame',
        type: 'GeoArrowPortFrame',
        description: 'Storage frame used to restore absolute XY, when supplied.'
      },
      {
        name: 'precision',
        type: 'GeoArrowPortPrecision',
        description: 'Original packing diagnostics, when supplied.'
      },
      {
        name: 'status',
        type: 'GeoArrowPortStatus & {count: number}',
        description: 'Live count and any supplied producer evidence.'
      }
    ],
    example: `import {materializeGeoArrowGeometryPort, prepareGeoArrowGeometryPort} from '@luma-contributors/analysis/geospatial-analysis';

const prepared = prepareGeoArrowGeometryPort(table, {geometryColumn: 'geometry'});
const output = materializeGeoArrowGeometryPort(prepared);`,
    preview: {kind: 'pipeline', caption: 'Illustration of packed host geometry returned to Arrow.'},
    related: ['prepare-geoarrow-geometry-port', 'materialize-gpu-geoarrow-geometry-port'],
    reference: 'api/geospatial',
    maturity: 'experimental'
  },
  {
    id: 'materialize-gpu-geoarrow-geometry-port',
    symbol: 'materializeGPUGeoArrowGeometryPort',
    kind: 'function',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'Materialize Resident Geometry as GeoArrow',
    summary:
      'Reads a submitted geometry port’s live prefixes and writes a native Float64 XY Arrow table.',
    explanation:
      'Resolve each graph handle to the physical buffer used by the completed submission. The host materializer consumes only the live geometry and feature lineage.',
    interpretation: {
      summary:
        'Supplied producer loss evidence remains attached to the retained rows. An inferred count alone creates no certificate.',
      cautions: [
        {
          text: 'Read buffers require COPY_SRC or MAP_READ and must remain stable through readback.'
        },
        {
          text: 'Count and lineage address logical features. Adapt per-piece output before materializing grouped geometry.'
        },
        {
          text: 'Native export uses signed 32-bit List offsets and the host materializer’s restoration limits.'
        }
      ]
    },
    dataTypes: {input: ['points', 'lines', 'polygons', 'table'], output: ['table']},
    useCases: ['transform'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'geometry',
        type: 'GeoArrowResidentGeometryPort',
        required: true,
        description: 'Resident packed XY geometry views from the submitted graph.'
      },
      {
        name: 'encoding',
        type: 'GeoArrowPortEncoding',
        description: 'Selects a compatible native single or multipart encoding.'
      },
      {
        name: 'frame',
        type: 'GeoArrowPortFrame',
        description: 'Source metadata and the origin to restore.'
      },
      {
        name: 'status',
        type: 'Partial<GPUGeneratedGeometryStatusPort>',
        description: 'Live feature count and optional producer evidence views.'
      },
      {name: 'validity', type: 'GPUUint32Rows', description: 'Feature-aligned validity words.'},
      {
        name: 'sourceFeatureRows',
        type: 'GPUUint32Rows',
        description: 'Optional feature-aligned source row view.'
      }
    ],
    outputs: [
      {
        name: 'table',
        type: 'Table',
        description: 'Native Float64 XY geometry and supplied lineage columns.'
      },
      {
        name: 'encoding',
        type: 'GeoArrowPortEncoding',
        description: 'Native encoding of the geometry field.'
      },
      {
        name: 'frame',
        type: 'GeoArrowPortFrame',
        description: 'Storage frame used to restore absolute XY, when supplied.'
      },
      {
        name: 'precision',
        type: 'GeoArrowPortPrecision',
        description: 'Original packing diagnostics, when supplied.'
      },
      {
        name: 'status',
        type: 'GeoArrowPortStatus & {count: number}',
        description: 'Live count and any supplied producer evidence.'
      }
    ],
    example: `import {materializeGPUGeoArrowGeometryPort} from '@luma-contributors/analysis/geospatial-analysis';

// result holds the completed submission's geometry, frame and optional status views.
const output = await materializeGPUGeoArrowGeometryPort(result, {
  resolveBuffer: handle => submittedBuffers.get(handle)
});`,
    preview: {
      kind: 'pipeline',
      caption: 'Illustration of a live geometry prefix read from GPU buffers.'
    },
    related: ['upload-geoarrow-geometry-port', 'materialize-geoarrow-geometry-port'],
    reference: 'api/geospatial',
    maturity: 'experimental'
  },
  {
    id: 'geoarrow-result-export',
    symbol: 'exportGeoArrowResult',
    kind: 'function',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'GeoArrow Result Export',
    summary:
      'Writes a GeoArrow result as Arrow IPC or GeoParquet with CRS and computation provenance.',
    explanation:
      'Export one materialized native XY geometry column. Arrow IPC keeps the native layout, and GeoParquet 1.1 stores WKB. Both formats keep feature row order and write source and computation identities in file metadata.',
    interpretation: {
      summary:
        'Save the returned bytes as a file and read its metadata for lineage and computation identity.',
      cautions: [
        {
          text: 'The table must have one top-level homogeneous native XY point, line or polygon field, including multi-geometries. A retained geo footer must describe that same sole geometry column.'
        },
        {
          text: 'GeoParquet needs equivalent inline PROJJSON for a string CRS other than OGC:CRS84. Coordinate values stay in source units and axes.'
        },
        {
          text: 'Use IPC for List, LargeList, FixedSizeList, Date, Timestamp, TimeSecond, Decimal and Map attributes, including nested and dictionary values, with loaders.gl 5.0.3.'
        },
        {
          text: 'Both writers buffer the full file in memory. WKB offsets are signed 32-bit per Arrow batch, and GeoParquet reserves the field name __proto__.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: []},
    useCases: ['transform'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'table',
        type: 'Table',
        required: true,
        description: 'Materialized native GeoArrow table.'
      },
      {
        name: 'options',
        type: 'GeoArrowResultExportOptions',
        required: true,
        description: 'Format, ordered source IDs, computation record and optional inline PROJJSON.'
      }
    ],
    outputs: [
      {
        name: 'file',
        type: 'ArrayBuffer',
        description: 'Caller-owned Arrow IPC or GeoParquet file bytes.'
      }
    ],
    example: `import {exportGeoArrowResult} from '@luma-contributors/analysis/geospatial-analysis';

// materialized.table comes from a GeoArrow result materializer.
const file = await exportGeoArrowResult(materialized.table, {
  format: 'geoparquet',
  sourceDatasetIds: ['synthetic:survey/footprints'],
  computationRecord: record
});`,
    preview: {
      kind: 'pipeline',
      caption: 'Illustrative pipeline from a materialized table to file bytes.'
    },
    related: ['geoparquet-table', 'raster-mask-polygons'],
    reference: 'api/geospatial',
    maturity: 'experimental'
  },
  {
    id: 'partitioned-table',
    symbol: 'PartitionedTableScan',
    kind: 'class',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'Partitioned Parquet Table',
    summary:
      'Uploads ordered Parquet dataset batches as resident chunk views for GPU table analysis.',
    explanation:
      'Pass a loaders.gl Parquet scan and project numeric columns into value, validity and file-row chunks. Each color in the preview marks a nonempty uploaded batch, and the probe shows a row’s original file position.',
    interpretation: {
      summary:
        'Chunk offsets follow the filtered scan. Each file ID and absolute row identify a source row within that scan.',
      cautions: [
        {
          text: 'The source applies bounding-box and partition filters. Files with missing descriptor statistics may remain candidates.'
        },
        {
          text: 'Cross-scan joins require unique, stable file IDs. Absolute file rows are exact through Number.MAX_SAFE_INTEGER.'
        },
        {
          text: 'Resident upload accepts up to 64 columns, 32,768 chunks and 4,294,967,294 rows. The default payload budget is 256 MiB, and per-buffer and storage-binding limits also apply.'
        },
        {
          text: 'Upload consumes decoded Arrow. Use Arrow 21.2.0 or later and share its instance with loaders.gl.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['transform'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'source',
        type: "PartitionedTableScanProps['source']",
        required: true,
        description: 'Caller-owned ordered Parquet dataset scan with batch provenance.'
      },
      {
        name: 'columns',
        type: 'Readonly<Record<string, PartitionedTableScanFormat>>',
        required: true,
        description: 'Top-level Float32, Int32 or Uint32 scalars or fixed-size lists of 2–4.'
      },
      {
        name: 'query',
        type: "PartitionedTableScanProps['query']",
        description: 'BBox, partitions, predicate and scan controls. Default batchSize is 65,536.'
      },
      {
        name: 'maximumResidentBytes',
        type: 'number',
        default: '256 MiB',
        description: 'Combined value, validity and file-row buffer payload budget.'
      },
      {
        name: 'maximumChunks',
        type: 'number',
        default: '32,768',
        description: 'Maximum nonempty batches retained by the upload.'
      }
    ],
    outputs: [
      {
        name: 'columns',
        type: "PartitionedTableScanOutput['columns']",
        description: 'A batch-aligned GPU vector per projected column.'
      },
      {
        name: 'validity',
        type: "PartitionedTableScanOutput['validity']",
        description: 'One uint32 mask per column, with nonzero for valid rows.'
      },
      {
        name: 'sourceRows',
        type: "GPUVector<'uint32x2'>",
        description: 'Absolute file rows as low and high uint32 words.'
      },
      {
        name: 'sourceIdentityScope',
        type: "'scan-local'",
        description: 'File IDs may be assigned from positions in the provider output.'
      },
      {
        name: 'chunks',
        type: 'readonly GPUParquetDatasetChunk[]',
        description: 'File, row group, partitions, scan offset and row count per batch.'
      },
      {
        name: 'rowCount',
        type: 'number',
        description: 'Total rows across nonempty batches, including null-valued rows.'
      },
      {
        name: 'destroy',
        type: '() => void',
        description: 'Releases owned buffers after graph submissions using them finish.'
      }
    ],
    example: `import {ParquetDatasetSource} from '@loaders.gl/tables/parquet/bundled';
import {PartitionedTableScan} from '@luma-contributors/analysis/geospatial-analysis';

const source = new ParquetDatasetSource(files);
try {
  const ingress = new PartitionedTableScan({
    source,
    columns: {measurement: 'float32'},
    query: {bbox: [0, 0, 10, 10], partitions: {region: 'keep'}, batchSize: 2048}
  });
  const uploaded = await ingress.upload(device);
  try {
    const values = graph.importGPUVector('measurement', uploaded.columns.measurement);
    const validity = graph.importGPUVector('validity', uploaded.validity.measurement);
    // Add a chunk-capable consumer and await its last submission.
  } finally {
    uploaded.destroy();
  }
} finally {
  await source.close();
}`,
    preview: {
      kind: 'points',
      caption: 'Five synthetic files in provider order, colored by uploaded batch.'
    },
    related: ['geoparquet-table', 'column-profile'],
    reference: 'api/geospatial',
    maturity: 'experimental'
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
