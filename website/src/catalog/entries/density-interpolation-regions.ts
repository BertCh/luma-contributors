// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Density surfaces, kriging and interpolation, point processes, sampling, Markov dynamics, region
// statistics and regionalization.

import type {CatalogEntry} from '../schema';

const ANALYSIS = '@luma-contributors/analysis/gpu-spatial-analysis';
const RASTER = '@luma-contributors/analysis/raster-analysis';
const GRAPH = '@luma.gl/graph/gpu-core';

const F32 = "GraphDataView<'float32'>";
const F32X2 = "GraphDataView<'float32x2'>";
const F32X4 = "GraphDataView<'float32x4'>";
const U32 = "GraphDataView<'uint32'>";
const U32X4 = "GraphDataView<'uint32x4'>";
const WEIGHTS = 'GPUSpatialWeights';
const GRID = 'GPURasterMetadata';
const INDEX_SIZE = 'readonly [number, number]';
const INDEX_BOUNDS = 'readonly [number, number, number, number]';

export const entries: CatalogEntry[] = [
  // ---------------------------------------------------------------- density surfaces
  {
    id: 'point-density',
    symbol: 'GPUPointDensity',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Point density',
    summary: 'Bins points into square or hexagon cells and writes a count, sum or mean raster.',
    explanation:
      'Point counts depend on grid size, and optional smoothing convolves the field in cell units. Wide rectangular grids with an endpoint of magnitude at least 2^125 use shared exact cell keys for counts and weighted sums.',
    dataTypes: {input: ['points'], output: ['raster']},
    useCases: ['summarize', 'find-patterns'],
    domains: ['spatial-statistics', 'urban'],
    params: [
      {
        name: 'positions',
        type: 'GPUFloat32Positions',
        required: true,
        description: 'Point locations.'
      },
      {
        name: 'bounds',
        type: 'GPUPointDensityBounds',
        required: true,
        description: 'Finite ordered float32 viewport [minX, minY, maxX, maxY], static or GPU view.'
      },
      {
        name: 'gridSize',
        type: INDEX_SIZE,
        required: true,
        description: 'Columns and rows of the output grid.'
      },
      {name: 'binning', type: "'grid' | 'hexagon'", description: 'Cell shape.', default: "'grid'"},
      {
        name: 'statistic',
        type: "'count' | 'sum' | 'mean'",
        description: 'What each cell holds.',
        default: "'count'"
      },
      {name: 'weights', type: F32, description: 'Per-point weight for sum and mean.'},
      {
        name: 'smoothing',
        type: 'GPUPointDensitySmoothing',
        description: 'Convolution kernel applied to the binned field.'
      },
      {
        name: 'output',
        type: 'GPUPointDensityOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'values', type: F32, description: 'Count, sum or mean per cell.'},
      {name: 'extent', type: F32, description: 'Field [min, max] for color scaling.'},
      {name: 'histogram', type: U32, description: 'Distribution of cell values.'},
      {
        name: 'texture',
        type: "GraphTextureView<'r32float'>",
        description: 'Optional field as a texture.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUPointDensity} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'heat'});
// positions, values, extent: graph views over caller-owned buffers
graph.add(
  new GPUPointDensity({
    positions,
    bounds: [minX, minY, maxX, maxY],
    gridSize: [256, 256],
    statistic: 'count',
    output: {values, extent}
  })
);
const compiled = graph.compile();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'raster',
      seed: 9201,
      caption: 'Points binned into cells; brighter means more.'
    },
    related: ['kernel-density', 'line-density', 'dot-density'],
    lensScenario: 'gpu-spatial-analysis.point-density',
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'stable'
  },
  {
    id: 'progressive-density',
    symbol: 'GPUProgressiveDensity',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Bounded progressive density',
    summary:
      'Refines cellwise census bounds for rectangular point counts and bounded integer sums as batches arrive.',
    explanation:
      'Use this when you know how many rows will arrive and how much each can contribute. Each cell keeps its observed mass and allows for the entire unseen contribution until every row has been counted.',
    interpretation: {
      summary:
        'The observed field is the lower endpoint, and each cell has its own inclusive upper endpoint.',
      cautions: [
        {
          text: 'Uses narrow unsmoothed rectangular grids and upstream float32 binning. Rounding can move points across an exact geometric cell edge.'
        },
        {
          text: 'The grid, population and population times the contribution cap each have a limit of 16,777,216. After float32 rounding, each bound magnitude must be below 2^125.'
        },
        {
          text: 'Keep non-transient state across consecutive batches on one queue. Packed views and scratch must fit device limits. A batch uses up to seven storage bindings per shader stage and eleven command nodes.'
        }
      ]
    },
    dataTypes: {input: ['points', 'table'], output: ['raster', 'terrain', 'table']},
    useCases: ['summarize', 'find-patterns'],
    domains: ['spatial-statistics', 'urban'],
    params: [
      {
        name: 'positions',
        type: F32X2,
        required: true,
        description: 'Packed planar XY rows for this batch.'
      },
      {
        name: 'weights',
        type: F32,
        description: 'Finite nonnegative integers at most the cap. Omit for counts.'
      },
      {
        name: 'populationRowCount',
        type: 'number',
        required: true,
        description: 'Number of rows in the entire population.'
      },
      {
        name: 'bounds',
        type: INDEX_BOUNDS,
        required: true,
        description: 'Fixed finite endpoints [minX, minY, maxX, maxY] below the wide limit.'
      },
      {
        name: 'gridSize',
        type: INDEX_SIZE,
        required: true,
        description: 'Fixed grid columns and rows.'
      },
      {
        name: 'parameters',
        type: U32,
        required: true,
        description: 'Three words for rowOffset, remainingRowCount and maximumContribution.'
      },
      {
        name: 'state',
        type: 'GPUProgressiveDensityState',
        required: true,
        description: 'Separate retained progress and sum buffers, zeroed before the first batch.'
      },
      {
        name: 'output',
        type: 'GPUProgressiveDensityOutput',
        required: true,
        description: 'Disjoint destination views for the grids, coverage and statuses.'
      }
    ],
    outputs: [
      {
        name: 'values',
        type: F32,
        description: 'Observed density and inclusive lower bound per cell.'
      },
      {
        name: 'upperBound',
        type: F32,
        description: 'Inclusive upper bound per cell, including all unseen mass.'
      },
      {
        name: 'rowCount',
        type: U32,
        description: 'Admitted rows with valid contributions, including off-grid points.'
      },
      {name: 'coverage', type: F32, description: 'Fraction of the population counted.'},
      {
        name: 'status',
        type: 'GPUProgressiveDensityStatus',
        description: 'One word each for complete, approximation and invalidCount.'
      }
    ],
    example: `import {GPUProgressiveDensity, getGPUProgressiveDensityBatchParameterValues} from '${ANALYSIS}';

// state uses two caller-owned buffers, zeroed once before the first batch.
graph.add(new GPUProgressiveDensity({
  positions, weights, populationRowCount,
  bounds: [0, 0, 1, 1], gridSize: [32, 32],
  parameters, state, output
}));
const compiled = graph.compile();
// Write the declaration before submitting this batch on the stream's queue.
parameterBuffer.write(getGPUProgressiveDensityBatchParameterValues({
  rowOffset, remainingRowCount, maximumContribution
}));
compiled.encode(encoder, {parameters: undefined});`,
    preview: {
      kind: 'raster',
      seed: 9201,
      caption: 'Observed mass on the left, upper bound on the right. The cluster arrives last.'
    },
    related: ['point-density', 'progressive-aggregation'],
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'partial'
  },
  {
    id: 'kernel-density',
    symbol: 'GPUKernelDensity',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Kernel density',
    summary:
      'Estimates event intensity on a raster with a planar kernel, a ground-unit bandwidth and edge correction.',
    explanation:
      'Each cell sums a Gaussian, quartic or Epanechnikov kernel over nearby points using replayable bandwidth and window parameters. Exact chunked execution reuses one raster accumulator and indexes one chunk at a time. Storage and sort limits apply per chunk, and the full graph must fit the command budget.',
    dataTypes: {input: ['points'], output: ['raster']},
    useCases: ['find-patterns', 'interpolate'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'> | GraphVectorView<'float32x2'>",
        required: true,
        description: 'Packed or chunked planar points with equal axis units.'
      },
      {name: 'grid', type: GRID, required: true, description: 'Axis-aligned output raster.'},
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'Bandwidth and window, from getGPUKernelDensityParameterValues.'
      },
      {
        name: 'indexGridSize',
        type: INDEX_SIZE,
        required: true,
        description: 'Internal point index resolution.'
      },
      {
        name: 'indexBounds',
        type: INDEX_BOUNDS,
        required: true,
        description: 'Must cover every point that should count.'
      },
      {
        name: 'edgeCorrection',
        type: "'none' | 'uniform' | 'diggle'",
        description: 'Compensates mass lost at the window edge.',
        default: "'uniform'"
      },
      {
        name: 'weights',
        type: "GraphDataView<'float32'> | GraphVectorView<'float32'>",
        description:
          'Optional weights with matching chunks. Nonfinite or negative weights skip a row.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'> | GraphVectorView<'uint32'>",
        description: 'Optional mask with matching chunks. Zero excludes a point.'
      }
    ],
    outputs: [
      {name: 'values', type: F32, description: 'Intensity per cell.'},
      {name: 'weightSum', type: F32, description: 'Optional total point weight.'},
      {
        name: 'status',
        type: '{invalidCount?, insufficientPadding?}',
        description: 'Optional diagnostics.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUKernelDensity, GPU_KERNEL_DENSITY_PARAMETER_LENGTH, getGPUKernelDensityParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {makeGPURasterMetadata} from '${RASTER}';

const graph = new GPUCommandGraph(device, {id: 'kde'});
const grid = makeGPURasterMetadata({width: 128, height: 128, cellSize: 125, origin: [x0, y0]});
const kdeParameters = new GPUParameterBuffer(device, {
  id: 'kde-parameters', format: 'float32', length: GPU_KERNEL_DENSITY_PARAMETER_LENGTH
});
// positions, values: graph views over caller-owned buffers
graph.add(new GPUKernelDensity({
  positions, grid, parameters: kdeParameters.importToGraph(graph),
  indexGridSize: [64, 64], indexBounds: [x0, y0, x1, y1],
  kernel: 'quartic', output: {values}
}));
const compiled = graph.compile();
kdeParameters.write(getGPUKernelDensityParameterValues({bandwidth: 250}, grid)); // meters
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'density-surface',
      seed: 9202,
      caption: 'Smoothed density of earthquake epicenters around Japan.'
    },
    related: ['point-density', 'inhomogeneous-point-pattern', 'line-density'],
    lensScenario: 'gpu-spatial-analysis.kernel-density',
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'stable'
  },
  {
    id: 'line-density',
    symbol: 'GPULineDensity',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Line density',
    summary:
      'Accumulates the length of line segments falling in each grid cell and divides by cell area.',
    explanation:
      'Best for road, river or track density maps. Segments are clipped to cells exactly, so length is conserved. Grid origin and cell size are per-frame parameters.',
    dataTypes: {input: ['lines'], output: ['raster']},
    useCases: ['summarize', 'measure'],
    domains: ['urban', 'transport'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Packed line vertices.'},
      {name: 'lineOffsets', type: U32, required: true, description: 'Vertex offsets per line.'},
      {name: 'columns', type: 'number', required: true, description: 'Grid columns.'},
      {name: 'rows', type: 'number', required: true, description: 'Grid rows.'},
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'minX, minY, cellWidth, cellHeight.'
      },
      {name: 'recordCapacity', type: 'number', description: 'Upper bound on segment-cell records.'},
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Planar frame of the coordinates.'
      },
      {
        name: 'output',
        type: 'GPULineDensityOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'lengths', type: F32, description: 'Total line length per cell.'},
      {name: 'densities', type: F32, description: 'Optional length per unit area.'},
      {
        name: 'status',
        type: 'GPUOverflowStatusPort',
        description: 'Overflow flag and required capacity.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPULineDensity, GPU_LINE_DENSITY_PARAMETER_LENGTH, getGPULineDensityParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'roads'});
const parameters = new GPUParameterBuffer(device, {
  id: 'line-density-parameters', format: 'float32', length: GPU_LINE_DENSITY_PARAMETER_LENGTH,
  values: getGPULineDensityParameterValues({minX, minY, cellWidth: 100, cellHeight: 100})
});
// positions, lineOffsets, lengths, densities, overflow: graph views
graph.add(new GPULineDensity({
  positions, lineOffsets, columns: 200, rows: 200,
  parameters: parameters.importToGraph(graph),
  output: {lengths, densities, status: {overflow}}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'lines', seed: 9203, caption: 'Line length per cell, drawn as a heat grid.'},
    related: ['line-length-per-polygon', 'kernel-density', 'point-density'],
    lensScenario: 'gpu-spatial-analysis.line-density',
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'stable'
  },
  {
    id: 'line-length-per-polygon',
    symbol: 'GPULineLengthPerPolygon',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Line length per polygon',
    summary: 'Sums the length of lines that fall inside each polygon, optionally weighted.',
    explanation:
      'Best for road length per tract or river length per watershed. Each line is split at polygon edges and measured exactly. Weights give length-weighted attributes such as lanes.',
    dataTypes: {input: ['lines', 'polygons'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['urban', 'transport'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Packed line vertices.'},
      {name: 'lineOffsets', type: U32, required: true, description: 'Vertex offsets per line.'},
      {
        name: 'polygons',
        type: 'GPUPackedGeometryPort<GPUPolygonGeometryPort>',
        required: true,
        description: 'Packed polygon geometry.'
      },
      {name: 'lineWeights', type: F32, description: 'Per-line weight for weightedLengths.'},
      {
        name: 'pairCapacity',
        type: 'number',
        description: 'Upper bound on line-polygon candidate pairs.'
      },
      {
        name: 'maximumCrossingCount',
        type: 'number',
        description: 'Upper bound on edge crossings per segment.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Frame of the lines.'},
      {
        name: 'output',
        type: 'GPULineLengthPerPolygonOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'clippedLengths', type: F32, description: 'Line length per polygon.'},
      {name: 'weightedLengths', type: F32, description: 'Optional weight-multiplied length.'},
      {name: 'segmentCounts', type: U32, description: 'Optional segments counted per polygon.'},
      {
        name: 'status',
        type: 'GPUOverflowStatusPort',
        description: 'Overflow flag; lengths can be low when 1.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPULineLengthPerPolygon} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'road-length'});
// roads: positions + lineOffsets; tracts: packed polygon geometry (graph views)
graph.add(
  new GPULineLengthPerPolygon({
    positions: roadPositions,
    lineOffsets: roadOffsets,
    polygons: {kind: 'polygons', positions: tractPositions,
      featureOffsets, polygonOffsets, ringOffsets},
    output: {clippedLengths: lengths, status: {overflow}}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygon-overlay',
      seed: 9204,
      caption: 'Lines clipped to polygons and measured.'
    },
    related: ['line-density', 'zonal-statistics'],
    lensScenario: 'gpu-spatial-analysis.line-length-per-polygon',
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'stable'
  },
  {
    id: 'dot-density',
    symbol: 'GPUDotDensity',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Dot density',
    summary: 'Scatters one dot per unit of a polygon attribute, with a category per dot.',
    explanation:
      'Best for dot maps of population or land use. Dots are placed uniformly inside each polygon by rejection sampling, seeded so results repeat. Output is compacted so it renders directly.',
    dataTypes: {input: ['polygons', 'table'], output: ['points']},
    useCases: ['transform', 'classify'],
    domains: ['demographics', 'cartography'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Packed polygon vertices.'},
      {
        name: 'featureOffsets',
        type: U32,
        required: true,
        description: 'Polygon offsets per feature.'
      },
      {name: 'polygonOffsets', type: U32, required: true, description: 'Ring offsets per polygon.'},
      {name: 'ringOffsets', type: U32, required: true, description: 'Vertex offsets per ring.'},
      {name: 'values', type: F32, required: true, description: 'Counts per category per feature.'},
      {name: 'categoryCount', type: 'number', description: 'Categories per feature.'},
      {name: 'parameters', type: U32, required: true, description: 'Seed and dots per unit.'},
      {
        name: 'output',
        type: 'GPUDotDensityOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'positions', type: F32X2, description: 'Dot locations.'},
      {name: 'dots', type: 'GPUCompactOutput', description: 'Compacted dot count.'},
      {name: 'categories', type: U32, description: 'Category index per dot.'},
      {name: 'status', type: '{failedCount?}', description: 'Dots that exhausted attempts.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUDotDensity, GPU_DOT_DENSITY_PARAMETER_LENGTH, getGPUDotDensityParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'dots'});
const parameters = new GPUParameterBuffer(device, {
  id: 'dot-parameters', format: 'uint32', length: GPU_DOT_DENSITY_PARAMETER_LENGTH,
  values: getGPUDotDensityParameterValues({seed: 7, dotsPerUnit: 1 / 100})
});
// polygon geometry views, per-tract counts, and outputs are graph views
graph.add(new GPUDotDensity({
  positions, featureOffsets, polygonOffsets, ringOffsets,
  values: populationByCategory, categoryCount: 3,
  parameters: parameters.importToGraph(graph),
  output: {positions: dotPositions, dots, categories}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'points',
      seed: 9205,
      caption: 'One colored dot per 100 people, inside each tract.'
    },
    related: ['random-points-in-polygon', 'random-points-on-line', 'point-density'],
    lensScenario: 'gpu-spatial-analysis.dot-density',
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'stable'
  },
  {
    id: 'random-points-in-polygon',
    symbol: 'GPURandomPointsInPolygon',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Random points in polygon',
    summary: 'Draws a requested number of uniform random points inside each polygon.',
    explanation:
      'Seeds simulations, null models or synthetic populations. Counts are per polygon; sampling is by seeded rejection, so reruns repeat. Output is a compact point list.',
    dataTypes: {input: ['polygons'], output: ['points']},
    useCases: ['simulate', 'transform'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Packed polygon vertices.'},
      {
        name: 'featureOffsets',
        type: U32,
        required: true,
        description: 'Polygon offsets per feature.'
      },
      {name: 'polygonOffsets', type: U32, required: true, description: 'Ring offsets per polygon.'},
      {name: 'ringOffsets', type: U32, required: true, description: 'Vertex offsets per ring.'},
      {name: 'counts', type: U32, required: true, description: 'Points to draw per feature.'},
      {
        name: 'parameters',
        type: U32,
        required: true,
        description: 'Seed, from getGPUDotDensityParameterValues.'
      },
      {
        name: 'maximumAttempts',
        type: 'number',
        description: 'Rejection tries per point.',
        default: '32'
      },
      {
        name: 'output',
        type: "Omit<GPUDotDensityOutput, 'categories'>",
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'positions', type: F32X2, description: 'Sampled locations.'},
      {name: 'dots', type: 'GPUCompactOutput', description: 'Compacted point count.'},
      {name: 'status', type: '{failedCount?}', description: 'Points that exhausted attempts.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPURandomPointsInPolygon, GPU_DOT_DENSITY_PARAMETER_LENGTH, getGPUDotDensityParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'random-points'});
const parameters = new GPUParameterBuffer(device, {
  id: 'seed', format: 'uint32', length: GPU_DOT_DENSITY_PARAMETER_LENGTH,
  values: getGPUDotDensityParameterValues({seed: 42})
});
// geometry views, counts (uint32 per polygon), and outputs are graph views
graph.add(new GPURandomPointsInPolygon({
  positions, featureOffsets, polygonOffsets, ringOffsets, counts,
  parameters: parameters.importToGraph(graph),
  output: {positions: samples, dots}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'points',
      seed: 9206,
      caption: 'Uniform random points inside irregular polygons.'
    },
    related: ['dot-density', 'random-points-on-line', 'continuous-spatial-sample'],
    lensScenario: 'gpu-spatial-analysis.random-points-in-polygon',
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'stable'
  },
  {
    id: 'random-points-on-line',
    symbol: 'GPURandomPointsOnLine',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Random points on line',
    summary: 'Draws a requested number of uniform random points along each line.',
    explanation:
      'Samples roads, rivers or tracks. Points are uniform by length, not by vertex. Optional `fractions` returns each point as a position along its line.',
    dataTypes: {input: ['lines'], output: ['points']},
    useCases: ['simulate', 'transform'],
    domains: ['transport', 'ecology'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Packed line vertices.'},
      {name: 'lineOffsets', type: U32, required: true, description: 'Vertex offsets per line.'},
      {name: 'counts', type: U32, required: true, description: 'Points to draw per line.'},
      {
        name: 'parameters',
        type: U32,
        required: true,
        description: 'Seed, from getGPUDotDensityParameterValues.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Frame of the coordinates.'},
      {
        name: 'output',
        type: 'GPURandomPointsOnLineOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'positions', type: F32X2, description: 'Sampled locations.'},
      {name: 'points', type: 'GPUCompactOutput', description: 'Compacted point count.'},
      {name: 'fractions', type: F32, description: 'Optional 0..1 position along the line.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPURandomPointsOnLine, GPU_DOT_DENSITY_PARAMETER_LENGTH, getGPUDotDensityParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'points-on-roads'});
const parameters = new GPUParameterBuffer(device, {
  id: 'seed', format: 'uint32', length: GPU_DOT_DENSITY_PARAMETER_LENGTH,
  values: getGPUDotDensityParameterValues({seed: 3})
});
// positions, lineOffsets, counts, outputs: graph views
graph.add(new GPURandomPointsOnLine({
  positions, lineOffsets, counts,
  parameters: parameters.importToGraph(graph),
  output: {positions: samples, points, fractions}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'lines', seed: 9207, caption: 'Points placed uniformly by length along roads.'},
    related: ['random-points-in-polygon', 'dot-density'],
    lensScenario: 'gpu-spatial-analysis.random-points-on-line',
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'stable'
  },
  // ---------------------------------------------------------------- interpolation
  {
    id: 'inverse-distance-weighting',
    symbol: 'GPUInverseDistanceWeighting',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Inverse distance weighting',
    summary:
      'Interpolates a raster from scattered samples, weighting neighbors by inverse distance.',
    explanation:
      'Best for a quick, assumption-light surface from stations or soundings. Nearer samples count more, controlled by `power`; a Shepard taper smooths the search edge. It cannot predict beyond the sample range.',
    dataTypes: {input: ['points'], output: ['raster']},
    useCases: ['interpolate'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Sample locations.'},
      {name: 'values', type: F32, required: true, description: 'Sample values.'},
      {name: 'grid', type: GRID, required: true, description: 'Output raster.'},
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'Search radius, power, taper, neighbor limits.'
      },
      {
        name: 'indexGridSize',
        type: INDEX_SIZE,
        required: true,
        description: 'Internal sample index resolution.'
      },
      {
        name: 'indexBounds',
        type: INDEX_BOUNDS,
        required: true,
        description: 'Must cover all samples.'
      },
      {name: 'maximumNeighborCount', type: 'number', description: 'Compile-time neighbor cap.'},
      {name: 'mask', type: U32, description: 'Zero excludes a sample.'}
    ],
    outputs: [
      {name: 'values', type: F32, description: 'Interpolated value per cell.'},
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        description: 'Optional neighbors used per cell.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUInverseDistanceWeighting, GPU_INVERSE_DISTANCE_WEIGHTING_PARAMETER_LENGTH, getGPUInverseDistanceWeightingParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {makeGPURasterMetadata} from '${RASTER}';

const graph = new GPUCommandGraph(device, {id: 'idw'});
const grid = makeGPURasterMetadata({width: 256, height: 256, cellSize: 50, origin: [x0, y0]});
const parameters = new GPUParameterBuffer(device, {
  id: 'idw-parameters', format: 'float32', length: GPU_INVERSE_DISTANCE_WEIGHTING_PARAMETER_LENGTH,
  values: getGPUInverseDistanceWeightingParameterValues({searchRadius: 2000, power: 2}, grid)
});
// positions, values, surface: graph views
graph.add(new GPUInverseDistanceWeighting({
  positions, values, grid, parameters: parameters.importToGraph(graph),
  indexGridSize: [32, 32], indexBounds: [x0, y0, x1, y1], output: {values: surface}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'interpolation',
      seed: 9208,
      caption: 'IDW of measured daily rainfall during Hurricane Helene.'
    },
    related: ['kriging', 'natural-neighbor', 'local-rbf'],
    lensScenario: 'gpu-spatial-analysis.inverse-distance-weighting',
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'stable'
  },
  {
    id: 'kriging',
    symbol: 'GPUKriging',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Kriging',
    summary: 'Ordinary kriging of scattered samples onto a raster, with prediction variance.',
    explanation:
      'Best when you can fit a variogram and want uncertainty with the surface. Each cell solves a local kriging system over its nearest samples using a spherical, exponential or gaussian model. Optional leave-one-out outputs validate the fit.',
    dataTypes: {input: ['points'], output: ['raster']},
    useCases: ['interpolate', 'model'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Sample locations.'},
      {name: 'values', type: F32, required: true, description: 'Sample values.'},
      {name: 'grid', type: GRID, required: true, description: 'Output raster.'},
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'Variogram, search radius and neighbor count.'
      },
      {
        name: 'indexGridSize',
        type: INDEX_SIZE,
        required: true,
        description: 'Internal sample index resolution.'
      },
      {
        name: 'indexBounds',
        type: INDEX_BOUNDS,
        required: true,
        description: 'Must cover all samples.'
      },
      {name: 'maximumNeighborCount', type: 'number', description: 'Compile-time neighbor cap.'},
      {name: 'invocationTileSize', type: 'number', description: 'Cells solved per dispatch tile.'}
    ],
    outputs: [
      {name: 'values', type: F32, description: 'Predicted value per cell.'},
      {name: 'variance', type: F32, description: 'Optional kriging variance.'},
      {
        name: 'crossValidationPrediction',
        type: F32,
        description: 'Optional leave-one-out prediction per sample.'
      },
      {
        name: 'status',
        type: '{invalidCount?, unresolvedCount?}',
        description: 'Optional diagnostics.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUKriging, GPU_KRIGING_PARAMETER_LENGTH, getGPUKrigingParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {makeGPURasterMetadata} from '${RASTER}';

const graph = new GPUCommandGraph(device, {id: 'kriging'});
const grid = makeGPURasterMetadata({width: 128, height: 128, cellSize: 100, origin: [x0, y0]});
const parameters = new GPUParameterBuffer(device, {
  id: 'kriging-parameters', format: 'float32', length: GPU_KRIGING_PARAMETER_LENGTH,
  values: getGPUKrigingParameterValues({
    searchRadius: 3000, neighborCount: 16,
    variogram: {model: 'spherical', nugget: 0.1, sill: 1, range: 1500}
  }, grid)
});
// positions, values, prediction, variance: graph views
graph.add(new GPUKriging({
  positions, values, grid, parameters: parameters.importToGraph(graph),
  indexGridSize: [32, 32], indexBounds: [x0, y0, x1, y1],
  output: {values: prediction, variance}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'interpolation',
      seed: 9209,
      caption: 'Predicted surface; uncertainty grows away from samples.'
    },
    related: ['local-kriging', 'conditional-gaussian-simulation', 'inverse-distance-weighting'],
    lensScenario: 'gpu-spatial-analysis.kriging',
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'stable'
  },
  {
    id: 'local-kriging',
    symbol: 'GPULocalKriging',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Local kriging',
    summary:
      'Simple, ordinary, universal, external-drift or co-kriging at arbitrary query supports.',
    explanation:
      'Best for prediction at points or blocks rather than a raster, or when you need drift terms or a second variable. Each query solves its own neighborhood system with per-observation error variance. Supports carry quadrature weights for block averages.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['interpolate', 'model'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Sample locations.'},
      {
        name: 'observations',
        type: F32X4,
        required: true,
        description: 'Rows of [value, error variance, variable, validity].'
      },
      {
        name: 'supports',
        type: "GraphDataView<'float32x2' | 'float32x4'>",
        required: true,
        description: 'Query points or [x, y, weight] quadrature.'
      },
      {
        name: 'mode',
        type: "'simple' | 'ordinary' | 'universal' | 'external-drift' | 'co-kriging'",
        required: true,
        description: 'Kriging system.'
      },
      {
        name: 'covariance',
        type: 'GPUPredictionCovariance',
        required: true,
        description: 'Model, range, sill and nugget.'
      },
      {name: 'neighborCount', type: 'number', description: 'Nearest samples per query.'},
      {name: 'searchRadius', type: 'number', description: 'Maximum neighbor distance.'},
      {name: 'output', type: '{values}', required: true, description: 'Destination views.'}
    ],
    outputs: [
      {
        name: 'values',
        type: F32X4,
        description: 'Prediction, variance and related terms per query.'
      },
      {name: 'status', type: U32, description: 'Per-query solve status.'},
      {name: 'weights', type: F32, description: 'Optional kriging weights.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPULocalKriging} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'local-kriging'});
// positions, observations [value, errorVariance, 0, 1], supports, outputs: graph views
graph.add(
  new GPULocalKriging({
    positions,
    observations,
    supports: queries,
    mode: 'ordinary',
    covariance: {model: 'exponential', range: 1200, sill: 1, nugget: 0.05},
    neighborCount: 16,
    output: {values, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'interpolation', seed: 9210, caption: 'Predictions at chosen query locations.'},
    related: ['kriging', 'local-rbf', 'conditional-gaussian-simulation'],
    lensScenario: 'gpu-spatial-analysis.local-kriging',
    reference: 'api/gpu-spatial-analysis/interpolation-expansion',
    maturity: 'stable'
  },
  {
    id: 'indicator-kriging',
    symbol: 'GPUIndicatorKriging',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Indicator kriging',
    summary: 'Estimates cumulative and exceedance probabilities at planar query points.',
    explanation:
      'Supply one variogram per threshold for up to 15 ordered thresholds and 32 neighbors. The valid raw estimates are projected to a nondecreasing CDF in [0, 1]. Packed views must fit device binding limits, and covariate models remain open.',
    dataTypes: {input: ['points', 'table'], output: ['table']},
    useCases: ['interpolate', 'model'],
    domains: ['spatial-statistics'],
    params: [
      {
        name: 'positions',
        type: F32X2,
        required: true,
        description: 'Original planar sample locations.'
      },
      {
        name: 'observations',
        type: F32,
        required: true,
        description: 'One observation per sample. Zero and normal float32 values are eligible.'
      },
      {name: 'mask', type: U32, description: 'Optional nonzero keep flag per sample.'},
      {name: 'queries', type: F32X2, required: true, description: 'Planar prediction locations.'},
      {
        name: 'thresholds',
        type: 'readonly number[] | Float32Array',
        required: true,
        description: '1–15 finite nondecreasing thresholds, encoding as zero or normal float32.'
      },
      {
        name: 'covariance',
        type: 'readonly GPUPredictionCovariance[]',
        required: true,
        description: 'One model per threshold with positive finite float32 total sill.'
      },
      {
        name: 'neighborCount',
        type: 'number',
        default: '16',
        description: '1–32 nearest usable samples.'
      },
      {
        name: 'output',
        type: 'GPUIndicatorKrigingOutput',
        required: true,
        description: 'Three disjoint query-major views with one word per query and threshold.'
      }
    ],
    outputs: [
      {
        name: 'rawProbabilities',
        type: F32,
        description: 'Raw cumulative estimates. NaN on failure.'
      },
      {
        name: 'values',
        type: F32,
        description: 'Bounded nondecreasing CDF. Strict exceedance is one minus this value.'
      },
      {
        name: 'validity',
        type: U32,
        description: 'One for a finite successful solve, zero on failure.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUIndicatorKriging} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'indicator-kriging'});
// Input and output variables are packed graph views.
// Each output holds two words per query. Use a separate buffer for values.
graph.add(new GPUIndicatorKriging({
  positions, observations, queries,
  thresholds: [0, 1],
  covariance: [
    {model: 'spherical', sill: 1, range: 0.2},
    {model: 'spherical', sill: 1, range: 2}
  ],
  neighborCount: 3,
  output: {rawProbabilities, values, validity}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'interpolation',
      seed: 9212,
      caption: 'Corrected exceedance of 1. Hover to compare raw and corrected estimates.'
    },
    related: ['local-kriging', 'kriging', 'conditional-gaussian-simulation'],
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'experimental'
  },
  {
    id: 'kriging-variance-reduction',
    symbol: 'GPUKrigingVarianceReduction',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Kriging variance reduction',
    summary:
      'Ranks and selects measurement sites by how much they reduce simple-kriging uncertainty.',
    explanation:
      'Use it to plan a small set of new planar measurements where predictions are uncertain. Each pick reduces summed latent variance over a fixed target list, and the remaining gains are recomputed. Unresolved float32 conditioning or rankings clear validity, and extreme noise-to-signal ratios can be rejected.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['interpolate', 'model'],
    domains: ['spatial-statistics'],
    params: [
      {
        name: 'observationPositions',
        type: F32X2,
        required: true,
        description: 'Existing sites, up to 32.'
      },
      {
        name: 'candidatePositions',
        type: F32X2,
        required: true,
        description: 'Candidate sites, 1–128.'
      },
      {
        name: 'targetPositions',
        type: F32X2,
        required: true,
        description: 'Equally weighted prediction sites, 1–256.'
      },
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'Packed covariance and measurement error variance.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Pick budget, 0 to the lesser of candidate count and 32.'
      },
      {
        name: 'output',
        type: 'GPUKrigingVarianceReductionOutput',
        required: true,
        description: 'Caller-owned gain, selection, validity and status views.'
      }
    ],
    outputs: [
      {name: 'varianceReduction', type: F32, description: 'Initial gain per candidate.'},
      {name: 'selectedCandidateRows', type: U32, description: 'Candidate rows in pick order.'},
      {name: 'selectedVarianceReduction', type: F32, description: 'Marginal gain per pick.'},
      {name: 'validity', type: U32, description: 'One on numerical success.'},
      {
        name: 'status',
        type: 'GPUKrigingVarianceReductionStatus',
        description: 'Pick count, convergence and budget exhaustion.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {
  GPUKrigingVarianceReduction, GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH,
  getGPUKrigingVarianceReductionParameterValues
} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device);
const parameters = new GPUParameterBuffer(device, {
  id: 'design-parameters', format: 'float32', length: GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH,
  values: getGPUKrigingVarianceReductionParameterValues({model: 'gaussian', range: 0.32, sill: 1}, 0.1)
});
// Positions and output fields are caller-owned graph views.
graph.add(new GPUKrigingVarianceReduction({
  observationPositions, candidatePositions, targetPositions,
  parameters: parameters.importToGraph(graph), maximumIterations: 3,
  output: {varianceReduction, selectedCandidateRows, selectedVarianceReduction, validity,
    status: {iterationCount, converged, iterationLimitReached}}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'points',
      seed: 9211,
      caption: 'Color shows initial gain; rings mark selected measurement sites.'
    },
    related: ['kriging', 'local-kriging', 'spatial-balanced-sample'],
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'partial'
  },
  {
    id: 'kriging-mutual-information',
    symbol: 'GPUKrigingMutualInformation',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Kriging mutual information',
    summary: 'Greedily selects measurements that reveal the most about latent prediction targets.',
    explanation:
      'Use it to choose new measurements for a fixed set of planar targets. Each pick recomputes the gains in nats given the information already supplied by earlier picks. Repeated target coordinates count once.',
    interpretation: {
      summary:
        'Candidate scores show initial gain. The selected rows carry the updated gain at each pick.',
      cautions: [
        {
          text: 'Independent measurement noise can make repeat measurements informative. Exact noiseless revelation of a still-random target has infinite gain.'
        },
        {
          text: 'Unresolved float32 pivots clear validity. Near ties and near-singular targets can differ from the float64 host form.'
        },
        {
          text: 'The GPU declares at most 199 commands. Its two largest scratch bindings are 692,224 bytes for joint covariance and 262,144 bytes for the target factor.'
        },
        {
          text: 'The host form caps combined covariance and factor storage at 4,194,304 float64 elements and estimated work at 67,108,864 element operations.'
        }
      ]
    },
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['interpolate', 'model'],
    domains: ['spatial-statistics'],
    params: [
      {
        name: 'observationPositions',
        type: F32X2,
        required: true,
        description: 'Existing planar sites, 0–32.'
      },
      {
        name: 'candidatePositions',
        type: F32X2,
        required: true,
        description: 'Prospective planar measurement sites, 1–128.'
      },
      {
        name: 'targetPositions',
        type: F32X2,
        required: true,
        description:
          'Planar latent prediction sites, 1–256. Positions use the covariance range units.'
      },
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'Eight float32 values encoding covariance and independent measurement error.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Pick budget, 0 to the lesser of the candidate count and 32.'
      },
      {
        name: 'output',
        type: 'GPUKrigingMutualInformationOutput',
        required: true,
        description: 'Caller-owned score, selection, validity and status views.'
      }
    ],
    outputs: [
      {name: 'mutualInformation', type: F32, description: 'Initial gain in nats per candidate.'},
      {
        name: 'selectedCandidateRows',
        type: U32,
        description: 'Zero-based candidate rows in pick order, with 0xffffffff for unused slots.'
      },
      {
        name: 'selectedMutualInformation',
        type: F32,
        description: 'Marginal gain in nats per pick, with NaN for unused slots.'
      },
      {name: 'validity', type: U32, description: 'One on numerical success.'},
      {
        name: 'status',
        type: 'GPUKrigingMutualInformationStatus',
        description: 'Pick count, convergence and budget exhaustion.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {
  GPUKrigingMutualInformation, GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH,
  getGPUKrigingMutualInformationParameterValues
} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device);
const parameters = new GPUParameterBuffer(device, {
  id: 'information-parameters',
  format: 'float32',
  length: GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH,
  values: getGPUKrigingMutualInformationParameterValues(
    {model: 'spherical', range: 0.34, sill: 1}, 0.15
  )
});
// Import the positions and output views into graph before adding the producer.
graph.add(new GPUKrigingMutualInformation({
  observationPositions, candidatePositions, targetPositions,
  parameters: parameters.importToGraph(graph), maximumIterations: 3,
  output: {mutualInformation, selectedCandidateRows, selectedMutualInformation, validity,
    status: {iterationCount, converged, iterationLimitReached}}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'points',
      seed: 9211,
      caption: 'Color shows initial gain in nats. Rings mark greedy picks.'
    },
    related: ['kriging-variance-reduction', 'kriging', 'local-kriging'],
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'partial'
  },
  {
    id: 'conditional-gaussian-simulation',
    symbol: 'GPUConditionalGaussianSimulation',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Conditional Gaussian simulation',
    summary: 'Draws equally likely surfaces that honor the samples and a covariance model.',
    explanation:
      'Use it to carry spatial uncertainty into downstream results: run many replicates and summarize. Each replicate is an exact joint draw conditioned on the observations, seeded for repeatability. Output includes per-query mean and variance.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['simulate', 'interpolate'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Sample locations.'},
      {
        name: 'observations',
        type: F32X4,
        required: true,
        description: 'Rows of [value, error variance, reserved, validity].'
      },
      {name: 'queries', type: F32X2, required: true, description: 'Locations to simulate.'},
      {
        name: 'covariance',
        type: 'GPUPredictionCovariance',
        required: true,
        description: 'Model, range, sill and nugget.'
      },
      {name: 'seed', type: 'number', required: true, description: 'Random seed.'},
      {
        name: 'replicateCount',
        type: 'number',
        required: true,
        description: 'Realizations to draw.'
      },
      {name: 'mean', type: 'number', description: 'Known process mean.'},
      {
        name: 'reusePreparation',
        type: 'boolean',
        description: 'Reuse the factorization across calls.'
      }
    ],
    outputs: [
      {name: 'values', type: F32, description: 'Simulated value per replicate and query.'},
      {name: 'moments', type: F32X2, description: 'Mean and variance across replicates.'},
      {name: 'status', type: U32, description: 'Solve status.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUConditionalGaussianSimulation} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'simulation'});
// positions, observations, queries, outputs: graph views
graph.add(
  new GPUConditionalGaussianSimulation({
    positions,
    observations,
    queries,
    covariance: {model: 'gaussian', range: 800, sill: 1, nugget: 0},
    mean: 0,
    seed: 2024,
    replicateCount: 32,
    output: {values, moments, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'interpolation',
      seed: 9211,
      caption: 'One of many surfaces consistent with the data.'
    },
    related: ['kriging', 'local-kriging'],
    lensScenario: 'gpu-spatial-analysis.conditional-gaussian-simulation',
    reference: 'api/gpu-spatial-analysis/interpolation-expansion',
    maturity: 'stable'
  },
  {
    id: 'local-rbf',
    symbol: 'GPULocalRBF',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Local radial basis functions',
    summary: 'Interpolates scattered values with local radial basis functions at query points.',
    explanation:
      'Best for smooth surfaces through exact or lightly smoothed samples when no variogram is available. Each query fits a small RBF system with a gaussian, thin-plate or polynomial kernel. Smoothing relaxes the exact fit.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['interpolate'],
    domains: ['spatial-statistics', 'three-d'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Sample locations.'},
      {name: 'values', type: F32, required: true, description: 'Sample values.'},
      {name: 'queries', type: F32X2, required: true, description: 'Prediction locations.'},
      {
        name: 'kernel',
        type: "'gaussian' | 'thin-plate-spline' | 'cubic' | 'linear' | 'quintic'",
        description: 'Basis function.'
      },
      {name: 'degree', type: '-1 | 0 | 1 | 2', description: 'Polynomial trend degree.'},
      {name: 'epsilon', type: 'number', description: 'Kernel shape parameter.'},
      {name: 'smoothing', type: 'number', description: 'Regularization; 0 interpolates exactly.'},
      {name: 'neighborCount', type: 'number', description: 'Nearest samples per query.'}
    ],
    outputs: [
      {name: 'values', type: F32X4, description: 'Prediction and related terms per query.'},
      {name: 'status', type: U32, description: 'Per-query solve status.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPULocalRBF} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'rbf'});
// positions, values, queries, outputs: graph views
graph.add(
  new GPULocalRBF({
    positions,
    values,
    queries,
    kernel: 'thin-plate-spline',
    degree: 1,
    smoothing: 0.01,
    neighborCount: 24,
    output: {values: predictions, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'interpolation',
      seed: 9212,
      caption: 'Smooth surface fit through the sample points.'
    },
    related: ['local-kriging', 'natural-neighbor', 'inverse-distance-weighting'],
    lensScenario: 'gpu-spatial-analysis.local-rbf',
    reference: 'api/gpu-spatial-analysis/interpolation-expansion',
    maturity: 'stable'
  },
  {
    id: 'global-rbf',
    symbol: 'GPUGlobalRBF',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Global radial basis interpolation',
    summary:
      'Fits one radial basis function to scattered observations and predicts at planar query points.',
    explanation:
      'Use a shared fit across a small set of sample sites. The GPU fits all usable observations with one positive-definite kernel system. Increasing smoothing reduces the influence of individual observations.',
    interpretation: {
      summary: 'The raster shows predictions from the same fitted model at every cell center.',
      cautions: [
        {text: 'The fit accepts at most 1,024 allocated samples and uses quadratic scratch.'},
        {
          text: 'Predictions at the iteration limit use the last iterate. The convergence flag reports the recursive solver residual.'
        },
        {
          text: 'An inverse-kernel basis that rounds to zero at a usable center invalidates that query.'
        }
      ]
    },
    dataTypes: {input: ['points', 'table'], output: ['table']},
    useCases: ['interpolate', 'model'],
    domains: ['spatial-statistics'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Planar sample locations.'},
      {name: 'values', type: F32, required: true, description: 'One observation per sample.'},
      {name: 'queries', type: F32X2, required: true, description: 'Planar prediction locations.'},
      {name: 'mask', type: U32, description: 'Nonzero includes the sample if its data are finite.'},
      {
        name: 'kernel',
        type: 'GPUGlobalRBFKernel',
        default: "'gaussian'",
        description: 'Gaussian, inverse multiquadric or inverse quadratic basis.'
      },
      {
        name: 'parameters',
        type: F32,
        default: '[1, 0]',
        description: 'Live [epsilon, smoothing] packed by getGPUGlobalRBFParameterValues.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'PCG iteration budget from 1 to 128.'
      },
      {
        name: 'output',
        type: 'GPUGlobalRBFOutput',
        required: true,
        description: 'Caller-owned prediction, validity and solver status views.'
      }
    ],
    outputs: [
      {name: 'values', type: F32, description: 'One prediction per query, or NaN if invalid.'},
      {name: 'validity', type: U32, description: 'One per finite, usable prediction.'},
      {
        name: 'status',
        type: "GPUGlobalRBFOutput['status']",
        description: 'Fit code, complete, converged and iterationLimitReached.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUGlobalRBF, GPU_GLOBAL_RBF_PARAMETER_LENGTH, getGPUGlobalRBFParameterValues} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'global-rbf'});
const parameterBuffer = new GPUParameterBuffer(device, {
  id: 'global-rbf-parameters',
  format: 'float32',
  length: GPU_GLOBAL_RBF_PARAMETER_LENGTH,
  values: getGPUGlobalRBFParameterValues({epsilon: 4, smoothing: 0.2})
});
// positions, observations, queries, predictions and validity are graph views.
// status holds one-row uint32 code, complete, converged and iterationLimitReached views.
graph.add(
  new GPUGlobalRBF({
    positions,
    values: observations,
    queries,
    parameters: parameterBuffer.importToGraph(graph),
    output: {values: predictions, validity, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'interpolation',
      seed: 9214,
      caption: 'One Gaussian surface fitted to six synthetic observations.'
    },
    related: ['local-rbf', 'local-kriging', 'natural-neighbor'],
    reference: 'api/gpu-spatial-analysis/interpolation-expansion',
    maturity: 'partial'
  },
  {
    id: 'global-kriging',
    symbol: 'GPUGlobalKriging',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Global covariance kriging',
    summary: 'Predicts point values from one spherical covariance fit with a known mean.',
    explanation:
      'Use one joint fit for planar observations with independent error variances. The spherical range sets where covariance falls to zero. Beyond all sample support the prediction returns to the supplied mean.',
    interpretation: {
      summary:
        'The raster shows latent predictions from the same fitted system at every cell center.',
      cautions: [
        {
          text: 'Limits are 2,048 sample rows, 4,096 query rows, 131,072 directed candidates per relation and 128 PCG rounds. Device binding limits apply.'
        },
        {
          text: 'The range is 2⁻³² to 2⁶⁰ in native planar units. Included sample coordinates are bounded by ±2⁶⁰ per axis. Sill plus nugget must give a positive normal float32 variance.'
        },
        {
          text: 'Either pair budget overflowing withholds predictions. Detected precision loss in centering or observation error also withholds them.'
        },
        {
          text: 'Check both residual and convergence before using a last-iterate prediction. The squared residual budget excludes float32 values in [2⁶³, 1e21).'
        },
        {text: 'This fit assumes a known mean and returns point means.'}
      ]
    },
    dataTypes: {input: ['points', 'table'], output: ['table']},
    useCases: ['interpolate', 'model'],
    domains: ['spatial-statistics'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Native planar sample points.'},
      {
        name: 'observations',
        type: F32X2,
        required: true,
        description: 'One pair of observed value and independent error variance per sample.'
      },
      {
        name: 'queries',
        type: F32X2,
        required: true,
        description: 'Native planar prediction points.'
      },
      {
        name: 'parameters',
        type: F32,
        description: 'Eight live words for covariance and mean, or supply the model as props.'
      },
      {
        name: 'samplePairCapacity',
        type: 'number',
        required: true,
        description: 'Directed training candidates, excluding the diagonal. Range 1–131,072.'
      },
      {
        name: 'queryPairCapacity',
        type: 'number',
        required: true,
        description: 'Directed prediction candidates, from 1 to 131,072.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'PCG iteration budget from 1 to 128.'
      },
      {
        name: 'toleranceSquared',
        type: 'number',
        default: '1e-12',
        description: 'Absolute squared residual budget for convergence.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {name: 'values', type: F32, description: 'One latent prediction per query, or NaN.'},
      {name: 'validity', type: U32, description: 'One for a finite, usable query prediction.'},
      {
        name: 'residualSquared',
        type: F32,
        description: 'One independently recomputed squared residual, or NaN.'
      },
      {
        name: 'status',
        type: "GPUGlobalKrigingOutput['status']",
        description: 'Code, complete, converged, iterationLimitReached and candidateOverflow.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUGlobalKriging} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'global-kriging'});
// Supply packed graph views and a one-row uint32 view for each status field.
graph.add(
  new GPUGlobalKriging({
    positions,
    observations,
    queries,
    covariance: {model: 'spherical', range: 2, sill: 2, nugget: 0.5},
    mean: 3,
    samplePairCapacity: 128,
    queryPairCapacity: 512,
    toleranceSquared: 1e-8,
    output: {values: predictions, validity, residualSquared, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'interpolation',
      seed: 9251,
      caption: 'One spherical covariance fit across six synthetic sites.'
    },
    related: ['local-kriging', 'global-rbf', 'conditional-gaussian-simulation'],
    reference: 'api/gpu-spatial-analysis/interpolation-expansion',
    maturity: 'partial'
  },
  {
    id: 'natural-neighbor',
    symbol: 'GPUNaturalNeighbor',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Natural neighbor',
    summary:
      'Interpolates at query points using Voronoi-area (Sibson) weights of neighboring samples.',
    explanation:
      'Best for a parameter-free surface that adapts to uneven sample spacing. Weights come from how much of each sample’s Voronoi cell a new point would steal. Results stay inside the data range.',
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['interpolate'],
    domains: ['spatial-statistics', 'hydrology'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Sample locations.'},
      {name: 'values', type: F32, required: true, description: 'Sample values.'},
      {name: 'queries', type: F32X2, required: true, description: 'Prediction locations.'},
      {name: 'triangles', type: U32, description: 'Precomputed Delaunay triangles.'},
      {name: 'queryTriangles', type: U32, description: 'Containing triangle per query.'},
      {
        name: 'maximumVertexCount',
        type: 'number',
        description: 'Capacity for the internal triangulation.'
      },
      {
        name: 'maximumNeighborCount',
        default: '32',
        type: 'number',
        description: 'Compile-time neighbor cap.'
      },
      {name: 'output', type: '{values}', required: true, description: 'Destination views.'}
    ],
    outputs: [
      {name: 'values', type: F32X4, description: 'Prediction and related terms per query.'},
      {name: 'status', type: U32, description: 'Per-query status.'},
      {
        name: 'weights',
        type: "GraphDataView<'float32' | 'float32x2'>",
        description: 'Optional neighbor weights.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUNaturalNeighbor} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'natural-neighbor'});
// positions, values, queries, outputs: graph views
graph.add(
  new GPUNaturalNeighbor({
    positions,
    values,
    queries,
    maximumNeighborCount: 32,
    output: {values: predictions, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'tessellation',
      seed: 9213,
      caption: 'Each sample owns a Voronoi cell; queries blend neighbors.'
    },
    related: ['inverse-distance-weighting', 'local-rbf', 'kriging'],
    lensScenario: 'gpu-spatial-analysis.natural-neighbor',
    reference: 'api/gpu-spatial-analysis/interpolation-expansion',
    maturity: 'stable'
  },
  {
    id: 'tin-grid',
    symbol: 'GPUTINGrid',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Delaunay TIN gridding',
    summary:
      'Samples a Delaunay surface at raster cell centers and marks cells with valid coverage.',
    explanation:
      'Barycentric weights blend the three source values in the triangle covering each cell center. Use one certified, ungrouped planar triangulation in the grid’s coordinate frame. Hull exterior stays invalid.',
    interpretation: {
      summary: 'The band carries a float32 value and a coverage mask for each cell.',
      cautions: [
        {
          text: 'Caps are 1,048,576 point rows, 65,536 triangle slots and 4,194,304 cells. The candidate binding reaches 64 MiB and device limits still apply.'
        },
        {
          text: 'Cells can visit up to 131,071 BVH nodes. Coordinates must be normal float32 or zero. Affine edge products spanning more than 180 exponent bits or unsafe height scaling can leave cells unresolved.'
        },
        {
          text: 'Check the completeness status before using the full band. Constrained breaklines and large-domain paging remain open.'
        }
      ]
    },
    dataTypes: {input: ['points'], output: ['raster', 'terrain']},
    useCases: ['interpolate'],
    domains: ['spatial-statistics', 'hydrology'],
    params: [
      {name: 'grid', type: GRID, required: true, description: 'Affine raster metadata.'},
      {name: 'parameters', type: F32, required: true, description: 'Eight packed affine words.'},
      {
        name: 'positions',
        type: F32X2,
        required: true,
        description: 'Original planar Delaunay sites.'
      },
      {
        name: 'values',
        type: F32,
        required: true,
        description: 'One scalar per original point row.'
      },
      {
        name: 'triangulation',
        type: 'GPUDelaunayTessellationOutput',
        required: true,
        description: 'Live ungrouped triangles and upstream completeness evidence.'
      },
      {
        name: 'output',
        type: 'GPUTINGridOutput',
        required: true,
        description: 'Caller-owned outputs.'
      }
    ],
    outputs: [
      {name: 'values', type: F32, description: 'Row-major samples, with NaN for invalid cells.'},
      {name: 'validity', type: U32, description: 'One for a usable sample and zero otherwise.'},
      {
        name: 'status',
        type: 'GPUTINGridStatus',
        description: 'Four scalar completeness and loss fields.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUDelaunayTessellation, GPUTINGrid} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'tin-grid'});
// Provide packed views on graph, with parameters populated by getGPUTINGridParameterValues(grid).
graph.add(new GPUDelaunayTessellation({positions, output: triangulation}));
const gridder = new GPUTINGrid({grid, parameters, positions, values, triangulation, output});
graph.add(gridder);
// gridder.band provides the masked raster output.
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'raster',
      seed: 9213,
      caption: 'Two triangles interpolate a crease and leave the hull exterior empty.'
    },
    related: ['delaunay-tessellation', 'natural-neighbor', 'inverse-distance-weighting'],
    reference: 'api/gpu-spatial-analysis/interpolation-expansion',
    maturity: 'partial'
  },
  {
    id: 'focal-statistics',
    symbol: 'GPUFocalStatistics',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Focal statistics',
    summary:
      'Computes moving-window mean, min, max, range, deviation and count for every raster cell.',
    explanation:
      'Use it to smooth rasters, find local relief or fill gaps. The window is a square or circle up to radius 64; nodata cells are skipped. Radius and shape are parameters, so they change without recompiling.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['summarize', 'transform'],
    domains: ['remote-sensing', 'hydrology'],
    params: [
      {name: 'values', type: F32, required: true, description: 'Row-major raster; NaN is nodata.'},
      {name: 'grid', type: GRID, required: true, description: 'Raster dimensions and affine.'},
      {
        name: 'maximumRadius',
        type: 'number',
        required: true,
        description: 'Compile-time radius cap, at most 64.'
      },
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'Radius, shape and minimum count.'
      },
      {name: 'validity', type: U32, description: 'Zero marks nodata.'},
      {name: 'noDataValue', type: 'number', description: 'Sentinel treated as nodata.'},
      {
        name: 'output',
        type: 'GPUFocalStatisticsOutput',
        required: true,
        description: 'Any non-empty subset of statistics.'
      }
    ],
    outputs: [
      {name: 'mean', type: F32, description: 'Window mean per cell.'},
      {name: 'standardDeviation', type: F32, description: 'Window deviation per cell.'},
      {name: 'min / max / range / sum', type: F32, description: 'Other window statistics.'},
      {name: 'counts', type: U32, description: 'Valid cells in each window.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUFocalStatistics, GPU_FOCAL_STATISTICS_PARAMETER_LENGTH, getGPUFocalStatisticsParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'focal'});
const parameters = new GPUParameterBuffer(device, {
  id: 'focal-parameters', format: 'float32', length: GPU_FOCAL_STATISTICS_PARAMETER_LENGTH,
  values: getGPUFocalStatisticsParameterValues({radius: 3, shape: 'circle', minimumCount: 5})
});
// raster values, grid metadata, outputs: graph views and GPURasterMetadata
graph.add(new GPUFocalStatistics({
  values: raster, noDataValue: -9999, grid, maximumRadius: 16,
  parameters: parameters.importToGraph(graph),
  output: {mean, standardDeviation, counts}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'raster', seed: 9214, caption: 'A circular window slides over every cell.'},
    related: ['zonal-statistics', 'kernel-density'],
    lensScenario: 'gpu-spatial-analysis.focal-statistics',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'areal-interpolation',
    symbol: 'GPUArealInterpolation',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Areal interpolation',
    summary: 'Transfers values between two zone systems by overlap area, extensive or intensive.',
    explanation:
      'Moves census counts or rates onto new boundaries. Both zone sets are rasterized on a fine grid, and each source-target pair gets an area share. Optional `cellWeights` make it dasymetric.',
    dataTypes: {input: ['polygons', 'raster'], output: ['spatial-weights']},
    useCases: ['relate', 'summarize'],
    domains: ['demographics', 'urban'],
    params: [
      {name: 'grid', type: GRID, required: true, description: 'Fine common raster.'},
      {name: 'sourceZones', type: U32, required: true, description: 'Source zone id per cell.'},
      {name: 'targetZones', type: U32, required: true, description: 'Target zone id per cell.'},
      {
        name: 'sourceZoneCount',
        type: 'number',
        required: true,
        description: 'Number of source zones.'
      },
      {
        name: 'targetZoneCount',
        type: 'number',
        required: true,
        description: 'Number of target zones.'
      },
      {name: 'cellWeights', type: F32, description: 'Ancillary weight per cell (dasymetric).'},
      {
        name: 'mode',
        type: "'extensive' | 'intensive'",
        description: 'Sum-preserving or average-preserving.'
      },
      {
        name: 'output',
        type: 'GPUArealInterpolationOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {
        name: 'weights',
        type: 'GPUSpatialWeights',
        description: 'Source-to-target share matrix; apply with GPUSpatialLag.'
      },
      {name: 'status', type: 'GPUOverflowStatusPort', description: 'Overflow and invalid counts.'},
      {name: 'categoryShares', type: F32, description: 'Optional per-category shares.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUArealInterpolation, GPUSpatialLag} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'areal'});
// zone rasters, weights buffers, outputs: graph views; grid is GPURasterMetadata
graph.add(new GPUArealInterpolation({
  grid, sourceZones, targetZones, sourceZoneCount: 120, targetZoneCount: 48,
  mode: 'extensive',
  output: {weights: {offsets, neighbors, weights}, status: {overflow}}
}));
graph.add(new GPUSpatialLag({
  weights: {offsets, neighbors, weights, status: {overflow}},
  values: populationBySource,
  output: populationByTarget
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygon-overlay',
      seed: 9215,
      caption: 'Source zones re-aggregated onto target zones.'
    },
    related: ['pycnophylactic', 'zonal-statistics'],
    lensScenario: 'gpu-spatial-analysis.areal-interpolation',
    reference: 'api/gpu-spatial-analysis/operators-accessibility',
    maturity: 'stable'
  },
  {
    id: 'pycnophylactic',
    symbol: 'GPUPycnophylacticInterpolation',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Pycnophylactic interpolation',
    summary:
      'Smooths zone totals into a continuous density surface that preserves each zone’s total.',
    explanation:
      'Turns polygon counts into a surface without sharp zone jumps (Tobler 1979). It alternates neighbor smoothing with a mass correction until the change drops below `tolerance`. The result sums back to each zone total.',
    dataTypes: {input: ['polygons', 'table'], output: ['raster']},
    useCases: ['interpolate', 'transform'],
    domains: ['demographics', 'urban'],
    params: [
      {name: 'grid', type: GRID, required: true, description: 'Output raster.'},
      {name: 'zones', type: U32, required: true, description: 'Zone id per cell.'},
      {name: 'zoneCount', type: 'number', required: true, description: 'Number of zones.'},
      {name: 'totals', type: F32, required: true, description: 'Value to preserve per zone.'},
      {name: 'maximumIterations', type: 'number', required: true, description: 'Iteration cap.'},
      {name: 'tolerance', type: F32, description: 'Convergence threshold.'},
      {name: 'kernel', type: "'rook' | 'box'", description: 'Smoothing neighborhood.'},
      {
        name: 'output',
        type: 'GPUPycnophylacticInterpolationOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'mass', type: F32, description: 'Mass per cell; sums to each zone total.'},
      {name: 'density', type: F32, description: 'Optional mass per unit area.'},
      {
        name: 'status',
        type: '{converged?, iterationCount?}',
        description: 'Optional convergence info.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUPycnophylacticInterpolation} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'pycno'});
// zones, totals, tolerance, outputs: graph views; grid is GPURasterMetadata
graph.add(
  new GPUPycnophylacticInterpolation({
    grid,
    zones,
    zoneCount: 64,
    totals: populationByZone,
    maximumIterations: 200,
    tolerance,
    kernel: 'rook',
    output: {mass, density, status: {converged, iterationCount}}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'density-surface',
      seed: 9216,
      caption: 'Zone totals relaxed into a smooth, mass-true surface.'
    },
    related: ['areal-interpolation', 'kernel-density'],
    lensScenario: 'gpu-spatial-analysis.pycnophylactic',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },
  // ---------------------------------------------------------------- point processes and sampling
  {
    id: 'inhomogeneous-point-pattern',
    symbol: 'GPUInhomogeneousPointPattern',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Inhomogeneous point pattern',
    summary:
      'Estimates intensity, K and pair correlation for a point pattern with varying density.',
    explanation:
      'Tests clustering while accounting for varying background density using supplied or estimated intensity. Polygon corrections include border, translation and isotropic. Isotropic arc weights can be unresolved, and annular pair correlation can fail even when K is valid.',
    dataTypes: {input: ['points', 'polygons'], output: ['table']},
    useCases: ['find-patterns', 'model'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Event locations.'},
      {
        name: 'studyWindow',
        type: 'GPUPolygonStudyWindow',
        required: true,
        description: 'Polygon observation window.'
      },
      {
        name: 'radii',
        type: F32,
        required: true,
        description: 'Distances at which K and g are evaluated.'
      },
      {
        name: 'suppliedIntensity',
        type: F32,
        description: 'Intensity per point; skips the kernel estimate.'
      },
      {name: 'bandwidth', type: 'number', description: 'Kernel bandwidth for intensity.'},
      {
        name: 'edgeCorrection',
        default: "'border'",
        type: "'border' | 'translation' | 'isotropic'",
        description: 'Isotropic uses the fraction of the pair circle inside the window.'
      },
      {
        name: 'selfContribution',
        default: "'exclude'",
        type: "'exclude' | 'include'",
        description: 'Whether a point counts toward its own intensity.'
      },
      {name: 'output', type: '{intensity}', required: true, description: 'Destination views.'}
    ],
    outputs: [
      {name: 'intensity', type: F32, description: 'Intensity at each point.'},
      {name: 'k', type: F32, description: 'Inhomogeneous K at each radius.'},
      {name: 'pairCorrelation', type: F32, description: 'Pair correlation g at each radius.'},
      {name: 'status', type: U32, description: 'Per radius. Code 5 means K is valid and g is NaN.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUInhomogeneousPointPattern} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'kinhom'});
// positions, studyWindow, radii, outputs: graph views and window geometry
graph.add(
  new GPUInhomogeneousPointPattern({
    positions,
    studyWindow,
    radii,
    bandwidth: 500,
    edgeCorrection: 'translation',
    selfContribution: 'exclude',
    output: {intensity, k, pairCorrelation, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'point-clusters',
      seed: 9217,
      caption: 'Clustering measured against a changing background.'
    },
    related: ['point-pattern-envelope', 'kernel-density'],
    lensScenario: 'gpu-spatial-analysis.inhomogeneous-point-pattern',
    reference: 'api/gpu-spatial-analysis/point-process',
    maturity: 'stable'
  },
  {
    id: 'point-pattern-envelope',
    symbol: 'GPUPointPatternEnvelope',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Point pattern envelope',
    summary: 'Builds simulation envelopes and a Monte Carlo p-value for a point pattern function.',
    explanation:
      'Compares an observed K or g curve with exchangeable simulations in a global deviation or extreme-rank test. Extreme-rank length compares full rank vectors and retains identical vectors as ties. State the null model and how parameters were fitted.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'find-patterns'],
    domains: ['spatial-statistics', 'ecology'],
    params: [
      {
        name: 'observed',
        type: F32,
        required: true,
        description: 'Observed function values per radius.'
      },
      {
        name: 'simulations',
        type: F32,
        required: true,
        description: 'Simulated values, replicate-major.'
      },
      {
        name: 'reference',
        type: F32,
        description: 'Fixed reference for deviation tests.'
      },
      {
        name: 'integrationWeights',
        type: F32,
        description: 'Positive quadrature weights for integrated squared deviation.'
      },
      {
        name: 'simulationCount',
        type: 'number',
        description: 'Optional replicate count; inferred from the view lengths.'
      },
      {
        name: 'statistic',
        type: "'maximum-deviation' | 'integrated-squared-deviation' | 'extreme-rank'",
        description: 'Global test statistic.'
      },
      {
        name: 'rankTieBreaker',
        type: "'extreme-rank-length'",
        description: 'Compare sorted two-sided midrank vectors for extreme-rank tests.'
      },
      {
        name: 'nullModel',
        type: 'string',
        required: true,
        description: 'Label of the simulated null.'
      }
    ],
    moreRequired: ['fittedParameters'],
    outputs: [
      {name: 'lower', type: F32, description: 'Lower envelope per radius.'},
      {name: 'upper', type: F32, description: 'Upper envelope per radius.'},
      {name: 'statistics', type: F32, description: 'Global statistics for observed and simulated.'},
      {name: 'pValueInterval', type: F32, description: 'Optional Monte Carlo p-value bounds.'},
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: '0 valid, 1 invalid or nonfinite curve.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUPointPatternEnvelope} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'envelope'});
// observed, simulations (99 x radii), reference, weights, outputs: graph views
graph.add(
  new GPUPointPatternEnvelope({
    observed,
    simulations,
    reference,
    integrationWeights,
    simulationCount: 99,
    rank: 5,
    nullModel: 'complete spatial randomness',
    fittedParameters: 'none',
    output: {lower, upper, statistics, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'regression',
      seed: 9218,
      caption: 'Observed curve against the simulated band.'
    },
    related: ['inhomogeneous-point-pattern'],
    lensScenario: 'gpu-spatial-analysis.point-pattern-envelope',
    reference: 'api/gpu-spatial-analysis/point-process',
    maturity: 'stable'
  },
  {
    id: 'continuous-spatial-sample',
    symbol: 'GPUContinuousSpatialSample',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Continuous spatial sample',
    summary:
      'Draws a well-spread random sample of sites on a line or in an area, with design weights.',
    explanation:
      'Picks field sites that cover a region evenly yet randomly. Candidates are accepted in waves when they respect a minimum `spacing`. Each site carries a design weight for unbiased estimates.',
    dataTypes: {input: ['lines', 'polygons'], output: ['points']},
    useCases: ['simulate', 'summarize'],
    domains: ['ecology', 'spatial-statistics'],
    params: [
      {
        name: 'frame',
        type: 'GPUContinuousSpatialFrame',
        required: true,
        description: 'Line or area to sample.'
      },
      {
        name: 'spacing',
        type: 'number',
        required: true,
        description: 'Minimum distance between sites.'
      },
      {name: 'seed', type: 'number', required: true, description: 'Random seed.'},
      {name: 'capacity', type: 'number', required: true, description: 'Maximum sites returned.'},
      {name: 'replicate', type: 'number', description: 'Independent replicate index.'},
      {name: 'waves', type: 'number', description: 'Candidate rounds.'},
      {
        name: 'maximumCandidates',
        default: '65536',
        type: 'number',
        description: 'Candidate cap per wave.'
      },
      {name: 'output', type: '{positions}', required: true, description: 'Destination views.'}
    ],
    outputs: [
      {name: 'positions', type: F32X2, description: 'Selected sites.'},
      {name: 'designWeights', type: F32, description: 'Inverse inclusion weight per site.'},
      {name: 'provenance', type: U32X4, description: 'How each site was drawn.'},
      {name: 'status', type: U32X4, description: 'Completeness counters.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUContinuousSpatialSample} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'sites'});
// frame polygon/line vertices and outputs are graph views
graph.add(
  new GPUContinuousSpatialSample({
    frame: {type: 'area', positions: boundary, bounds: [x0, y0, x1, y1]},
    spacing: 250,
    seed: 11,
    capacity: 200,
    output: {positions: sites, designWeights, provenance, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'points', seed: 9219, caption: 'Random yet evenly spread sample sites.'},
    related: ['spatial-balanced-sample', 'random-points-in-polygon'],
    lensScenario: 'gpu-spatial-analysis.continuous-spatial-sample',
    reference: 'api/gpu-spatial-analysis/point-process',
    maturity: 'stable'
  },
  {
    id: 'continuous-survey-response',
    symbol: 'GPUContinuousSurveyResponse',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Continuous survey reserve substitution',
    summary: 'Fills survey response shortfalls with ordered reserves from the same stratum.',
    explanation:
      'Keeps responding primary sites, then fills each stratum from reserves in draw order. The GPU supports up to 1024 total slots and 64 strata, with output capacity from 1 to the input stride. For finite inference, supply marginal probabilities for the actual response policy, including reserve exhaustion.',
    interpretation: {
      summary: 'Use the returned source rows to gather original positions and provenance.',
      cautions: [
        {
          text: 'The first unusable wave stops selection. Check unresolvedCount and inputIncomplete.'
        },
        {
          text: 'Finite marginals come from the caller. Continuous-frame GRTS variance remains open.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['ecology', 'spatial-statistics'],
    params: [
      {name: 'waves', type: 'number', required: true, description: 'Primary plus reserve waves.'},
      {
        name: 'capacity',
        type: 'number',
        required: true,
        description: 'Input slots per wave. The product with waves is at most 1024.'
      },
      {
        name: 'stratumCount',
        type: 'number',
        required: true,
        description: 'Number of dense stratum IDs, from 1 to 64.'
      },
      {
        name: 'provenance',
        type: U32X4,
        required: true,
        description: 'Unmodified sampler provenance in wave order.'
      },
      {name: 'waveStatus', type: U32X4, required: true, description: 'Sampler status per wave.'},
      {name: 'mask', type: U32, required: true, description: 'Nonzero for a responding site.'},
      {name: 'frameIds', type: U32, description: 'Optional stable finite-unit IDs within stratum.'},
      {
        name: 'inclusionProbabilities',
        type: F32,
        description: 'Marginal probabilities for the response design. Requires frameIds.'
      }
    ],
    moreRequired: ['strata'],
    outputs: [
      {name: 'sourceRows', type: U32, description: 'Selected linear slots in primary-first order.'},
      {name: 'strata', type: U32, description: 'Selected stratum IDs. Legacy rows use 0xffffffff.'},
      {
        name: 'inclusionProbabilities',
        type: F32,
        description: 'Copied finite probabilities. NaN when unavailable.'
      },
      {
        name: 'status',
        type: "GPUContinuousSurveyResponseOutput['status']",
        description: 'count, requiredCount, overflow, complete, unresolvedCount, inputIncomplete.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUContinuousSurveyResponse} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'survey-response'});
// Input strata and mask each have one uint32 row per wave slot.
graph.add(new GPUContinuousSurveyResponse({
  waves: 2,
  capacity: 128,
  stratumCount: 2,
  provenance,
  waveStatus,
  strata,
  mask,
  frameIds,
  inclusionProbabilities,
  output: {
    sourceRows,
    strata: selectedStrata,
    inclusionProbabilities: selectedProbabilities,
    status: {count, requiredCount, overflow, complete, unresolvedCount, inputIncomplete}
  }
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'points',
      seed: 9232,
      caption: 'Move a nonresponse window over synthetic primary and reserve sites.'
    },
    related: [
      'continuous-spatial-sample',
      'spatial-balanced-sample',
      'spatial-sample-local-variance'
    ],
    reference: 'api/gpu-spatial-analysis/point-process',
    maturity: 'experimental'
  },
  {
    id: 'poisson-disk-sample',
    symbol: 'GPUPoissonDiskSample',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Poisson-disk sampling',
    summary:
      'Generates seeded points at least a chosen distance apart in a rectangle or raster mask.',
    explanation:
      'Use it to spread sample sites across eligible ground with a fixed minimum separation. The GPU tries seeded candidates, then checks coverage with probes.',
    dataTypes: {input: ['raster'], output: ['points', 'table']},
    useCases: ['simulate'],
    domains: ['ecology', 'spatial-statistics'],
    params: [
      {
        name: 'domain',
        type: 'GPUPoissonDiskSampleDomain',
        required: true,
        description: 'Planar rectangle or enabled pixels of an axis-aligned area raster.'
      },
      {
        name: 'radius',
        type: 'number',
        required: true,
        description: 'Minimum separation between sample points in native planar units.'
      },
      {name: 'seed', type: 'number', default: '0', description: 'Random seed as a uint32 word.'},
      {
        name: 'attemptsPerRound',
        type: 'number',
        default: '8',
        description: 'Random dart attempts per enabled, unoccupied cell per round.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '16',
        description:
          'Sampling round budget. Zero publishes the initial diagnostics without sampling.'
      },
      {
        name: 'output',
        type: 'GPUPoissonDiskSampleOutput',
        required: true,
        description: 'Packed point and ID destinations with one-row status views.'
      }
    ],
    outputs: [
      {name: 'positions', type: F32X2, description: 'Sample points in native planar coordinates.'},
      {name: 'ids', type: U32, description: 'Ascending row-major sampling cell IDs.'},
      {
        name: 'status',
        type: 'GPUPoissonDiskSampleStatus',
        description: 'Counts, overflow, convergence and bounded coverage certification.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUPoissonDiskSample} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'sampling'});
// positions, ids and all nine status views are caller-owned
graph.add(
  new GPUPoissonDiskSample({
    domain: {kind: 'rectangle', bounds: [0, 0, 100, 60]},
    radius: 5,
    seed: 79,
    output: {positions, ids, status}
  })
);
const encoder = device.createCommandEncoder();
(await graph.compileAsync()).encode(encoder, {parameters: undefined});
device.submit(encoder.finish());`,
    preview: {kind: 'points', seed: 79, caption: 'Seeded points with a minimum separation.'},
    related: ['continuous-spatial-sample', 'spatial-balanced-sample'],
    reference: 'api/gpu-spatial-analysis/point-process',
    maturity: 'experimental'
  },
  {
    id: 'poisson-disk-sample-elimination',
    symbol: 'GPUPoissonDiskSampleElimination',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Weighted sample elimination',
    summary: 'Selects a requested number of well-spread points from supplied planar candidates.',
    explanation:
      'Thin a dense candidate cloud by repeatedly removing its most crowded point. The reference GPU route handles up to 128 candidates with a 64 KiB pair matrix and 2.5 KiB of scores. The host alternative handles up to 2,048 candidates with a 32 MiB pair matrix.',
    interpretation: {
      summary: 'Use the published prefix when count and complete confirm the requested sample.',
      cautions: [
        {
          text: 'Short input, capacity clipping or a removal budget can prevent exact output cardinality.'
        },
        {
          text: 'Spacing and coverage depend on the input cloud. Float32 scoring can change near-tied choices or erase weights near the cutoff.'
        }
      ]
    },
    dataTypes: {input: ['points'], output: ['points', 'table']},
    useCases: ['simulate'],
    domains: ['ecology', 'spatial-statistics'],
    params: [
      {
        name: 'candidatePositions',
        type: F32X2,
        required: true,
        description: 'Up to 128 packed planar x/y rows. Nonfinite rows are excluded.'
      },
      {
        name: 'domainArea',
        type: 'number',
        required: true,
        description: 'Area in squared coordinate units, from 2^-100 through 2^100.'
      },
      {
        name: 'sampleCount',
        type: 'number',
        required: true,
        description: 'Requested survivor count before capacity clipping, 0–128.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: 'candidate surplus',
        description: 'Budget of 0–128 weighted removals.'
      },
      {name: 'seed', type: 'number', default: '0', description: 'Uint32 tie seed.'},
      {
        name: 'parameters',
        type: U32,
        description: 'Optional resident tie seed and float32 area bits, in that order.'
      },
      {
        name: 'output',
        type: 'GPUPoissonDiskSampleEliminationOutput',
        required: true,
        description: 'Caller-owned vectors of up to 1,048,576 rows and nine status views.'
      }
    ],
    outputs: [
      {name: 'ids', type: U32, description: 'Ascending original row indices.'},
      {name: 'positions', type: F32X2, description: 'Original positions of the retained rows.'},
      {
        name: 'status',
        type: 'GPUPoissonDiskSampleEliminationStatus',
        description: 'Counts, clipping, completion, convergence and removal progress.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUPoissonDiskSampleElimination} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'sample-elimination'});
// candidatePositions, ids, positions and nine status views belong to graph.
graph.add(
  new GPUPoissonDiskSampleElimination({
    candidatePositions,
    domainArea: 1,
    sampleCount: 8,
    output: {ids, positions, status}
  })
);
const encoder = device.createCommandEncoder();
(await graph.compileAsync()).encode(encoder, {parameters: undefined});
device.submit(encoder.finish());`,
    preview: {
      kind: 'point-clusters',
      seed: 37,
      caption: 'Retained points from a small synthetic cloud.'
    },
    related: ['poisson-disk-sample', 'spatial-balanced-sample'],
    reference: 'api/gpu-spatial-analysis/point-process',
    maturity: 'experimental'
  },
  {
    id: 'spatial-balanced-sample',
    symbol: 'GPUSpatialBalancedSample',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Spatially balanced sample',
    summary:
      'Selects units from a finite frame so the sample is spread across space within each stratum.',
    explanation:
      'Samples parcels, plots or addresses with an even footprint. Allocations set the sample size per stratum, and inclusion probabilities are returned for design-based estimates. A seed and replicate index make draws reproducible.',
    dataTypes: {input: ['points', 'table'], output: ['table']},
    useCases: ['simulate', 'summarize'],
    domains: ['ecology', 'demographics'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Frame unit locations.'},
      {name: 'frameIds', type: U32, required: true, description: 'Stable id per frame unit.'},
      {
        name: 'allocations',
        type: 'readonly GPUSpatialSampleAllocation[]',
        required: true,
        description: 'Sample count per stratum.'
      },
      {
        name: 'bounds',
        type: INDEX_BOUNDS,
        required: true,
        description: 'Extent used for spatial ordering.'
      },
      {name: 'seed', type: 'number', required: true, description: 'Random seed.'},
      {name: 'strata', type: U32, description: 'Stratum id per unit.'},
      {
        name: 'replicate',
        default: '0',
        type: 'number',
        description: 'Independent replicate index.'
      },
      {name: 'output', type: '{frameIds}', required: true, description: 'Destination views.'}
    ],
    outputs: [
      {name: 'frameIds', type: U32, description: 'Selected unit ids.'},
      {name: 'inclusionProbabilities', type: F32, description: 'Chance each unit was selected.'},
      {name: 'designWeights', type: F32, description: 'Inverse inclusion probability.'},
      {name: 'status', type: U32, description: 'Selection status.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUSpatialBalancedSample} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'balanced-sample'});
// positions, frameIds, strata, outputs: graph views
graph.add(
  new GPUSpatialBalancedSample({
    positions,
    frameIds,
    strata,
    allocations: [
      {stratumId: 0, sampleCount: 30},
      {stratumId: 1, sampleCount: 20}
    ],
    bounds: [x0, y0, x1, y1],
    seed: 5,
    output: {frameIds: selected, inclusionProbabilities, designWeights, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'points',
      seed: 9220,
      caption: 'A sample drawn evenly across clusters and strata.'
    },
    related: ['continuous-spatial-sample', 'random-points-in-polygon'],
    lensScenario: 'gpu-spatial-analysis.spatial-balanced-sample',
    reference: 'api/gpu-spatial-analysis/point-process',
    maturity: 'stable'
  },
  {
    id: 'spatial-sample-local-variance',
    symbol: 'GPUSpatialSampleLocalVariance',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Spatial sample local variance',
    summary: 'Estimates the design variance of a survey total for one finite planar stratum.',
    explanation:
      'Compares nearby observed sites using their realized inclusion probabilities. The GPU handles up to 32 sites, with at least four for a noncensus sample. After reserve substitution, supply analysis probabilities for the realized sample.',
    dataTypes: {input: ['points', 'table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['ecology', 'spatial-statistics'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Observed planar sites.'},
      {name: 'values', type: F32, required: true, description: 'Response at each observed site.'},
      {
        name: 'inclusionProbabilities',
        type: F32,
        required: true,
        description: 'Realized analysis probabilities, positive normal float32 values at most one.'
      },
      {
        name: 'output',
        type: 'GPUSpatialSampleLocalVarianceOutput',
        required: true,
        description: 'Caller-owned scalar destinations.'
      }
    ],
    outputs: [
      {
        name: 'variance',
        type: F32,
        description: 'Design variance of the total, or NaN if unusable.'
      },
      {name: 'validity', type: U32, description: 'One when the variance estimate is usable.'},
      {
        name: 'status',
        type: '{invalidCount: GPUStatusScalar}',
        description: 'Count of unusable input rows.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUSpatialSampleLocalVariance} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'survey-variance'});
// Bind observed sites, responses and probabilities as graph views.
graph.add(
  new GPUSpatialSampleLocalVariance({
    positions,
    values,
    inclusionProbabilities,
    output: {variance, validity, status: {invalidCount}}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'points',
      seed: 9231,
      caption: 'Design variance for eight synthetic survey sites.'
    },
    related: ['spatial-balanced-sample', 'continuous-spatial-sample'],
    reference: 'api/gpu-spatial-analysis/point-process',
    maturity: 'experimental'
  },
  {
    id: 'geographic-distribution',
    symbol: 'GPUGeographicDistribution',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Geographic distribution',
    summary:
      'Computes mean center, median center, standard distance and directional ellipse per group.',
    explanation:
      'Summarizes where a set of events sits and how it is stretched, such as crime by type or species by year. Weights and group ids allow many groups in one pass. Ellipse vertices are ready to draw.',
    dataTypes: {input: ['points'], output: ['table', 'polygons']},
    useCases: ['summarize', 'measure'],
    domains: ['spatial-statistics', 'urban'],
    params: [
      {name: 'positions', type: F32X2, required: true, description: 'Point locations.'},
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'Origin and ellipse deviations.'
      },
      {name: 'weights', type: F32, description: 'Per-point weight.'},
      {name: 'groupIds', type: U32, description: 'Group id per point.'},
      {name: 'groupCount', type: 'number', description: 'Number of groups.'},
      {name: 'mask', type: U32, description: 'Zero excludes a point.'},
      {name: 'maximumMedianIterations', type: 'number', description: 'Weiszfeld iteration cap.'},
      {
        name: 'reduction',
        type: "'auto' | 'chunked' | 'sorted'",
        description: 'Group reduction strategy.',
        default: "'auto'"
      }
    ],
    outputs: [
      {name: 'meanCenters', type: F32X2, description: 'Weighted mean center per group.'},
      {name: 'medianCenters', type: F32X2, description: 'Geometric median per group.'},
      {name: 'standardDistances', type: F32, description: 'Standard distance per group.'},
      {name: 'ellipses', type: F32, description: 'Directional ellipse parameters.'},
      {name: 'ellipseVertices', type: F32X2, description: 'Outline vertices for drawing.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUGeographicDistribution, GPU_GEOGRAPHIC_DISTRIBUTION_PARAMETER_LENGTH, getGPUGeographicDistributionParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'distribution'});
const parameters = new GPUParameterBuffer(device, {
  id: 'distribution-parameters', format: 'float32', length: GPU_GEOGRAPHIC_DISTRIBUTION_PARAMETER_LENGTH,
  values: getGPUGeographicDistributionParameterValues({origin: [x0, y0], standardDeviations: 2})
});
// positions, weights, groupIds, outputs: graph views
graph.add(new GPUGeographicDistribution({
  positions, weights, groupIds, groupCount: 8,
  parameters: parameters.importToGraph(graph),
  output: {meanCenters, standardDistances, ellipses, ellipseVertices}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'point-clusters',
      seed: 9221,
      caption: 'Mean center and standard-deviation ellipse per group.'
    },
    related: ['rose-statistic', 'point-density'],
    lensScenario: 'gpu-spatial-analysis.geographic-distribution',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'rose-statistic',
    symbol: 'GPURoseStatistic',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Rose statistic',
    summary:
      'Summarizes the directions of line segments as a rose diagram with circular statistics.',
    explanation:
      'Best for street orientation, fault trends or movement headings. Bearings are binned into a rose and reduced to a mean direction and concentration. Choose directional (0..360) or axial (0..180) mode.',
    dataTypes: {input: ['lines', 'points'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['urban', 'transport'],
    params: [
      {name: 'starts', type: F32X2, required: true, description: 'Segment start points.'},
      {name: 'ends', type: F32X2, required: true, description: 'Segment end points.'},
      {
        name: 'circular',
        type: 'GPUCircularStatisticsContract',
        required: true,
        description: 'Mode and bin count.'
      },
      {name: 'weights', type: F32, description: 'Per-segment weight, such as length.'},
      {name: 'groupIds', type: U32, description: 'Group id per segment.'},
      {name: 'groupCount', type: 'number', description: 'Number of groups.'},
      {name: 'mask', type: U32, description: 'Zero excludes a segment.'},
      {
        name: 'output',
        type: 'GPURoseStatisticOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'bins', type: F32, description: 'Weighted count per angular bin.'},
      {name: 'summary', type: F32, description: 'Mean direction and concentration per group.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPURoseStatistic} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'street-rose'});
// starts, ends, lengths, bins, summary: graph views
graph.add(
  new GPURoseStatistic({
    starts,
    ends,
    weights: lengths,
    circular: {
      mode: 'axial',
      angleUnit: 'radians',
      origin: 'positive-x-counter-clockwise',
      binCount: 36
    },
    output: {bins, summary}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'histogram', seed: 9222, caption: 'Street bearings binned into a rose.'},
    related: ['geographic-distribution'],
    lensScenario: 'gpu-spatial-analysis.rose-statistic',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  // ---------------------------------------------------------------- distribution dynamics
  {
    id: 'class-assignment',
    symbol: 'GPUClassAssignment',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Class assignment',
    summary: 'Assigns every value to a class of shared breaks, one legend across all periods.',
    explanation:
      'Best before a transition matrix: classify each period with the same pooled breaks. A value gets the number of inner breaks it meets or exceeds. NaN and masked rows get a no-class sentinel.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['classify'],
    domains: ['demographics', 'spatial-statistics'],
    params: [
      {name: 'values', type: F32, required: true, description: 'Column to classify.'},
      {
        name: 'breaks',
        type: F32,
        required: true,
        description: 'Class edges from a classification.'
      },
      {name: 'classCount', type: U32, required: true, description: 'Single row holding k.'},
      {name: 'mask', type: U32, description: 'Zero excludes a row.'},
      {name: 'output', type: U32, required: true, description: 'Class per row, 0..k-1.'}
    ],
    outputs: [
      {name: 'output', type: U32, description: 'Class per row; sentinel for NaN or masked rows.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUClassAssignment} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'classes'});
// values (all periods stacked), breaks (k + 1), classCount, classes: graph views
graph.add(
  new GPUClassAssignment({
    values,
    breaks,
    classCount,
    output: classes
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'classification', seed: 9223, caption: 'Values mapped to five shared classes.'},
    related: ['classification-fit', 'transition-matrix'],
    lensScenario: 'gpu-spatial-analysis.class-assignment',
    reference: 'api/gpu-spatial-analysis/operators-dynamics',
    maturity: 'stable'
  },
  {
    id: 'classification-fit',
    symbol: 'GPUClassificationFit',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Classification fit',
    summary:
      'Scores how well a classification describes a column: class counts, medians, deviations and GADF.',
    explanation:
      'Compares class schemes (quantile, natural breaks, equal interval) on one footing. The goodness of absolute deviation fit compares within-class to overall deviation around the median. Higher is better.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['classify', 'model'],
    domains: ['demographics', 'spatial-statistics'],
    params: [
      {name: 'values', type: F32, required: true, description: 'Column that was classified.'},
      {name: 'classes', type: U32, required: true, description: 'Class per row.'},
      {name: 'classCount', type: 'number', required: true, description: 'Number of classes.'},
      {name: 'mask', type: U32, description: 'Zero excludes a row.'},
      {
        name: 'output',
        type: 'GPUClassificationFitOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'counts', type: U32, description: 'Rows per class.'},
      {name: 'medians', type: F32, description: 'Median per class.'},
      {name: 'absoluteDeviations', type: F32, description: 'Absolute deviation per class.'},
      {name: 'squaredDeviations', type: F32, description: 'Squared deviation per class.'},
      {name: 'summary', type: F32, description: 'Overall fit statistics including GADF.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUClassificationFit} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'fit'});
// values, classes, outputs: graph views
graph.add(
  new GPUClassificationFit({
    values,
    classes,
    classCount: 5,
    output: {counts, medians, absoluteDeviations, squaredDeviations, summary}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'classification',
      seed: 9224,
      caption: 'Within-class spread versus overall spread.'
    },
    related: ['class-assignment'],
    lensScenario: 'gpu-spatial-analysis.classification-fit',
    reference: 'api/gpu-spatial-analysis/operators-dynamics',
    maturity: 'stable'
  },
  {
    id: 'transition-matrix',
    symbol: 'GPUTransitionMatrix',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Transition matrix',
    summary:
      'Counts class-to-class moves between periods and turns them into transition probabilities.',
    explanation:
      'Shows how places move between classes over time, such as income quintiles. Rows are classes at time t, columns at t + lag. A condition class splits the matrix by context.',
    dataTypes: {input: ['table', 'time-series'], output: ['table']},
    useCases: ['detect-change', 'model'],
    domains: ['demographics', 'spatial-statistics'],
    params: [
      {
        name: 'classes',
        type: U32,
        required: true,
        description: 'Class per place and period, period-major.'
      },
      {name: 'periodCount', type: 'number', required: true, description: 'Number of periods.'},
      {name: 'classCount', type: 'number', required: true, description: 'Number of classes.'},
      {
        name: 'periodLag',
        type: 'number',
        description: 'Periods between observations.',
        default: '1'
      },
      {
        name: 'conditionClasses',
        type: U32,
        description: 'Conditioning class per place and period.'
      },
      {name: 'conditionCount', type: 'number', description: 'Number of condition classes.'},
      {
        name: 'minimumTransitions',
        type: 'number',
        description: 'Row total below which a row is sparse.'
      },
      {
        name: 'output',
        type: 'GPUTransitionMatrixOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'counts', type: U32, description: 'Transition counts.'},
      {name: 'probabilities', type: F32, description: 'Row-normalized probabilities.'},
      {name: 'rowTotals', type: U32, description: 'Transitions out of each class.'},
      {name: 'steadyStates', type: F32, description: 'Optional long-run distribution.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUTransitionMatrix} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'transitions'});
// classes (places x periods, uint32), outputs: graph views
graph.add(
  new GPUTransitionMatrix({
    classes,
    periodCount: 6,
    classCount: 5,
    minimumTransitions: 5,
    output: {counts, probabilities, rowTotals, steadyStates}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'time-series',
      seed: 9225,
      caption: 'Probability of moving from one class to another.'
    },
    related: ['spatial-markov', 'lisa-markov', 'rank-markov', 'transition-diagnostics'],
    lensScenario: 'gpu-spatial-analysis.transition-matrix',
    reference: 'api/gpu-spatial-analysis/operators-dynamics',
    maturity: 'stable'
  },
  {
    id: 'spatial-markov',
    symbol: 'GPUSpatialMarkov',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Spatial Markov',
    summary: 'Transition matrices conditioned on the class of each place’s spatial lag.',
    explanation:
      'Tests whether a rich neighbor changes a place’s chances of moving up. It classifies the weights-based lag, then builds one transition matrix per lag class. Compare matrices with the diagnostics.',
    dataTypes: {input: ['table', 'spatial-weights'], output: ['table']},
    useCases: ['detect-change', 'model'],
    domains: ['spatial-statistics', 'demographics'],
    params: [
      {name: 'values', type: F32, required: true, description: 'Values per place and period.'},
      {name: 'classes', type: U32, required: true, description: 'Class per place and period.'},
      {name: 'classCount', type: 'number', required: true, description: 'Number of classes.'},
      {name: 'weights', type: WEIGHTS, required: true, description: 'Neighbor weights.'},
      {name: 'periodCount', type: 'number', required: true, description: 'Number of periods.'},
      {
        name: 'maximumLagClassCount',
        type: 'number',
        required: true,
        description: 'Compile-time lag class cap.'
      },
      {
        name: 'lagParameters',
        type: F32,
        required: true,
        description: 'Lag classification parameters.'
      },
      {
        name: 'lagMethods',
        type: 'readonly GPUClassBreaksMethod[]',
        description: 'How lag classes are cut.'
      }
    ],
    outputs: [
      {name: 'counts', type: U32, description: 'Counts per lag class.'},
      {name: 'probabilities', type: F32, description: 'Probabilities per lag class.'},
      {name: 'lagBreaks', type: F32, description: 'Breaks of the lag classification.'},
      {
        name: 'lagClassCount',
        type: 'GraphDataView<"uint32">',
        description: 'Number of lag classes produced.'
      },
      {name: 'homogeneity', type: F32, description: 'Optional test of equal matrices.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUSpatialMarkov} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'spatial-markov'});
// values, classes, weights, lagParameters, outputs: graph views
graph.add(
  new GPUSpatialMarkov({
    values,
    classes,
    classCount: 5,
    weights,
    periodCount: 6,
    maximumLagClassCount: 5,
    lagParameters,
    output: {counts, probabilities, lagBreaks, lagClassCount, homogeneity}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'time-series',
      seed: 9226,
      caption: 'One transition matrix per neighbor class.'
    },
    related: ['transition-matrix', 'lisa-markov', 'transition-diagnostics'],
    lensScenario: 'gpu-spatial-analysis.spatial-markov',
    reference: 'api/gpu-spatial-analysis/operators-dynamics',
    maturity: 'stable'
  },
  {
    id: 'lisa-markov',
    symbol: 'GPULISAMarkov',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'LISA Markov',
    summary: 'Transition matrix between local Moran quadrants (HH, LH, LL, HL) across periods.',
    explanation:
      'Shows how hot and cold spots persist or flip over time. Each period gets a local Moran quadrant, optionally gated by significance. Transitions between those states form the matrix.',
    dataTypes: {input: ['table', 'spatial-weights'], output: ['table']},
    useCases: ['detect-change', 'find-patterns'],
    domains: ['spatial-statistics', 'urban'],
    params: [
      {name: 'values', type: F32, required: true, description: 'Values per place and period.'},
      {name: 'weights', type: WEIGHTS, required: true, description: 'Neighbor weights.'},
      {name: 'periodCount', type: 'number', required: true, description: 'Number of periods.'},
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'Local Moran parameters, including significance level.'
      },
      {
        name: 'gating',
        type: "'significance' | 'none'",
        description: 'Whether non-significant places form their own state.'
      },
      {
        name: 'periodLag',
        type: 'number',
        description: 'Periods between observations.',
        default: '1'
      },
      {
        name: 'minimumTransitions',
        type: 'number',
        description: 'Row total below which a row is sparse.'
      },
      {name: 'mask', type: U32, description: 'Zero excludes a row.'}
    ],
    outputs: [
      {name: 'counts', type: U32, description: 'Transition counts between states.'},
      {name: 'probabilities', type: F32, description: 'Row-normalized probabilities.'},
      {name: 'quadrants', type: U32, description: 'Optional state per place and period.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPULISAMarkov} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'lisa-markov'});
// values, weights, parameters (getGPUSpatialAutocorrelationParameterValues), outputs: graph views
graph.add(
  new GPULISAMarkov({
    values,
    weights,
    periodCount: 6,
    parameters,
    gating: 'significance',
    output: {counts, probabilities, quadrants}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'hotspots', seed: 9227, caption: 'Hot and cold spots moving between periods.'},
    related: ['spatial-markov', 'transition-matrix', 'transition-diagnostics'],
    lensScenario: 'gpu-spatial-analysis.lisa-markov',
    reference: 'api/gpu-spatial-analysis/operators-dynamics',
    maturity: 'stable'
  },
  {
    id: 'rank-markov',
    symbol: 'GPURankMarkov',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Rank Markov',
    summary: 'Measures how place ranks or the occupants of fixed ranks change across periods.',
    explanation:
      'Full-rank transitions support average ties, and either mode can interpolate interior gaps. Pairwise ranking allows 64 rows, and the dense layout allows up to 65,535 states subject to device binding and allocation limits.',
    interpretation: {
      summary:
        'Full-rank transitions support average ties, and either mode can interpolate interior gaps. Above 64 states the GPU tiles diagnostics using separate output buffers.',
      cautions: [
        {
          text: 'Pairwise ranking allows 64 rows, and the dense layout allows up to 65,535 states subject to device binding and allocation limits.'
        },
        {
          text: 'Steady states require a second square binding of 4 × stateCount² bytes, cubic work and 16 + 5 × (stateCount − 1) diagnostic commands within the 32,768-node budget.'
        },
        {text: 'Sparsity alone uses a fixed 16-command allowance and no square solver scratch.'}
      ]
    },
    dataTypes: {input: ['table', 'time-series'], output: ['table']},
    useCases: ['detect-change', 'model'],
    domains: ['demographics', 'spatial-statistics'],
    params: [
      {name: 'values', type: F32, required: true, description: 'Period-major panel values.'},
      {name: 'periodCount', type: 'number', required: true, description: 'Number of periods.'},
      {
        name: 'mode',
        type: "'full-rank' | 'geographic-rank'",
        default: "'full-rank'",
        description: 'Follow places through ranks or fixed ranks through occupants.'
      },
      {
        name: 'tieOrder',
        type: "'giddy' | 'row-id' | 'average'",
        default: "'giddy'",
        description: 'Ordinal tie order or midranks in full-rank mode.'
      },
      {
        name: 'missingPanel',
        type: "'complete-case' | 'interpolate'",
        default: "'complete-case'",
        description: 'Exclude incomplete rows or fill interior gaps on an equally spaced axis.'
      },
      {name: 'mask', type: U32, description: 'Zero excludes a row.'},
      {
        name: 'output',
        type: 'GPURankMarkovProps["output"]',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {
        name: 'ranks',
        type: U32,
        description: 'Rank per place and period, doubled for average ties.'
      },
      {name: 'mobility', type: F32, description: 'Mean absolute rank movement per period pair.'},
      {name: 'counts', type: U32, description: 'Dense transition counts in row-major state order.'},
      {name: 'steadyStates', type: F32, description: 'Optional long-run distribution.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPURankMarkov} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'rank-markov'});
// values (places x periods), outputs: graph views
graph.add(
  new GPURankMarkov({
    values,
    periodCount: 6,
    mode: 'full-rank',
    tieOrder: 'giddy',
    output: {ranks, mobility, counts, probabilities}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'time-series', seed: 9228, caption: 'Rank trajectories across periods.'},
    related: ['transition-matrix', 'spatial-markov'],
    lensScenario: 'gpu-spatial-analysis.rank-markov',
    reference: 'api/gpu-spatial-analysis/coverage-statistics',
    maturity: 'stable'
  },
  {
    id: 'sparse-rank-markov',
    symbol: 'GPUSparseRankMarkov',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Sparse Rank Markov',
    summary: 'Counts observed rank transitions between adjacent periods in sparse rows.',
    explanation:
      'Tracks ranks or the occupants of fixed ranks across a balanced panel. It groups observed pairs in ascending source and destination order and reports how many entries the caller needs.',
    interpretation: {
      summary:
        'Each stored row lists destination states with exact counts. A diagonal entry counts transitions that stayed in the same state.',
      cautions: [
        {
          text: 'Check overflow before interpreting absent entries as zero. When capacity runs out, the first pairs in source and destination order retain their full counts.'
        },
        {
          text: 'The panel accepts 2 to 65,536 periods and at most 2³¹ observations. Sorted ranking allows 65,535 ordinal rows, or 32,768 rows for full-rank average ties. Pairwise ranking allows 64 rows.'
        },
        {
          text: 'Bindings and linear scratch must fit the device. The status pass uses five storage bindings, or seven with ignored counts. Float32 rounding can change the rank order near ties.'
        },
        {text: 'Use dense Rank Markov for probabilities, steady states and diagnostics.'}
      ]
    },
    dataTypes: {input: ['table', 'time-series'], output: ['table']},
    useCases: ['detect-change', 'summarize'],
    domains: ['demographics', 'spatial-statistics'],
    params: [
      {name: 'values', type: F32, required: true, description: 'Period-major panel values.'},
      {name: 'periodCount', type: 'number', required: true, description: 'Number of periods.'},
      {name: 'mask', type: U32, description: 'Zero excludes a row from all periods.'},
      {
        name: 'mode',
        type: "'full-rank' | 'geographic-rank'",
        default: "'full-rank'",
        description: 'Follow locations through ranks or fixed ranks through occupants.'
      },
      {
        name: 'rankingMethod',
        type: "'auto' | 'pairwise' | 'sorted'",
        default: "'auto'",
        description: 'Pairwise ranking through 64 rows in auto mode, then stable sorting.'
      },
      {
        name: 'tieOrder',
        type: "'giddy' | 'row-id' | 'average'",
        default: "'giddy'",
        description: 'Ordinal tie order or doubled midranks in full-rank mode.'
      },
      {
        name: 'missingPanel',
        type: "'complete-case' | 'interpolate'",
        default: "'complete-case'",
        description: 'Exclude incomplete rows or fill interior gaps on an equal period axis.'
      },
      {
        name: 'output',
        type: 'GPUSparseRankMarkovOutput',
        required: true,
        description: 'Caller-owned views for ranks, CSR and status.'
      }
    ],
    outputs: [
      {name: 'ranks', type: U32, description: 'Rank state for each location and period.'},
      {name: 'rowOffsets', type: U32, description: 'CSR row offsets and terminal stored count.'},
      {name: 'columnIndices', type: U32, description: 'Ascending destination states in each row.'},
      {
        name: 'counts',
        type: U32,
        description: 'Exact count per stored pair. The tail is untouched.'
      },
      {
        name: 'status',
        type: 'Required<GPUCardinalityPort> & GPUOverflowStatusPort',
        description: 'One-word stored count, required count and overflow views.'
      },
      {name: 'ignored', type: U32, description: 'Optional count of excluded transitions.'},
      {
        name: 'mobility',
        type: F32,
        description: 'Optional mean absolute rank move per period pair.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUSparseRankMarkov} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'sparse-rank-markov'});
// values and outputs are graph views; counts and columnIndices have equal capacity.
graph.add(
  new GPUSparseRankMarkov({
    values,
    periodCount: 4,
    tieOrder: 'average',
    missingPanel: 'interpolate',
    output: {ranks, rowOffsets, columnIndices, counts, status: {count, requiredCount, overflow}}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'raster', seed: 9231, caption: 'Observed transitions between doubled ranks.'},
    related: ['rank-markov', 'transition-matrix', 'transition-diagnostics'],
    reference: 'api/gpu-spatial-analysis/coverage-statistics',
    maturity: 'partial'
  },
  {
    id: 'transition-diagnostics',
    symbol: 'GPUTransitionDiagnostics',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Transition diagnostics',
    summary: 'Tests homogeneity and finds steady states of transition counts.',
    explanation:
      'Compares conditional transition matrices with a chi-square test and solves for steady states. Sparse rows are flagged. The only writable status field is `converged`.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'detect-change'],
    domains: ['spatial-statistics', 'demographics'],
    params: [
      {
        name: 'counts',
        type: U32,
        required: true,
        description: 'Transition counts, one matrix per condition.'
      },
      {name: 'classCount', type: 'number', required: true, description: 'Number of classes.'},
      {name: 'conditionCount', type: 'number', description: 'Number of conditions.'},
      {
        name: 'minimumTransitions',
        type: 'number',
        description: 'Row total below which a row is sparse.'
      },
      {
        name: 'output',
        type: 'GPUTransitionDiagnosticsOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'homogeneity', type: F32, description: 'Chi-square test of equal matrices.'},
      {name: 'steadyStates', type: F32, description: 'Long-run distribution per condition.'},
      {name: 'stateSparsity', type: U32, description: 'Sparse rows per condition.'},
      {name: 'status', type: '{converged?}', description: 'Steady-state convergence flag.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUTransitionDiagnostics} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'diagnostics'});
// counts from GPUTransitionMatrix or GPUSpatialMarkov, outputs: graph views
graph.add(
  new GPUTransitionDiagnostics({
    counts,
    classCount: 5,
    conditionCount: 5,
    minimumTransitions: 5,
    output: {homogeneity, steadyStates, stateSparsity, status: {converged}}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'histogram',
      seed: 9229,
      caption: 'Long-run class shares from a transition matrix.'
    },
    related: ['transition-matrix', 'spatial-markov', 'lisa-markov'],
    lensScenario: 'gpu-spatial-analysis.transition-diagnostics',
    reference: 'api/gpu-spatial-analysis/operators-dynamics',
    maturity: 'stable'
  },
  // ---------------------------------------------------------------- region statistics
  {
    id: 'region-statistics',
    symbol: 'GPURegionStatistics',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Region statistics',
    summary:
      'Count, sum, mean, extremes and histogram of values inside a rectangle, polygon, radius or pick.',
    explanation:
      'Best for live brush-and-summarize interaction on huge point sets. The region is a per-frame view, so dragging never recompiles. An optional grid index avoids testing every row.',
    dataTypes: {input: ['points', 'polygons'], output: ['table']},
    useCases: ['summarize', 'find-patterns'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'region',
        type: 'GPURegionSelection',
        required: true,
        description: 'Rectangle, polygon, radius, pick or mask.'
      },
      {name: 'positions', type: 'GPUFloat32Positions', description: 'Point locations.'},
      {name: 'values', type: F32, description: 'Values to summarize.'},
      {name: 'sourceIds', type: 'GPUUint32Rows', description: 'Ids reported for selected rows.'},
      {name: 'histogram', type: 'GPURegionHistogramProps', description: 'Bin count and range.'},
      {
        name: 'spatialIndex',
        type: 'GPURegionStatisticsGridIndex',
        description: 'Grid index to skip distant rows.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Planar or geographic frame.'
      },
      {
        name: 'output',
        type: 'GPURegionStatisticsOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {
        name: 'summary',
        type: U32,
        description: 'Packed count, sum, mean, min, max, flags, histogram.'
      },
      {name: 'mask', type: U32, description: 'Optional selected-row mask.'},
      {name: 'selectedRows', type: 'GPUCompactOutput', description: 'Optional compacted ids.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPURegionStatistics} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'brush'});
const bounds = new GPUParameterBuffer(device, {id: 'bounds', format: 'float32', length: 4});
// positions, values, sourceIds, summary, selectedRows: graph views
graph.add(new GPURegionStatistics({
  region: {kind: 'rectangle', bounds: bounds.importToGraph(graph)},
  positions, values, sourceIds,
  histogram: {binCount: 16},
  output: {summary, selectedRows}
}));
const compiled = graph.compile();
bounds.write(new Float32Array([minX, minY, maxX, maxY])); // every pointer move
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'points', seed: 9230, caption: 'Drag a region; statistics update on the GPU.'},
    related: ['region-statistics-readback', 'region-mask', 'pick-region-mask', 'zonal-statistics'],
    lensScenario: 'gpu-spatial-analysis.region-statistics',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'region-statistics-readback',
    symbol: 'GPURegionStatisticsReadback',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Region statistics readback',
    summary:
      'Reads a region summary back to the CPU through a small ring, without stalling the frame.',
    explanation:
      'Shows numbers in the UI while the GPU keeps brushing. `encodeRead` copies the summary into a free ring slot and returns a ticket; `read` resolves it later as plain numbers.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'id',
        type: 'string',
        description: 'Resource id.',
        default: "'region-statistics-readback'"
      },
      {
        name: 'binCount',
        type: 'number',
        description: 'Histogram bins in the summary.',
        default: '0'
      },
      {name: 'slotCount', type: 'number', description: 'Ring slots in flight.', default: '3'}
    ],
    outputs: [
      {
        name: 'selectedCount, valueCount',
        type: 'number',
        description: 'Rows selected and rows with a value.'
      },
      {name: 'sum, mean, minimum, maximum', type: 'number', description: 'Value statistics.'},
      {name: 'histogram', type: 'Uint32Array', description: 'Bin counts.'},
      {
        name: 'selectionTruncated, regionTruncated, candidatesTruncated',
        type: 'boolean',
        description: 'Capacity flags.'
      }
    ],
    example: `import {GPURegionStatisticsReadback} from '${ANALYSIS}';

const readback = new GPURegionStatisticsReadback(device, {binCount: 16});

// each frame, after encoding GPURegionStatistics into \`encoder\`
const ticket = readback.encodeRead(encoder, summaryBuffer);
device.submit(encoder.finish());
if (ticket) {
  const {selectedCount, mean, histogram} = await readback.read(ticket);
  updateLegend(selectedCount, mean, histogram);
}

readback.destroy();`,
    preview: {kind: 'pipeline', seed: 9231, caption: 'GPU summary slots drained a frame later.'},
    related: ['region-statistics', 'region-mask'],
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'region-mask',
    symbol: 'GPURegionMask',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Region mask',
    summary: 'Marks which points fall inside a rectangle or polygon, as a reusable uint32 mask.',
    explanation:
      "Filters once and reuse the mask in density, statistics or rendering. The shape is a per-frame view, so dragging is free. Mask feeds `GPURegionStatistics` as `kind: 'mask'`.",
    dataTypes: {input: ['points', 'polygons'], output: ['table']},
    useCases: ['relate', 'summarize'],
    domains: ['data-engineering', 'cartography'],
    params: [
      {
        name: 'positions',
        type: 'GPUFloat32Positions',
        required: true,
        description: 'Point locations.'
      },
      {
        name: 'region',
        type: 'GPURegionShape',
        required: true,
        description: 'Rectangle or polygon.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Frame of the points.'},
      {
        name: 'regionSpatialContext',
        type: 'GPUSpatialContext',
        description: 'Frame of the region.'
      },
      {
        name: 'output',
        type: 'GPURegionMaskOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'mask', type: U32, description: '1 inside, 0 outside, per point.'},
      {name: 'status', type: 'GPUOverflowStatusPort', description: 'Capacity and lon/lat flags.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPURegionMask} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'mask'});
const bounds = new GPUParameterBuffer(device, {id: 'bounds', format: 'float32', length: 4});
// positions, mask, status: graph views
graph.add(
  new GPURegionMask({
    positions,
    region: {kind: 'rectangle', bounds: bounds.importToGraph(graph)},
    output: {mask, status}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'points', seed: 9232, caption: 'Points inside the shape light up.'},
    related: ['pick-region-mask', 'region-statistics'],
    lensScenario: 'gpu-spatial-analysis.region-mask',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'pick-region-mask',
    symbol: 'GPUPickRegionMask',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Pick region mask',
    summary: 'Turns a screen-space region pick into a per-object mask.',
    explanation:
      'Selects what is visible inside a drawn rectangle: render with picking, then convert object ids to a mask. The mask then drives statistics or highlights, with no CPU readback.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['relate', 'summarize'],
    domains: ['cartography', 'data-engineering'],
    params: [
      {
        name: 'picks',
        type: U32,
        required: true,
        description: 'Region-pick result [count, overflow, ids...].'
      },
      {name: 'batchIndex', type: 'number', description: 'Only objects from this batch.'},
      {
        name: 'output',
        type: 'GPUPickRegionMaskOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'mask', type: U32, description: '1 for picked objects.'},
      {name: 'status', type: 'GPUOverflowStatusPort', description: 'Pick overflow flag.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUPickRegionMask} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'pick-mask'});
// picks: output of GPUIndexPickingTarget.addRegionPass; mask and overflow: graph views
graph.add(
  new GPUPickRegionMask({
    picks,
    batchIndex: 0,
    output: {mask, status: {overflow}}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'polygons', seed: 9233, caption: 'Rubber-band selection becomes a mask.'},
    related: ['region-mask', 'region-statistics'],
    lensScenario: 'gpu-spatial-analysis.pick-region-mask',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'zonal-statistics',
    symbol: 'GPUZonalStatistics',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Zonal statistics',
    summary:
      'Count, sum, mean, min, max and deviation of points or raster values within each polygon.',
    explanation:
      "Rolls point events or raster cells up to zones such as tracts or parcels. Polygons are indexed and tested on the GPU, then reduced per zone. `sumOrder: 'sorted'` makes sums bit-reproducible.",
    dataTypes: {input: ['points', 'polygons', 'raster'], output: ['table']},
    useCases: ['summarize', 'relate'],
    domains: ['data-engineering', 'demographics'],
    params: [
      {
        name: 'features',
        type: 'GPUZonalStatisticsFeatures',
        required: true,
        description: 'Polygons, or precomputed point-to-feature rows.'
      },
      {name: 'positions', type: 'GPUFloat32Positions', description: 'Point locations.'},
      {name: 'values', type: F32, description: 'Values to aggregate.'},
      {name: 'weights', type: F32, description: 'Per-point weight.'},
      {name: 'areas', type: F32, description: 'Feature areas for density outputs.'},
      {
        name: 'sumOrder',
        type: "'atomic' | 'sorted'",
        description: 'Reproducibility of float sums.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Frame of the points.'},
      {
        name: 'output',
        type: 'GPUZonalStatisticsOutput',
        required: true,
        description: 'Any subset of statistics.'
      }
    ],
    outputs: [
      {name: 'pointCount', type: U32, description: 'Assigned points per zone.'},
      {name: 'validCount', type: U32, description: 'Assigned points with finite inputs per zone.'},
      {name: 'sum / mean', type: F32, description: 'Value sum and mean per zone.'},
      {name: 'weightSum', type: F32, description: 'Total weight of accepted values per zone.'},
      {name: 'minimum / maximum', type: F32, description: 'Extremes per zone.'},
      {
        name: 'variance / standardDeviation',
        type: F32,
        description: 'Sample spread using n − 1 or the reliability-weight divisor V1 − V2 / V1.'
      },
      {name: 'densities', type: F32, description: 'Count per unit area.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUZonalStatistics} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'zonal'});
// tract geometry views, point positions and values, outputs: graph views
graph.add(
  new GPUZonalStatistics({
    features: {kind: 'polygons', positions: tractPositions,
      featureOffsets, polygonOffsets, ringOffsets, candidateCapacity: 1 << 20},
    positions: pointPositions,
    values,
    sumOrder: 'sorted',
    output: {pointCount, mean, standardDeviation}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygons',
      seed: 9234,
      caption: 'Points rolled up to the polygons that contain them.'
    },
    related: ['region-statistics', 'focal-statistics', 'line-length-per-polygon'],
    lensScenario: 'gpu-spatial-analysis.zonal-statistics',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },
  // ---------------------------------------------------------------- regionalization
  {
    id: 'spatial-weights-minimum-spanning-tree',
    symbol: 'GPUSpatialWeightsMinimumSpanningTree',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Minimum spanning tree',
    summary:
      'Builds the minimum spanning tree of a contiguity graph weighted by attribute dissimilarity.',
    explanation:
      'The first step of SKATER regionalization. Edges join neighbors and cost their attribute distance; the tree keeps the cheapest connected set. Disconnected islands get separate component labels.',
    dataTypes: {input: ['spatial-weights', 'table'], output: ['table']},
    useCases: ['relate', 'find-patterns'],
    domains: ['spatial-statistics', 'demographics'],
    params: [
      {name: 'weights', type: WEIGHTS, required: true, description: 'Contiguity graph.'},
      {name: 'values', type: F32, required: true, description: 'Attribute columns, row-major.'},
      {name: 'columnCount', type: 'number', description: 'Attribute columns per place.'},
      {name: 'standardize', type: 'boolean', description: 'Z-score columns first.'},
      {
        name: 'output',
        type: 'GPUSpatialWeightsMinimumSpanningTreeOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'treeEdgeFlags', type: U32, description: '1 for edges kept in the tree.'},
      {name: 'componentLabels', type: U32, description: 'Connected component per place.'},
      {name: 'edgeDissimilarities', type: F32, description: 'Optional cost of each tree edge.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUSpatialWeightsMinimumSpanningTree} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'mst'});
// weights: contiguity from GPUContiguityWeights; values, outputs: graph views
graph.add(
  new GPUSpatialWeightsMinimumSpanningTree({
    weights,
    values,
    columnCount: 3,
    standardize: true,
    output: {treeEdgeFlags, componentLabels}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'network',
      seed: 9235,
      caption: 'The cheapest tree through neighboring polygons.'
    },
    related: ['skater-regions', 'ward-regions'],
    lensScenario: 'gpu-spatial-analysis.spatial-weights-minimum-spanning-tree',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'point-minimum-spanning-forest',
    symbol: 'GPUPointMinimumSpanningForest',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Point minimum spanning forest',
    summary:
      'Builds a minimum spanning forest and single-linkage clusters from points or weighted edges.',
    explanation:
      'The forest is exact for the available graph after convergence. Close kNN cutoffs or sparse searches at the indexed k limit can scan all points for an affected row. An optional radius check can certify a Euclidean tree on an eligible coordinate lattice.',
    interpretation: {
      summary:
        'Each forest edge contributes one finite H0 pair. Point colors follow the threshold labels.',
      cautions: [
        {
          text: 'The kNN graph can omit Euclidean tree edges. The full radius certificate verifies the Euclidean tree when it is available.'
        },
        {
          text: 'Wide coordinate exponent spans or an unresolved neighbor ranking can clear complete while still returning a forest.'
        }
      ]
    },
    dataTypes: {input: ['points', 'network'], output: ['network', 'table']},
    useCases: ['find-patterns', 'relate'],
    domains: ['spatial-statistics'],
    params: [
      {
        name: 'input',
        type: 'GPUPointMinimumSpanningForestInput',
        required: true,
        description: 'Point positions and neighborCount, or vertices and weighted edges.'
      },
      {
        name: 'parameters',
        type: F32,
        required: true,
        description: 'Packed distanceThreshold and verificationRadius.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: 'ceil(log2(vertexCount)) + 1',
        description: 'Maximum Boruvka merge rounds.'
      },
      {
        name: 'output',
        type: 'GPUPointMinimumSpanningForestOutput',
        required: true,
        description: 'Caller-owned edge, label, persistence and status views.'
      }
    ],
    outputs: [
      {name: 'ids', type: U32, description: 'Original edge rows or directed candidate slots.'},
      {
        name: 'endpoints',
        type: "GraphDataView<'uint32x2'>",
        description: 'Canonical vertex pairs in ascending weight order.'
      },
      {name: 'weights', type: F32, description: 'Weight of each emitted forest edge.'},
      {name: 'persistencePairs', type: F32X2, description: 'Finite H0 pairs (0, edge weight).'},
      {name: 'clusterLabels', type: U32, description: 'Minimum vertex ID per threshold cluster.'},
      {
        name: 'status',
        type: 'GPUPointMinimumSpanningForestStatus',
        description: 'Counts including componentCount, loss flags and optional cut certificates.'
      }
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUPointMinimumSpanningForestParameterValues,
  GPU_POINT_SPANNING_FOREST_PARAMETER_LENGTH,
  GPUPointMinimumSpanningForest
} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'point-forest'});
const cutoff = new GPUParameterBuffer(device, {
  id: 'point-forest-parameters',
  format: 'float32',
  length: GPU_POINT_SPANNING_FOREST_PARAMETER_LENGTH
});
cutoff.write(getGPUPointMinimumSpanningForestParameterValues({distanceThreshold: 0.17}));
// positions and output are graph views over caller-owned buffers.
graph.add(new GPUPointMinimumSpanningForest({
  input: {kind: 'points', positions, neighborCount: 3},
  parameters: cutoff.importToGraph(graph),
  output
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'network',
      seed: 9238,
      caption: 'Forest edges connect the points. Colors show the clusters at the cutoff.'
    },
    related: ['spatial-weights-minimum-spanning-tree', 'hdbscan-clustering'],
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'experimental'
  },
  {
    id: 'skater-regions',
    symbol: 'GPUSkaterRegions',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'SKATER regions',
    summary: 'Partitions places into contiguous, homogeneous regions by cutting a spanning tree.',
    explanation:
      'Builds regions that stay connected and similar inside. It repeatedly cuts the tree edge that most reduces within-region variance until `regionCount` is reached. A minimum region size guards against slivers.',
    dataTypes: {input: ['spatial-weights', 'table'], output: ['table']},
    useCases: ['find-patterns', 'classify'],
    domains: ['spatial-statistics', 'demographics'],
    params: [
      {name: 'weights', type: WEIGHTS, required: true, description: 'Contiguity graph.'},
      {
        name: 'treeEdgeFlags',
        type: U32,
        required: true,
        description: 'Tree edges from the spanning tree step.'
      },
      {
        name: 'componentLabels',
        type: U32,
        required: true,
        description: 'Components from the spanning tree step.'
      },
      {name: 'values', type: F32, required: true, description: 'Attribute columns, row-major.'},
      {
        name: 'maximumRegionCount',
        type: 'number',
        required: true,
        description: 'Compile-time region cap.'
      },
      {
        name: 'parameters',
        type: U32,
        required: true,
        description: 'regionCount and minimumRegionSize.'
      },
      {name: 'columnCount', type: 'number', description: 'Attribute columns per place.'},
      {
        name: 'output',
        type: 'GPUSkaterRegionsOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {name: 'labels', type: U32, description: 'Region id per place.'},
      {name: 'regionCount', type: U32, description: 'Regions produced.'},
      {name: 'cutEdges', type: U32, description: 'Tree edges cut, in order.'},
      {name: 'cutGains', type: F32, description: 'Variance reduction of each cut.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUSkaterRegions, getGPUSkaterRegionsParameterValues} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'skater'});
const settings = {regionCount: 8, minimumRegionSize: 5};
const parameters = new GPUParameterBuffer(device, {
  id: 'skater-parameters', format: 'uint32', length: 2,
  values: getGPUSkaterRegionsParameterValues(settings)
});
// weights, tree flags, components, values, outputs: graph views
graph.add(new GPUSkaterRegions({
  weights, treeEdgeFlags, componentLabels, values, columnCount: 3,
  maximumRegionCount: 8, parameters: parameters.importToGraph(graph),
  output: {labels, regionCount, cutEdges, cutGains}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygons',
      seed: 9236,
      caption: 'Tracts grouped into connected, similar regions.'
    },
    related: [
      'spatial-weights-minimum-spanning-tree',
      'region-partition-evaluation',
      'ward-regions'
    ],
    lensScenario: 'gpu-spatial-analysis.skater-regions',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'ward-regions',
    symbol: 'GPUWardRegions',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Ward regions',
    summary: 'Agglomerative Ward clustering constrained to contiguous neighbors.',
    explanation:
      'Best for hierarchical regions that merge the pair raising variance least. Only adjacent regions merge, so every region stays connected. `mutual-nearest` merges many pairs per round for speed.',
    dataTypes: {input: ['spatial-weights', 'table'], output: ['table']},
    useCases: ['find-patterns', 'classify'],
    domains: ['spatial-statistics', 'demographics'],
    params: [
      {
        name: 'weights',
        type: WEIGHTS,
        required: true,
        description: 'Loss suppresses labels (0xffffffff), objective (NaN) and convergence.'
      },
      {name: 'values', type: F32, required: true, description: 'Attribute columns, row-major.'},
      {
        name: 'targetRegionCount',
        type: 'number',
        required: true,
        description: 'Regions to stop at.'
      },
      {name: 'maximumIterations', type: 'number', required: true, description: 'Merge round cap.'},
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Seed, from getGPUWardRegionsParameterValues.'
      },
      {
        name: 'mergeSchedule',
        type: "'sequential' | 'mutual-nearest'",
        description: 'How merges are batched.'
      },
      {name: 'columnCount', type: 'number', description: 'Attribute columns per place.'},
      {name: 'standardize', type: 'boolean', description: 'Z-score columns first.'}
    ],
    outputs: [
      {name: 'labels', type: U32, description: 'Region id per place.'},
      {name: 'objective', type: F32, description: 'Within-region sum of squares.'},
      {name: 'status', type: U32, description: 'Iterations and convergence.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUWardRegions, getGPUWardRegionsParameterValues, GPU_WARD_REGIONS_PARAMETER_LENGTH} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'ward'});
const parameters = new GPUParameterBuffer(device, {
  id: 'ward-parameters', format: 'uint32', length: GPU_WARD_REGIONS_PARAMETER_LENGTH,
  values: getGPUWardRegionsParameterValues({seed: 1})
});
// weights, values, outputs: graph views
graph.add(new GPUWardRegions({
  weights, values, columnCount: 3, standardize: true,
  targetRegionCount: 8, maximumIterations: 512, mergeSchedule: 'mutual-nearest',
  parameters: parameters.importToGraph(graph),
  output: {labels, objective, status}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygons',
      seed: 9237,
      caption: 'Neighbors merge until targetRegionCount regions remain.'
    },
    related: ['skater-regions', 'azp-regions', 'max-p-regions'],
    lensScenario: 'gpu-spatial-analysis.ward-regions',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'azp-regions',
    symbol: 'GPUAZPRegions',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'AZP regions',
    summary:
      'Improves a region partition by moving border places to reduce within-region variance.',
    explanation:
      'Polishes a starting partition (from SKATER or Ward) under contiguity. Moves are batched and deterministic, bounded by `maximumIterations`. Optional extensive thresholds keep regions above a minimum.',
    dataTypes: {input: ['spatial-weights', 'table'], output: ['table']},
    useCases: ['find-patterns', 'classify'],
    domains: ['spatial-statistics', 'demographics'],
    params: [
      {name: 'weights', type: WEIGHTS, required: true, description: 'Contiguity graph.'},
      {name: 'values', type: F32, required: true, description: 'Attribute columns, row-major.'},
      {
        name: 'initialLabels',
        type: U32,
        required: true,
        description: 'Starting region id per place.'
      },
      {
        name: 'regionCapacity',
        type: 'number',
        required: true,
        description: 'Compile-time region cap.'
      },
      {name: 'maximumIterations', type: 'number', required: true, description: 'Move round cap.'},
      {
        name: 'parameters',
        type: U32,
        required: true,
        description: 'Seed, from getGPUAZPRegionsParameterValues.'
      },
      {name: 'extensiveValues', type: F32, description: 'Summed attribute for a region floor.'},
      {name: 'extensiveThreshold', type: F32, description: 'Minimum summed attribute per region.'}
    ],
    outputs: [
      {name: 'labels', type: U32, description: 'Improved region id per place.'},
      {name: 'objective', type: F32, description: 'Within-region sum of squares.'},
      {name: 'status', type: U32, description: 'Iterations and convergence.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUAZPRegions, getGPUAZPRegionsParameterValues, GPU_AZP_REGIONS_PARAMETER_LENGTH} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'azp'});
const parameters = new GPUParameterBuffer(device, {
  id: 'azp-parameters', format: 'uint32', length: GPU_AZP_REGIONS_PARAMETER_LENGTH,
  values: getGPUAZPRegionsParameterValues({seed: 9})
});
// weights, values, initialLabels (from SKATER), outputs: graph views
graph.add(new GPUAZPRegions({
  weights, values, columnCount: 3, initialLabels,
  regionCapacity: 8, maximumIterations: 64,
  parameters: parameters.importToGraph(graph),
  output: {labels, objective, status}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'polygons', seed: 9238, caption: 'Border tracts swap regions to tighten them.'},
    related: ['skater-regions', 'ward-regions', 'region-partition-evaluation'],
    lensScenario: 'gpu-spatial-analysis.azp-regions',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'max-p-regions',
    symbol: 'GPUMaxPRegions',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Max-p regions',
    summary: 'Finds as many contiguous regions as possible while each meets a minimum threshold.',
    explanation:
      'Best when regions must reach a floor, such as 10,000 people, and you want the most regions. It grows regions from several random starts, then improves them. The best start wins.',
    dataTypes: {input: ['spatial-weights', 'table'], output: ['table']},
    useCases: ['find-patterns', 'classify'],
    domains: ['demographics', 'spatial-statistics'],
    params: [
      {name: 'weights', type: WEIGHTS, required: true, description: 'Contiguity graph.'},
      {name: 'values', type: F32, required: true, description: 'Similarity attribute columns.'},
      {
        name: 'extensiveValues',
        type: F32,
        required: true,
        description: 'Attribute that must reach the threshold.'
      },
      {
        name: 'threshold',
        type: F32,
        required: true,
        description: 'Minimum extensive total per region.'
      },
      {
        name: 'parameters',
        type: U32,
        required: true,
        description: 'Seed, from getGPUMaxPRegionsParameterValues.'
      },
      {name: 'startCount', type: 'number', description: 'Random starts to try.'},
      {name: 'maximumGrowthSteps', type: 'number', description: 'Region growth cap.'},
      {name: 'maximumIterations', type: 'number', description: 'Improvement round cap.'}
    ],
    outputs: [
      {name: 'labels', type: U32, description: 'Region id per place.'},
      {name: 'objective', type: F32, description: 'Within-region sum of squares.'},
      {name: 'status', type: U32, description: 'Region count and feasibility.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPUMaxPRegions, getGPUMaxPRegionsParameterValues, GPU_MAX_P_REGIONS_PARAMETER_LENGTH} from '${ANALYSIS}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'max-p'});
const parameters = new GPUParameterBuffer(device, {
  id: 'max-p-parameters', format: 'uint32', length: GPU_MAX_P_REGIONS_PARAMETER_LENGTH,
  values: getGPUMaxPRegionsParameterValues({seed: 4})
});
// weights, values, population, threshold (one row), outputs: graph views
graph.add(new GPUMaxPRegions({
  weights, values, columnCount: 2, extensiveValues: population, threshold,
  startCount: 16, parameters: parameters.importToGraph(graph),
  output: {labels, objective, status}
}));
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygons',
      seed: 9239,
      caption: 'As many regions as the population floor allows.'
    },
    related: ['skater-regions', 'azp-regions', 'region-partition-evaluation'],
    lensScenario: 'gpu-spatial-analysis.max-p-regions',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'region-partition-evaluation',
    symbol: 'GPURegionPartitionEvaluation',
    kind: 'class',
    importPath: ANALYSIS,
    title: 'Region partition evaluation',
    summary: 'Scores a region partition: sizes, within-region sum of squares and contiguity.',
    explanation:
      'Compares candidate partitions from different methods or parameters. Lower within-region sum of squares means more homogeneous regions. Pass weights to also check that every region is connected.',
    dataTypes: {input: ['table', 'spatial-weights'], output: ['table']},
    useCases: ['model', 'classify'],
    domains: ['spatial-statistics', 'demographics'],
    params: [
      {name: 'values', type: F32, required: true, description: 'Attribute columns, row-major.'},
      {name: 'labels', type: U32, required: true, description: 'Region id per place.'},
      {name: 'columnCount', type: 'number', description: 'Attribute columns per place.'},
      {name: 'labelCapacity', type: 'number', description: 'Compile-time label cap.'},
      {
        name: 'weights',
        type: 'GPUSpatialWeights | GPUChunkedSpatialWeights',
        description: 'Contiguity graph for connectivity checks.'
      },
      {
        name: 'output',
        type: 'GPURegionPartitionEvaluationOutput',
        required: true,
        description: 'Destination views.'
      }
    ],
    outputs: [
      {
        name: 'summary',
        type: F32,
        description: 'Total sum of squares, within, between, region count.'
      },
      {name: 'regionSizes', type: U32, description: 'Places per region.'},
      {name: 'regionWithinSumOfSquares', type: F32, description: 'Spread inside each region.'}
    ],
    example: `import {GPUCommandGraph} from '${GRAPH}';
import {GPURegionPartitionEvaluation} from '${ANALYSIS}';

const graph = new GPUCommandGraph(device, {id: 'evaluate'});
// values, labels (from any regionalization), weights, outputs: graph views
graph.add(
  new GPURegionPartitionEvaluation({
    values,
    columnCount: 3,
    labels,
    weights,
    output: {summary, regionSizes, regionWithinSumOfSquares}
  })
);
graph.compile().encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'histogram',
      seed: 9240,
      caption: 'Region sizes and internal spread at a glance.'
    },
    related: ['skater-regions', 'ward-regions', 'azp-regions', 'max-p-regions'],
    lensScenario: 'gpu-spatial-analysis.region-partition-evaluation',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  }
];
