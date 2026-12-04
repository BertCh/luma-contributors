// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_GROUP_COUNT,
  GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT,
  GPUPointCloudPlotMetrics,
  getGPUPointCloudPlotMetricsParameterValues,
  type GPUPointCloudPlotMetricsProps
} from '../../../src/pointcloud-analysis/plot-metrics/index';
import {
  GPUPointCloudRasterize,
  type GPUPointCloudRasterizeProps
} from '../../../src/pointcloud-analysis/rasterize/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  CELL_GRID,
  CELL_POINTS,
  PROBABILITIES,
  cellRowOf,
  computePlotMetricsReference,
  makeCellReferenceInput,
  makePolygonReferenceInput
} from './plot-metrics-oracle';

function makeDeclaration(pointCount = 12) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let sequence = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `plot-metrics-test-${sequence++}`, format, length);
  const props = {
    id: 'plot-metrics-test',
    membership: {
      kind: 'cells',
      grid: {...CELL_GRID, width: Number(CELL_GRID.width)},
      cellRows: view('uint32', pointCount)
    },
    elevations: view('float32', pointCount),
    sourceRows: view('uint32', pointCount),
    sourceStatus: {complete: view('uint32', 1)},
    mask: view('uint32', pointCount),
    returnNumber: view('uint32', pointCount),
    areas: view('float32', 6),
    parameters: view('float32', 6),
    output: {
      pointCount: view('uint32', 6),
      validity: view('uint32', 6),
      canopyCover: view('float32', 6),
      pointDensity: view('float32', 6),
      heightPercentile: view('float32', 30),
      returnRatio: view('float32', 90),
      status: {complete: view('uint32', 1)}
    }
  } satisfies GPUPointCloudPlotMetricsProps;
  return {graph, props, view};
}

it('derives half-open cell population, tied percentiles and missing LAS return ratios', () => {
  expect(CELL_POINTS.map(cellRowOf)).toEqual([
    0, 0, 0, 0, 1, 1, 3, 0xffffffff, 0xffffffff, 1, 2, 4
  ]);
  const result = computePlotMetricsReference(makeCellReferenceInput());
  expect(result.pointCount).toEqual([4, 2, 0, 1, 1, 0]);
  expect(result.validity).toEqual([1, 1, 0, 1, 1, 0]);
  expect(result.canopyCover).toEqual([1 / 4, 1 / 2, NaN, 1, 1, NaN]);
  expect(result.pointDensity).toEqual([2, 1, 0, 0.5, NaN, 0]);
  expect(result.heightPercentile.slice(0, 15)).toEqual([
    -4,
    0.5,
    2,
    4,
    10,
    -3,
    -1.25,
    0.5,
    2.25,
    4,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN
  ]);
  expect(result.heightPercentile.slice(15, 25)).toEqual([8, 8, 8, 8, 8, 3, 3, 3, 3, 3]);
  expect(result.returnRatio.slice(0, 15)).toEqual([0.25, 0.25, ...Array<number>(12).fill(0), 0.25]);
  expect(result.returnRatio.slice(15, 30)).toEqual([0, 0.5, ...Array<number>(13).fill(0)]);
  expect(result.returnRatio.slice(30, 45)).toEqual(Array<number>(15).fill(NaN));
  expect(result.returnRatio.slice(60, 75)).toEqual(Array<number>(15).fill(0));
});

it('counts an intersecting return in both plots and locates the empty plot row', () => {
  const result = computePlotMetricsReference(makePolygonReferenceInput());
  expect(result.pointCount).toEqual([5, 5, 0]);
  expect(result.canopyCover).toEqual([0.4, 0.4, NaN]);
  expect(result.pointDensity).toEqual([5 / 16, 5 / 16, 0]);
  expect(result.heightPercentile).toEqual([
    0,
    2,
    2,
    6,
    10,
    -2,
    0,
    2,
    6,
    10,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN
  ]);
  expect(result.returnRatio.slice(0, 2)).toEqual([0.2, 0.2]);
  expect(result.returnRatio.slice(15, 17)).toEqual([0, 0.4]);
  expect(result.returnRatio[14]).toBe(0.2);
  expect(result.returnRatio[29]).toBe(0.2);
});

it('preserves a mathematical type-7 weight smaller than the GPU contract supports', () => {
  const result = computePlotMetricsReference({
    elevations: [0, 2 ** 127],
    members: [[0, 1]],
    areas: [1],
    heightThreshold: 0,
    probabilities: [2 ** -130, 2 ** -126]
  });
  expect(result.heightPercentile).toEqual([0.125, 2]);
});

it('checks parameter inputs and preserves the supplied probability order', () => {
  expect(
    getGPUPointCloudPlotMetricsParameterValues({
      heightThreshold: -2,
      percentileProbabilities: [1, ...PROBABILITIES, 0.25]
    })
  ).toEqual(Float32Array.of(-2, 1, 0, 0.25, 0.5, 0.75, 1, 0.25));
  const checks = [
    [
      {heightThreshold: Infinity, percentileProbabilities: [0.5]},
      'heightThreshold must be a finite number'
    ],
    [
      {heightThreshold: 0, percentileProbabilities: null as never},
      'percentileProbabilities must be an array'
    ],
    [
      {heightThreshold: 0, percentileProbabilities: []},
      'percentileProbabilities.length must be an integer in [1, 32]'
    ],
    [
      {heightThreshold: 0, percentileProbabilities: new Array<number>(33).fill(1)},
      'percentileProbabilities.length must be an integer in [1, 32]'
    ],
    [
      {heightThreshold: 0, percentileProbabilities: [-0.5]},
      'percentileProbabilities[0] must be a finite number in [0, 1]'
    ],
    [
      {heightThreshold: 0, percentileProbabilities: [0.5, 1.5]},
      'percentileProbabilities[1] must be a finite number in [0, 1]'
    ],
    [
      {heightThreshold: 0, percentileProbabilities: Array<number>(1)},
      'percentileProbabilities[0] must be a finite number in [0, 1]'
    ]
  ] as const;
  for (const [settings, message] of checks) {
    expect(() => getGPUPointCloudPlotMetricsParameterValues(settings)).toThrow(
      `gpu-pointcloud-plot-metrics ${message}`
    );
  }
});

it('refuses incorrect memberships, packed layouts, capacities and scalar status', () => {
  const {props, view} = makeDeclaration();
  const oversizedCount = GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT + 1;
  const unsigned = view('uint32', 1);
  const floating = view('float32', 1);
  const polygonMembership = {
    kind: 'polygons',
    featurePolygonMembership: view('uint32', 72)
  } as const;
  const checks: [Partial<GPUPointCloudPlotMetricsProps>, string][] = [
    [{membership: undefined}, "membership.kind must be 'cells' or 'polygons'"],
    [{membership: {kind: 'unknown'} as never}, "membership.kind must be 'cells' or 'polygons'"],
    [
      {membership: {...props.membership, status: null as never}},
      'membership.status must be a record'
    ],
    [
      {membership: {...props.membership, status: {uncertainCount: unsigned}}},
      'membership.status.uncertainCount is supported only for the polygon join legacy status'
    ],
    [
      {membership: {...props.membership, status: {antimeridianUncertainCount: unsigned}}},
      'membership.status.antimeridianUncertainCount is supported only for polygon membership'
    ],
    [
      {membership: {...props.membership, grid: null as never}},
      'grid must be provided for cell membership'
    ],
    [
      {membership: {...props.membership, grid: {...CELL_GRID, width: 0}}},
      'grid.width must be an integer in'
    ],
    [
      {membership: {...props.membership, cellRows: floating as never}},
      'membership.cellRows must be packed, uint32-aligned uint32'
    ],
    [
      {membership: {...props.membership, cellRows: unsigned}},
      'membership.cellRows must have 12 rows'
    ],
    [
      {membership: {...polygonMembership, featurePolygonMembership: floating as never}},
      'membership.featurePolygonMembership must be packed, uint32-aligned uint32'
    ],
    [
      {membership: {...polygonMembership, featurePolygonMembership: unsigned}},
      'membership.featurePolygonMembership must have 72 rows'
    ],
    [
      {membership: {...polygonMembership, status: {poleUncertainCount: view('uint32', 2)}}},
      'membership.status.poleUncertainCount must have 1 rows'
    ],
    [
      {membership: polygonMembership, sourceRows: view('uint32', 700000)},
      'membership.featurePolygonMembership row count must be at most 4194304'
    ],
    [{areas: unsigned as never}, 'areas must be packed, uint32-aligned float32'],
    [{areas: floating}, 'areas must have 6 rows'],
    [
      {areas: view('float32', GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_GROUP_COUNT + 1)},
      'areas.length must be an integer in [0, 1048576]'
    ],
    [{elevations: unsigned as never}, 'elevations must be packed, uint32-aligned float32'],
    [
      {elevations: view('float32', oversizedCount)},
      'elevations.length must be an integer in [0, 4194304]'
    ],
    [{sourceRows: floating as never}, 'sourceRows must be packed, uint32-aligned uint32'],
    [
      {sourceRows: view('uint32', oversizedCount)},
      'membership point rows must be an integer in [0, 4194304]'
    ],
    [{sourceStatus: null as never}, 'sourceStatus must be a record'],
    [
      {sourceStatus: {complete: floating as never}},
      'sourceStatus.complete must be packed, uint32-aligned uint32'
    ],
    [
      {membership: {...props.membership, status: {unresolvedCount: view('uint32', 2)}}},
      'membership.status.unresolvedCount must have 1 rows'
    ],
    [{mask: unsigned}, 'mask must have 12 rows'],
    [{returnNumber: floating as never}, 'returnNumber must be packed, uint32-aligned uint32'],
    [{returnNumber: unsigned}, 'returnNumber must have 12 rows'],
    [{parameters: unsigned as never}, 'parameters must be packed, uint32-aligned float32'],
    [{parameters: floating}, 'parameters.length must be an integer in [2, 33]'],
    [{parameters: view('float32', 34)}, 'parameters.length must be an integer in [2, 33]'],
    [{output: undefined}, 'output must contain packed destinations'],
    [
      {output: {...props.output, status: undefined as never}},
      'output.status must contain a one-row uint32 complete view'
    ],
    [
      {output: {...props.output, status: {complete: undefined as never}}},
      'output.status.complete must be one packed view'
    ],
    [
      {output: {...props.output, status: {complete: floating as never}}},
      'output.status.complete must be packed, uint32-aligned uint32'
    ],
    [
      {output: {...props.output, status: {complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, overflow: unsigned} as typeof props.output.status
        }
      },
      'output.status.overflow has no writer; supported fields: complete'
    ],
    [
      {output: {...props.output, validity: props.output.pointCount}},
      'logical byte ranges must not overlap'
    ],
    [
      {output: {...props.output, pointDensity: props.areas}},
      'outputs must not share buffers with inputs'
    ]
  ];
  for (const [changes, message] of checks) {
    expect(
      () => new GPUPointCloudPlotMetrics({...props, ...changes} as GPUPointCloudPlotMetricsProps)
    ).toThrow(message);
  }
  for (const [name, length] of [
    ['pointCount', 6],
    ['validity', 6],
    ['canopyCover', 6],
    ['pointDensity', 6],
    ['heightPercentile', 30],
    ['returnRatio', 90]
  ] as const) {
    const format = props.output[name].format;
    expect(
      () =>
        new GPUPointCloudPlotMetrics({
          ...props,
          output: {...props.output, [name]: view(format, length - 1)}
        })
    ).toThrow(`plot-metrics-test output.${name} must have ${length} rows`);
  }
});

it('allows adjacent outputs in separate dispatches and rejects co-bound prefixes', () => {
  const {graph, props, view} = makeDeclaration();
  const backing = view('uint32', 96).buffer;
  const pointCount = graph.createDataView(backing, {format: 'uint32', length: 6});
  const returnRatio = graph.createDataView(backing, {
    format: 'float32',
    length: 90,
    byteOffset: 24
  });
  expect(
    () =>
      new GPUPointCloudPlotMetrics({
        ...props,
        output: {...props.output, pointCount, returnRatio}
      })
  ).not.toThrow();

  const overlappingRatios = graph.createDataView(backing, {
    format: 'float32',
    length: 90,
    byteOffset: 20
  });
  expect(
    () =>
      new GPUPointCloudPlotMetrics({
        ...props,
        output: {...props.output, pointCount, returnRatio: overlappingRatios}
      })
  ).toThrow(
    'output.pointCount chunk 0 and output.returnRatio chunk 0 logical byte ranges must not overlap'
  );

  const adjacentValidity = graph.createDataView(backing, {
    format: 'uint32',
    length: 6,
    byteOffset: 24
  });
  expect(
    () =>
      new GPUPointCloudPlotMetrics({
        ...props,
        output: {...props.output, pointCount, validity: adjacentValidity}
      })
  ).toThrow(
    'output.pointCount chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap'
  );
});

it('uses stable sorting, bounded rank lookup and only the captured destinations', () => {
  const {graph, props, view} = makeDeclaration(320);
  const originalMembership = props.membership.cellRows;
  const originalRatio = props.output.returnRatio;
  const originalSourceComplete = props.sourceStatus.complete;
  const contributor = new GPUPointCloudPlotMetrics(props);
  props.membership.cellRows = view('uint32', 320);
  props.output.returnRatio = view('float32', 1);
  props.sourceStatus.complete = view('uint32', 2);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const packing = sources.get('plot-metrics-test-pack-memberships');
  expect(packing).toContain('const GROUP_COUNT: u32 = 6u');
  expect(packing).toContain('sourceRows[sourceRowsOffset + pointRow]');
  expect(packing).toContain('atomicAdd(&returnCounts');
  for (const {source} of sources.getConfigurations('plot-metrics-test-pack-memberships')) {
    expect(source.match(/@binding\(/g)).toHaveLength(8);
  }
  expect(sources.get('plot-metrics-test-publish-population')).toContain(
    'upperBoundSortedHeights(first, last, thresholdKey)'
  );
  expect(sources.get('plot-metrics-test-publish-percentiles')).toContain(
    'multiplyUint32Wide(count - 1u, significand)'
  );
  expect(sources.get('plot-metrics-test-completeness')).toContain(
    'sourceComplete[sourceCompleteOffset] == 1u'
  );
  expect(nodes.some(node => node.id.includes('sort-height'))).toBe(true);
  expect(nodes.some(node => node.id.includes('sort-group'))).toBe(true);
  for (const [suffix, original, replacement, usage] of [
    ['pack-memberships', originalMembership, props.membership.cellRows, 'storage-read'],
    ['publish-return-ratios', originalRatio, props.output.returnRatio, 'storage-read-write'],
    ['completeness', originalSourceComplete, props.sourceStatus.complete, 'storage-read']
  ] as const) {
    const resources = nodes.find(node => node.id === `plot-metrics-test-${suffix}`)?.resources;
    expect(
      resources?.some(
        resource => 'buffer' in resource && resource.buffer === original && resource.usage === usage
      )
    ).toBe(true);
    expect(
      resources?.some(resource => 'buffer' in resource && resource.buffer === replacement)
    ).toBe(false);
  }
});

it('checks graph ownership of an empty source even when the GPU will not bind it', () => {
  const {graph, props, view} = makeDeclaration(0);
  const foreignGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const backing = createTransientView(foreignGraph, 'foreign-backing', 'float32', 64);
  const elevations = foreignGraph.createDataView(backing.buffer, {
    format: 'float32',
    length: 0,
    byteOffset: 256
  });
  const contributor = new GPUPointCloudPlotMetrics({
    ...props,
    membership: {kind: 'polygons', featurePolygonMembership: view('uint32', 0)},
    elevations
  });
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    'plot-metrics-test views must belong to the target graph'
  );
});

it('declares rasterizer cell rows only for bin mode and with a destination per point', () => {
  const {graph, props, view} = makeDeclaration();
  const floatBand = () => view('float32', 6);
  const cellRows = view('uint32', 12);
  const settings = {
    id: 'rasterize-plot-test',
    mode: 'bin',
    grid: CELL_GRID,
    positions: view('float32x3', 12),
    output: {
      pointCount: props.output.pointCount,
      minimum: floatBand(),
      maximum: floatBand(),
      mean: floatBand(),
      standardDeviation: floatBand(),
      idw: floatBand(),
      validity: props.output.validity,
      cellRows
    }
  } satisfies GPUPointCloudRasterizeProps;
  expect(() => new GPUPointCloudRasterize({...settings, mode: 'radius'})).toThrow(
    "rasterize-plot-test output.cellRows requires mode 'bin'"
  );
  expect(
    () =>
      new GPUPointCloudRasterize({
        ...settings,
        output: {...settings.output, cellRows: view('uint32', 11)}
      })
  ).toThrow('rasterize-plot-test output.cellRows must have 12 rows');
  expect(
    () =>
      new GPUPointCloudRasterize({
        ...settings,
        output: {...settings.output, cellRows: view('float32', 12) as never}
      })
  ).toThrow('rasterize-plot-test output.cellRows must be packed, uint32-aligned uint32');
  const rasterizer = new GPUPointCloudRasterize(settings);
  const nodes = rasterizer.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(rasterizer.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const population = sources.get('rasterize-plot-test-population');
  expect(population).toContain('cellRows[cellRowsOffset + index] = NO_ROW;');
  expect(population).toContain('cellRows[cellRowsOffset + index] = cellRow;');
  expect(sources.get('rasterize-plot-test-sums')).not.toContain('cellRows[cellRowsOffset + index]');
});
