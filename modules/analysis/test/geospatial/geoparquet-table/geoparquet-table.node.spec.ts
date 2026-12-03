// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {
  createGPUParquetEncodedPageBatchInputBuffer,
  planGPUParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';
import {expect, it} from 'vitest';
import {GPUGeoParquetTable} from '../../../src/geospatial-analysis/geoparquet-table/gpu-geoparquet-table';
import {readGeoParquetGeometryMetadata} from '../../../src/geospatial-analysis/geoparquet-table/geoparquet-metadata';
import type {GPUGeoParquetTableProps} from '../../../src/geospatial-analysis/geoparquet-table/geoparquet-table-types';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  geoMetadata,
  nativeDictionaryFixture,
  nativeLineFixture,
  pointFixture,
  polygonFixture
} from './geoparquet-table-reference';

it('uses per-column CRS metadata and distinguishes omitted CRS from explicitly unknown CRS', () => {
  expect(readGeoParquetGeometryMetadata(geoMetadata('WKB', [])).crs).toBe('OGC:CRS84');
  const projection = {type: 'ProjectedCRS', id: {authority: 'EPSG', code: 32633}};
  const geo = JSON.stringify({
    version: '1.1.0',
    primary_column: 'primary',
    columns: {
      primary: {encoding: 'WKB', geometry_types: [], crs: null},
      other: {
        encoding: 'polygon',
        geometry_types: ['Polygon'],
        crs: projection,
        epoch: 2020.25,
        edges: 'spherical'
      }
    }
  });
  expect(readGeoParquetGeometryMetadata(geo).crs).toBeNull();
  const metadata = readGeoParquetGeometryMetadata(geo, 'other');
  expect(metadata).toMatchObject({
    columnName: 'other',
    crs: projection,
    epoch: 2020.25,
    edges: 'spherical',
    encoding: 'polygon'
  });
  expect(Object.isFrozen(metadata.crs)).toBe(true);
  expect(Object.isFrozen((metadata.crs as typeof projection).id)).toBe(true);
  expect(() => readGeoParquetGeometryMetadata(geo, 'toString')).toThrow(
    /^GPUGeoParquetTable geometryColumn must name an entry/
  );
});

it('refuses malformed or unsupported metadata with the property and accepted domain', () => {
  expect(() => readGeoParquetGeometryMetadata('{')).toThrow(/^GPUGeoParquetTable geo must be/);
  expect(() => readGeoParquetGeometryMetadata('[]')).toThrow(/^GPUGeoParquetTable geo must be/);
  expect(() => readGeoParquetGeometryMetadata('{"version":"2.0.0"}')).toThrow(
    /^GPUGeoParquetTable geo\.version must be a GeoParquet 1\.x release/
  );
  expect(() =>
    readGeoParquetGeometryMetadata('{"version":"1.1.0","primary_column":"missing","columns":{}}')
  ).toThrow(/^GPUGeoParquetTable geo\.primary_column must name/);
  const metadata = (column: unknown) =>
    JSON.stringify({version: '1.1.0', primary_column: 'geometry', columns: {geometry: column}});
  const valid = {encoding: 'WKB', geometry_types: []};
  for (const [column, message] of [
    [null, /^GPUGeoParquetTable geo\.columns entry must be an object/],
    [{...valid, encoding: 'WKT'}, /^GPUGeoParquetTable geo\.columns encoding must be WKB/],
    [
      {...valid, geometry_types: [3]},
      /^GPUGeoParquetTable geo\.columns geometry_types must be an array/
    ],
    [{...valid, crs: 'EPSG:32633'}, /^GPUGeoParquetTable geo\.columns crs must be omitted/],
    [
      {...valid, edges: 'ellipsoidal'},
      /^GPUGeoParquetTable geo\.columns edges must be planar or spherical/
    ],
    [
      {...valid, epoch: '2020'},
      /^GPUGeoParquetTable geo\.columns epoch must be a finite decimal year/
    ]
  ] as const) {
    expect(() => readGeoParquetGeometryMetadata(metadata(column))).toThrow(message);
  }
});

it('uses independent hand-computed source rows, part boundaries, holes and float32 coordinates', () => {
  const points = pointFixture().expected;
  expect(points.featureOffsets).toEqual([0, 1, 1, 3, 3, 3]);
  expect(points.positions).toEqual([1 + 2 ** -23, -7.25, -100.125, 42.5, 18.75, -0.125]);
  expect(points.validity).toEqual([1, 0, 1, 1, 0]);
  expect(points.invalidCount).toBe(1);
  const lines = nativeLineFixture().expected;
  expect(lines.featureOffsets).toEqual([0, 2, 2, 2, 3]);
  expect(lines.lineOffsets).toEqual([0, 3, 3, 5]);
  expect(lines.sourceFeatureRows).toEqual([0, 1, 2, 3]);
  const polygons = polygonFixture().expected;
  expect(polygons.featureOffsets).toEqual([0, 2, 2, 3]);
  expect(polygons.polygonOffsets).toEqual([0, 2, 3, 3]);
  expect(polygons.ringOffsets).toEqual([0, 4, 8, 12]);
});

it('validates packed output shape, status writers, upload, limits and row group shape at construction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const fixture = pointFixture();
  const plan = planGPUParquetEncodedPageBatch(fixture.batch);
  const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, plan);
  const fallbackPlan = planGPUParquetEncodedPageBatch(fixture.batch, {minimumGPUByteLength: 1024});
  const fallbackBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, fallbackPlan);
  const badBuffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  const view = (name: string, length: number) => createTransientView(graph, name, 'uint32', length);
  const output = {
    geometry: {
      kind: 'points' as const,
      positionCapacity: createTransientView(graph, 'positions', 'float32x2', 16),
      featureOffsets: view('feature-offsets', 6)
    },
    validity: view('validity', 5),
    sourceFeatureRows: view('source-feature-rows', 5),
    status: {
      complete: view('complete', 1),
      invalidCount: view('invalid-count', 1),
      layoutInvalid: view('layout-invalid', 1),
      vertexCount: view('vertex-count', 1)
    }
  };
  const props: GPUGeoParquetTableProps = {
    pageBatch: plan,
    inputBuffer,
    geo: fixture.geo,
    rowCount: 5,
    output
  };
  try {
    const table = new GPUGeoParquetTable(props);
    expect(table.output.geometry).toMatchObject({
      positionCapacity: output.geometry.positionCapacity
    });
    expect(() => table.getDecodedAttributePages(graph)).toThrow(
      /^GPUGeoParquetTable graph must first add/
    );
    const noUpload = {...props, inputBuffer: badBuffer};
    const missingPlan = {...props, pageBatch: undefined as never};
    const cases: [GPUGeoParquetTableProps, RegExp][] = [
      [missingPlan, /^GPUGeoParquetTable pageBatch must be produced/],
      [noUpload, /^GPUGeoParquetTable inputBuffer must be the pageBatch upload/],
      [
        {...props, pageBatch: {...plan, pages: Array(33).fill(plan.pages[0])}},
        /^GPUGeoParquetTable pageBatch\.pages\.length must be an integer in \[0, 32\]/
      ],
      [
        {...props, rowCount: -1},
        /^GPUGeoParquetTable rowCount must be an integer in \[0, 1048576\]/
      ],
      [
        {...props, rowCount: 4},
        /^GPUGeoParquetTable rowCount must equal the WKB column valueCount/
      ],
      [
        {...props, geo: geoMetadata('WKB', ['Point Z'])},
        /^GPUGeoParquetTable geo\.columns geometry_types must declare only XY/
      ],
      [
        {...props, output: {...output, validity: output.sourceFeatureRows}},
        /^GPUGeoParquetTable output\.validity must use a distinct output buffer/
      ],
      [
        {...props, output: {...output, validity: output.status.complete}},
        /^GPUGeoParquetTable output\.validity must have 5 rows/
      ],
      [
        {...props, output: {...output, status: {...output.status, complete: output.validity}}},
        /^GPUGeoParquetTable output\.status\.complete must have 1 rows/
      ],
      [
        {
          ...props,
          output: {
            ...output,
            status: {...output.status, approximation: output.status.complete} as never
          }
        },
        /^GPUGeoParquetTable output\.status\.approximation has no writer/
      ],
      [
        {
          ...props,
          output: {...output, geometry: {...output.geometry, sourceIds: output.validity} as never}
        },
        /^GPUGeoParquetTable output\.geometry\.sourceIds has no writer/
      ],
      [
        {
          ...props,
          output: {
            ...output,
            geometry: {...output.geometry, positionCapacity: output.validity as never}
          }
        },
        /^GPUGeoParquetTable output\.geometry\.positionCapacity.*float32x2/
      ],
      [
        {
          ...props,
          output: {
            ...output,
            geometry: {
              ...output.geometry,
              positionCapacity: createTransientView(graph, 'small', 'float32x2', 1)
            }
          }
        },
        /^GPUGeoParquetTable output\.geometry\.positionCapacity\.length must be an integer in/
      ],
      [
        {
          ...props,
          pageBatch: {
            ...plan,
            pages: plan.pages.map((page, index) =>
              index === 0 ? {...page, path: ['other']} : page
            )
          }
        },
        /^GPUGeoParquetTable pageBatch planned paths and level streams for geometry/
      ],
      [
        {...props, pageBatch: fallbackPlan, inputBuffer: fallbackBuffer},
        /^GPUGeoParquetTable pageBatch\.pages must all support GPU decoding/
      ]
    ];
    for (const [invalid, message] of cases) {
      expect(() => new GPUGeoParquetTable(invalid)).toThrow(message);
    }
    const nodes = table.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(table.estimatedCommandNodeCount);
    expect(table.getDecodedAttributePages(graph).map(page => page.plan.path)).toEqual([
      ['population'],
      ['population']
    ]);
    const sources = getGPUCommandNodeKernelSources(nodes);
    const scatter = sources.find(source => source.id.includes('wkb-0-scatter'));
    expect(scatter).toBeDefined();
    expect(scatter?.source).toContain('byteLength <= PAGE_BYTE_LENGTH - byteStart');
    expect(scatter?.source).toContain('header.x != SINGLE_TYPE + 3u');
    expect(scatter?.source).toContain('prefixAt(3u, row) == prefixAt(3u, row + 1u)');
  } finally {
    inputBuffer.destroy();
    fallbackBuffer.destroy();
    badBuffer.destroy();
    device.destroy();
  }
});

it('refuses incompatible native geometry levels and unmatched coordinate pages', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const fixture = nativeLineFixture();
  const plan = planGPUParquetEncodedPageBatch(fixture.batch, {requireGPU: true});
  const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, plan);
  const view = (name: string, length: number) => createTransientView(graph, name, 'uint32', length);
  const props: GPUGeoParquetTableProps = {
    pageBatch: plan,
    inputBuffer,
    geo: fixture.geo,
    rowCount: 4,
    output: {
      geometry: {
        kind: 'lines',
        positions: createTransientView(graph, 'native-positions', 'float32x2', 5),
        featureOffsets: view('native-feature-offsets', 5),
        lineOffsets: view('native-line-offsets', 9)
      },
      validity: view('native-validity', 4),
      sourceFeatureRows: view('native-source-rows', 4),
      status: {
        complete: view('native-complete', 1),
        invalidCount: view('native-invalid-count', 1),
        layoutInvalid: view('native-layout-invalid', 1),
        vertexCount: view('native-vertex-count', 1),
        lineCount: view('native-line-count', 1)
      }
    }
  };
  try {
    const table = new GPUGeoParquetTable(props);
    expect(table.metadata.encoding).toBe('multilinestring');
    const [xColumn, yColumn] = plan.source.columns;
    const changeYColumn = (changes: Partial<typeof yColumn>) => ({
      ...plan,
      source: {...plan.source, columns: [xColumn, {...yColumn, ...changes}]}
    });
    expect(
      () =>
        new GPUGeoParquetTable({
          ...props,
          pageBatch: changeYColumn({physicalType: 'FLOAT'})
        })
    ).toThrow(/^GPUGeoParquetTable geometryColumn native encoding must contain exactly/);
    expect(
      () =>
        new GPUGeoParquetTable({
          ...props,
          pageBatch: changeYColumn({maxDefinitionLevel: 4})
        })
    ).toThrow(/^GPUGeoParquetTable geometryColumn native levels must match/);
    expect(
      () =>
        new GPUGeoParquetTable({
          ...props,
          pageBatch: {...plan, pages: plan.pages.slice(0, -1)}
        })
    ).toThrow(
      /^GPUGeoParquetTable pageBatch planned slot count for geometry.list.element.list.element.y/
    );
    expect(() => new GPUGeoParquetTable({...props, rowCount: 9})).toThrow(
      /^GPUGeoParquetTable rowCount must fit the native slot count/
    );
    expect(
      () =>
        new GPUGeoParquetTable({
          ...props,
          output: {
            ...props.output,
            status: {
              complete: props.output.status.complete,
              invalidCount: props.output.status.invalidCount,
              layoutInvalid: props.output.status.layoutInvalid,
              vertexCount: props.output.status.vertexCount
            }
          } as GPUGeoParquetTableProps['output']
        })
    ).toThrow(/^GPUGeoParquetTable output\.status\.lineCount is required/);
  } finally {
    inputBuffer.destroy();
    device.destroy();
  }
});

it('refuses both zero and out-of-range native dictionary indices without upstream validity', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = (name: string, length: number) => createTransientView(graph, name, 'uint32', length);
  const output = {
    geometry: {
      kind: 'points' as const,
      positionCapacity: createTransientView(graph, 'dictionary-points', 'float32x2', 1),
      featureOffsets: view('dictionary-feature-offsets', 2)
    },
    validity: view('dictionary-validity', 1),
    sourceFeatureRows: view('dictionary-source-rows', 1),
    status: {
      complete: view('dictionary-complete', 1),
      invalidCount: view('dictionary-invalid-count', 1),
      layoutInvalid: view('dictionary-layout-invalid', 1),
      vertexCount: view('dictionary-vertex-count', 1)
    }
  };
  try {
    for (const dictionaryIndex of [0, 1] as const) {
      const fixture = nativeDictionaryFixture(dictionaryIndex);
      const pageBatch = planGPUParquetEncodedPageBatch(fixture.batch, {requireGPU: true});
      expect(pageBatch.pages[0]).toMatchObject({values: {kind: 'dictionary-fixed'}});
      const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, pageBatch);
      try {
        expect(
          () =>
            new GPUGeoParquetTable({
              pageBatch,
              inputBuffer,
              geo: fixture.geo,
              rowCount: 1,
              output
            })
        ).toThrow(
          /^GPUGeoParquetTable pageBatch native coordinate pages must expose packed DOUBLE words with PLAIN or BYTE_STREAM_SPLIT/
        );
      } finally {
        inputBuffer.destroy();
      }
    }
  } finally {
    device.destroy();
  }
});

it('keeps the nullable polygon scatter within the eight-binding WebGPU budget', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const fixture = polygonFixture();
  const pageBatch = planGPUParquetEncodedPageBatch(fixture.batch, {requireGPU: true});
  const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, pageBatch);
  const view = (name: string, length: number) => createTransientView(graph, name, 'uint32', length);
  try {
    const table = new GPUGeoParquetTable({
      geo: fixture.geo,
      pageBatch,
      inputBuffer,
      rowCount: 3,
      output: {
        geometry: {
          kind: 'polygons',
          positions: createTransientView(graph, 'polygon-vertices', 'float32x2', 32),
          featureOffsets: view('features', 4),
          polygonOffsets: view('polygons', 40),
          ringOffsets: view('rings', 80)
        },
        validity: view('polygon-validity', 3),
        sourceFeatureRows: view('polygon-source-rows', 3),
        status: {
          complete: view('polygon-complete', 1),
          invalidCount: view('polygon-invalid-count', 1),
          layoutInvalid: view('polygon-layout-invalid', 1),
          vertexCount: view('polygon-vertex-count', 1),
          polygonCount: view('polygon-count', 1),
          ringCount: view('ring-count', 1)
        }
      }
    });
    const nodes = table.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(table.estimatedCommandNodeCount);
    const scatter = getGPUCommandNodeKernelSources(nodes).find(source =>
      source.id.includes('wkb-0-scatter')
    );
    expect(scatter?.source).toContain('var<storage, read> rowLookup');
    expect(scatter?.source).toContain('var<storage, read_write> polygonOffsets');
    expect(scatter?.source).toContain('var<storage, read_write> partOffsets');
    expect(getStorageBindingCount(scatter!.source)).toBe(8);
  } finally {
    inputBuffer.destroy();
    device.destroy();
  }
});
