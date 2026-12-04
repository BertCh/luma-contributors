// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {
  createGPUParquetEncodedPageBatchInputBuffer,
  planGPUParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';
import {expect, it, vi} from 'vitest';
import geospatialApiDocumentation from '../../../../docs/api/geospatial.md?raw';
import {
  frameGeoParquetFile,
  routeGeoParquetFileUpload
} from '../../src/geospatial-analysis/geoparquet-table/geoparquet-file';
import {GPUGeoParquetTable} from '../../src/geospatial-analysis/geoparquet-table/gpu-geoparquet-table';
import type {GPUGeoParquetTableOutput} from '../../src/geospatial-analysis/geoparquet-table/geoparquet-table-types';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../utils/gpu-contributor-test-utils';
import {FILE_CRS, FILE_EPOCH} from './geoparquet-file-reference';
import {
  makeNativePointBatch,
  makeNativePointSource,
  NATIVE_POINT_GEO,
  referenceNativePointGroup
} from './geoparquet-native-pagination-reference';

const fileToken = new Blob([new Uint8Array(12)]);

it('documents independent native page layouts for direct input and file framing', () => {
  const tableSection = geospatialApiDocumentation
    .split(/^## /m)
    .find(section => section.startsWith('`GPUGeoParquetTable`'));
  const [directInput, fileFraming] = (tableSection ?? '')
    .replace(/\s+/g, ' ')
    .split('### Frame and upload a complete GeoParquet file');
  expect(directInput).toContain('X and Y may have different page types and boundaries');
  expect(directInput).toContain('cumulative physical value counts at every shared page end');
  expect(directInput).toMatch(
    /direct callers must pass `nativeOffsetIndex` with `x` and `y` booleans/
  );
  expect(directInput).not.toContain('matching X and Y page types and boundaries');
  expect(fileFraming).toContain(
    'File framing accepts independently paginated native X and Y leaves'
  );
  expect(fileFraming).not.toContain('independently split native X/Y pages');
});

function createPointOutput(graph: GPUCommandGraph): GPUGeoParquetTableOutput {
  const view = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
  return {
    geometry: {
      kind: 'points',
      positionCapacity: createTransientView(graph, 'positions', 'float32x2', 4),
      featureOffsets: view('featureOffsets', 7)
    },
    validity: view('validity', 6),
    sourceFeatureRows: view('sourceFeatureRows', 6),
    status: {
      complete: view('complete'),
      invalidCount: view('invalidCount'),
      layoutInvalid: view('layoutInvalid'),
      vertexCount: view('vertexCount')
    }
  };
}

it('gives identical row group capacities and CRS for aligned and staggered leaf pages', async () => {
  const frame = (staggered: boolean) =>
    frameGeoParquetFile(fileToken, {
      openSource: () => makeNativePointSource(staggered),
      scalarColumns: ['population']
    });
  const aligned = await frame(false);
  const staggered = await frame(true);
  expect(staggered.rowCount).toBe(12);
  expect(staggered.metadata).toEqual(aligned.metadata);
  expect(staggered.metadata).toMatchObject({crs: FILE_CRS, edges: 'spherical', epoch: FILE_EPOCH});
  expect(staggered.rowGroups.map(group => [group.rowOffset, group.rowCount])).toEqual([
    [0, 6],
    [6, 6]
  ]);
  expect(staggered.rowGroups.map(group => group.outputLengths)).toEqual(
    aligned.rowGroups.map(group => group.outputLengths)
  );
  expect(staggered.rowGroups.map(group => group.outputLengths.positions)).toEqual([4, 4]);
  expect(
    staggered.rowGroups[0].pageBatch.source.columns
      .slice(0, 2)
      .map(column => column.pages.map(page => [page.valueCount, page.nonNullValueCount]))
  ).toEqual([
    [
      [2, 1],
      [1, 0],
      [3, 3]
    ],
    [
      [4, 2],
      [2, 2]
    ]
  ]);

  const first = referenceNativePointGroup(0);
  expect(first.positions).toEqual([
    0x3eaaaaab, 0x80000000, 0x40e80000, 0xc1520000, 0x3dcccccd, 0x41a40000
  ]);
  expect(first.featureOffsets).toEqual([0, 1, 1, 1, 1, 2, 3]);
  expect(first.validity).toEqual([1, 0, 0, 1, 1, 1]);
  expect(referenceNativePointGroup(1).featureOffsets).toEqual([0, 0, 1, 2, 2, 2, 3]);
});

it.each([
  [
    'short-slots',
    /^staggered-test pageBatch native x and y column slot counts must match within the row group$/
  ],
  [
    'short-values',
    /^staggered-test pageBatch native x and y physical value counts must match within the row group$/
  ],
  [
    'aligned-prefix',
    /^staggered-test pageBatch native x and y cumulative physical value counts must match at shared slot boundary 2$/
  ]
] as const)('refuses mismatched leaf coverage %s at construction', (yDamage, message) => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const pageBatch = planGPUParquetEncodedPageBatch(makeNativePointBatch(0, true, {yDamage}), {
    requireGPU: true
  });
  const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, pageBatch);
  try {
    const output = createPointOutput(graph);
    expect(
      () =>
        new GPUGeoParquetTable({
          id: 'staggered-test',
          pageBatch,
          inputBuffer,
          geo: NATIVE_POINT_GEO,
          rowCount: 6,
          output
        })
    ).toThrow(message);
  } finally {
    inputBuffer.destroy();
    device.destroy();
  }
});

it('declares disjoint overlap kernels with independent inputs and bounded bindings', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const pageBatch = planGPUParquetEncodedPageBatch(makeNativePointBatch(0, true), {
    requireGPU: true
  });
  const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, pageBatch);
  try {
    const props = {
      pageBatch,
      inputBuffer,
      geo: NATIVE_POINT_GEO,
      rowCount: 6,
      output: createPointOutput(graph)
    };
    expect(() => new GPUGeoParquetTable({...props, nativeOffsetIndex: {x: true} as never})).toThrow(
      /^GPUGeoParquetTable nativeOffsetIndex\.x and nativeOffsetIndex\.y must both be boolean when supplied$/
    );
    const table = new GPUGeoParquetTable(props);
    const nodes = table.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(table.estimatedCommandNodeCount);
    const coordinateNodes = nodes.filter(node => node.id.includes('-native-check-coordinates-'));
    const kernels = getGPUCommandNodeKernelSources(coordinateNodes);
    expect(
      kernels.map(({constants}) => [
        constants['SLOT_START'],
        constants['INVOCATION_COUNT'],
        constants['X_LOCAL_START'],
        constants['Y_LOCAL_START']
      ])
    ).toEqual([
      [0, 2, 0, 0],
      [2, 1, 0, 2],
      [3, 1, 0, 3],
      [4, 2, 1, 0]
    ]);
    expect(kernels.map(({source}) => getStorageBindingCount(source))).toEqual([8, 8, 8, 8]);
  } finally {
    inputBuffer.destroy();
    device.destroy();
  }
});

it.each([
  [
    'optional-y',
    /^GPUGeoParquetTable geometryColumn native schema must have a required or optional root and no optional children$/
  ],
  [
    'optional-xy',
    /^GPUGeoParquetTable geometryColumn native schema must have a required or optional root and no optional children$/
  ],
  [
    'z',
    /^GPUGeoParquetTable geometryColumn native encoding must contain exactly the x and y DOUBLE leaves/
  ],
  [
    'short-slots',
    /^GPUGeoParquetTable pageBatch native x and y column slot counts must match within the row group$/
  ],
  [
    'aligned-prefix',
    /^GPUGeoParquetTable pageBatch native x and y cumulative physical value counts must match at shared slot boundary 2$/
  ]
] as const)('falls back once with the whole original file on %s', async (refusal, message) => {
  const source =
    refusal === 'short-slots' || refusal === 'aligned-prefix'
      ? makeNativePointSource(true, {}, [
          makeNativePointBatch(0, true),
          makeNativePointBatch(1, true, {yDamage: refusal})
        ])
      : makeNativePointSource(true, {unsupported: refusal});
  const close = vi.spyOn(source, 'close');
  const readPages = vi.spyOn(source, 'readPages');
  const uploadFramed = vi.fn(async () => 'framed');
  const uploadFallback = vi.fn(async (original: Blob | Uint8Array, reason: unknown) => {
    expect(original).toBe(fileToken);
    expect((reason as Error).message).toMatch(message);
    expect(close).toHaveBeenCalledTimes(1);
    return 'fallback';
  });
  await expect(
    routeGeoParquetFileUpload(fileToken, {
      openSource: () => source,
      scalarColumns: ['population'],
      uploadFramed,
      uploadFallback
    })
  ).resolves.toBe('fallback');
  expect(uploadFramed).not.toHaveBeenCalled();
  expect(uploadFallback).toHaveBeenCalledTimes(1);
  if (refusal === 'optional-xy') {
    // Identical leaf paths and maximum levels to the admitted nullable-root fixture.
    expect(readPages).not.toHaveBeenCalled();
  }
});
