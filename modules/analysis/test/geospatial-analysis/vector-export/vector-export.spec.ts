// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import initializeParquetWasm, {readParquet} from 'parquet-wasm/esm';
import parquetWasmUrl from 'parquet-wasm/esm/parquet_wasm_bg.wasm?url';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {exportGeoArrowResult} from '../../../src/geospatial-analysis/vector-export/index';
import {
  getGPURasterMaskPolygonsParameterValues,
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  GPURasterMaskPolygons,
  materializeGPURasterMaskPolygonsGeoArrow,
  type GPURasterMaskPolygonsProps,
  type GPURasterMaskPolygonsStatus
} from '../../../src/raster-analysis/mask-polygons/index';
import {MASK_POLYGON_STATUS_FIELDS} from '../../../src/raster-analysis/mask-polygons/mask-polygons-kernels';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {PROVENANCE, readNativePolygons, readWKBPolygons} from './vector-export-reference';

it('exports a submitted raster polygon with a one-cell hole in both formats', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await initializeParquetWasm({module_or_path: parquetWasmUrl});
  const graph = new GPUCommandGraph(device);
  const grid: GPURasterMaskPolygonsProps['grid'] = {
    width: 3,
    height: 3,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const mask = createInputBuffer(device, Uint32Array.of(5, 5, 5, 5, 0, 5, 5, 5, 5));
  const parameters = new GPUParameterBuffer(device, {
    id: 'vector-export-raster-parameters',
    format: 'float32',
    length: GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
    values: getGPURasterMaskPolygonsParameterValues({noDataValue: 0}, grid)
  });
  const positions = createOutputBuffer(device, 64);
  const ringOffsets = createOutputBuffer(device, 3);
  const polygonOffsets = createOutputBuffer(device, 2);
  const polygonClassValue = createOutputBuffer(device, 1);
  const polygonArea = createOutputBuffer(device, 1);
  const sourceFeatureRows = createOutputBuffer(device, 1);
  const statusBuffer = createOutputBuffer(device, MASK_POLYGON_STATUS_FIELDS.length);
  let compiled: ReturnType<GPUCommandGraph['compile']> | undefined;

  try {
    const statusHandle = importGraphBuffer(graph, 'status', statusBuffer, 'uint32').buffer;
    const status = Object.fromEntries(
      MASK_POLYGON_STATUS_FIELDS.map((name, word) => [
        name,
        graph.createDataView(statusHandle, {format: 'uint32', length: 1, byteOffset: word * 4})
      ])
    ) as GPURasterMaskPolygonsStatus;
    graph.add(
      new GPURasterMaskPolygons({
        grid,
        input: {
          id: 'mask',
          format: 'uint32',
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'mask', mask, 'uint32', 9)
          }
        },
        parameters: parameters.importToGraph(graph),
        output: {
          positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', 32),
          ringOffsets: importGraphBuffer(graph, 'rings', ringOffsets, 'uint32'),
          polygonOffsets: importGraphBuffer(graph, 'polygons', polygonOffsets, 'uint32'),
          polygonClassValue: importGraphBuffer(graph, 'classes', polygonClassValue, 'uint32'),
          polygonArea: importGraphBuffer(graph, 'areas', polygonArea, 'float32'),
          sourceFeatureRows: importGraphBuffer(graph, 'source-rows', sourceFeatureRows, 'uint32'),
          status
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    const [count, , ringCount, , vertexCount, , overflow, complete] =
      await readUint32(statusBuffer);
    expect([count, ringCount, overflow, complete]).toEqual([1, 2, 0, 1]);
    const table = materializeGPURasterMaskPolygonsGeoArrow({
      count,
      ringCount,
      vertexCount,
      positions: Float32Array.from(await readFloat32(positions)),
      ringOffsets: Uint32Array.from(await readUint32(ringOffsets)),
      polygonOffsets: Uint32Array.from(await readUint32(polygonOffsets))
    });
    const arrowFile = await exportGeoArrowResult(table, {...PROVENANCE, format: 'arrow'});
    const parquetFile = await exportGeoArrowResult(table, {...PROVENANCE, format: 'geoparquet'});
    const nativeRows = readNativePolygons(
      arrow.tableFromIPC(new Uint8Array(arrowFile)),
      'geometry'
    );
    const parquetTable = arrow.tableFromIPC(
      readParquet(new Uint8Array(parquetFile)).intoIPCStream()
    );
    const serializedRows = readWKBPolygons(parquetTable, 'geometry');
    expect(serializedRows).toEqual(nativeRows);
    expect(serializedRows).toHaveLength(1);
    const [rings] = serializedRows;
    expect(rings).toHaveLength(2);
    // The independent rectilinear reference is the 3x3 shell less the central unit square.
    expect(
      rings!.map(ring => {
        expect(ring[0]).toEqual(ring.at(-1));
        return (
          ring.slice(1).reduce((sum, [x, y], index) => {
            const [previousX, previousY] = ring[index];
            return sum + previousX * y - x * previousY;
          }, 0) / 2
        );
      })
    ).toEqual([9, -1]);
    const exterior = rings![0].slice(0, -1);
    const exteriorX = exterior.map(position => position[0]);
    const exteriorY = exterior.map(position => position[1]);
    expect([
      Math.min(...exteriorX),
      Math.min(...exteriorY),
      Math.max(...exteriorX),
      Math.max(...exteriorY)
    ]).toEqual([0, 0, 3, 3]);
    // The polygonizer drops collinear lattice vertices unless the class across the edge changes
    // (mask-polygons-oracle.ts), so the shell keeps only its four corners.
    const lowerLeft = exterior.findIndex(([x, y]) => x === 0 && y === 0);
    expect(lowerLeft).toBeGreaterThanOrEqual(0);
    expect([...exterior.slice(lowerLeft), ...exterior.slice(0, lowerLeft)]).toEqual([
      [0, 0],
      [3, 0],
      [3, 3],
      [0, 3]
    ]);
    expect(rings![1]).toEqual(
      expect.arrayContaining([
        [1, 1],
        [1, 2],
        [2, 2],
        [2, 1]
      ])
    );
  } finally {
    compiled?.destroy();
    parameters.destroy();
    for (const buffer of [
      mask,
      positions,
      ringOffsets,
      polygonOffsets,
      polygonClassValue,
      polygonArea,
      sourceFeatureRows,
      statusBuffer
    ]) {
      buffer.destroy();
    }
  }
});
