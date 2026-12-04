// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import type {GPURasterExportTilesProps} from '../../../src/raster-analysis/raster-export/index';
import {RASTER_EXPORT_GRID} from './raster-export-oracle';

type RasterExportTestInput<Format extends GPURasterScalarFormat> = {
  graph: GPUCommandGraph;
  props: Omit<GPURasterExportTilesProps, 'id' | 'input'> & {
    id: string;
    input: GPURasterBufferBand<Format>;
  };
  destroy(): void;
};

export function createRasterExportInput<Format extends GPURasterScalarFormat>(
  device: Device,
  format: Format,
  values: Float32Array | Uint32Array | Int32Array,
  validity?: readonly number[]
): RasterExportTestInput<Format> {
  const graph = new GPUCommandGraph(device);
  const usage = Buffer.STORAGE | Buffer.COPY_SRC;
  const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
  const valuesBuffer = device.createBuffer({data: values, usage, byteOffset: wordBytes});
  const validityBuffer = validity
    ? device.createBuffer({data: Uint32Array.from(validity), usage, byteOffset: 2 * wordBytes})
    : undefined;
  const valuesHandle = graph.importBuffer(
    {id: 'result-values', byteLength: valuesBuffer.byteLength, usage},
    valuesBuffer
  );
  const validityHandle =
    validityBuffer &&
    graph.importBuffer(
      {id: 'result-validity', byteLength: validityBuffer.byteLength, usage},
      validityBuffer
    );
  // The band and its view use the same format. TypeScript cannot resolve the distributed band
  // type while Format is generic.
  const input = {
    id: 'result',
    format,
    storage: {
      kind: 'buffer',
      values: graph.createDataView(valuesHandle, {
        format,
        length: values.length,
        byteOffset: wordBytes
      })
    },
    validity:
      validityHandle &&
      graph.createDataView(validityHandle, {
        format: 'uint32',
        length: values.length,
        byteOffset: 2 * wordBytes
      })
  } as GPURasterBufferBand<Format>;
  const props = {
    id: 'tileoverview-test',
    grid: RASTER_EXPORT_GRID,
    input,
    valuesBuffer,
    validityBuffer,
    maximumByteLength: 396,
    maximumCoreWidth: 2,
    maximumCoreHeight: 2,
    maximumLevels: 3
  };
  return {
    graph,
    props,
    destroy: () => {
      valuesBuffer.destroy();
      validityBuffer?.destroy();
    }
  };
}
