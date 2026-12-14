// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  CPUData,
  CPUVector,
  GPUVector,
  getGPUVectorFormatInfo,
  makeGPUVectorFromCPUVector
} from '@luma.gl/graph/api';
import type {NetworkMultimodalTransferResult} from './multimodal-transfer-parameters';

type MultimodalColumnFormats = NetworkMultimodalTransferResult['formats'];

export type GPUNetworkMultimodalTransferUpload = {
  stateVertices: GPUVector<'uint32'>;
  transitions: GPUVector<'uint32x2'>;
  costs: GPUVector<'float32x2'>;
  endpoints: GPUVector<'uint32'>;
  /** Releases all four vectors after their GPU consumers are finished. */
  destroy(): void;
};

/**
 * Upload the prepared routing columns using luma.gl. Empty transitions and costs retain zero
 * logical rows and one physical binding row each. The caller owns the returned allocation.
 */
export function uploadGPUNetworkMultimodalTransfer(
  device: Device,
  prepared: NetworkMultimodalTransferResult
): GPUNetworkMultimodalTransferUpload {
  const {formats} = prepared;
  const allocated: {destroy(): void}[] = [];
  try {
    return {
      stateVertices: uploadColumn('stateVertices', formats.stateVertices, prepared.stateVertices),
      transitions: uploadColumn('transitions', formats.transitions, prepared.transitions),
      costs: uploadColumn('costs', formats.costs, prepared.costs),
      endpoints: uploadColumn('endpoints', formats.endpoints, prepared.endpoints),
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }

  function destroy(): void {
    for (const column of allocated) column.destroy();
    allocated.length = 0;
  }

  function uploadColumn<Format extends MultimodalColumnFormats[keyof MultimodalColumnFormats]>(
    name: string,
    format: Format,
    values: Uint32Array | Float32Array
  ): GPUVector<Format> {
    const {byteLength} = getGPUVectorFormatInfo(format);
    const length = values.byteLength / byteLength;
    if (!length) {
      const buffer = device.createBuffer({
        byteLength,
        usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC
      });
      try {
        const empty = new GPUVector({
          type: 'buffer',
          name,
          format,
          buffer,
          length: 0,
          ownsBuffer: true
        });
        allocated.push(empty);
        return empty;
      } catch (error) {
        buffer.destroy();
        throw error;
      }
    }
    const cpuData = new CPUData({buffer: values, format, length});
    const vector = makeGPUVectorFromCPUVector(
      device,
      new CPUVector({name, format, data: [cpuData]}),
      {usage: Buffer.STORAGE}
    );
    allocated.push(vector);
    return vector;
  }
}
