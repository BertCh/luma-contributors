// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {compileProjectionProgram} from '@luma.gl/graph/gpu-project';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {vi} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import type {GPURasterReprojectionProps} from '../../src/raster-analysis/gpu-raster-reprojection';
import {
  createInputBuffer,
  createOutputBuffer
} from '../../src/testing/gpu-contributor-test-utils';
import {getGPUResourceCounts, type GPUResourceCounts} from '../../src/testing/gpu-resource-counts';

const REPROJECTION_ID = 'resource-count-reprojection';
const AFFINE_PARAMETER_ID = `${REPROJECTION_ID}-affine-parameters`;
const PROJECTION_PARAMETER_ID = `${REPROJECTION_ID}-projection-parameters`;
const SOURCE_VALUES = [8, 13, 21, 34, 37.5, -6.25] as const;
const SOURCE_GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [1, 0, 2, 0, 1, 4],
  pixelInterpretation: 'area'
};
const DESTINATION_GRID: GPURasterMetadata = {
  width: 2,
  height: 1,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'area'
};
const PROJECTION_OFFSET = [3, 5] as const;
const OUTPUT_CAPACITY = 3;
const UNWRITTEN_WORD = 0xdeadbeef;

/** For these unit area grids, floor the projected center measured from the source grid corner. */
export function getReprojectionOracle(): {valueWords: number[]; validityWords: number[]} {
  const sourceRow = Math.floor(0.5 + PROJECTION_OFFSET[1] - SOURCE_GRID.affine[5]);
  const samples = Array.from({length: DESTINATION_GRID.width}, (_, destinationColumn) => {
    const sourceColumn = Math.floor(
      destinationColumn + 0.5 + PROJECTION_OFFSET[0] - SOURCE_GRID.affine[2]
    );
    return SOURCE_VALUES[sourceRow * SOURCE_GRID.width + sourceColumn];
  });
  const valueWords = Array.from(new Uint32Array(new Float32Array(samples).buffer));
  return {
    valueWords: [...valueWords, UNWRITTEN_WORD],
    validityWords: [...samples.map(() => 1), UNWRITTEN_WORD]
  };
}

export function createReprojectionFixture(device: Device) {
  const callerBuffers: Buffer[] = [];
  const destroy = () => {
    for (const buffer of callerBuffers) buffer.destroy();
  };
  try {
    const source = createInputBuffer(device, new Float32Array(SOURCE_VALUES));
    callerBuffers.push(source);
    const values = createOutputBuffer(device, OUTPUT_CAPACITY);
    callerBuffers.push(values);
    const validity = createOutputBuffer(device, OUTPUT_CAPACITY);
    callerBuffers.push(validity);
    const inverseProjection = compileProjectionProgram({
      precision: 'local-f32',
      destinationOrigin: [1, 2],
      operations: [{type: 'affine', scale: [1, 1], offset: PROJECTION_OFFSET}]
    });
    return {
      callerBuffers,
      values,
      validity,
      destroy,
      resetOutputs: () => {
        const initialWords = new Uint32Array(OUTPUT_CAPACITY).fill(UNWRITTEN_WORD);
        values.write(initialWords);
        validity.write(initialWords);
      },
      createAttempt: () => {
        const graph = new GPUCommandGraph(device);
        const props: GPURasterReprojectionProps = {
          id: REPROJECTION_ID,
          sourceGrid: SOURCE_GRID,
          destinationGrid: DESTINATION_GRID,
          inverseProjection,
          method: 'nearest',
          input: {
            id: 'source',
            format: 'float32',
            storage: {
              kind: 'buffer',
              values: importGraphBuffer(graph, 'source', source, 'float32', SOURCE_VALUES.length)
            }
          },
          output: {
            values: importGraphBuffer(graph, 'values', values, 'float32', OUTPUT_CAPACITY),
            validity: importGraphBuffer(graph, 'validity', validity, 'uint32', OUTPUT_CAPACITY)
          }
        };
        return {graph, props};
      }
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

/** Fails a real parameter upload, after both contributor-owned buffers have been allocated. */
export function injectProjectionUploadFailure(device: Device) {
  const error = new Error('injected reprojection parameter upload failure');
  const allocatedBuffers: Buffer[] = [];
  let countsAtFailure: GPUResourceCounts | undefined;
  let restoreUpload: (() => void) | undefined;
  const createBuffer = device.createBuffer.bind(device);
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
    const buffer = createBuffer(properties);
    if (buffer.id === AFFINE_PARAMETER_ID || buffer.id === PROJECTION_PARAMETER_ID) {
      allocatedBuffers.push(buffer);
    }
    if (buffer.id === PROJECTION_PARAMETER_ID) {
      const upload = vi.spyOn(buffer, 'write').mockImplementationOnce(() => {
        countsAtFailure = getGPUResourceCounts();
        throw error;
      });
      restoreUpload = () => upload.mockRestore();
    }
    return buffer;
  });
  return {
    error,
    allocatedBuffers,
    getCountsAtFailure: () => countsAtFailure,
    restore: () => {
      allocation.mockRestore();
      restoreUpload?.();
    }
  };
}
