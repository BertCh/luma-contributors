// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import {createFewShotFixtureProps} from '../../../../analysis/test/gpu-raster/few-shot-classifier/few-shot-classifier-fixture';
import type {FewShotMapCorrectionImport} from '../../../src/gpu-raster/computation-pack/few-shot-map-correction/index';
import {GRID, MASK, VECTORS} from './correction-lens-oracle';

const BYTE_OFFSET = 4;
const DEFAULT_USAGE = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;

export function createCorrectionStorage(
  device: Device,
  method: 'prototype' | 'knn' = 'prototype',
  usageFor: (name: string) => number = () => DEFAULT_USAGE,
  {
    grid = GRID,
    sharedInputs
  }: {grid?: GPURasterMetadata; sharedInputs?: Readonly<Record<string, number>>} = {}
) {
  const buffers = new Map<string, {buffer: Buffer; length: number; byteOffset: number}>();
  let sharedBuffer: Buffer | undefined;
  const write = (name: string, values: Uint32Array | Float32Array) => {
    const {buffer, byteOffset} = buffers.get(name)!;
    buffer.write(values, byteOffset);
  };
  return {
    bind(importBuffer: FewShotMapCorrectionImport) {
      return createFewShotFixtureProps(
        (format, length, name) => {
          let binding = buffers.get(name);
          if (!binding) {
            const sharedOffset = sharedInputs?.[name];
            let buffer: Buffer;
            if (sharedOffset === undefined) {
              buffer = device.createBuffer({
                id: name,
                byteLength: 4 * (length + 2),
                usage: usageFor(name)
              });
            } else {
              sharedBuffer ??= device.createBuffer({
                id: 'shared-correction-inputs',
                byteLength: 128,
                usage: DEFAULT_USAGE
              });
              buffer = sharedBuffer;
            }
            binding = {buffer, length, byteOffset: sharedOffset ?? BYTE_OFFSET};
            buffers.set(name, binding);
          }
          return importBuffer(name, binding.buffer, format, length, binding.byteOffset);
        },
        method,
        {...grid, affine: [...grid.affine]}
      );
    },
    write,
    seed(vectors: readonly number[] = VECTORS, mask: readonly number[] = MASK) {
      write('vectors', Float32Array.from(vectors));
      write('mask', Uint32Array.from(mask));
    },
    read(name: string) {
      const {buffer, length, byteOffset} = buffers.get(name)!;
      return readPackedBuffer(buffer, byteOffset, 'uint32', length);
    },
    destroy() {
      for (const buffer of new Set([...buffers.values()].map(binding => binding.buffer))) {
        buffer.destroy();
      }
    }
  };
}
