// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core';

/**
 * Reusable WebGPU readback slots. Each slot owns a MAP_READ | COPY_DST staging buffer and
 * copies into a persistent, caller-owned Float32Array. Keep the target attached and at its
 * original length throughout the ring's lifetime.
 *
 * WebGPU unmap unavoidably detaches the ArrayBuffer returned by getMappedRange in the
 * mapping isolate. V8's detaching protector is per isolate, so an AudioWorklet or a
 * separate Worker that never detaches a buffer is unaffected. The copy never detaches
 * the target's backing buffer, including a SharedArrayBuffer used as an audio ring.
 * Measured in headless Chromium 151 (array-buffer-detach-benchmark.spec.ts, fresh worker per
 * condition): after a WebGPU map/unmap, per-element loops over a SharedArrayBuffer-backed
 * Float32Array in that worker ran about 2.1× slower; loops over ordinary Float32Arrays were
 * unchanged, and WebGPU use without mapping changed nothing. Keep hot per-element loops over
 * shared memory out of the mapping isolate, or move data there with bulk set()/copyWithin.
 *
 * Each read creates only a temporary Float32Array view in the copy callback. luma.gl
 * creates the mapped ArrayBuffer wrapper, promises and an error-scope callback per read.
 * The aligned, directly mappable slots avoid luma.gl's fallback staging buffer and slice.
 */
export class MappedReadbackRing {
  private readonly slots: ReturnType<typeof createReadbackSlot>[] = [];

  /** Allocates one staging buffer per target, sized to the target's float32 samples. */
  constructor(device: Device, targets: readonly Float32Array[], id = 'mapped-readback') {
    validateRequirement(id, device.type === 'webgpu', 'device must be WebGPU');
    validateCapacity(id, 'targets.length', targets.length);
    for (const target of targets) {
      validateCapacity(id, 'target.byteLength', target.byteLength, 4, device.limits.maxBufferSize);
    }
    try {
      for (const [index, target] of targets.entries()) {
        const staging = device.createBuffer({
          id: `${id}-${index}`,
          byteLength: target.byteLength,
          usage: Buffer.MAP_READ | Buffer.COPY_DST
        });
        this.slots.push(createReadbackSlot(staging, target));
      }
    } catch (error) {
      this.destroy();
      throw error;
    }
  }

  /** Encodes a copy of the target's byte length from the start of a COPY_SRC buffer into the slot. */
  copyToStaging(encoder: CommandEncoder, source: Buffer, stagingIndex: number): void {
    this.slots[stagingIndex].copy(encoder, source);
  }

  /** Maps a submitted slot and fills its target. Wait for this promise before reusing the slot. */
  read(stagingIndex: number): Promise<void> {
    return this.slots[stagingIndex].read();
  }

  /** Releases the staging buffers. Call after all outstanding reads have settled. */
  destroy(): void {
    for (const {staging} of this.slots) staging.destroy();
    this.slots.length = 0;
  }
}

function createReadbackSlot(staging: Buffer, target: Float32Array) {
  const length = target.length;
  const copyOptions = {sourceBuffer: staging, destinationBuffer: staging, size: target.byteLength};

  function copyMapped(mapped: ArrayBuffer): void {
    target.set(new Float32Array(mapped, 0, length));
  }

  return {
    staging,
    copy(encoder: CommandEncoder, source: Buffer) {
      copyOptions.sourceBuffer = source;
      encoder.copyBufferToBuffer(copyOptions);
    },
    read() {
      return staging.mapAndReadAsync(copyMapped);
    }
  };
}
