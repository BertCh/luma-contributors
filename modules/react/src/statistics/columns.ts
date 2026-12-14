// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {definePipeline} from '../core/pipeline';
import {rollbackResources} from '../core/resources';
import type {MoranInput} from './types';

export type ResidentColumn = {
  buffer: Buffer;
  retain(): () => void;
};

type ColumnLease = ResidentColumn & {release(): void; refresh(): void};

type Upload = {
  buffer: Buffer;
  references: number;
  hostBindings: number;
  revision: symbol | undefined;
  dispose(): void;
};
const uploads = new WeakMap<Device, WeakMap<Float32Array, Upload>>();
const managed = new WeakMap<Buffer, Upload>();
const hostRevisions = new WeakMap<Float32Array, symbol>();

/** Mark an edited host column so the next binding refreshes its upload on each device. */
export function markColumnDirty(values: Float32Array): void {
  hostRevisions.set(values, Symbol());
}

/** Share live uploads of the same host view. A downstream buffer consumer can pin storage too. */
export function acquireColumn(
  device: Device,
  input: MoranInput,
  count: number,
  refreshExisting = false
): ColumnLease {
  if (device.isLost) throw new Error('Column requires a live buffer on the analysis device');
  if (!Number.isSafeInteger(count) || count < 1) {
    throw new RangeError('Column count must be a positive integer');
  }
  function validateBuffer(buffer: Buffer) {
    if (device.isLost || buffer.destroyed || buffer.device !== device) {
      throw new Error('Column requires a live buffer on the analysis device');
    }
    if (buffer.byteLength < count * 4) throw new Error(`Column requires ${count} float32 values`);
    if (!(buffer.usage & Buffer.STORAGE)) throw new Error('Column requires STORAGE usage');
  }
  function validateHostLength(values: Float32Array) {
    if (values.length !== count) throw new Error(`Column requires ${count} values`);
  }
  function writeHostValues(buffer: Buffer, values: Float32Array) {
    const revision = hostRevisions.get(values);
    const storage = values.buffer;
    const canChangeLength =
      ('resizable' in storage && storage.resizable) || ('growable' in storage && storage.growable);
    // Submit fixed-length storage to the device when the host view can change its length.
    buffer.write(canChangeLength ? values.slice(0, count) : values);
    return revision;
  }
  function upload(values: Float32Array): Upload {
    validateHostLength(values);
    const cache = uploads.get(device) ?? new WeakMap<Float32Array, Upload>();
    const current = cache.get(values);
    const byteLength = count * Float32Array.BYTES_PER_ELEMENT;
    if (current?.buffer.byteLength === byteLength) {
      validateBuffer(current.buffer);
      // Storage can survive its producer through a renderer pin or a borrowed buffer binding.
      if (
        refreshExisting ||
        current.hostBindings === 0 ||
        current.revision !== hostRevisions.get(values)
      ) {
        current.revision = writeHostValues(current.buffer, values);
      }
      return current;
    }
    const buffer = device.createBuffer({
      id: 'moran-values',
      byteLength,
      usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC
    });
    const entry: Upload = {
      buffer,
      references: 0,
      hostBindings: 0,
      revision: undefined,
      dispose() {
        if (cache.get(values) === entry) cache.delete(values);
        managed.delete(buffer);
        buffer.destroy();
      }
    };
    try {
      entry.revision = writeHostValues(buffer, values);
    } catch (cause) {
      rollbackResources('Column upload', [buffer], cause, 'write');
    }
    uploads.set(device, cache);
    cache.set(values, entry);
    managed.set(buffer, entry);
    return entry;
  }
  const hostInput = input instanceof Float32Array;
  const buffer = hostInput ? upload(input).buffer : input;
  validateBuffer(buffer);
  const entry = managed.get(buffer);
  function hold(hostBinding: boolean) {
    if (buffer.destroyed) throw new Error('Column buffer has been released');
    if (entry) {
      entry.references++;
      if (hostBinding) entry.hostBindings++;
    }
    let held = true;
    return () => {
      if (!held) return;
      held = false;
      if (entry) {
        if (hostBinding) entry.hostBindings--;
        if (--entry.references === 0) entry.dispose();
      }
    };
  }
  return {
    buffer,
    retain() {
      return hold(false);
    },
    release: hold(hostInput),
    refresh() {
      validateBuffer(buffer);
      if (hostInput && entry) {
        validateHostLength(input);
        entry.revision = writeHostValues(buffer, input);
      }
    }
  };
}

/** A session returning to a previously bound host view explicitly refreshes that upload. */
export function createColumnAcquirer(device: Device, count: number) {
  const seen = new WeakSet<Float32Array>();
  return (input: MoranInput): ColumnLease => {
    const host = input instanceof Float32Array;
    const lease = acquireColumn(device, input, count, host && seen.has(input));
    if (host) seen.add(input);
    return lease;
  };
}

export const columnPipeline = definePipeline<number, MoranInput, ResidentColumn>({
  create(device, count) {
    const acquire = createColumnAcquirer(device, count);
    let previous: {input: MoranInput; lease: ColumnLease} | undefined;
    return {
      run(input) {
        if (previous?.input === input) {
          previous.lease.refresh();
        } else {
          const lease = acquire(input);
          const old = previous;
          previous = {input, lease};
          old?.lease.release();
        }
        const {buffer, retain} = previous.lease;
        return {buffer, retain};
      },
      destroy() {
        const old = previous;
        previous = undefined;
        old?.lease.release();
      }
    };
  }
});
