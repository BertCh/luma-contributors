// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUReadbackRing} from '@luma.gl/graph/gpu-core';

/** Read a word-aligned range from a resident output of the captured run. */
export type RunRead = (
  source: {readonly buffer: Buffer},
  byteOffset?: number,
  byteLength?: number
) => Promise<Uint8Array>;

type Request = {
  buffer: Buffer;
  sourceOffset: number;
  byteLength: number;
  destinationOffset: number;
  complete(bytes: Uint8Array): void;
  fail(error: unknown): void;
};

type Revision = {
  reads: WeakMap<Buffer, Map<string, Promise<Uint8Array>>>;
  pending: Set<Request>;
  queued: Request[];
};

export type RunPeekEntry = {
  format: string;
  data: Float32Array | Uint32Array | Int32Array | null;
  revision: number;
};

/** Refresh each subscription independently and publish only if its execution is current. */
export async function refreshRunPeekEntries<Source>(
  peeks: Iterable<readonly [Source, RunPeekEntry]>,
  read: (source: Source) => Promise<Uint8Array>,
  revision: number,
  isCurrent: () => boolean
): Promise<boolean> {
  const wanted = [...peeks];
  const results = await Promise.all(
    wanted.map(async ([source, entry]) => {
      try {
        const bytes = await read(source);
        const length = bytes.byteLength / 4;
        const ArrayType: new (
          buffer: ArrayBufferLike,
          byteOffset: number,
          length: number
        ) => NonNullable<RunPeekEntry['data']> = entry.format.startsWith('uint32')
          ? Uint32Array
          : entry.format.startsWith('sint32')
            ? Int32Array
            : Float32Array;
        return new ArrayType(bytes.buffer, bytes.byteOffset, length);
      } catch {
        return null;
      }
    })
  );
  if (!isCurrent()) return false;
  wanted.forEach(([, entry], index) => {
    entry.data = results[index];
    entry.revision = revision;
  });
  return true;
}

/**
 * Coalesces output reads requested in the same turn. A read is eligible only after its graph
 * has submitted. Only successful reads from that execution can serve subsequent requests.
 */
export class RunReadbacks {
  private revision: Revision | undefined;
  private ring: GPUReadbackRing | undefined;
  private readonly directMappings = new WeakMap<Buffer, Promise<void>>();
  private destroyed = false;

  constructor(private readonly device: Device) {}

  /** Call before changing inputs or submitting another execution. */
  restart(): void {
    this.invalidate('run-readback execution was superseded');
  }

  /** Call after successful graph submission. */
  settle(): void {
    if (this.destroyed) return;
    this.restart();
    this.revision = {reads: new WeakMap(), pending: new Set(), queued: []};
  }

  /** Capture the current execution, including for requests made after an await. */
  capture(options: {cache?: boolean} = {}): RunRead {
    const revision = this.revision;
    const shouldCache = options.cache ?? true;
    return async ({buffer}, sourceOffset = 0, byteLength = buffer.byteLength - sourceOffset) => {
      if (this.destroyed) throw new Error('run-readback has been disposed');
      if (!revision || this.revision !== revision) {
        throw new Error('run-readback requires the current settled execution');
      }
      if (
        !Number.isSafeInteger(sourceOffset) ||
        sourceOffset < 0 ||
        sourceOffset % 4 !== 0 ||
        !Number.isSafeInteger(byteLength) ||
        byteLength < 0 ||
        byteLength % 4 !== 0 ||
        byteLength > buffer.byteLength - sourceOffset
      ) {
        throw new Error(
          'run-readback byteOffset and byteLength must be word-aligned and within the buffer'
        );
      }
      if (buffer.destroyed) throw new Error('run-readback source buffer has been destroyed');
      if (buffer.device !== this.device) {
        throw new Error('run-readback source buffer must belong to the run device');
      }
      if ((buffer.usage & (Buffer.MAP_READ | Buffer.COPY_SRC)) === 0) {
        throw new Error('run-readback source buffer must have MAP_READ or COPY_SRC usage');
      }
      if (byteLength === 0) return new Uint8Array(0);

      let pending: Promise<Uint8Array>;
      if (shouldCache) {
        let byRange = revision.reads.get(buffer);
        if (!byRange) {
          byRange = new Map();
          revision.reads.set(buffer, byRange);
        }
        const key = `${sourceOffset}:${byteLength}`;
        const ranges = byRange;
        pending =
          ranges.get(key) ??
          this.enqueue(revision, buffer, sourceOffset, byteLength, () => {
            ranges.delete(key);
          });
        ranges.set(key, pending);
      } else {
        pending = this.enqueue(revision, buffer, sourceOffset, byteLength);
      }
      const bytes = await pending;
      if (this.revision !== revision) throw new Error('run-readback execution was superseded');
      // Keep cached bytes isolated from callers that interpret or edit their result in place.
      return shouldCache ? bytes.slice() : bytes;
    };
  }

  destroy(): void {
    this.destroyed = true;
    this.invalidate('run-readback has been disposed');
    this.ring?.destroy();
    this.ring = undefined;
  }

  private invalidate(message: string): void {
    const revision = this.revision;
    this.revision = undefined;
    if (!revision) return;
    for (const request of revision.pending) request.fail(new Error(message));
    revision.queued.length = 0;
  }

  private enqueue(
    revision: Revision,
    buffer: Buffer,
    sourceOffset: number,
    byteLength: number,
    onFailure?: () => void
  ): Promise<Uint8Array> {
    return new Promise<Uint8Array>((resolve, reject) => {
      const request: Request = {
        buffer,
        sourceOffset,
        byteLength,
        destinationOffset: 0,
        complete: bytes => {
          if (revision.pending.delete(request)) resolve(bytes);
        },
        fail: error => {
          if (!revision.pending.delete(request)) return;
          onFailure?.();
          reject(error);
        }
      };
      revision.pending.add(request);
      if (revision.queued.length === 0) queueMicrotask(() => this.flush(revision));
      revision.queued.push(request);
    });
  }

  private flush(revision: Revision): void {
    if (this.revision !== revision) return;
    const limit = this.device.limits.maxBufferSize;
    const queued = revision.queued.splice(0);
    const directlyMappable = new Map<Buffer, Request[]>();
    let batch: Request[] = [];
    let byteLength = 0;
    for (const request of queued) {
      if (request.buffer.destroyed) {
        request.fail(new Error('run-readback source buffer has been destroyed'));
        continue;
      }
      if (request.buffer.usage & Buffer.MAP_READ) {
        const ranges = directlyMappable.get(request.buffer);
        if (ranges) ranges.push(request);
        else directlyMappable.set(request.buffer, [request]);
        continue;
      }
      if (request.byteLength > limit) {
        void this.readIndividually(request);
        continue;
      }
      if (byteLength + request.byteLength > limit) {
        void this.readBatch(batch, byteLength);
        batch = [];
        byteLength = 0;
      }
      request.destinationOffset = byteLength;
      batch.push(request);
      byteLength += request.byteLength;
    }
    if (batch.length) void this.readBatch(batch, byteLength);
    for (const [buffer, requests] of directlyMappable) {
      this.mapSource(revision, buffer, requests);
    }
  }

  private mapSource(revision: Revision, buffer: Buffer, requests: readonly Request[]): void {
    const map = async () => {
      // Later turns can request more ranges while the same native buffer is still mapped.
      // Invalidation rejects queued callers, so an obsolete request never starts a new map.
      if (this.revision !== revision) return;
      try {
        let start = buffer.byteLength;
        let end = 0;
        for (const request of requests) {
          start = Math.min(start, request.sourceOffset);
          end = Math.max(end, request.sourceOffset + request.byteLength);
        }
        const bytes = await buffer.readAsync(start, end - start);
        for (const request of requests) {
          const offset = request.sourceOffset - start;
          request.complete(bytes.slice(offset, offset + request.byteLength));
        }
      } catch (error) {
        for (const request of requests) request.fail(error);
      }
    };
    const waiting = this.directMappings.get(buffer);
    const mapping = waiting ? waiting.then(map) : map();
    this.directMappings.set(buffer, mapping);
    void mapping.then(() => {
      if (this.directMappings.get(buffer) === mapping) this.directMappings.delete(buffer);
    });
  }

  private async readIndividually(request: Request): Promise<void> {
    try {
      request.complete(await request.buffer.readAsync(request.sourceOffset, request.byteLength));
    } catch (error) {
      request.fail(error);
    }
  }

  private async readBatch(batch: readonly Request[], byteLength: number): Promise<void> {
    try {
      if (!this.ring || this.ring.byteLength < byteLength) {
        this.ring?.destroy();
        this.ring = undefined;
        this.ring = new GPUReadbackRing(this.device, {
          id: 'run-readbacks',
          byteLength,
          slotCount: 2
        });
      }
      const ticket = this.ring.tryAcquire();
      // Submit the snapshot now. A wait for a slot could cross into another execution.
      if (!ticket) {
        await Promise.all(batch.map(request => this.readIndividually(request)));
        return;
      }
      let encoded = false;
      let reading = false;
      try {
        const encoder = this.device.createCommandEncoder({id: 'run-readbacks-copy'});
        try {
          for (const request of batch) {
            encoder.copyBufferToBuffer({
              sourceBuffer: request.buffer,
              sourceOffset: request.sourceOffset,
              destinationBuffer: ticket.buffer,
              destinationOffset: request.destinationOffset,
              size: request.byteLength
            });
          }
          const commands = encoder.finish();
          ticket.markEncoded({byteLength});
          encoded = true;
          this.device.submit(commands);
        } finally {
          encoder.destroy();
        }
        reading = true;
        const bytes = await ticket.read();
        for (const request of batch) {
          const offset = request.destinationOffset;
          request.complete(bytes.slice(offset, offset + request.byteLength));
        }
      } finally {
        if (encoded && !reading) {
          // A throwing submit can have queued the copy. Drain it before releasing the slot.
          const discarded = ticket.read();
          ticket.cancel();
          await discarded.catch(() => undefined);
        } else {
          ticket.cancel();
        }
      }
    } catch (error) {
      for (const request of batch) request.fail(error);
    }
  }
}
