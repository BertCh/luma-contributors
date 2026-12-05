// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {fetchFile} from '@loaders.gl/core';
import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  captureWeightModels,
  validateWeightCacheVersion,
  WEIGHT_CACHE_ID,
  type PerceptionWeightManifest,
  type PerceptionWeightModel
} from './weight-manifest';
import {WEIGHT_STORES, type PerceptionWeightSource} from './weight-stores';

export type PerceptionWeightProgress = {
  readonly modelId: string;
  readonly source: PerceptionWeightSource;
  /** Bytes received so far. Network progress can reach the total before digest verification. */
  readonly loadedBytes: number;
  readonly totalBytes: number;
};

export type PerceptionWeightLoadOptions = {
  readonly signal?: AbortSignal;
  readonly onProgress?: (progress: PerceptionWeightProgress) => void;
};

/** Delivery of caller-specified checkpoints for browser examples. */
export class PerceptionWeightCache {
  readonly #version: string;
  readonly #models: ReadonlyMap<string, PerceptionWeightModel>;

  constructor(manifest: PerceptionWeightManifest) {
    validateRequirement(
      WEIGHT_CACHE_ID,
      manifest !== null && typeof manifest === 'object',
      'manifest must be an object'
    );
    const {version, models} = manifest;
    validateWeightCacheVersion(version, 'version');
    this.#version = version;
    this.#models = captureWeightModels(models);
  }

  /** Returns a caller-owned buffer only after its length and SHA-256 match the manifest. */
  async load(
    modelId: string,
    {signal, onProgress}: PerceptionWeightLoadOptions = {}
  ): Promise<ArrayBuffer> {
    signal?.throwIfAborted();
    const model = this.#models.get(modelId);
    validateRequirement(
      WEIGHT_CACHE_ID,
      model !== undefined,
      'modelId must identify a model in the manifest'
    );
    const subtle = globalThis.crypto?.subtle;
    validateRequirement(
      WEIGHT_CACHE_ID,
      subtle !== undefined,
      'crypto.subtle must be available to verify SHA-256'
    );
    if (!signal) return this.#loadModel(model, subtle, undefined, onProgress);

    // Cache Storage, OPFS and SubtleCrypto do not accept a signal. Stop waiting immediately and
    // check the signal again inside the operation before progressing to another stage.
    let rejectOnAbort: (() => void) | undefined;
    const aborted = new Promise<never>((_resolve, reject) => {
      rejectOnAbort = () => reject(signal.reason);
      signal.addEventListener('abort', rejectOnAbort, {once: true});
    });
    try {
      const bytes = await Promise.race([
        aborted,
        this.#loadModel(model, subtle, signal, onProgress)
      ]);
      signal.throwIfAborted();
      return bytes;
    } finally {
      if (rejectOnAbort) signal.removeEventListener('abort', rejectOnAbort);
    }
  }

  /** Evict explicitly retired versions in both stores. Call after users of those versions stop. */
  async evictVersions(versions: readonly string[]): Promise<void> {
    validateRequirement(WEIGHT_CACHE_ID, Array.isArray(versions), 'versions must be an array');
    const retired = [...new Set(versions)];
    for (const [index, version] of retired.entries()) {
      validateWeightCacheVersion(version, `versions[${index}]`);
      validateRequirement(
        WEIGHT_CACHE_ID,
        version !== this.#version,
        `versions[${index}] must differ from the current manifest version`
      );
    }
    const removals = await Promise.allSettled(
      retired.flatMap(version => WEIGHT_STORES.map(store => store.evict(version)))
    );
    const failures = removals.flatMap(result =>
      result.status === 'rejected' ? [result.reason] : []
    );
    if (failures.length > 0) {
      throw new AggregateError(failures, `${WEIGHT_CACHE_ID} could not evict all retired versions`);
    }
  }

  async #loadModel(
    model: PerceptionWeightModel,
    subtle: SubtleCrypto,
    signal?: AbortSignal,
    onProgress?: PerceptionWeightLoadOptions['onProgress']
  ): Promise<ArrayBuffer> {
    const key = `${model.sha256}-${model.bytes}`;
    const report = (source: PerceptionWeightSource, loadedBytes: number) => {
      signal?.throwIfAborted();
      onProgress?.({modelId: model.id, source, loadedBytes, totalBytes: model.bytes});
      signal?.throwIfAborted();
    };
    for (const store of WEIGHT_STORES) {
      let cached: ArrayBuffer | undefined;
      try {
        const body = await store.read(this.#version, key, signal);
        if (body) {
          const bytes = await readWeightBytes(body, model, signal);
          signal?.throwIfAborted();
          if (await matchesDigest(subtle, bytes, model.sha256)) cached = bytes;
        }
      } catch {
        // A blocked, unreadable or corrupt cache entry is a miss.
      }
      signal?.throwIfAborted();
      if (cached) {
        report(store.source, model.bytes);
        return cached;
      }
    }

    report('network', 0);
    const response = await fetchFile(model.url, {
      signal,
      credentials: 'omit',
      cache: 'no-store',
      referrerPolicy: 'no-referrer'
    });
    if (signal?.aborted || !response.ok || response.status === 206 || !response.body) {
      void response.body?.cancel().catch(() => undefined);
      signal?.throwIfAborted();
      throw new Error(
        `${WEIGHT_CACHE_ID} ${model.id} expected a full response body (HTTP ${response.status})`
      );
    }
    // Content-Length can be absent or describe the compressed transport, so count decoded bytes.
    const bytes = await readWeightBytes(response.body, model, signal, loaded =>
      report('network', loaded)
    );
    signal?.throwIfAborted();
    const digestMatches = await matchesDigest(subtle, bytes, model.sha256);
    signal?.throwIfAborted();
    if (!digestMatches) {
      throw new Error(
        `${WEIGHT_CACHE_ID} ${model.id} response SHA-256 does not match the manifest`
      );
    }
    for (const store of WEIGHT_STORES) {
      let stored = false;
      try {
        stored = await store.write(this.#version, key, bytes, signal);
      } catch {
        // Storage is an optimization. Try the next store when access or quota fails.
      }
      signal?.throwIfAborted();
      if (stored) break;
    }
    return bytes;
  }
}

async function readWeightBytes(
  body: ReadableStream<Uint8Array>,
  model: PerceptionWeightModel,
  signal?: AbortSignal,
  onBytes?: (loaded: number) => void
): Promise<ArrayBuffer> {
  const reader = body.getReader();
  const cancel = () => {
    void reader.cancel().catch(() => undefined);
  };
  signal?.addEventListener('abort', cancel, {once: true});
  try {
    signal?.throwIfAborted();
    let loaded = 0;
    let destination: Uint8Array<ArrayBuffer> | undefined;
    for (;;) {
      const chunk = await reader.read();
      signal?.throwIfAborted();
      if (chunk.done) break;
      if (chunk.value.byteLength === 0) continue;
      if (chunk.value.byteLength > model.bytes - loaded) {
        throw new Error(
          `${WEIGHT_CACHE_ID} ${model.id} body exceeds manifest bytes (${model.bytes})`
        );
      }
      destination ??= new Uint8Array(model.bytes);
      destination.set(chunk.value, loaded);
      loaded += chunk.value.byteLength;
      onBytes?.(loaded);
    }
    if (!destination || loaded !== model.bytes) {
      throw new Error(
        `${WEIGHT_CACHE_ID} ${model.id} body has ${loaded} bytes, expected ${model.bytes}`
      );
    }
    return destination.buffer;
  } catch (error) {
    cancel();
    throw error;
  } finally {
    signal?.removeEventListener('abort', cancel);
    reader.releaseLock();
  }
}

async function matchesDigest(subtle: SubtleCrypto, bytes: ArrayBuffer, expected: string) {
  const digest = new Uint8Array(await subtle.digest('SHA-256', bytes));
  const actual = Array.from(digest, value => value.toString(16).padStart(2, '0')).join('');
  return actual === expected;
}
