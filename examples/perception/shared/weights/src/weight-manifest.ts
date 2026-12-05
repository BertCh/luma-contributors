// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';

export const WEIGHT_CACHE_ID = 'perception-weight-cache';

export type PerceptionWeightModel = {
  readonly id: string;
  readonly url: string;
  /** SHA-256 of the decoded response body, in hexadecimal. */
  readonly sha256: string;
  /** Exact safetensors file length, including its header. */
  readonly bytes: number;
  readonly licence: string;
  /** Checkpoint dtype or description for a mixed or quantized checkpoint. */
  readonly dtype: string;
};

export type PerceptionWeightManifest = {
  /** Version of the example's weight manifest. Used to isolate persistent cache entries. */
  readonly version: string;
  readonly models: readonly PerceptionWeightModel[];
};

export function validateWeightCacheVersion(version: string, name: string): void {
  validateRequirement(
    WEIGHT_CACHE_ID,
    typeof version === 'string' &&
      version.length <= 80 &&
      /^[A-Za-z0-9]/.test(version) &&
      !/[^A-Za-z0-9._-]/.test(version),
    `${name} must be 1–80 letters, digits, dots, underscores or hyphens, starting with a letter or digit`
  );
}

export function captureWeightModels(
  models: PerceptionWeightManifest['models']
): ReadonlyMap<string, PerceptionWeightModel> {
  validateRequirement(WEIGHT_CACHE_ID, Array.isArray(models), 'models must be an array');
  const captured = new Map<string, PerceptionWeightModel>();
  for (const [index, entry] of models.entries()) {
    const name = `models[${index}]`;
    validateRequirement(
      WEIGHT_CACHE_ID,
      entry !== null && typeof entry === 'object',
      `${name} must be an object`
    );
    const {id, url, sha256, bytes, licence, dtype} = entry as PerceptionWeightModel;
    for (const [field, value] of Object.entries({id, url, licence, dtype})) {
      validateRequirement(
        WEIGHT_CACHE_ID,
        typeof value === 'string' && value.trim().length > 0,
        `${name}.${field} must be a nonempty string`
      );
    }
    validateRequirement(WEIGHT_CACHE_ID, !captured.has(id), `${name}.id must be unique`);
    validateRequirement(
      WEIGHT_CACHE_ID,
      typeof sha256 === 'string' && sha256.length === 64 && !/[^0-9a-f]/i.test(sha256),
      `${name}.sha256 must contain exactly 64 hexadecimal digits`
    );
    validateCapacity(WEIGHT_CACHE_ID, `${name}.bytes`, bytes, 1, Number.MAX_SAFE_INTEGER);
    captured.set(id, {
      id,
      url: resolveWeightURL(url, name),
      sha256: sha256.toLowerCase(),
      bytes,
      licence,
      dtype
    });
  }
  return captured;
}

function resolveWeightURL(url: string, name: string): string {
  const message = `${name}.url must resolve to an HTTP or HTTPS URL without user credentials`;
  let resolved: URL;
  try {
    resolved = new URL(url, globalThis.document?.baseURI ?? globalThis.location?.href);
  } catch {
    validateRequirement(WEIGHT_CACHE_ID, false, message);
  }
  validateRequirement(
    WEIGHT_CACHE_ID,
    (resolved.protocol === 'https:' || resolved.protocol === 'http:') &&
      !resolved.username &&
      !resolved.password,
    message
  );
  return resolved.href;
}
