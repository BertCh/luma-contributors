// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {expect} from 'vitest';
import {
  BytePairTokenizer,
  parseNeuralSafetensors
} from '../../src/analysis-core/neural-kernels/index';
import {getGPUVideoFrameTensorParameterValues} from '../../src/raster-analysis/video-frame-tensor/index';
import type {CheckpointProvenance, CheckpointReference} from './language-checkpoint-reference';

export function readCheckpointJSON<Value>(directory: string, file: string): Value {
  return JSON.parse(readFileSync(join(directory, file), 'utf8')) as Value;
}

export function expectTokenizerCases(tokenizer: BytePairTokenizer, reference: CheckpointReference) {
  for (const {label, text, addSpecialTokens, ids} of reference.tokenizerCases) {
    const result = tokenizer.encodeWithStatus(text, {addSpecialTokens});
    const name = `${label} (boundaries ${addSpecialTokens})`;
    expect.soft(result.status, name).toEqual({complete: 1, invalidCount: 0});
    expect.soft(Array.from(result.tokenIds), name).toEqual(ids);
  }
}

export function readCheckpointInventory(
  directory: string,
  revision: string,
  reference: CheckpointReference
) {
  const provenance = readCheckpointJSON<CheckpointProvenance>(directory, 'PROVENANCE.json');
  expect(provenance.revision).toBe(revision);
  expect(reference.revision).toBe(revision);
  const filename = 'model.safetensors';
  const bytes = readFileSync(join(directory, filename));
  expect(bytes.byteLength).toBe(provenance.files[filename].size);
  expect(createHash('sha256').update(bytes).digest('hex')).toBe(provenance.files[filename].sha256);
  expect(reference.checkpointSha256).toBe(provenance.files[filename].sha256);
  const {tensors} = parseNeuralSafetensors(bytes);
  expect(
    Object.fromEntries(Array.from(tensors, ([name, {dtype, shape}]) => [name, {dtype, shape}]))
  ).toEqual(readCheckpointJSON(directory, 'reference/inventory.json'));
  return {bytes, tensors};
}

export function expectCheckpointPixels(
  directory: string,
  reference: CheckpointReference,
  preset: 'smolvlm-single-view' | 'florence-2',
  side: number
) {
  expect(reference.pixelShape).toEqual([3, side, side]);
  expect(reference.resizedRgbShape).toEqual(reference.pixelShape);
  const resized = readFileSync(join(directory, 'reference/resized-rgb.u8'));
  const expected = readFileSync(join(directory, 'reference/pixels.f32'));
  const pixelCount = side ** 2;
  expect(resized.byteLength).toBe(3 * pixelCount);
  expect(expected.byteLength).toBe(resized.byteLength * 4);
  const parameters = getGPUVideoFrameTensorParameterValues({preset});
  let maximumError = 0;
  for (let index = 0; index < resized.length; index++) {
    const channel = Math.floor(index / pixelCount);
    const scaled = Math.fround(resized[index] / 255);
    const normalized = Math.fround(
      Math.fround(scaled - parameters[channel]) / parameters[channel + 3]
    );
    maximumError = Math.max(maximumError, Math.abs(normalized - expected.readFloatLE(4 * index)));
  }
  // PIL supplies the resized uint8 planes. This checks the contributor's CPU parameter packing
  // and the documented caller normalization on every pixel. The GPU video resizer is a separate path.
  expect(maximumError).toBeLessThanOrEqual(2 * 2 ** -23);
}
