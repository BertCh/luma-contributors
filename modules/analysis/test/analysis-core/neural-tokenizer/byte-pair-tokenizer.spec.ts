// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {expect, it} from 'vitest';
import {BytePairTokenizer} from '../../../src/analysis-core/neural-kernels/tokenizer/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats} from '../../spatial-test-utils';
import {
  EMBEDDING_PROMPT,
  EMBEDDING_ROWS,
  EMBEDDING_TOKEN_COUNT,
  getTokenizerFixture
} from './tokenizer-reference';

it('uses browser CPU token IDs as row indices for a fixed WebGPU embedding table', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tokenizer = new BytePairTokenizer(getTokenizerFixture());
  const tokenIds = tokenizer.encode(EMBEDDING_PROMPT);
  expect(tokenIds).toHaveLength(EMBEDDING_TOKEN_COUNT);
  expect(tokenizer.decode(tokenIds)).toBe(EMBEDDING_PROMPT);

  const embeddings = new Float32Array(128 * 3);
  for (let tokenId = 0; tokenId < 128; tokenId++) {
    embeddings.set([3 * tokenId - 5, 128 - tokenId, tokenId ** 2], tokenId * 3);
  }
  const fixture = makeSpatialFixture(device);
  try {
    const source = fixture.view('float32x3', embeddings);
    const indices = fixture.view('uint32', tokenIds);
    const output = fixture.view('float32x3', new Float32Array(3 * EMBEDDING_TOKEN_COUNT));
    fixture.graph.add(
      new GPUGather({
        id: 'test-embedding-lookup',
        source: source.view,
        indices: indices.view,
        output: output.view
      })
    );
    await fixture.run();
    expect(await readFloats(output.buffer)).toEqual(EMBEDDING_ROWS);
  } finally {
    fixture.destroy();
  }
});
