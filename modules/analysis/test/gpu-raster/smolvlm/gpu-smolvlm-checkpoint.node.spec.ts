// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {describe, expect, it} from 'vitest';
import {
  buildSmolVLMPrompt,
  BytePairTokenizer
} from '../../../src/analysis-core/neural-kernels/index';
import {getSmolVLMWeightShapes} from '../../../src/raster-analysis/smolvlm/index';
import {
  expectCheckpointPixels,
  expectTokenizerCases,
  readCheckpointInventory,
  readCheckpointJSON
} from '../language-checkpoint-node';
import {SMOLVLM_REVISION, type CheckpointReference} from '../language-checkpoint-reference';

const directory = process.env['VITE_SMOLVLM_WEIGHTS']!;

type SmolVLMReference = CheckpointReference & {promptText: string};

describe.skipIf(!directory)('SmolVLM-256M-Instruct checkpoint on CPU', () => {
  const reference = () =>
    readCheckpointJSON<SmolVLMReference>(directory, 'reference/reference.json');

  it('matches the checkpoint tokenizer and expanded single-image chat prompt', () => {
    const expected = reference();
    const tokenizer = new BytePairTokenizer(
      readCheckpointJSON<unknown>(directory, 'tokenizer.json')
    );
    expectTokenizerCases(tokenizer, expected);
    const prompt = buildSmolVLMPrompt([
      {
        role: 'user',
        content: [{type: 'image'}, {type: 'text', text: expected.promptText}]
      }
    ]);
    expect(Array.from(tokenizer.encode(prompt))).toEqual(expected.promptIds);
  });

  it('matches the checkpoint inventory and all loader names, dimensions and dtypes', () => {
    const {tensors} = readCheckpointInventory(directory, SMOLVLM_REVISION, reference());
    const expected = Object.entries(getSmolVLMWeightShapes());
    const mismatches = expected.flatMap(([name, shape]) => {
      const tensor = tensors.get(name);
      return tensor &&
        ['F16', 'BF16', 'F32'].includes(tensor.dtype) &&
        tensor.shape.length === shape.length &&
        shape.every((axis, index) => tensor.shape[index] === axis)
        ? []
        : [
            {
              name,
              expectedShape: shape,
              actualShape: tensor?.shape,
              actualDtype: tensor?.dtype
            }
          ];
    });
    expect(mismatches).toEqual([]);
  }, 30_000);

  it('matches upstream full-tile normalization with the host preset parameters', () => {
    expectCheckpointPixels(directory, reference(), 'smolvlm-single-view', 512);
  });
});
