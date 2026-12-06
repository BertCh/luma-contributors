// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {
  BytePairTokenizer,
  type BytePairAddedToken,
  getFlorence2BaseAddedTokens,
  type Florence2Task
} from '../../../src/analysis-core/neural-kernels/index';
import {
  encodeFlorence2Prompt,
  getFlorence2WeightLayout,
  readFlorence2WeightData
} from '../../../src/raster-analysis/florence2/index';
import {
  expectCheckpointPixels,
  expectTokenizerCases,
  readCheckpointInventory,
  readCheckpointJSON
} from '../language-checkpoint-node';
import {FLORENCE2_REVISION, type CheckpointReference} from '../language-checkpoint-reference';

const directory = process.env['VITE_FLORENCE2_WEIGHTS']!;

type Florence2Reference = CheckpointReference & {
  promptCases: {task: Florence2Task; caption: string | null; ids: number[]}[];
};

describe.skipIf(!directory)('Florence-2-base checkpoint on CPU', () => {
  const reference = () =>
    readCheckpointJSON<Florence2Reference>(directory, 'reference/reference.json');

  it('matches the extended BART tokenizer and both grounding prompts', () => {
    const expected = reference();
    const metadata = readCheckpointJSON<
      Record<string, unknown> & {added_tokens?: BytePairAddedToken[]}
    >(directory, 'tokenizer.json');
    const tokenizer = new BytePairTokenizer({
      ...metadata,
      added_tokens: [...(metadata.added_tokens ?? []), ...getFlorence2BaseAddedTokens()]
    });
    expectTokenizerCases(tokenizer, expected);
    for (const {task, caption, ids} of expected.promptCases) {
      const result = encodeFlorence2Prompt(tokenizer, task, caption ?? undefined);
      expect.soft(result.status, task).toEqual({complete: 1, invalidCount: 0});
      expect.soft(Array.from(result.tokenIds), task).toEqual(ids);
    }
  });

  it('matches the checkpoint inventory and packs the encode and decode layouts', () => {
    const {bytes} = readCheckpointInventory(directory, FLORENCE2_REVISION, reference());
    for (const stage of ['encode', 'decode'] as const) {
      const packedLengths = Object.fromEntries(
        Array.from(readFlorence2WeightData(bytes, stage), ({name, values}) => [name, values.length])
      );
      expect(packedLengths, stage).toEqual(
        Object.fromEntries(
          Object.entries(getFlorence2WeightLayout(stage)).map(([name, shape]) => [
            name,
            shape.reduce((length, dimension) => length * dimension, 1)
          ])
        )
      );
    }
  }, 120_000);

  it('matches upstream full-image normalization with the host preset parameters', () => {
    expectCheckpointPixels(directory, reference(), 'florence-2', 768);
  });
});
