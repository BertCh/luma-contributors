// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {expect, it} from 'vitest';
import {
  buildFlorence2Prompt,
  buildSmolVLMPrompt,
  BytePairTokenizer,
  getFlorence2BaseAddedTokens,
  parseFlorence2Locations,
  type Florence2Task,
  type SmolVLMChatMessage
} from '@luma-contributors/analysis/analysis-core';
import {encodeFlorence2Prompt} from '@luma-contributors/analysis/raster-analysis';
import {
  FLORENCE_BOXES,
  FLORENCE_BOX_TEXT,
  FLORENCE_IMAGE_SIZE,
  getTokenizerFixture
} from './tokenizer-reference';

it('renders role prefixes, image-first spacing and interleaved SmolVLM content', () => {
  const messages: SmolVLMChatMessage[] = [
    {role: 'system', content: [{type: 'text', text: 'Use short answers.'}]},
    {role: 'user', content: [{type: 'image'}, {type: 'text', text: 'Describe this.'}]},
    {role: 'assistant', content: [{type: 'text', text: 'Two cats.'}]},
    {role: 'user', content: [{type: 'text', text: 'Compare: '}, {type: 'image'}]}
  ];
  expect(buildSmolVLMPrompt(messages, {expandImageTokens: false, addGenerationPrompt: false})).toBe(
    '<|im_start|>System: Use short answers.<end_of_utterance>\n' +
      'User:<image>Describe this.<end_of_utterance>\n' +
      'Assistant: Two cats.<end_of_utterance>\n' +
      'User: Compare: <image><end_of_utterance>\n'
  );
  const single = buildSmolVLMPrompt(messages.slice(1, 2));
  expect(single).toBe(
    '<|im_start|>User:<fake_token_around_image><global-img>' +
      '<image>'.repeat(64) +
      '<fake_token_around_image>Describe this.<end_of_utterance>\nAssistant:'
  );
});

it('lays out tiled SmolVLM image slots in row order before the global image', () => {
  const messages: SmolVLMChatMessage[] = [
    {
      role: 'user',
      content: [{type: 'image', tileGrid: {rows: 2, columns: 1}}]
    }
  ];
  expect(buildSmolVLMPrompt(messages, {imageTokenCount: 2})).toBe(
    '<|im_start|>User:<fake_token_around_image><row_1_col_1><image><image>\n' +
      '<fake_token_around_image><row_2_col_1><image><image>\n\n' +
      '<fake_token_around_image><global-img><image><image><fake_token_around_image>' +
      '<end_of_utterance>\nAssistant:'
  );
  expect(() => buildSmolVLMPrompt(messages, {imageTokenCount: 0})).toThrow(
    'smolvlm-prompt imageTokenCount must be an integer in [1, 256]'
  );
  expect(() =>
    buildSmolVLMPrompt([
      {
        role: 'user',
        content: [{type: 'image', tileGrid: {rows: 2, columns: 7}}]
      }
    ])
  ).toThrow('smolvlm-prompt messages[0].content[0].tileGrid.columns must be an integer in [1, 6]');
  expect(() => buildSmolVLMPrompt([{role: 'user', content: []}])).toThrow(
    'smolvlm-prompt messages[0].content.length must be an integer in [1, 128]'
  );
});

it('refuses SmolVLM text that contributes an image marker without embeddings', () => {
  const messages: SmolVLMChatMessage[][] = [
    [{role: 'user', content: [{type: 'image'}, {type: 'text', text: 'Explain <image>'}]}],
    [
      {
        role: 'user',
        content: [
          {type: 'image'},
          {type: 'text', text: 'Explain <im'},
          {type: 'text', text: 'age>'}
        ]
      }
    ]
  ];
  for (const conversation of messages) {
    for (const expandImageTokens of [true, false]) {
      expect(() => buildSmolVLMPrompt(conversation, {expandImageTokens})).toThrow(
        'smolvlm-prompt prompt must contain exactly one <image> placeholder per image part'
      );
    }
  }
});

it('expands seeded asymmetric grids in row order, followed by their global slots', () => {
  let state = 317;
  const next = (limit: number) => {
    state = (state * 16807) % 2147483647;
    return 1 + (state % limit);
  };
  for (let caseIndex = 0; caseIndex < 24; caseIndex++) {
    const rows = caseIndex === 0 ? 1 : next(6);
    const columns = caseIndex === 23 ? 6 : next(6);
    const imageTokenCount = caseIndex === 23 ? 256 : next(7);
    const text = buildSmolVLMPrompt(
      [{role: 'user', content: [{type: 'image', tileGrid: {rows, columns}}]}],
      {imageTokenCount, addGenerationPrompt: false}
    );
    const blocks = Array.from(
      text.matchAll(/<(row_\d+_col_\d+|global-img)>((?:<image>)+)/gu),
      ([, marker, slots]) => [marker, slots.length / '<image>'.length]
    );
    const expected = Array.from({length: rows * columns}, (_, index) => [
      `row_${Math.floor(index / columns) + 1}_col_${(index % columns) + 1}`,
      imageTokenCount
    ]);
    expected.push(['global-img', imageTokenCount]);
    expect(blocks).toEqual(expected);
    expect(text.match(/<image>/gu)).toHaveLength((rows * columns + 1) * imageTokenCount);
  }
});

it('renders Florence-2 detection and phrase grounding task prompts', () => {
  expect(buildFlorence2Prompt('<OD>')).toBe('Locate the objects with category name in the image.');
  expect(buildFlorence2Prompt('<CAPTION_TO_PHRASE_GROUNDING>', ' red cat. ')).toBe(
    'Locate the phrases in the caption:  red cat. '
  );
  expect(() => buildFlorence2Prompt('<OD>', 'cat')).toThrow(
    'florence2-prompt caption must be omitted'
  );
  expect(() => buildFlorence2Prompt('<CAPTION_TO_PHRASE_GROUNDING>', ' ')).toThrow(
    'florence2-prompt caption must be nonempty'
  );
  expect(() => buildFlorence2Prompt('<OCR>' as Florence2Task)).toThrow(
    'florence2-prompt task must be'
  );
});

it('encodes one BART BOS/EOS pair through the public Florence-2 entry point', () => {
  const body = 'Locate the objects with category name in the image.';
  const tokenizer = new BytePairTokenizer({
    model: {vocab: {'<s>': 0, '</s>': 2}, merges: []},
    added_tokens: [{id: 17, content: body, normalized: false}],
    post_processor: {
      type: 'RobertaProcessing',
      cls: ['<s>', 0],
      sep: ['</s>', 2],
      trim_offsets: true,
      add_prefix_space: false
    }
  });
  expect(encodeFlorence2Prompt(tokenizer, '<OD>')).toEqual({
    tokenIds: Uint32Array.of(0, 17, 2),
    status: {complete: 1, invalidCount: 0}
  });
});

it('decodes Florence-2-base processor IDs between exact reserved-token anchors', () => {
  const processorTokens = getFlorence2BaseAddedTokens();
  expect(processorTokens).toHaveLength(1024);
  expect(processorTokens[0]).toMatchObject({id: 50_265, content: '<od>'});
  expect(processorTokens[4]).toMatchObject({id: 50_269, content: '<loc_0>'});
  expect(processorTokens[1003]).toMatchObject({id: 51_268, content: '<loc_999>'});
  expect(processorTokens[1023]).toMatchObject({id: 51_288, content: '<and>'});
  expect(processorTokens.slice(4, 1004)).toEqual(
    Array.from({length: 1000}, (_, bin) => ({
      id: 50_269 + bin,
      content: `<loc_${bin}>`,
      normalized: false,
      special: true
    }))
  );

  const fixture = getTokenizerFixture();
  const tokenizer = new BytePairTokenizer({
    ...fixture,
    added_tokens: [...fixture.added_tokens, ...processorTokens]
  });
  const sequence = Uint32Array.of(40, 0, 50_269, 51_268, 41);
  const text = tokenizer.decode(sequence);
  expect(text).toBe('<s>a<loc_0><loc_999></s>');
  expect(tokenizer.encode(text)).toEqual(sequence);
  expect(tokenizer.decode(sequence, {skipSpecialTokens: true})).toBe('a');
  expect(parseFlorence2Locations(text, FLORENCE_IMAGE_SIZE, 'point')).toEqual({
    boxes: [],
    points: [{phrase: 'a', point: [0.5, 499.25]}],
    status: {complete: 1, invalidCount: 0}
  });
});

it('maps repeated boxes and standalone points to pixel bin centers on non-square images', () => {
  expect(parseFlorence2Locations(FLORENCE_BOX_TEXT, FLORENCE_IMAGE_SIZE)).toEqual({
    boxes: FLORENCE_BOXES,
    points: [],
    status: {complete: 1, invalidCount: 0}
  });
  expect(
    parseFlorence2Locations('<loc_100><loc_200><loc_500><loc_600>', FLORENCE_IMAGE_SIZE, 'point')
  ).toEqual({
    boxes: [],
    points: [
      {phrase: '', point: [200.5, 99.75]},
      {phrase: '', point: [1000.5, 299.75]}
    ],
    status: {complete: 1, invalidCount: 0}
  });
});

it('places the first and last Florence bins at integer sample centers for a 1000-pixel axis', () => {
  const imageSize = {width: 1000, height: 1000};
  const text = 'frame<loc_0><loc_0><loc_999><loc_999>';
  expect(parseFlorence2Locations(text, imageSize)).toEqual({
    boxes: [{phrase: 'frame', box: [0, 0, 999, 999]}],
    points: [],
    status: {complete: 1, invalidCount: 0}
  });
});

it('maps seeded asymmetric Florence bins from half-pixel edge positions on both axes', () => {
  let state = 223;
  const random = (limit: number) => {
    state = (state * 16807) % 2147483647;
    return state % limit;
  };
  for (let caseIndex = 0; caseIndex < 24; caseIndex++) {
    const width = caseIndex === 0 ? 1 : 1 + random(511);
    const height = 512 + random(2048);
    const left = caseIndex === 0 ? 0 : random(500);
    const top = random(500);
    const right = caseIndex === 0 ? 999 : 500 + random(500);
    const bottom = caseIndex === 23 ? 999 : 500 + random(500);
    const location = (bin: number) => `<loc_${bin}>`;
    const result = parseFlorence2Locations(
      `red fin${location(left)}${location(top)}${location(right)}${location(bottom)}`,
      {width, height}
    );
    expect(result.status).toEqual({complete: 1, invalidCount: 0});
    expect(result.points).toEqual([]);
    expect(result.boxes).toHaveLength(1);
    expect(result.boxes[0].phrase).toBe('red fin');
    for (const [axis, [bin, size]] of [
      [left, width],
      [top, height],
      [right, width],
      [bottom, height]
    ].entries()) {
      // Pixel-centre rational (2 * bin + 1) * size / 2000 - 1/2. Allow four
      // binary64 ULPs at the axis size for the different order of operations.
      const expected = ((2 * bin + 1) * size - 1000) / 2000;
      expect(Math.abs(result.boxes[0].box[axis] - expected)).toBeLessThanOrEqual(
        4 * Number.EPSILON * size
      );
    }
  }
});

it('publishes bin 500 on a 200-pixel axis in the native centre convention', () => {
  const {points} = parseFlorence2Locations(
    'cat<loc_500><loc_500>',
    {width: 200, height: 100},
    'point'
  );
  expect(points).toHaveLength(1);
  expect(points[0].point[0]).toBeCloseTo(99.6, 10);
  expect(points[0].point[1]).toBeCloseTo(49.55, 10);
});

it('isolates invalid Florence tuples and counts each omission without changing later boxes', () => {
  const text =
    '<s>bad<loc_1000><loc_1><loc_2><loc_3>' +
    'half<loc_1><loc_2></box>' +
    'backwards<loc_9><loc_1><loc_8><loc_2>' +
    'good<loc_0><loc_0><loc_1><loc_1>damaged<loc_9';
  expect(parseFlorence2Locations(text, FLORENCE_IMAGE_SIZE)).toEqual({
    boxes: [{phrase: 'good', box: [0.5, -0.25, 2.5, 0.25]}],
    points: [],
    status: {complete: 0, invalidCount: 4}
  });
  expect(parseFlorence2Locations('<s></s>', FLORENCE_IMAGE_SIZE)).toEqual({
    boxes: [],
    points: [],
    status: {complete: 1, invalidCount: 0}
  });
  expect(() => parseFlorence2Locations('', {width: 0, height: 500})).toThrow(
    'florence2-locations imageSize.width must be an integer in [1, 4294967295]'
  );
  expect(() => parseFlorence2Locations('', {width: 2000, height: 0.5})).toThrow(
    'florence2-locations imageSize.height must be an integer in [1, 4294967295]'
  );
});

it('withholds all geometry in an incomplete Florence run when alignment is ambiguous', () => {
  const ambiguous = 'cat<loc_1><loc_1><loc_2> <loc_10><loc_20><loc_30><loc_40>';
  const following = ' dog<loc_10><loc_20><loc_30><loc_40>';
  expect(parseFlorence2Locations(ambiguous + following, FLORENCE_IMAGE_SIZE)).toEqual({
    boxes: [{phrase: 'dog', box: [20.5, 9.75, 60.5, 19.75]}],
    points: [],
    status: {complete: 0, invalidCount: 1}
  });
  expect(parseFlorence2Locations(ambiguous, FLORENCE_IMAGE_SIZE)).toEqual({
    boxes: [],
    points: [],
    status: {complete: 0, invalidCount: 1}
  });
  expect(parseFlorence2Locations('cat<loc_1><loc_3><loc_4>', FLORENCE_IMAGE_SIZE, 'point')).toEqual(
    {
      boxes: [],
      points: [],
      status: {complete: 0, invalidCount: 1}
    }
  );
});
