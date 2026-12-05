// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateRequirement} from '../../kernels/gpu-contributor-utils';
import {BYTE_PAIR_TOKENIZER_LIMITS} from './byte-pair-config';

const PROMPT_ID = 'smolvlm-prompt';
const IMAGE_TOKEN = '<image>';
const IMAGE_DELIMITER = '<fake_token_around_image>';
const GLOBAL_IMAGE = '<global-img>';
const ROLE_PREFIX = {system: 'System', user: 'User', assistant: 'Assistant'};
// The published vocabulary contains row/column markers 1 through 6 on each axis.
const MAXIMUM_TILES_PER_AXIS = 6;
// Bound host chat processing and repeated image markers, including zero-length text parts.
const MAXIMUM_MESSAGES = 256;
const MAXIMUM_MESSAGE_PARTS = 128;
const MAXIMUM_IMAGE_TOKEN_COUNT = 256;

export type SmolVLMChatPart =
  | {type: 'text'; text: string}
  | {type: 'image'; tileGrid?: {rows: number; columns: number}};

export type SmolVLMChatMessage = {
  role: 'system' | 'user' | 'assistant';
  content: readonly SmolVLMChatPart[];
};

export type SmolVLMPromptOptions = {
  /** Number of embeddings per image or tile. Defaults to 64 for SmolVLM-256M-Instruct. */
  imageTokenCount?: number;
  /** Expand each image part to vision-token slots. Defaults to true. */
  expandImageTokens?: boolean;
  /** End with the assistant role prefix. Defaults to true. */
  addGenerationPrompt?: boolean;
};

/** Renders the SmolVLM-256M-Instruct chat template and optional Idefics3 image expansion. */
export function buildSmolVLMPrompt(
  messages: readonly SmolVLMChatMessage[],
  options: SmolVLMPromptOptions = {}
): string {
  const {imageTokenCount = 64, expandImageTokens = true, addGenerationPrompt = true} = options;
  validateCapacity(PROMPT_ID, 'imageTokenCount', imageTokenCount, 1, MAXIMUM_IMAGE_TOKEN_COUNT);
  validateCapacity(PROMPT_ID, 'messages.length', messages.length, 0, MAXIMUM_MESSAGES);
  const segments: string[] = [];
  const images: {part: Extract<SmolVLMChatPart, {type: 'image'}>; path: string}[] = [];
  let length = 0;
  function append(segment: string): void {
    length += segment.length;
    validateCapacity(
      PROMPT_ID,
      'prompt.length',
      length,
      0,
      BYTE_PAIR_TOKENIZER_LIMITS.maximumTextLength
    );
    segments.push(segment);
  }
  append('<|im_start|>');
  for (const [index, {role, content}] of messages.entries()) {
    const path = `messages[${index}]`;
    validateRequirement(
      PROMPT_ID,
      Object.hasOwn(ROLE_PREFIX, role),
      `${path}.role must be system, user or assistant`
    );
    validateCapacity(PROMPT_ID, `${path}.content.length`, content.length, 1, MAXIMUM_MESSAGE_PARTS);
    append(`${ROLE_PREFIX[role]}:${content[0].type === 'image' ? '' : ' '}`);
    for (const [partIndex, part] of content.entries()) {
      const partPath = `${path}.content[${partIndex}]`;
      if (part.type === 'text') {
        validateRequirement(
          PROMPT_ID,
          typeof part.text === 'string',
          `${partPath}.text must be a string`
        );
        append(part.text);
        continue;
      }
      validateRequirement(
        PROMPT_ID,
        part.type === 'image',
        `${partPath}.type must be text or image`
      );
      images.push({part, path: partPath});
      append(IMAGE_TOKEN);
    }
    append('<end_of_utterance>\n');
  }
  if (addGenerationPrompt) append('Assistant:');

  const unexpandedPrompt = segments.join('');
  const sections = unexpandedPrompt.split(IMAGE_TOKEN);
  validateRequirement(
    PROMPT_ID,
    sections.length === images.length + 1,
    'prompt must contain exactly one <image> placeholder per image part'
  );
  if (!expandImageTokens || images.length === 0) return unexpandedPrompt;

  const imageSlots = IMAGE_TOKEN.repeat(imageTokenCount);
  segments.length = 0;
  length = 0;
  append(sections[0]);
  for (const [index, {part, path}] of images.entries()) {
    if (part.tileGrid) {
      const {rows, columns} = part.tileGrid;
      validateCapacity(PROMPT_ID, `${path}.tileGrid.rows`, rows, 1, MAXIMUM_TILES_PER_AXIS);
      validateCapacity(PROMPT_ID, `${path}.tileGrid.columns`, columns, 1, MAXIMUM_TILES_PER_AXIS);
      for (let row = 1; row <= rows; row++) {
        for (let column = 1; column <= columns; column++) {
          append(`${IMAGE_DELIMITER}<row_${row}_col_${column}>${imageSlots}`);
        }
        append('\n');
      }
      append('\n');
    }
    append(`${IMAGE_DELIMITER}${GLOBAL_IMAGE}${imageSlots}${IMAGE_DELIMITER}`);
    append(sections[index + 1]);
  }
  return segments.join('');
}
