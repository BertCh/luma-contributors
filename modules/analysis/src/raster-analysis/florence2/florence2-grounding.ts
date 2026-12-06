// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {pixelCentreToEdge, pixelEdgeToCentre} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  buildFlorence2Prompt,
  BYTE_PAIR_TOKENIZER_LIMITS,
  parseFlorence2Locations,
  type BytePairTokenizer,
  type Florence2PixelBox,
  type Florence2Task
} from '../../analysis-core/neural-kernels/tokenizer/index';
import {FLORENCE2_ID, FLORENCE2_MAXIMUM_POSITION_COUNT} from './florence2-parameters';

export const FLORENCE2_BASE_TOKEN_IDS = Object.freeze({
  beginning: 0,
  padding: 1,
  end: 2,
  decoderStart: 2
});

/** Source dimensions for full-frame stretch, or the submitted video frame's tensor geometry. */
export type Florence2BoxCoordinates =
  | Readonly<{width: number; height: number}>
  | Readonly<{
      tensorSize: readonly [width: number, height: number];
      cropTransform: Readonly<{
        /** Maps each tensor pixel edge to the corresponding source pixel edge. */
        tensorToSource: readonly [scaleX: number, scaleY: number, offsetX: number, offsetY: number];
      }>;
    }>;

// Case-sensitive exclusions from Microsoft's caption-to-phrase-grounding postprocessor.
const CAPTION_GROUNDING_EXCLUSIONS = new Set([
  'I',
  'a',
  'a group',
  'a set',
  'all',
  'an',
  'another',
  'any',
  'anybody',
  'anyone',
  'anything',
  'each',
  'each other',
  'everybody',
  'everyone',
  'everything',
  'few',
  'he',
  'her',
  'hers',
  'herself',
  'him',
  'himself',
  'his',
  'image',
  'images',
  'it',
  'its',
  'itself',
  'lots',
  'many',
  'me',
  'mine',
  'myself',
  'nobody',
  'none',
  'one',
  'one another',
  'oneself',
  'other objects',
  'our',
  'ours',
  'ourselves',
  'several',
  'she',
  'some',
  'somebody',
  'someone',
  'something',
  'that',
  'the',
  'the image',
  'their',
  'theirs',
  'them',
  'themselves',
  'these',
  'they',
  'this',
  'those',
  'us',
  'we',
  'what',
  'which',
  'who',
  'whom',
  'whose',
  'you',
  'your',
  'yours',
  'yourself',
  'yourselves'
]);

const LOCATION_PARTS = /<loc_[^<>]*>?|[^<]+|</gu;
const GENERATED_LOCATION_PARTS = /<loc_[^<>]*>?|<[^<>]*>|[^<]+|</gu;
const BOX_WRAPPERS = new Set(['<box>', '</box>', '<bbox>', '</bbox>']);
const CANONICAL_LOCATION = /^<loc_(?:0|[1-9][0-9]{0,2})>$/u;
// A valid scale stays positive in the producer's float32 frame identity.
const MINIMUM_POSITIVE_TRANSFORM_SCALE = 2 ** -149;

/** Produces the unpadded token IDs for the object detection or caption grounding task. */
export function encodeFlorence2Prompt(
  tokenizer: BytePairTokenizer,
  task: Florence2Task,
  caption?: string
) {
  const prompt = buildFlorence2Prompt(task, caption);
  const {beginning, end} = FLORENCE2_BASE_TOKEN_IDS;
  validateRequirement(
    FLORENCE2_ID,
    tokenizer.getTokenId('<s>') === beginning && tokenizer.getToken(beginning) === '<s>',
    'tokenizer must map <s> to BART BOS ID 0'
  );
  validateRequirement(
    FLORENCE2_ID,
    tokenizer.getTokenId('</s>') === end && tokenizer.getToken(end) === '</s>',
    'tokenizer must map </s> to BART EOS ID 2'
  );
  const {tokenIds: body, status} = tokenizer.encodeWithStatus(prompt, {addSpecialTokens: false});
  validateRequirement(
    FLORENCE2_ID,
    !body.includes(beginning) && !body.includes(end),
    'prompt body must exclude BART BOS ID 0 and EOS ID 2'
  );
  const tokenIds = new Uint32Array(body.length + 2);
  tokenIds[0] = beginning;
  tokenIds.set(body, 1);
  tokenIds[tokenIds.length - 1] = end;
  return {tokenIds, status};
}

// Generated tokens are bounded by the decoder, but a label can expand past the prompt text
// limit. Feed only the location runs to the shared parser and retain their full labels here.
function parseLongGeneratedBoxes(text: string, imageSize: {width: number; height: number}) {
  const boxes: Florence2PixelBox[] = [];
  let phrase = '';
  let invalidCount = 0;
  const run: string[] = [];
  function publishRun() {
    if (run.length % 4 !== 0) {
      invalidCount++;
    } else {
      // Keep complete tuples together. Even 4,096 nine-character tags fit the parser's bound.
      for (let start = 0; start < run.length; start += 4096) {
        const parsed = parseFlorence2Locations(run.slice(start, start + 4096).join(''), imageSize);
        invalidCount += parsed.status.invalidCount;
        for (const {box} of parsed.boxes) boxes.push({phrase, box});
      }
    }
    run.length = 0;
  }
  // Validate dimensions even if the only generated content is a label or an invalid run.
  parseFlorence2Locations('', imageSize);
  for (const [part] of text.matchAll(GENERATED_LOCATION_PARTS)) {
    if (part.startsWith('<loc_')) {
      run.push(CANONICAL_LOCATION.test(part) ? part : '<loc_>');
    } else if (part.trim().length > 0) {
      publishRun();
      if (!BOX_WRAPPERS.has(part)) phrase = part.startsWith('<') ? '' : part.trim();
    }
  }
  publishRun();
  return {boxes, status: {invalidCount}};
}

/**
 * Reads generated token IDs after the initial decoder input. Complete leading tuples survive a
 * canonical location run truncated before EOS. Coordinates are in the source's pixel-centre convention. Regions
 * outside the source (for example from letterbox padding) are left unclipped.
 */
export function decodeFlorence2Boxes(
  tokenizer: BytePairTokenizer,
  task: Florence2Task,
  generatedTokens: ArrayLike<number>,
  coordinates: Florence2BoxCoordinates
) {
  validateRequirement(
    FLORENCE2_ID,
    task === '<OD>' || task === '<CAPTION_TO_PHRASE_GROUNDING>',
    'task must be <OD> or <CAPTION_TO_PHRASE_GROUNDING>'
  );
  validateCapacity(
    FLORENCE2_ID,
    'generatedTokens.length',
    generatedTokens.length,
    0,
    FLORENCE2_MAXIMUM_POSITION_COUNT
  );
  let imageSize: {width: number; height: number};
  let tensorToSource: readonly [number, number, number, number] | undefined;
  if ('tensorSize' in coordinates) {
    const {tensorSize, cropTransform} = coordinates;
    validateRequirement(
      FLORENCE2_ID,
      Array.isArray(tensorSize) && tensorSize.length === 2,
      'coordinates.tensorSize must supply [width, height]'
    );
    tensorToSource = cropTransform?.tensorToSource;
    validateRequirement(
      FLORENCE2_ID,
      Array.isArray(tensorToSource) && tensorToSource.length === 4,
      'coordinates.cropTransform.tensorToSource must supply [scaleX, scaleY, offsetX, offsetY]'
    );
    const [scaleX, scaleY, offsetX, offsetY] = tensorToSource;
    validateFiniteNumber(
      FLORENCE2_ID,
      'coordinates.cropTransform.tensorToSource.scaleX',
      scaleX,
      MINIMUM_POSITIVE_TRANSFORM_SCALE
    );
    validateFiniteNumber(
      FLORENCE2_ID,
      'coordinates.cropTransform.tensorToSource.scaleY',
      scaleY,
      MINIMUM_POSITIVE_TRANSFORM_SCALE
    );
    validateFiniteNumber(FLORENCE2_ID, 'coordinates.cropTransform.tensorToSource.offsetX', offsetX);
    validateFiniteNumber(FLORENCE2_ID, 'coordinates.cropTransform.tensorToSource.offsetY', offsetY);
    imageSize = {width: tensorSize[0], height: tensorSize[1]};
  } else {
    imageSize = coordinates;
  }
  const tokens: number[] = [];
  let ended = false;
  const {beginning, padding, end} = FLORENCE2_BASE_TOKEN_IDS;
  for (let index = 0; index < generatedTokens.length; index++) {
    const token = generatedTokens[index];
    if (token === end || token === 0xffffffff) {
      ended = token === end;
      break;
    }
    if (token !== beginning && token !== padding) tokens.push(token);
  }
  let text = tokenizer.decode(tokens);
  let incompleteTail = 0;
  if (!ended) {
    const tail: number[] = [];
    let canonical = true;
    for (const part of text.matchAll(LOCATION_PARTS)) {
      const [value] = part;
      if (value.startsWith('<loc_')) {
        tail.push(part.index!);
        canonical = canonical && CANONICAL_LOCATION.test(value);
      } else if (value.trim().length > 0) {
        tail.length = 0;
        canonical = true;
      }
    }
    const remainder = tail.length % 4;
    if (remainder && canonical) {
      // Only a canonical run at the generation boundary has a known missing suffix.
      text = text.slice(0, tail[tail.length - remainder]);
      incompleteTail = 1;
    }
  }
  const {boxes, status} =
    text.length <= BYTE_PAIR_TOKENIZER_LIMITS.maximumTextLength
      ? parseFlorence2Locations(text, imageSize)
      : parseLongGeneratedBoxes(text, imageSize);
  const labelledBoxes = boxes.filter(result => result.phrase.length > 0);
  const invalidCount = status.invalidCount + boxes.length - labelledBoxes.length + incompleteTail;
  const taskBoxes =
    task === '<OD>'
      ? labelledBoxes
      : labelledBoxes.filter(({phrase}) => !CAPTION_GROUNDING_EXCLUSIONS.has(phrase));
  let sourceBoxes = taskBoxes;
  if (tensorToSource) {
    const [scaleX, scaleY, offsetX, offsetY] = tensorToSource;
    // The tokenizer publishes centres and the video affine maps edges.
    sourceBoxes = taskBoxes.map(
      ({phrase, box}): Florence2PixelBox => ({
        phrase,
        box: [
          pixelEdgeToCentre(pixelCentreToEdge(box[0]) * scaleX + offsetX),
          pixelEdgeToCentre(pixelCentreToEdge(box[1]) * scaleY + offsetY),
          pixelEdgeToCentre(pixelCentreToEdge(box[2]) * scaleX + offsetX),
          pixelEdgeToCentre(pixelCentreToEdge(box[3]) * scaleY + offsetY)
        ]
      })
    );
  }
  return {
    boxes: sourceBoxes,
    status: {complete: ended && invalidCount === 0 ? (1 as const) : (0 as const), invalidCount}
  };
}

/** Adapts to the RF-DETR/D-FINE pixel-edge boundary used by the text-pointing proposal packer. */
export function getFlorence2TextPointingProposals(result: ReturnType<typeof decodeFlorence2Boxes>) {
  return {
    boxes: result.boxes.map(({phrase, box}) => ({
      phrase,
      box: [
        pixelCentreToEdge(box[0]),
        pixelCentreToEdge(box[1]),
        pixelCentreToEdge(box[2]),
        pixelCentreToEdge(box[3])
      ] as const
    })),
    status: result.status
  };
}
