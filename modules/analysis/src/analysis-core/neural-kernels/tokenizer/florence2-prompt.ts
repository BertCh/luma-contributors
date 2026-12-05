// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {pixelEdgeToCentre, type GPUCameraPixel} from '../../contracts/camera-geometry';
import {validateCapacity, validateRequirement} from '../../kernels/gpu-contributor-utils';
import {BYTE_PAIR_TOKENIZER_LIMITS, type BytePairAddedToken} from './byte-pair-config';

const PROMPT_ID = 'florence2-prompt';
const LOCATION_ID = 'florence2-locations';
const LOCATION_BIN_COUNT = 1000;
// The released microsoft/Florence-2-base BART tokenizer has 50,265 rows before processor additions.
const FIRST_BASE_PROCESSOR_TOKEN_ID = 50_265;
const BOX_WRAPPERS = new Set(['<box>', '</box>', '<bbox>', '</bbox>']);
const LOCATION_TOKEN = /^<loc_(0|[1-9][0-9]{0,2})>$/u;
// Capture an incomplete location tag separately so it cannot shift coordinates of another group.
const LOCATION_PARTS = /<loc_[^<>]*>?|<[^<>]*>|[^<]+|</gu;

export type Florence2Task = '<OD>' | '<CAPTION_TO_PHRASE_GROUNDING>';

/** Expands a Florence-2 task selector to the text expected by the BART encoder. */
export function buildFlorence2Prompt(task: Florence2Task, caption?: string): string {
  if (task === '<OD>') {
    validateRequirement(PROMPT_ID, caption === undefined, 'caption must be omitted for <OD>');
    return 'Locate the objects with category name in the image.';
  }
  validateRequirement(
    PROMPT_ID,
    task === '<CAPTION_TO_PHRASE_GROUNDING>',
    'task must be <OD> or <CAPTION_TO_PHRASE_GROUNDING>'
  );
  validateRequirement(
    PROMPT_ID,
    typeof caption === 'string' && caption.trim().length > 0,
    'caption must be nonempty for <CAPTION_TO_PHRASE_GROUNDING>'
  );
  const prompt = `Locate the phrases in the caption: ${caption}`;
  validateCapacity(
    PROMPT_ID,
    'prompt.length',
    prompt.length,
    0,
    BYTE_PAIR_TOKENIZER_LIMITS.maximumTextLength
  );
  return prompt;
}

/** Processor-owned tokens for the unextended tokenizer JSON of microsoft/Florence-2-base. */
export function getFlorence2BaseAddedTokens(): BytePairAddedToken[] {
  const contents = ['<od>', '</od>', '<ocr>', '</ocr>'];
  for (let bin = 0; bin < LOCATION_BIN_COUNT; bin++) contents.push(`<loc_${bin}>`);
  contents.push(
    '<cap>',
    '</cap>',
    '<ncap>',
    '</ncap>',
    '<dcap>',
    '</dcap>',
    '<grounding>',
    '</grounding>',
    '<seg>',
    '</seg>',
    '<sep>',
    '<region_cap>',
    '</region_cap>',
    '<region_to_desciption>',
    '</region_to_desciption>',
    '<proposal>',
    '</proposal>',
    '<poly>',
    '</poly>',
    '<and>'
  );
  return contents.map((content, index) => ({
    id: FIRST_BASE_PROCESSOR_TOKEN_ID + index,
    content,
    normalized: false,
    special: true
  }));
}

export type Florence2PixelBox = {
  phrase: string;
  /** Pixel-centre coordinates [minimum X, minimum Y, maximum X, maximum Y]. Pixel centres are integers. */
  box: readonly [number, number, number, number];
};

export type Florence2PixelPoint = {
  phrase: string;
  /** Pixel-centre coordinates [X, Y]. The top-left sample is at (0, 0). */
  point: GPUCameraPixel;
};

export type Florence2LocationResult = {
  boxes: Florence2PixelBox[];
  points: Florence2PixelPoint[];
  status: {
    /** All emitted location tuples were parsed, including any empty response. */
    complete: 0 | 1;
    /** Number of malformed or inverted tuples and incomplete runs that were omitted. */
    invalidCount: number;
  };
};

/**
 * Decodes generated <loc_*> tuples into pixel-centre coordinates on imageSize's grid.
 * Each bin's midpoint is first measured from the image edge. Keep special tokens in the input text.
 */
export function parseFlorence2Locations(
  text: string,
  imageSize: {width: number; height: number},
  kind: 'box' | 'point' = 'box'
): Florence2LocationResult {
  validateRequirement(LOCATION_ID, typeof text === 'string', 'text must be a Unicode string');
  validateCapacity(
    LOCATION_ID,
    'text.length',
    text.length,
    0,
    BYTE_PAIR_TOKENIZER_LIMITS.maximumTextLength
  );
  validateCapacity(LOCATION_ID, 'imageSize.width', imageSize.width, 1);
  validateCapacity(LOCATION_ID, 'imageSize.height', imageSize.height, 1);
  validateRequirement(LOCATION_ID, kind === 'box' || kind === 'point', 'kind must be box or point');

  const boxes: Florence2PixelBox[] = [];
  const points: Florence2PixelPoint[] = [];
  const tupleLength = kind === 'box' ? 4 : 2;
  const xPerBin = imageSize.width / LOCATION_BIN_COUNT;
  const yPerBin = imageSize.height / LOCATION_BIN_COUNT;
  let phrase = '';
  let invalidCount = 0;
  const bins: number[] = [];

  function publishRun(): void {
    // A missing coordinate could be anywhere in this run. Its tuple boundaries are ambiguous.
    if (bins.length % tupleLength !== 0) {
      invalidCount++;
      bins.length = 0;
      return;
    }
    for (let start = 0; start < bins.length; start += tupleLength) {
      const tuple = bins.slice(start, start + tupleLength);
      const [firstX, firstY, lastX, lastY] = tuple;
      if (tuple.some(Number.isNaN) || (kind === 'box' && (firstX > lastX || firstY > lastY))) {
        invalidCount++;
      } else {
        const x = pixelEdgeToCentre((firstX + 0.5) * xPerBin);
        const y = pixelEdgeToCentre((firstY + 0.5) * yPerBin);
        if (kind === 'box') {
          boxes.push({
            phrase,
            box: [
              x,
              y,
              pixelEdgeToCentre((lastX + 0.5) * xPerBin),
              pixelEdgeToCentre((lastY + 0.5) * yPerBin)
            ]
          });
        } else {
          points.push({phrase, point: [x, y]});
        }
      }
    }
    bins.length = 0;
  }

  for (const [part] of text.matchAll(LOCATION_PARTS)) {
    if (part.startsWith('<loc_')) {
      const location = LOCATION_TOKEN.exec(part);
      bins.push(location ? Number(location[1]) : NaN);
    } else if (part.trim().length > 0) {
      publishRun();
      if (BOX_WRAPPERS.has(part)) continue;
      // Other markup separates labels. Plain text after a run starts the next label.
      phrase = part.startsWith('<') ? '' : part.trim();
    }
  }
  publishRun();
  return {boxes, points, status: {complete: invalidCount === 0 ? 1 : 0, invalidCount}};
}
